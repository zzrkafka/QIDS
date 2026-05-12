"""Unit tests for idsq.anomaly — anomaly safety-net detectors.

Test coverage:
- Fit scope is train_model normal-only (y == 0 rows used exclusively).
- Score direction: higher score means more anomalous.
- Threshold selection never touches test-split labels.
- Row alignment is enforced throughout.
- Model and score artifacts include correct metadata.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pytest

from idsq.anomaly.detectors import (
    IsolationForestAnomaly,
    NormalGaussianMahalanobis,
    OneClassSVMAnomaly,
    build_detector,
)
from idsq.anomaly.scores import (
    anomaly_score_frame,
    export_anomaly_model,
    export_anomaly_scores,
)
from idsq.anomaly.threshold import (
    select_benefit_threshold,
    select_normal_fpr_threshold,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────

RNG = np.random.default_rng(0)

# Normal cluster: tight Gaussian centred at 0.
NORMAL_EMBEDDINGS = RNG.normal(loc=0.0, scale=0.2, size=(200, 6)).astype(np.float32)

# Attack cluster: offset Gaussian far from normal.
ATTACK_EMBEDDINGS = RNG.normal(loc=3.0, scale=0.2, size=(80, 6)).astype(np.float32)

# Mixed embeddings (train_model): 200 normal + 80 attack
TRAIN_EMBEDDINGS = np.vstack([NORMAL_EMBEDDINGS, ATTACK_EMBEDDINGS])
TRAIN_LABELS = np.array([0] * 200 + [1] * 80, dtype=np.int8)
TRAIN_ROW_IDS = np.arange(len(TRAIN_LABELS))

# Separate evaluation set: a few normal + a few attack.
EVAL_NORMAL = RNG.normal(loc=0.0, scale=0.2, size=(30, 6)).astype(np.float32)
EVAL_ATTACK = RNG.normal(loc=3.0, scale=0.2, size=(20, 6)).astype(np.float32)
EVAL_EMBEDDINGS = np.vstack([EVAL_NORMAL, EVAL_ATTACK])
EVAL_LABELS = np.array([0] * 30 + [1] * 20, dtype=np.int8)
EVAL_ROW_IDS = np.arange(1000, 1000 + len(EVAL_LABELS))

_SEED_BUNDLE = {"main_split_seed": 42}
_DATASET = "synthetic"


def _make_detector(cls):
    """Instantiate a detector with minimal hyperparameters."""
    if cls is IsolationForestAnomaly:
        return cls(n_estimators=20, random_state=0)
    return cls()


DETECTOR_CLASSES = [
    NormalGaussianMahalanobis,
    OneClassSVMAnomaly,
    IsolationForestAnomaly,
]


# ── 1. Fit scope: normal-only ─────────────────────────────────────────────────


@pytest.mark.parametrize("cls", DETECTOR_CLASSES)
def test_fit_uses_only_normal_rows(cls):
    """Detector must be fit on train_model and must only use y==0 rows."""
    detector = _make_detector(cls)
    meta = detector.fit(
        TRAIN_EMBEDDINGS,
        TRAIN_LABELS,
        dataset=_DATASET,
        seed_bundle=_SEED_BUNDLE,
    )
    assert meta.fit_split == "train_model", "fit_split must be 'train_model'"
    assert meta.fit_normal_only is True, "fit_normal_only must be True"
    # n_fit_rows must equal the number of normal rows, not the total.
    n_normal = int(np.sum(TRAIN_LABELS == 0))
    assert meta.n_fit_rows == n_normal, (
        f"n_fit_rows={meta.n_fit_rows} should equal normal row count={n_normal}"
    )


@pytest.mark.parametrize("cls", DETECTOR_CLASSES)
def test_fit_rejects_all_attack_data(cls):
    """Fit must raise ValueError when no normal-label rows are provided."""
    detector = _make_detector(cls)
    all_attack = np.ones((50, 6), dtype=np.float32)
    all_attack_labels = np.ones(50, dtype=np.int8)
    with pytest.raises(ValueError, match="[Nn]ormal"):
        detector.fit(
            all_attack,
            all_attack_labels,
            dataset=_DATASET,
            seed_bundle=_SEED_BUNDLE,
        )


# ── 2. Score direction: higher is more anomalous ──────────────────────────────


@pytest.mark.parametrize("cls", DETECTOR_CLASSES)
def test_score_direction_higher_is_more_anomalous(cls):
    """Mean anomaly score on attack samples must exceed mean on normal samples."""
    detector = _make_detector(cls)
    detector.fit(
        TRAIN_EMBEDDINGS,
        TRAIN_LABELS,
        dataset=_DATASET,
        seed_bundle=_SEED_BUNDLE,
    )
    normal_scores = detector.score(EVAL_NORMAL)
    attack_scores = detector.score(EVAL_ATTACK)

    assert normal_scores.mean() < attack_scores.mean(), (
        f"{cls.__name__}: mean normal score ({normal_scores.mean():.4f}) "
        f"should be lower than mean attack score ({attack_scores.mean():.4f})"
    )


@pytest.mark.parametrize("cls", DETECTOR_CLASSES)
def test_score_output_shape(cls):
    """score() must return a 1-D float32 array aligned with the input rows."""
    detector = _make_detector(cls)
    detector.fit(TRAIN_EMBEDDINGS, TRAIN_LABELS, dataset=_DATASET, seed_bundle=_SEED_BUNDLE)
    scores = detector.score(EVAL_EMBEDDINGS)
    assert scores.ndim == 1
    assert scores.shape[0] == EVAL_EMBEDDINGS.shape[0]
    assert scores.dtype == np.float32


# ── 3. Threshold selection does not touch test ────────────────────────────────


def test_normal_fpr_threshold_accepts_only_calibration_split_data():
    """select_normal_fpr_threshold must work on calibration split labels only.

    We verify that the function produces a result without receiving any
    test-split data.  If the function required test labels it could not be
    called with this fixture.
    """
    detector = NormalGaussianMahalanobis()
    detector.fit(TRAIN_EMBEDDINGS, TRAIN_LABELS, dataset=_DATASET, seed_bundle=_SEED_BUNDLE)

    # Use EVAL as a stand-in for validation_calibration_threshold.
    calib_scores = detector.score(EVAL_EMBEDDINGS)
    result = select_normal_fpr_threshold(
        calib_scores,
        EVAL_LABELS,
        max_fpr=0.05,
    )

    assert result.strategy == "normal_fpr_constraint"
    assert result.split_used == "validation_calibration_threshold"
    assert np.isfinite(result.threshold)
    # FPR of the selected candidate must be <= max_fpr (when feasible).
    # With well-separated clusters this should always pass.
    assert result.selected_candidate.fpr_on_normal <= 0.05 + 1e-9, (
        f"FPR {result.selected_candidate.fpr_on_normal:.4f} exceeds max_fpr=0.05"
    )


def test_benefit_threshold_accepts_only_validation_select_data():
    """select_benefit_threshold must only use validation_select labels."""
    detector = NormalGaussianMahalanobis()
    detector.fit(TRAIN_EMBEDDINGS, TRAIN_LABELS, dataset=_DATASET, seed_bundle=_SEED_BUNDLE)

    val_scores = detector.score(EVAL_EMBEDDINGS)
    result = select_benefit_threshold(val_scores, EVAL_LABELS, beta=2.0)

    assert result.strategy == "benefit_constrained"
    assert result.split_used == "validation_select"
    assert np.isfinite(result.threshold)
    assert result.selected_candidate.fbeta >= 0.0


def test_threshold_result_records_no_test_split():
    """AnomalyThresholdResult must not reference 'test' as the split."""
    detector = NormalGaussianMahalanobis()
    detector.fit(TRAIN_EMBEDDINGS, TRAIN_LABELS, dataset=_DATASET, seed_bundle=_SEED_BUNDLE)

    scores = detector.score(EVAL_EMBEDDINGS)
    for fn in (
        lambda s, y: select_normal_fpr_threshold(s, y, max_fpr=0.05),
        lambda s, y: select_benefit_threshold(s, y, beta=2.0),
    ):
        result = fn(scores, EVAL_LABELS)
        assert "test" not in result.split_used.lower(), (
            f"split_used={result.split_used!r} must not reference test data"
        )


# ── 4. Row alignment ──────────────────────────────────────────────────────────


@pytest.mark.parametrize("cls", DETECTOR_CLASSES)
def test_score_frame_row_alignment(cls):
    """anomaly_score_frame must preserve row_id ordering."""
    detector = _make_detector(cls)
    detector.fit(TRAIN_EMBEDDINGS, TRAIN_LABELS, dataset=_DATASET, seed_bundle=_SEED_BUNDLE)

    frame = anomaly_score_frame(
        detector,
        EVAL_EMBEDDINGS,
        row_ids=EVAL_ROW_IDS,
        labels=EVAL_LABELS,
        split="validation_select",
    )

    assert list(frame["row_id"]) == EVAL_ROW_IDS.tolist(), "row_id order must be preserved"
    assert list(frame["y_true"]) == EVAL_LABELS.tolist()
    assert len(frame) == len(EVAL_EMBEDDINGS)


def test_score_frame_raises_on_row_id_mismatch():
    """anomaly_score_frame must raise when row_ids do not align with embeddings."""
    detector = NormalGaussianMahalanobis()
    detector.fit(TRAIN_EMBEDDINGS, TRAIN_LABELS, dataset=_DATASET, seed_bundle=_SEED_BUNDLE)

    wrong_row_ids = np.arange(5)  # len=5, but EVAL has 50 rows
    with pytest.raises(ValueError, match="row_ids"):
        anomaly_score_frame(
            detector,
            EVAL_EMBEDDINGS,
            row_ids=wrong_row_ids,
            labels=EVAL_LABELS,
            split="validation_select",
        )


def test_score_frame_raises_on_label_mismatch():
    """anomaly_score_frame must raise when labels do not align with embeddings."""
    detector = NormalGaussianMahalanobis()
    detector.fit(TRAIN_EMBEDDINGS, TRAIN_LABELS, dataset=_DATASET, seed_bundle=_SEED_BUNDLE)

    wrong_labels = np.zeros(5, dtype=np.int8)
    with pytest.raises(ValueError, match="labels"):
        anomaly_score_frame(
            detector,
            EVAL_EMBEDDINGS,
            row_ids=EVAL_ROW_IDS,
            labels=wrong_labels,
            split="validation_select",
        )


# ── 5. Artifact export ────────────────────────────────────────────────────────


@pytest.mark.parametrize("cls", DETECTOR_CLASSES)
def test_export_anomaly_scores_parquet_and_sidecar(cls, tmp_path):
    """export_anomaly_scores must write Parquet + JSON sidecar with metadata."""
    detector = _make_detector(cls)
    detector.fit(TRAIN_EMBEDDINGS, TRAIN_LABELS, dataset=_DATASET, seed_bundle=_SEED_BUNDLE)

    out_path = tmp_path / "scores" / "anomaly_val.parquet"
    export = export_anomaly_scores(
        out_path,
        detector,
        EVAL_EMBEDDINGS,
        dataset=_DATASET,
        split="validation_select",
        row_ids=EVAL_ROW_IDS,
        labels=EVAL_LABELS,
        seed_bundle=_SEED_BUNDLE,
        config_hash="abc123",
    )

    assert export.parquet_path.exists()
    assert export.sidecar_path.exists()

    sidecar = json.loads(export.sidecar_path.read_text(encoding="utf-8"))
    assert sidecar["detector_name"] == cls.detector_name  # type: ignore[attr-defined]
    assert sidecar["fit_normal_only"] is True
    assert sidecar["score_direction"] == "higher_is_more_anomalous"
    assert sidecar["split"] == "validation_select"
    assert len(sidecar["row_ids"]) == len(EVAL_EMBEDDINGS)

    import pyarrow.parquet as pq
    table = pq.read_table(export.parquet_path)
    assert set(table.schema.names) >= {"row_id", "split", "y_true", "anomaly_score"}


def test_export_anomaly_model_pickle_and_sidecar(tmp_path):
    """export_anomaly_model must pickle detector and write JSON sidecar."""
    detector = NormalGaussianMahalanobis()
    detector.fit(TRAIN_EMBEDDINGS, TRAIN_LABELS, dataset=_DATASET, seed_bundle=_SEED_BUNDLE)

    pkl_path = tmp_path / "models" / "gaussian_mahalanobis.pkl"
    export_anomaly_model(
        pkl_path,
        detector,
        dataset=_DATASET,
        seed_bundle=_SEED_BUNDLE,
        config_hash="abc123",
    )

    assert pkl_path.exists()
    sidecar_path = pkl_path.with_suffix(".json")
    assert sidecar_path.exists()

    sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    assert sidecar["artifact_kind"] == "anomaly_detector"
    assert sidecar["fit_normal_only"] is True
    assert sidecar["score_direction"] == "higher_is_more_anomalous"


def test_export_model_then_load_and_score(tmp_path):
    """Saved detector must load and produce identical scores."""
    import pickle

    detector = NormalGaussianMahalanobis()
    detector.fit(TRAIN_EMBEDDINGS, TRAIN_LABELS, dataset=_DATASET, seed_bundle=_SEED_BUNDLE)

    scores_before = detector.score(EVAL_EMBEDDINGS)

    pkl_path = tmp_path / "gaussian.pkl"
    detector.save(pkl_path)

    loaded = NormalGaussianMahalanobis.load(pkl_path)
    scores_after = loaded.score(EVAL_EMBEDDINGS)

    np.testing.assert_array_equal(scores_before, scores_after)


# ── 6. build_detector factory ─────────────────────────────────────────────────


def test_build_detector_gaussian():
    det = build_detector("NormalGaussianMahalanobis", {"regularization": 1e-5})
    assert isinstance(det, NormalGaussianMahalanobis)
    assert det.regularization == 1e-5


def test_build_detector_svm():
    det = build_detector("OneClassSVMAnomaly", {"nu": 0.1})
    assert isinstance(det, OneClassSVMAnomaly)
    assert det.nu == 0.1


def test_build_detector_iforest():
    det = build_detector("IsolationForestAnomaly", {"n_estimators": 50, "random_state": 7})
    assert isinstance(det, IsolationForestAnomaly)
    assert det.n_estimators == 50


def test_build_detector_unknown_raises():
    with pytest.raises(ValueError, match="Unknown anomaly detector"):
        build_detector("NonExistentDetector", {})


# ── 7. Edge cases ─────────────────────────────────────────────────────────────


def test_score_before_fit_raises():
    detector = NormalGaussianMahalanobis()
    with pytest.raises(RuntimeError, match="not been fit"):
        detector.score(EVAL_EMBEDDINGS)


def test_fit_metadata_embedding_dim():
    """Fit metadata must record the correct embedding dimension."""
    detector = NormalGaussianMahalanobis()
    meta = detector.fit(TRAIN_EMBEDDINGS, TRAIN_LABELS, dataset=_DATASET, seed_bundle=_SEED_BUNDLE)
    assert meta.embedding_dim == TRAIN_EMBEDDINGS.shape[1]


def test_normal_fpr_threshold_fallback_when_no_candidate_satisfies():
    """select_normal_fpr_threshold must return a valid threshold even when
    max_fpr=0 (impossible to satisfy strictly).
    """
    detector = NormalGaussianMahalanobis()
    detector.fit(TRAIN_EMBEDDINGS, TRAIN_LABELS, dataset=_DATASET, seed_bundle=_SEED_BUNDLE)
    scores = detector.score(EVAL_EMBEDDINGS)
    # max_fpr=0.0 is extremely strict; fallback path should trigger.
    result = select_normal_fpr_threshold(scores, EVAL_LABELS, max_fpr=0.0)
    assert np.isfinite(result.threshold)


def test_score_direction_all_splits_no_refit():
    """Detector scored on multiple splits must not be refit between them."""
    detector = NormalGaussianMahalanobis()
    meta1 = detector.fit(
        TRAIN_EMBEDDINGS, TRAIN_LABELS, dataset=_DATASET, seed_bundle=_SEED_BUNDLE
    )

    val_scores = detector.score(EVAL_EMBEDDINGS[:30])  # validation_select
    calib_scores = detector.score(EVAL_EMBEDDINGS[30:])  # validation_calibration_threshold

    # The detector should still report the same fit metadata after scoring.
    meta2 = detector.fit_metadata
    assert meta1.n_fit_rows == meta2.n_fit_rows

    # Both score arrays should be finite and 1-D.
    assert np.isfinite(val_scores).all()
    assert np.isfinite(calib_scores).all()
