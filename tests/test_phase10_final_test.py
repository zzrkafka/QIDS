"""Tests for Phase 10 final frozen test evaluation.

Acceptance criteria
-------------------
1. Final evaluation refuses unfrozen artifacts (None manifest or bad split names).
2. Test evaluation does not call fit / select / calibrate / threshold functions.
3. Prediction schema exactly matches PHASE5_PREDICTION_COLUMNS.
4. Prediction split column is always ``"test"``.
5. Row IDs are preserved exactly.
6. Metrics JSON contains required provenance keys.
7. Correction/harm metrics are computed for gated heads relative to linear baseline.
8. Rare-category and hard-slice sub-blocks are present in metrics.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from idsq.artifacts.predictions import PHASE5_PREDICTION_COLUMNS
from idsq.experiments.phase10_final_test import (
    FinalTestRunConfig,
    FreezeManifest,
    ModelPredictionSpec,
    UnfrozenArtifactError,
    compute_model_metrics,
    run_phase10_final_test,
    verify_freeze_manifest,
)


# ---------------------------------------------------------------------------
# Synthetic fixture helpers
# ---------------------------------------------------------------------------

_N = 40
_RNG = np.random.default_rng(42)


def _row_ids() -> np.ndarray:
    return np.arange(_N, dtype=np.int64)


def _labels() -> np.ndarray:
    y = (_row_ids() % 2).astype(np.int8)
    return y


def _probs(labels: np.ndarray, *, noise: float = 0.05) -> np.ndarray:
    sign = np.where(labels == 1, 1.0, -1.0)
    p = np.clip(0.5 + 0.25 * sign + noise * _RNG.standard_normal(_N), 0.05, 0.95)
    return p.astype(np.float64)


def _log_odds(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))


def _linear_spec(labels: np.ndarray) -> ModelPredictionSpec:
    p = _probs(labels)
    return ModelPredictionSpec(
        model_kind="linear_only",
        score_log_odds=_log_odds(p),
        calibrated_probability=p,
        threshold=0.5,
        gate_invoked=np.zeros(_N, dtype=bool),
    )


def _gated_spec(labels: np.ndarray) -> ModelPredictionSpec:
    p = _probs(labels, noise=0.03)
    gate = np.zeros(_N, dtype=bool)
    gate[labels == 1] = True
    return ModelPredictionSpec(
        model_kind="gated_rbf",
        score_log_odds=_log_odds(p),
        calibrated_probability=p,
        threshold=0.5,
        gate_invoked=gate,
    )


def _run_config() -> FinalTestRunConfig:
    return FinalTestRunConfig(
        run_id="test_run_001",
        dataset_hash="a" * 64,
        preprocessing_hash="b" * 64,
        encoder_checkpoint_hash="c" * 64,
        model_config_hash="d" * 64,
        seed_tuple=(42, 7, 13),
    )


def _good_manifest() -> FreezeManifest:
    return FreezeManifest(
        hyperparameters_config_hash="d" * 64,
        thresholds_frozen_at_split="validation_calibration_threshold",
        gates_frozen_at_split="validation_calibration_threshold",
        calibrators_frozen_at_split="validation_calibration_threshold",
        references_frozen_at_split="train_model",
        seeds_frozen=(42, 7, 13),
        model_choices={"linear_only": "best_auprc_validation_select"},
        angle_mapping_fallback="clamp_to_pi",
    )


def _run_minimal(tmp_path: Path) -> Any:
    labels = _labels()
    linear = _linear_spec(labels)
    return run_phase10_final_test(
        run_root=tmp_path / "run",
        run_config=_run_config(),
        test_row_ids=_row_ids(),
        test_labels=labels,
        model_predictions=[linear],
        freeze_manifest=_good_manifest(),
        dataset="synthetic",
    )


def _run_with_gated(tmp_path: Path) -> Any:
    labels = _labels()
    linear = _linear_spec(labels)
    gated = _gated_spec(labels)
    return run_phase10_final_test(
        run_root=tmp_path / "run",
        run_config=_run_config(),
        test_row_ids=_row_ids(),
        test_labels=labels,
        model_predictions=[linear, gated],
        freeze_manifest=_good_manifest(),
        dataset="synthetic",
        rare_attack_mask=(labels == 1),
    )


# ---------------------------------------------------------------------------
# 1. Freeze gate: refuses unfrozen artifacts
# ---------------------------------------------------------------------------


def test_refuses_none_manifest(tmp_path: Path) -> None:
    labels = _labels()
    with pytest.raises(UnfrozenArtifactError, match="FreezeManifest is required"):
        run_phase10_final_test(
            run_root=tmp_path / "run",
            run_config=_run_config(),
            test_row_ids=_row_ids(),
            test_labels=labels,
            model_predictions=[_linear_spec(labels)],
            freeze_manifest=None,
            dataset="synthetic",
        )


def test_verify_freeze_manifest_none_raises() -> None:
    with pytest.raises(UnfrozenArtifactError):
        verify_freeze_manifest(None)


@pytest.mark.parametrize(
    "bad_field,bad_value,expected_fragment",
    [
        (
            "hyperparameters_config_hash",
            "",
            "hyperparameters_config_hash is empty",
        ),
        (
            "thresholds_frozen_at_split",
            "train_model",
            "thresholds must be frozen at 'validation_calibration_threshold'",
        ),
        (
            "gates_frozen_at_split",
            "validation_select",
            "gates must be frozen at 'validation_calibration_threshold'",
        ),
        (
            "calibrators_frozen_at_split",
            "train_model",
            "calibrators must be frozen at 'validation_calibration_threshold'",
        ),
        (
            "references_frozen_at_split",
            "validation_select",
            "references must be frozen at 'train_model'",
        ),
        (
            "seeds_frozen",
            (),
            "seeds_frozen is empty",
        ),
        (
            "model_choices",
            {},
            "model_choices is empty",
        ),
        (
            "angle_mapping_fallback",
            "",
            "angle_mapping_fallback is empty",
        ),
    ],
)
def test_refuses_incomplete_manifest(
    bad_field: str,
    bad_value: Any,
    expected_fragment: str,
) -> None:
    good = _good_manifest()
    kwargs = {
        "hyperparameters_config_hash": good.hyperparameters_config_hash,
        "thresholds_frozen_at_split": good.thresholds_frozen_at_split,
        "gates_frozen_at_split": good.gates_frozen_at_split,
        "calibrators_frozen_at_split": good.calibrators_frozen_at_split,
        "references_frozen_at_split": good.references_frozen_at_split,
        "seeds_frozen": good.seeds_frozen,
        "model_choices": dict(good.model_choices),
        "angle_mapping_fallback": good.angle_mapping_fallback,
    }
    kwargs[bad_field] = bad_value
    bad_manifest = FreezeManifest(**kwargs)  # type: ignore[arg-type]
    with pytest.raises(UnfrozenArtifactError, match=expected_fragment):
        verify_freeze_manifest(bad_manifest)


# ---------------------------------------------------------------------------
# 2. Test evaluation does not call fit / select / calibrate / threshold
# ---------------------------------------------------------------------------


def test_no_fit_functions_called(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Phase 10 must never call any fitting or calibration functions."""
    _sentinel = []

    def _fail_if_called(*args: Any, **kwargs: Any) -> Any:
        _sentinel.append(True)
        raise AssertionError("Phase 10 must not call fitting functions")

    # Patch the most dangerous functions that would indicate a fitting call.
    monkeypatch.setattr(
        "idsq.calibration.platt.fit_platt_calibrator", _fail_if_called
    )
    monkeypatch.setattr(
        "idsq.calibration.threshold.select_f2_threshold", _fail_if_called
    )
    monkeypatch.setattr(
        "idsq.linear.train.fit_linear_ids", _fail_if_called, raising=False
    )

    _run_minimal(tmp_path)

    assert not _sentinel, "A fitting function was unexpectedly called by Phase 10"


# ---------------------------------------------------------------------------
# 3. Prediction schema exactly matches PHASE5_PREDICTION_COLUMNS
# ---------------------------------------------------------------------------


def test_prediction_schema_columns(tmp_path: Path) -> None:
    result = _run_minimal(tmp_path)
    for export in result.model_exports.values():
        frame = pd.read_parquet(export.prediction_export.parquet_path)
        assert list(frame.columns) == list(PHASE5_PREDICTION_COLUMNS), (
            f"Columns mismatch for {export.model_kind}: {list(frame.columns)}"
        )


def test_prediction_schema_types(tmp_path: Path) -> None:
    result = _run_minimal(tmp_path)
    for export in result.model_exports.values():
        frame = pd.read_parquet(export.prediction_export.parquet_path)
        assert frame["y_true"].dtype in (np.dtype("int8"), np.dtype("int64"), np.dtype("int32")), \
            "y_true must be integer"
        assert frame["prediction"].dtype in (np.dtype("int8"), np.dtype("int64"), np.dtype("int32")), \
            "prediction must be integer"
        assert frame["calibrated_probability"].dtype == np.float64, \
            "calibrated_probability must be float64"


# ---------------------------------------------------------------------------
# 4. Prediction split column is always "test"
# ---------------------------------------------------------------------------


def test_prediction_split_is_test(tmp_path: Path) -> None:
    result = _run_with_gated(tmp_path)
    for export in result.model_exports.values():
        frame = pd.read_parquet(export.prediction_export.parquet_path)
        unique_splits = frame["split"].unique().tolist()
        assert unique_splits == ["test"], (
            f"Expected split='test' only, got {unique_splits}"
        )


# ---------------------------------------------------------------------------
# 5. Row IDs are preserved exactly
# ---------------------------------------------------------------------------


def test_row_ids_preserved(tmp_path: Path) -> None:
    result = _run_minimal(tmp_path)
    expected = _row_ids().tolist()
    for export in result.model_exports.values():
        frame = pd.read_parquet(export.prediction_export.parquet_path)
        assert frame["row_id"].tolist() == expected, (
            f"row_ids mismatch for {export.model_kind}"
        )


def test_row_ids_in_sidecar(tmp_path: Path) -> None:
    result = _run_minimal(tmp_path)
    expected = _row_ids().tolist()
    for export in result.model_exports.values():
        sidecar = json.loads(
            export.prediction_export.sidecar_path.read_text(encoding="utf-8")
        )
        assert sidecar["row_ids"] == expected


# ---------------------------------------------------------------------------
# 6. Metrics JSON has required provenance keys
# ---------------------------------------------------------------------------

_REQUIRED_METRICS_KEYS = {
    "phase",
    "run_id",
    "dataset",
    "dataset_hash",
    "preprocessing_hash",
    "encoder_checkpoint_hash",
    "model_config_hash",
    "seed_tuple",
    "seed_bundle",
    "split",
    "model_kind",
    "metrics",
}


def test_metrics_json_provenance_keys(tmp_path: Path) -> None:
    result = _run_minimal(tmp_path)
    for export in result.model_exports.values():
        payload = json.loads(export.metrics_path.read_text(encoding="utf-8"))
        missing = _REQUIRED_METRICS_KEYS - set(payload.keys())
        assert not missing, (
            f"Metrics JSON missing keys for {export.model_kind}: {missing}"
        )


def test_metrics_json_phase_is_phase10(tmp_path: Path) -> None:
    result = _run_minimal(tmp_path)
    for export in result.model_exports.values():
        payload = json.loads(export.metrics_path.read_text(encoding="utf-8"))
        assert payload["phase"] == "phase10_final_test"


def test_metrics_json_split_is_test(tmp_path: Path) -> None:
    result = _run_minimal(tmp_path)
    for export in result.model_exports.values():
        payload = json.loads(export.metrics_path.read_text(encoding="utf-8"))
        assert payload["split"] == "test"


def test_metrics_json_run_id_matches(tmp_path: Path) -> None:
    result = _run_minimal(tmp_path)
    for export in result.model_exports.values():
        payload = json.loads(export.metrics_path.read_text(encoding="utf-8"))
        assert payload["run_id"] == "test_run_001"


def test_metrics_json_seed_tuple_matches(tmp_path: Path) -> None:
    result = _run_minimal(tmp_path)
    for export in result.model_exports.values():
        payload = json.loads(export.metrics_path.read_text(encoding="utf-8"))
        assert payload["seed_tuple"] == [42, 7, 13]


# ---------------------------------------------------------------------------
# 7. Correction/harm metrics computed for gated heads
# ---------------------------------------------------------------------------


def test_correction_harm_present_for_gated_head(tmp_path: Path) -> None:
    result = _run_with_gated(tmp_path)
    gated_export = result.model_exports["gated_rbf"]
    metrics = gated_export.metrics

    assert "correction_harm" in metrics
    ch = metrics["correction_harm"]
    required_keys = {
        "successful_correction",
        "FN_recovered",
        "rare_attack_FN_recovered",
        "novel_attack_FN_recovered",
        "harmful_override",
        "FP_introduced",
        "rare_to_normal_override",
        "net_correction",
    }
    assert required_keys <= set(ch.keys()), (
        f"correction_harm missing keys: {required_keys - set(ch.keys())}"
    )


def test_correction_harm_empty_for_linear_baseline(tmp_path: Path) -> None:
    result = _run_with_gated(tmp_path)
    linear_export = result.model_exports["linear_only"]
    assert linear_export.metrics["correction_harm"] == {}


def test_correction_harm_net_correction_is_int(tmp_path: Path) -> None:
    result = _run_with_gated(tmp_path)
    gated_export = result.model_exports["gated_rbf"]
    ch = gated_export.metrics["correction_harm"]
    assert isinstance(ch["net_correction"], int)
    assert ch["net_correction"] == ch["successful_correction"] - ch["harmful_override"]


# ---------------------------------------------------------------------------
# 8. Required metric sub-blocks present
# ---------------------------------------------------------------------------


def test_global_metrics_keys_present(tmp_path: Path) -> None:
    result = _run_minimal(tmp_path)
    for export in result.model_exports.values():
        m = export.metrics
        for key in ("accuracy", "precision", "recall", "f1", "f2", "macro_f1", "fpr", "tpr"):
            assert key in m, f"global metric {key!r} missing for {export.model_kind}"


def test_hard_slice_block_present(tmp_path: Path) -> None:
    result = _run_minimal(tmp_path)
    for export in result.model_exports.values():
        assert "hard_slice" in export.metrics
        hs = export.metrics["hard_slice"]
        assert "hard_slice_rate" in hs
        assert "hard_slice_n" in hs
        assert "hard_slice_metrics" in hs


def test_rare_category_block_present(tmp_path: Path) -> None:
    result = _run_with_gated(tmp_path)
    for export in result.model_exports.values():
        assert "rare_category" in export.metrics
        rc = export.metrics["rare_category"]
        assert "rare_attack_n" in rc
        assert "rare_attack_metrics" in rc


def test_cost_block_present(tmp_path: Path) -> None:
    result = _run_minimal(tmp_path)
    for export in result.model_exports.values():
        assert "cost" in export.metrics
        cost = export.metrics["cost"]
        for key in ("fn_cost_weight", "fp_cost_weight", "fn_count", "fp_count", "total_weighted_cost"):
            assert key in cost, f"cost key {key!r} missing"


def test_drift_subset_block_present(tmp_path: Path) -> None:
    labels = _labels()
    drift_mask = np.zeros(_N, dtype=bool)
    drift_mask[:10] = True
    result = run_phase10_final_test(
        run_root=tmp_path / "run",
        run_config=_run_config(),
        test_row_ids=_row_ids(),
        test_labels=labels,
        model_predictions=[_linear_spec(labels)],
        freeze_manifest=_good_manifest(),
        dataset="synthetic",
        drift_subset_mask=drift_mask,
    )
    for export in result.model_exports.values():
        assert "drift_subset" in export.metrics
        ds = export.metrics["drift_subset"]
        assert ds["drift_subset_n"] == 10
        assert "drift_subset_metrics" in ds


# ---------------------------------------------------------------------------
# 9. AUC metrics use continuous scores (not hard labels)
# ---------------------------------------------------------------------------


def test_auc_metrics_present_and_finite(tmp_path: Path) -> None:
    result = _run_minimal(tmp_path)
    for export in result.model_exports.values():
        m = export.metrics
        assert "roc_auc" in m and "auprc" in m
        # Synthetic fixture has two classes → AUC must be numeric
        assert np.isfinite(m["roc_auc"]), "roc_auc must be finite"
        assert np.isfinite(m["auprc"]), "auprc must be finite"


# ---------------------------------------------------------------------------
# 10. Prediction Parquet file exists on disk
# ---------------------------------------------------------------------------


def test_parquet_files_exist_on_disk(tmp_path: Path) -> None:
    result = _run_with_gated(tmp_path)
    for export in result.model_exports.values():
        assert export.prediction_export.parquet_path.exists(), (
            f"Parquet missing: {export.prediction_export.parquet_path}"
        )
        assert export.prediction_export.sidecar_path.exists(), (
            f"Sidecar JSON missing: {export.prediction_export.sidecar_path}"
        )
        assert export.metrics_path.exists(), (
            f"Metrics JSON missing: {export.metrics_path}"
        )


# ---------------------------------------------------------------------------
# 11. Sidecar contains run provenance
# ---------------------------------------------------------------------------


def test_prediction_sidecar_has_run_provenance(tmp_path: Path) -> None:
    result = _run_minimal(tmp_path)
    for export in result.model_exports.values():
        sidecar = json.loads(
            export.prediction_export.sidecar_path.read_text(encoding="utf-8")
        )
        assert sidecar["run_id"] == "test_run_001"
        assert sidecar["dataset_hash"] == "a" * 64
        assert sidecar["encoder_checkpoint_hash"] == "c" * 64
        assert sidecar["seed_tuple"] == [42, 7, 13]


# ---------------------------------------------------------------------------
# 12. Misaligned inputs raise ValueError, not UnfrozenArtifactError
# ---------------------------------------------------------------------------


def test_misaligned_row_ids_raises(tmp_path: Path) -> None:
    labels = _labels()
    with pytest.raises(ValueError, match="test_row_ids length"):
        run_phase10_final_test(
            run_root=tmp_path / "run",
            run_config=_run_config(),
            test_row_ids=np.arange(_N + 1, dtype=np.int64),
            test_labels=labels,
            model_predictions=[_linear_spec(labels)],
            freeze_manifest=_good_manifest(),
            dataset="synthetic",
        )


def test_misaligned_prediction_spec_raises(tmp_path: Path) -> None:
    labels = _labels()
    bad_spec = ModelPredictionSpec(
        model_kind="bad_model",
        score_log_odds=np.zeros(_N + 5),
        calibrated_probability=np.full(_N + 5, 0.5),
        threshold=0.5,
        gate_invoked=np.zeros(_N + 5, dtype=bool),
    )
    with pytest.raises(ValueError, match="score_log_odds length"):
        run_phase10_final_test(
            run_root=tmp_path / "run",
            run_config=_run_config(),
            test_row_ids=_row_ids(),
            test_labels=labels,
            model_predictions=[bad_spec],
            freeze_manifest=_good_manifest(),
            dataset="synthetic",
        )


def test_empty_model_predictions_raises(tmp_path: Path) -> None:
    labels = _labels()
    with pytest.raises(ValueError, match="model_predictions must be non-empty"):
        run_phase10_final_test(
            run_root=tmp_path / "run",
            run_config=_run_config(),
            test_row_ids=_row_ids(),
            test_labels=labels,
            model_predictions=[],
            freeze_manifest=_good_manifest(),
            dataset="synthetic",
        )


# ---------------------------------------------------------------------------
# 13. compute_model_metrics unit test (pure function, no IO)
# ---------------------------------------------------------------------------


def test_compute_model_metrics_no_linear_spec() -> None:
    labels = _labels()
    spec = _linear_spec(labels)
    metrics = compute_model_metrics(labels, spec, linear_spec=None)
    assert metrics["correction_harm"] == {}
    assert "roc_auc" in metrics
    assert "hard_slice" in metrics
    assert "cost" in metrics


def test_compute_model_metrics_with_gated_spec() -> None:
    labels = _labels()
    linear = _linear_spec(labels)
    gated = _gated_spec(labels)
    metrics = compute_model_metrics(
        labels,
        gated,
        linear,
        rare_attack_mask=(labels == 1),
    )
    ch = metrics["correction_harm"]
    assert "successful_correction" in ch
    assert "FN_recovered" in ch
    assert metrics["rare_category"]["rare_attack_n"] == int((labels == 1).sum())


def test_compute_model_metrics_n_test_field() -> None:
    labels = _labels()
    spec = _linear_spec(labels)
    metrics = compute_model_metrics(labels, spec, linear_spec=None)
    assert metrics["n_test"] == _N


def test_compute_model_metrics_threshold_preserved() -> None:
    labels = _labels()
    spec = _linear_spec(labels)
    metrics = compute_model_metrics(labels, spec, linear_spec=None)
    assert metrics["threshold"] == pytest.approx(0.5)


def test_compute_model_metrics_uses_final_prediction_when_present() -> None:
    labels = np.array([1, 1, 0, 0], dtype=np.int8)
    linear = ModelPredictionSpec(
        model_kind="linear_only",
        score_log_odds=_log_odds(np.array([0.8, 0.8, 0.2, 0.2])),
        calibrated_probability=np.array([0.8, 0.8, 0.2, 0.2]),
        threshold=0.5,
        gate_invoked=np.zeros(4, dtype=bool),
    )
    fused = ModelPredictionSpec(
        model_kind="gated_qlsh",
        score_log_odds=_log_odds(np.array([0.1, 0.8, 0.2, 0.2])),
        calibrated_probability=np.array([0.1, 0.8, 0.2, 0.2]),
        threshold=0.5,
        gate_invoked=np.array([True, False, False, False]),
        final_prediction=np.array([1, 1, 0, 0], dtype=np.int8),
    )

    metrics = compute_model_metrics(labels, fused, linear)

    assert metrics["fn"] == 0
    assert metrics["correction_harm"]["harmful_override"] == 0


# ---------------------------------------------------------------------------
# 14. Degenerate single-class labels produce NaN AUC (no crash)
# ---------------------------------------------------------------------------


def test_single_class_labels_nan_auc(tmp_path: Path) -> None:
    labels = np.zeros(_N, dtype=np.int8)
    p = np.full(_N, 0.5)
    spec = ModelPredictionSpec(
        model_kind="linear_only",
        score_log_odds=_log_odds(p),
        calibrated_probability=p,
        threshold=0.5,
        gate_invoked=np.zeros(_N, dtype=bool),
    )
    result = run_phase10_final_test(
        run_root=tmp_path / "run",
        run_config=_run_config(),
        test_row_ids=np.arange(_N, dtype=np.int64),
        test_labels=labels,
        model_predictions=[spec],
        freeze_manifest=_good_manifest(),
        dataset="synthetic",
    )
    m = result.model_exports["linear_only"].metrics
    assert np.isnan(m["roc_auc"])
    assert np.isnan(m["auprc"])


# ---------------------------------------------------------------------------
# 15. Per-category metrics populated when attack_category_labels provided
# ---------------------------------------------------------------------------


def test_per_category_metrics_populated(tmp_path: Path) -> None:
    labels = _labels()
    categories = np.where(labels == 1, "DoS", "Normal")
    result = run_phase10_final_test(
        run_root=tmp_path / "run",
        run_config=_run_config(),
        test_row_ids=_row_ids(),
        test_labels=labels,
        model_predictions=[_linear_spec(labels)],
        freeze_manifest=_good_manifest(),
        dataset="synthetic",
        attack_category_labels=categories,
    )
    for export in result.model_exports.values():
        per_cat = export.metrics["rare_category"]["per_category_metrics"]
        assert "DoS" in per_cat or "Normal" in per_cat
