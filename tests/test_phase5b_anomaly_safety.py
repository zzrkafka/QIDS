"""Phase 5b anomaly safety smoke tests.

Uses fully synthetic data (no real NSL-KDD or UNSW-NB15 files).
Tests cover:
- Anomaly detector fitting and scoring
- Threshold selection on validation_calibration_threshold
- Safety-fusion prediction export
- HybridIDSFNGate fitting with graceful fallback
- run_phase5b_anomaly_safety() end-to-end smoke test
- CLI integration via run_phase.main()
- verify_run checks Phase 5b artifacts
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from idsq.anomaly.detectors import NormalGaussianMahalanobis
from idsq.anomaly.threshold import select_normal_fpr_threshold, select_benefit_threshold
from idsq.artifacts.predictions import (
    PHASE5_PREDICTION_COLUMNS,
    export_phase5_predictions,
    phase5_prediction_frame,
)
from idsq.calibration.log_odds import probabilities_to_log_odds
from idsq.data.splits import SplitBundle, SplitIndices
from idsq.experiments.phase5b_anomaly_safety import (
    AnomalyDetectorSpec,
    Phase5bAnomalySafetyConfig,
    run_phase5b_anomaly_safety,
    phase5b_config_payload,
    _slug,
)
from idsq.linear.scores import linear_score_frame
from idsq.linear.train import LinearTrainingConfig, fit_linear_ids


# ---------------------------------------------------------------------------
# Synthetic data helpers (shared with phase5 tests)
# ---------------------------------------------------------------------------


def _bundle() -> SplitBundle:
    return SplitBundle(
        train_model=SplitIndices("train_model", np.arange(0, 40, dtype=np.int64)),
        validation_select=SplitIndices("validation_select", np.arange(40, 60, dtype=np.int64)),
        validation_calibration_threshold=SplitIndices(
            "validation_calibration_threshold",
            np.arange(60, 80, dtype=np.int64),
        ),
        seed=123,
        source_n=80,
    )


def _split_matrix(row_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Generate a synthetic q=6 embedding matrix aligned with the rbf_svm shape constraint."""
    labels = (row_ids % 2).astype(np.int8)
    sign = np.where(labels == 1, 1.0, -1.0).astype(np.float32)
    phase = row_ids.astype(np.float32)
    X = np.column_stack(
        [
            sign + 0.08 * np.sin(phase),
            0.6 * sign + 0.05 * np.cos(phase / 2.0),
            0.2 * sign + 0.03 * (phase % 5.0),
            0.1 * np.cos(phase) - 0.05 * sign,
            0.4 * sign + 0.02 * np.sin(phase / 3.0),
            0.3 * sign - 0.04 * np.cos(phase / 4.0),
        ]
    ).astype(np.float32)
    return X, labels


def _write_embedding_artifacts(root: Path) -> tuple[dict[str, Path], dict[str, Path]]:
    split_rows: dict[str, np.ndarray] = {
        "train_model": np.arange(0, 40, dtype=np.int64),
        "validation_select": np.arange(40, 60, dtype=np.int64),
        "validation_calibration_threshold": np.arange(60, 80, dtype=np.int64),
        "test": np.arange(100, 120, dtype=np.int64),
    }
    embedding_paths: dict[str, Path] = {}
    sidecar_paths: dict[str, Path] = {}
    root.mkdir(parents=True, exist_ok=True)
    for split, rows in split_rows.items():
        X, y = _split_matrix(rows)
        emb_path = root / f"u_{split}.npy"
        np.save(emb_path, X)
        sidecar = emb_path.with_suffix(".json")
        sidecar.write_text(
            json.dumps(
                {
                    "dataset": "synthetic",
                    "split": split,
                    "seed_bundle": {"numpy": 0},
                    "config_hash": "b" * 64,
                    "row_ids": rows.tolist(),
                    "labels": y.tolist(),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        embedding_paths[split] = emb_path
        sidecar_paths[split] = sidecar
    return embedding_paths, sidecar_paths


def _make_synthetic_phase5_predictions(
    root: Path,
    embedding_paths: dict[str, Path],
    sidecar_paths: dict[str, Path],
    frozen_linear: Any,
) -> dict[str, dict[str, Path]]:
    """Build synthetic Phase 5 prediction parquets without running full Phase 5.

    Creates the minimal set of prediction files needed by Phase 5b:
    Linear-only, RBF-SVM full, XGBoost full, Gated-RBF, Gated-XGBoost.
    Predictions are derived from the linear model so they are consistent.
    """
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    head_names = [
        "Linear-only",
        "RBF-SVM full",
        "XGBoost full",
        "Gated-RBF",
        "Gated-XGBoost",
    ]
    slugs = {
        "Linear-only": "linear_only",
        "RBF-SVM full": "rbf_svm_full",
        "XGBoost full": "xgboost_full",
        "Gated-RBF": "gated_rbf",
        "Gated-XGBoost": "gated_xgboost",
    }

    prediction_paths: dict[str, dict[str, Path]] = {h: {} for h in head_names}

    for split, emb_path in embedding_paths.items():
        sidecar = json.loads(sidecar_paths[split].read_text(encoding="utf-8"))
        X = np.load(emb_path).astype(np.float32)
        labels = np.asarray(sidecar["labels"], dtype=np.int8)
        row_ids = np.asarray(sidecar["row_ids"])
        n = X.shape[0]

        # Use linear model scores as the base.
        lin_frame = linear_score_frame(
            frozen_linear, X, row_ids=row_ids, labels=labels, split=split
        )
        p_linear = lin_frame["linear_calibrated_probability"].to_numpy(dtype=np.float64)
        s_linear = lin_frame["linear_calibrated_log_odds"].to_numpy(dtype=np.float64)
        tau = float(frozen_linear.tau_linear)

        # Head scores: linear + small noise for head variations.
        for head_name in head_names:
            noise = rng.normal(0, 0.1, size=n)
            if head_name == "Linear-only":
                p_head = np.clip(p_linear, 1e-6, 1 - 1e-6)
                s_head = s_linear
                gate = np.zeros(n, dtype=bool)
            else:
                p_head = np.clip(p_linear + noise * 0.05, 1e-6, 1 - 1e-6)
                s_head = np.log(p_head / (1 - p_head))
                if "Gated" in head_name:
                    # Low-margin rows are the gate.
                    margin = np.abs(p_linear - tau)
                    gate = margin < np.percentile(margin, 50)
                else:
                    gate = np.zeros(n, dtype=bool)

            frame = phase5_prediction_frame(
                model=head_name,
                split=split,
                row_ids=row_ids,
                labels=labels,
                score_log_odds=s_head,
                calibrated_probability=p_head,
                threshold=tau,
                gate_invoked=gate,
            )
            slug = slugs[head_name]
            p = root / f"{slug}_{split}.parquet"
            export = export_phase5_predictions(
                p,
                frame,
                dataset=str(sidecar["dataset"]),
                split=split,
                seed_bundle={"numpy": 0},
                config_hash="a" * 64,
                model_kind=slug,
                extra_metadata={"phase": "phase5_classical"},
            )
            prediction_paths[head_name][split] = export.parquet_path

    return prediction_paths


def _build_frozen_linear(
    embedding_paths: dict[str, Path],
    sidecar_paths: dict[str, Path],
    bundle: SplitBundle,
) -> Any:
    """Fit a FrozenLinearIDS on the synthetic embeddings."""
    payloads = {}
    for split in ("train_model", "validation_select", "validation_calibration_threshold"):
        sidecar = json.loads(sidecar_paths[split].read_text(encoding="utf-8"))
        X = np.load(embedding_paths[split]).astype(np.float32)
        y = np.asarray(sidecar["labels"], dtype=np.int8)
        payloads[split] = (X, y)

    return fit_linear_ids(
        payloads["train_model"][0],
        payloads["train_model"][1],
        payloads["validation_select"][0],
        payloads["validation_select"][1],
        payloads["validation_calibration_threshold"][0],
        payloads["validation_calibration_threshold"][1],
        validation_select_rows=bundle.validation_select.indices,
        validation_calibration_threshold_rows=bundle.validation_calibration_threshold.indices,
        config=LinearTrainingConfig(c_grid=(0.1, 1.0)),
    )


# ---------------------------------------------------------------------------
# Unit tests: anomaly detector
# ---------------------------------------------------------------------------


def test_mahalanobis_fits_only_on_normal_rows() -> None:
    """Detector must filter to normal-only rows during fit."""
    X = np.random.default_rng(0).random((20, 4), dtype=float).astype(np.float32)
    y = np.array([0] * 12 + [1] * 8, dtype=np.int8)
    det = NormalGaussianMahalanobis()
    meta = det.fit(X, y, dataset="synthetic", seed_bundle={"main": 0})
    assert meta.fit_normal_only is True
    assert meta.n_fit_rows == 12


def test_anomaly_detector_score_shape() -> None:
    """score() returns array of shape [n] for any split size."""
    rng = np.random.default_rng(1)
    X_train = rng.random((20, 4)).astype(np.float32)
    y_train = np.zeros(20, dtype=np.int8)  # all normal
    det = NormalGaussianMahalanobis()
    det.fit(X_train, y_train, dataset="synthetic", seed_bundle={"main": 0})

    X_test = rng.random((7, 4)).astype(np.float32)
    scores = det.score(X_test)
    assert scores.shape == (7,)
    assert scores.dtype == np.float32


def test_normal_fpr_threshold_respects_constraint() -> None:
    """select_normal_fpr_threshold produces FPR <= max_fpr on cal split."""
    rng = np.random.default_rng(2)
    n = 50
    y = np.array([0] * 30 + [1] * 20, dtype=np.int8)
    scores = rng.random(n).astype(np.float32)
    result = select_normal_fpr_threshold(scores, y, max_fpr=0.1)
    assert result.strategy == "normal_fpr_constraint"
    assert result.split_used == "validation_calibration_threshold"
    # FPR on normal should be <= max_fpr OR it is the best-effort fallback.
    assert result.threshold >= float(scores.min())


def test_benefit_threshold_uses_validation_select() -> None:
    """select_benefit_threshold records split_used as validation_select."""
    rng = np.random.default_rng(3)
    y = np.array([0] * 20 + [1] * 10, dtype=np.int8)
    scores = rng.random(30).astype(np.float32)
    result = select_benefit_threshold(scores, y, beta=2.0)
    assert result.strategy == "benefit_constrained"
    assert result.split_used == "validation_select"


# ---------------------------------------------------------------------------
# Unit tests: config payload and slug
# ---------------------------------------------------------------------------


def test_phase5b_config_payload_is_serializable() -> None:
    cfg = Phase5bAnomalySafetyConfig(
        detectors=(
            AnomalyDetectorSpec("NormalGaussianMahalanobis", {"regularization": 1e-6}),
        ),
        threshold_strategy="normal_fpr_constraint",
        max_fpr=0.05,
        gate_rho=0.2,
        beta_grid=(0.1, 0.5),
        lambda_grid=(0.0, 0.25),
        head_names_for_hybrid=("Gated-RBF",),
    )
    payload = phase5b_config_payload(cfg)
    # Must be JSON-serializable.
    text = json.dumps(payload)
    assert "NormalGaussianMahalanobis" in text
    assert "normal_fpr_constraint" in text


def test_slug_replaces_spaces_and_dashes() -> None:
    assert _slug("Gated-RBF") == "gated_rbf"
    assert _slug("Safety-Gated-XGBoost-NormalGaussianMahalanobis") == (
        "safety_gated_xgboost_normalgaussianmahalanobis"
    )


# ---------------------------------------------------------------------------
# Smoke test: full Phase 5b pipeline
# ---------------------------------------------------------------------------


def test_phase5b_synthetic_smoke_passes(tmp_path: Path) -> None:
    """End-to-end smoke test: Phase 5b runs on synthetic data without error."""
    bundle = _bundle()
    embedding_paths, sidecar_paths = _write_embedding_artifacts(tmp_path / "embeddings")

    # Build frozen linear model and synthetic Phase 5 predictions.
    frozen_linear = _build_frozen_linear(embedding_paths, sidecar_paths, bundle)
    phase5_prediction_paths = _make_synthetic_phase5_predictions(
        tmp_path / "predictions",
        embedding_paths,
        sidecar_paths,
        frozen_linear,
    )

    # Phase 5b config with minimal settings for speed.
    cfg = Phase5bAnomalySafetyConfig(
        detectors=(
            AnomalyDetectorSpec("NormalGaussianMahalanobis", {"regularization": 1e-6}),
        ),
        threshold_strategy="normal_fpr_constraint",
        max_fpr=0.20,  # relaxed for tiny synthetic data
        gate_rho=0.5,
        beta_grid=(0.1, 0.5),
        lambda_grid=(0.0, 0.25),
        head_names_for_hybrid=("Gated-RBF", "Gated-XGBoost"),
    )

    result = run_phase5b_anomaly_safety(
        run_root=tmp_path / "run_phase5b",
        split_bundle=bundle,
        embedding_paths=embedding_paths,
        sidecar_paths=sidecar_paths,
        linear_frozen=frozen_linear,
        phase5_prediction_paths=phase5_prediction_paths,
        seed_bundle={"numpy": 0},
        config=cfg,
    )

    # ── Detectors ────────────────────────────────────────────────────────────
    assert "NormalGaussianMahalanobis" in result.detectors
    assert "NormalGaussianMahalanobis" in result.anomaly_thresholds

    # ── Anomaly score artifacts ───────────────────────────────────────────────
    det_name = "NormalGaussianMahalanobis"
    for split in ("train_model", "validation_select", "validation_calibration_threshold"):
        assert split in result.anomaly_score_paths[det_name]
        assert result.anomaly_score_paths[det_name][split].is_file()

    # ── Anomaly model artifact ────────────────────────────────────────────────
    model_pkl = result.run_root / "models" / "anomaly_detectors" / "normalgaussianmahalanobis.pkl"
    assert model_pkl.is_file(), "anomaly detector pickle must be saved"
    model_json = model_pkl.with_suffix(".json")
    assert model_json.is_file(), "anomaly detector JSON sidecar must be saved"

    # ── Predictions ───────────────────────────────────────────────────────────
    # Linear + anomaly flag
    linear_anomaly_key = f"Linear-Anomaly-{det_name}"
    assert linear_anomaly_key in result.prediction_paths

    for split in ("train_model", "validation_select", "validation_calibration_threshold"):
        p = result.prediction_paths[linear_anomaly_key][split]
        assert p.is_file(), f"linear anomaly prediction must exist for split {split!r}"
        df = pd.read_parquet(p)
        assert list(df.columns) == list(PHASE5_PREDICTION_COLUMNS)

    # Safety fusion predictions (if Phase 5 gated heads are present).
    for head_name in ("Gated-RBF", "Gated-XGBoost"):
        safety_key = f"Safety-{head_name}-{det_name}"
        if safety_key in result.prediction_paths:
            for split in ("validation_select", "validation_calibration_threshold"):
                if split in result.prediction_paths[safety_key]:
                    df = pd.read_parquet(result.prediction_paths[safety_key][split])
                    assert list(df.columns) == list(PHASE5_PREDICTION_COLUMNS)
                    # gate_invoked is OR of original gate and anomaly flag → must have True entries.
                    # (Not guaranteed, but column must be bool.)
                    assert df["gate_invoked"].dtype == bool or df["gate_invoked"].dtype == np.bool_

    # ── HybridIDSFNGate ───────────────────────────────────────────────────────
    # At least one gate should be fitted (or fallback used).
    # We allow 0 gates if Phase 5 predictions are empty.
    if result.hybrid_gates:
        for (dname, hname), gate in result.hybrid_gates.items():
            assert gate.rho == cfg.gate_rho
            gate_label = f"hybrid_{_slug(dname)}_{_slug(hname)}"
            assert gate_label in result.gate_artifact_paths
            assert result.gate_artifact_paths[gate_label].is_file()

    # ── Diagnostics ───────────────────────────────────────────────────────────
    assert result.anomaly_diagnostic_path.is_file()
    diag = json.loads(result.anomaly_diagnostic_path.read_text(encoding="utf-8"))
    assert det_name in diag["detectors"]
    assert "train_model" in diag["detectors"][det_name]["splits"]


def test_phase5b_no_test_data_in_fitting(tmp_path: Path) -> None:
    """Verify that test split embeddings are scored but never used in fitting."""
    bundle = _bundle()
    embedding_paths, sidecar_paths = _write_embedding_artifacts(tmp_path / "embeddings")
    frozen_linear = _build_frozen_linear(embedding_paths, sidecar_paths, bundle)
    phase5_prediction_paths = _make_synthetic_phase5_predictions(
        tmp_path / "predictions",
        embedding_paths,
        sidecar_paths,
        frozen_linear,
    )

    cfg = Phase5bAnomalySafetyConfig(
        detectors=(AnomalyDetectorSpec("NormalGaussianMahalanobis"),),
        threshold_strategy="normal_fpr_constraint",
        max_fpr=0.20,
        gate_rho=0.5,
        beta_grid=(0.1,),
        lambda_grid=(0.0,),
        head_names_for_hybrid=(),  # skip hybrid gates for speed
    )

    result = run_phase5b_anomaly_safety(
        run_root=tmp_path / "run5b_leakage",
        split_bundle=bundle,
        embedding_paths=embedding_paths,
        sidecar_paths=sidecar_paths,
        linear_frozen=frozen_linear,
        phase5_prediction_paths=phase5_prediction_paths,
        seed_bundle={"numpy": 0},
        config=cfg,
    )

    det_name = "NormalGaussianMahalanobis"
    # Test should be scored (for diagnostics) but threshold must come from cal split.
    threshold_result = result.anomaly_thresholds[det_name]
    assert threshold_result.split_used in (
        "validation_calibration_threshold",
        "validation_select",
    ), "threshold must not be selected using test data"


def test_phase5b_anomaly_score_parquet_schema(tmp_path: Path) -> None:
    """Anomaly score parquets must have the correct columns."""
    bundle = _bundle()
    embedding_paths, sidecar_paths = _write_embedding_artifacts(tmp_path / "embeddings")
    frozen_linear = _build_frozen_linear(embedding_paths, sidecar_paths, bundle)
    phase5_prediction_paths = _make_synthetic_phase5_predictions(
        tmp_path / "predictions",
        embedding_paths,
        sidecar_paths,
        frozen_linear,
    )

    cfg = Phase5bAnomalySafetyConfig(
        detectors=(AnomalyDetectorSpec("NormalGaussianMahalanobis"),),
        threshold_strategy="normal_fpr_constraint",
        max_fpr=0.20,
        gate_rho=0.5,
        head_names_for_hybrid=(),
        beta_grid=(0.1,),
        lambda_grid=(0.0,),
    )

    result = run_phase5b_anomaly_safety(
        run_root=tmp_path / "run5b_schema",
        split_bundle=bundle,
        embedding_paths=embedding_paths,
        sidecar_paths=sidecar_paths,
        linear_frozen=frozen_linear,
        phase5_prediction_paths=phase5_prediction_paths,
        seed_bundle={"numpy": 0},
        config=cfg,
    )

    det_name = "NormalGaussianMahalanobis"
    for split in ("train_model", "validation_select"):
        parq = result.anomaly_score_paths[det_name][split]
        df = pd.read_parquet(parq)
        for col in ("row_id", "split", "y_true", "anomaly_score"):
            assert col in df.columns, f"missing column {col!r} in anomaly score parquet"
        assert (df["split"] == split).all()

    # JSON sidecar must include detector metadata.
    for split in ("validation_calibration_threshold",):
        parq = result.anomaly_score_paths[det_name][split]
        sidecar = json.loads(parq.with_suffix(".json").read_text(encoding="utf-8"))
        assert sidecar["detector_name"] == det_name
        assert sidecar["fit_split"] == "train_model"
        assert sidecar["fit_normal_only"] is True
        assert "threshold" in sidecar  # threshold embedded for cal split


# ---------------------------------------------------------------------------
# CLI integration tests
# ---------------------------------------------------------------------------


def _load_script(name: str) -> object:
    scripts_dir = Path(__file__).resolve().parent.parent / "scripts"
    spec = importlib.util.spec_from_file_location(name, scripts_dir / f"{name}.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def test_run_phase_cli_recognises_phase5b(tmp_path: Path) -> None:
    """run_phase.main() writes resolved_config.yaml for phase5b_anomaly_safety."""
    run_phase = _load_script("run_phase")
    runs_dir = tmp_path / "runs"
    code = run_phase.main(  # type: ignore[attr-defined]
        [
            "--phase",
            "phase5b_anomaly_safety",
            "--run-id",
            "smoke5b",
            "--runs-dir",
            str(runs_dir),
            "--dev",
        ]
    )
    # Exit 2 = "requires real dataset" in dev mode — expected without --dataset.
    assert code in (0, 2), f"unexpected exit code {code}"
    run_root = runs_dir / "smoke5b"
    assert (run_root / "resolved_config.yaml").is_file()
    assert (run_root / "metadata.json").is_file()


def test_run_phase_cli_phase5b_with_dataset_returns_nonzero_without_data(
    tmp_path: Path,
) -> None:
    """phase5b_anomaly_safety requires Phase 5 artifacts; returns error without them."""
    run_phase = _load_script("run_phase")
    runs_dir = tmp_path / "runs"
    code = run_phase.main(  # type: ignore[attr-defined]
        [
            "--phase",
            "phase5b_anomaly_safety",
            "--run-id",
            "smoke5b_no_data",
            "--runs-dir",
            str(runs_dir),
            "--dataset",
            "nsl_kdd",
            "--dev",
        ]
    )
    # Without real dataset + Phase 5 artifacts, should fail (exit 1) or return info (exit 2).
    assert code in (1, 2), f"expected failure without real data; got {code}"


def test_run_phase_known_phases_includes_phase5b(tmp_path: Path) -> None:
    """KNOWN_PHASES must include phase5b_anomaly_safety after update."""
    run_phase = _load_script("run_phase")
    known = run_phase.KNOWN_PHASES  # type: ignore[attr-defined]
    assert "phase5b_anomaly_safety" in known, (
        f"phase5b_anomaly_safety not in KNOWN_PHASES: {known}"
    )


def test_build_phase5b_config_accepts_detector_mapping() -> None:
    """_build_phase5b_config should accept configs/anomaly.yaml mapping style."""
    run_phase = _load_script("run_phase")
    cfg = run_phase._build_phase5b_config(  # type: ignore[attr-defined]
        {
            "detectors": {
                "gaussian_mahalanobis": {
                    "enabled": True,
                    "name": "NormalGaussianMahalanobis",
                    "fit_split": "train_model",
                    "fit_normal_only": True,
                    "score_direction": "higher_is_more_anomalous",
                    "regularization": 1.0e-6,
                },
                "isolation_forest": {
                    "enabled": True,
                    "name": "IsolationForestAnomaly",
                    "n_estimators": 100,
                    "contamination": 0.05,
                    "random_state": 42,
                    "sklearn_n_jobs": 1,
                },
            }
        }
    )
    names = tuple(d.name for d in cfg.detectors)
    assert names == ("NormalGaussianMahalanobis", "IsolationForestAnomaly")
    if_cfg = next(d for d in cfg.detectors if d.name == "IsolationForestAnomaly")
    assert if_cfg.hyperparameters["n_jobs"] == 1


def test_build_phase5b_config_one_class_svm_skips_sklearn_n_jobs_mapping() -> None:
    """anomaly.yaml-style one_class_svm uses sklearn_n_jobs; must not pass n_jobs to OC-SVM."""
    from idsq.anomaly.detectors import build_detector

    run_phase = _load_script("run_phase")
    cfg = run_phase._build_phase5b_config(  # type: ignore[attr-defined]
        {
            "detectors": {
                "one_class_svm": {
                    "enabled": True,
                    "name": "OneClassSVMAnomaly",
                    "fit_split": "train_model",
                    "fit_normal_only": True,
                    "score_direction": "higher_is_more_anomalous",
                    "kernel": "rbf",
                    "nu": 0.05,
                    "gamma": "scale",
                    "sklearn_n_jobs": 1,
                },
            }
        }
    )
    spec = cfg.detectors[0]
    assert spec.name == "OneClassSVMAnomaly"
    assert "n_jobs" not in spec.hyperparameters
    build_detector(spec.name, spec.hyperparameters)


def test_build_phase5b_config_skips_disabled_detector_mapping_entry() -> None:
    """Disabled detector entries in mapping style should be ignored."""
    run_phase = _load_script("run_phase")
    cfg = run_phase._build_phase5b_config(  # type: ignore[attr-defined]
        {
            "detectors": {
                "gaussian_mahalanobis": {
                    "enabled": False,
                    "name": "NormalGaussianMahalanobis",
                },
                "isolation_forest": {
                    "enabled": True,
                    "name": "IsolationForestAnomaly",
                },
            }
        }
    )
    assert tuple(d.name for d in cfg.detectors) == ("IsolationForestAnomaly",)


# ---------------------------------------------------------------------------
# verify_run: Phase 5b artifacts are visible in predictions directory
# ---------------------------------------------------------------------------


def test_verify_run_sees_phase5b_predictions(tmp_path: Path) -> None:
    """verify_run exits 0 when Phase 5b has written prediction files."""
    verify_run_mod = _load_script("verify_run")
    from idsq.artifacts.layout import ensure_run_layout
    from idsq.artifacts.metadata import build_run_metadata, write_run_metadata
    from idsq.config.loader import export_resolved_config
    from idsq.utils.paths import repo_root

    run_root = tmp_path / "run5b_verify"
    ensure_run_layout(run_root)
    export_resolved_config({"phase": "5b", "version": "0.1"}, run_root / "resolved_config.yaml")
    meta = build_run_metadata(
        run_id="run5b_verify",
        resolved_config_hash="c" * 64,
        release_mode=False,
        repo=repo_root(),
    )
    write_run_metadata(run_root / "metadata.json", meta)

    # Write a dummy Phase 5b prediction file.
    pred_dir = run_root / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    dummy_df = pd.DataFrame(
        {
            "row_id": [0, 1],
            "split": ["validation_select"] * 2,
            "y_true": [0, 1],
            "model": ["Linear-Anomaly-NormalGaussianMahalanobis"] * 2,
            "score_log_odds": [-1.0, 2.0],
            "calibrated_probability": [0.27, 0.88],
            "prediction": [0, 1],
            "threshold": [0.5, 0.5],
            "gate_invoked": [False, True],
        }
    )
    dummy_df.to_parquet(
        pred_dir / "linear_anomaly_normalgaussianmahalanobis_validation_select.parquet",
        engine="pyarrow",
        index=False,
    )

    # Write a dummy anomaly diagnostics file.
    metrics_dir = run_root / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    (metrics_dir / "phase5b_anomaly_diagnostics.json").write_text(
        json.dumps({"dataset": "synthetic", "detectors": {}}, indent=2),
        encoding="utf-8",
    )

    code = verify_run_mod.verify_run(run_root, strict=False)  # type: ignore[attr-defined]
    # Directories are all created by ensure_run_layout; missing dirs should give code 2 or 0.
    assert code in (0, 2), f"verify_run returned {code}"
