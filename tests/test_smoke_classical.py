from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from idsq.artifacts.predictions import (
    PHASE5_PREDICTION_COLUMNS,
    export_phase5_predictions,
    phase5_prediction_columns_present,
    phase5_prediction_frame,
)
from idsq.calibration.log_odds import log_odds_to_probabilities, probabilities_to_log_odds
from idsq.classical.residual_linear import ResidualTrainingConfig, select_residual_alpha
from idsq.classical.residual_mlp import ResidualMlpConfig
from idsq.classical.rbf_svm import RbfSvmConfig, fit_rbf_svm_head
from idsq.classical.xgboost_head import XGBoostHeadConfig, fit_xgboost_head
from idsq.data.splits import SplitBundle, SplitIndices
from idsq.experiments import phase5_classical
from idsq.experiments.phase5_classical import Phase5ClassicalConfig, run_phase5_classical
from idsq.gates.low_margin import LowMarginGate
from idsq.linear.scores import linear_score_frame
from idsq.linear.train import LinearTrainingConfig, fit_linear_ids


def test_classical_heads_reject_non_q4_embeddings() -> None:
    X_train, y_train = _split_matrix(np.arange(0, 20))
    X_val, y_val = _split_matrix(np.arange(20, 30))
    X_cal, y_cal = _split_matrix(np.arange(30, 40))

    with pytest.raises(ValueError, match=r"\[n, 4\]"):
        fit_rbf_svm_head(
            np.column_stack([X_train, np.ones(X_train.shape[0])]),
            y_train,
            X_val,
            y_val,
            X_cal,
            y_cal,
            config=RbfSvmConfig(c_grid=(0.1,), gamma_grid=("scale",)),
        )
    with pytest.raises(ValueError, match=r"\[n, 4\]"):
        fit_xgboost_head(
            np.column_stack([X_train, np.ones(X_train.shape[0])]),
            y_train,
            X_val,
            y_val,
            X_cal,
            y_cal,
            config=XGBoostHeadConfig(
                n_estimators_grid=(5,),
                max_depth_grid=(2,),
                learning_rate_grid=(0.1,),
                early_stopping_rounds=2,
            ),
        )


def test_final_calibration_is_applied_after_gated_mixing(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, np.ndarray] = {}

    class FakeCalibrator:
        def transform(self, probabilities: np.ndarray) -> np.ndarray:
            return probabilities

    def fake_platt(probabilities: np.ndarray, _labels: np.ndarray) -> FakeCalibrator:
        captured["probabilities"] = np.asarray(probabilities, dtype=np.float64)
        return FakeCalibrator()

    monkeypatch.setattr(phase5_classical, "fit_platt_calibrator", fake_platt)
    gate = LowMarginGate(
        rho=0.5,
        delta=0.02,
        validation_row_ids=(1, 3),
        validation_invocation_rate=0.5,
    )
    linear_probs = np.array([0.49, 0.80, 0.51, 0.20], dtype=np.float64)
    linear_log_odds = probabilities_to_log_odds(linear_probs)
    head_log_odds = probabilities_to_log_odds(np.array([0.90, 0.10, 0.85, 0.05]))

    phase5_classical._fit_gated_non_residual(
        "gated_test",
        gate,
        linear_log_odds,
        linear_probs,
        head_log_odds,
        np.array([1, 0, 1, 0], dtype=np.int8),
        tau_linear=0.5,
        cal_rows=np.arange(4),
    )

    expected_gate = np.array([True, False, True, False])
    expected_mixed = np.where(expected_gate, head_log_odds, linear_log_odds)
    np.testing.assert_allclose(captured["probabilities"], log_odds_to_probabilities(expected_mixed))


def test_alpha_selection_enforces_harm_constraints() -> None:
    y = np.array([1, 0, 1, 0], dtype=np.int8)
    linear_probs = np.array([0.40, 0.10, 0.80, 0.20], dtype=np.float64)
    linear_log_odds = probabilities_to_log_odds(linear_probs)
    residual = np.array([0.8, 8.0, 0.0, 0.0], dtype=np.float64)

    selection = select_residual_alpha(
        residual,
        y,
        linear_log_odds=linear_log_odds,
        linear_probabilities=linear_probs,
        tau_linear=0.5,
        config=ResidualTrainingConfig(
            alpha_grid=(0.25, 1.0),
            max_harmful_overrides_absolute_allowance=0,
            max_harmful_overrides_relative_allowance=0.0,
            max_fp_overrides_absolute_allowance=0,
            max_fp_overrides_relative_allowance=0.0,
        ),
    )

    by_alpha = {candidate.alpha: candidate for candidate in selection.candidates}
    assert by_alpha[1.0].eligible is False
    assert selection.selected.alpha == 0.25


def test_phase5_prediction_parquet_schema(tmp_path: Path) -> None:
    frame = phase5_prediction_frame(
        model="Gated-RBF",
        split="validation_select",
        row_ids=np.array([10, 11]),
        labels=np.array([0, 1]),
        score_log_odds=np.array([-1.0, 2.0]),
        calibrated_probability=np.array([0.2, 0.8]),
        threshold=0.5,
        gate_invoked=np.array([False, True]),
    )
    export = export_phase5_predictions(
        tmp_path / "predictions.parquet",
        frame,
        dataset="synthetic",
        split="validation_select",
        seed_bundle={"numpy": 0},
        config_hash="a" * 64,
        model_kind="gated_rbf",
    )

    loaded = pd.read_parquet(export.parquet_path)
    assert list(loaded.columns) == list(PHASE5_PREDICTION_COLUMNS)
    assert loaded["row_id"].tolist() == [10, 11]
    assert loaded["split"].tolist() == ["validation_select", "validation_select"]
    sidecar = json.loads(export.sidecar_path.read_text(encoding="utf-8"))
    assert sidecar["row_ids"] == [10, 11]
    assert sidecar["split"] == "validation_select"


def test_phase5_prediction_columns_present_detects_incomplete_frames() -> None:
    full = phase5_prediction_frame(
        model="m",
        split="test",
        row_ids=[0],
        labels=[0],
        score_log_odds=[0.0],
        calibrated_probability=[0.5],
        threshold=0.5,
    )
    assert phase5_prediction_columns_present(full) is True
    thin = full.drop(columns=["threshold"])
    assert phase5_prediction_columns_present(thin) is False


def test_phase5_synthetic_smoke_passes(tmp_path: Path) -> None:
    bundle = _bundle()
    embedding_paths, sidecar_paths = _write_embedding_artifacts(tmp_path / "embeddings")
    payloads = {
        split: (
            np.load(path),
            np.asarray(json.loads(sidecar_paths[split].read_text(encoding="utf-8"))["labels"], dtype=np.int8),
        )
        for split, path in embedding_paths.items()
    }
    linear = fit_linear_ids(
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
    train_sidecar = json.loads(sidecar_paths["train_model"].read_text(encoding="utf-8"))
    linear_train_frame = linear_score_frame(
        linear,
        payloads["train_model"][0],
        row_ids=train_sidecar["row_ids"],
        labels=train_sidecar["labels"],
        split="train_model",
    )
    oof = pd.DataFrame(
        {
            "row_id": linear_train_frame["row_id"],
            "split": "train_model",
            "margin_oof_probability": np.maximum(linear_train_frame["linear_margin"].abs(), 0.01),
        }
    )

    result = run_phase5_classical(
        run_root=tmp_path / "run",
        split_bundle=bundle,
        embedding_paths=embedding_paths,
        sidecar_paths=sidecar_paths,
        linear_frozen=linear,
        oof_margin_frame=oof,
        seed_bundle={"numpy": 0, "python": 0},
        config=Phase5ClassicalConfig(
            rbf_svm=RbfSvmConfig(c_grid=(0.1,), gamma_grid=("scale",)),
            xgboost=XGBoostHeadConfig(
                n_estimators_grid=(5,),
                max_depth_grid=(2,),
                learning_rate_grid=(0.1,),
                early_stopping_rounds=2,
            ),
            residual_linear=ResidualTrainingConfig(
                alpha_grid=(0.25,),
                max_harmful_relative_increase=np.inf,
                max_fp_relative_increase=np.inf,
            ),
            residual_mlp=ResidualMlpConfig(
                residual=ResidualTrainingConfig(
                    alpha_grid=(0.25,),
                    max_harmful_relative_increase=np.inf,
                    max_fp_relative_increase=np.inf,
                ),
                max_epochs=10,
            ),
            gate_rho=0.5,
        ),
    )

    assert set(result.prediction_paths) == {
        "Linear-only",
        "RBF-SVM full",
        "XGBoost full",
        "Classical-Residual-Linear",
        "Classical-Residual-MLP",
        "Gated-RBF",
        "Gated-XGBoost",
        "Gated-Classical-Residual-Linear",
        "Gated-Classical-Residual-MLP",
    }
    frame = pd.read_parquet(result.prediction_paths["Gated-RBF"]["test"])
    assert list(frame.columns) == list(PHASE5_PREDICTION_COLUMNS)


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
    labels = (row_ids % 2).astype(np.int8)
    sign = np.where(labels == 1, 1.0, -1.0).astype(np.float32)
    phase = row_ids.astype(np.float32)
    X = np.column_stack(
        [
            sign + 0.08 * np.sin(phase),
            0.6 * sign + 0.05 * np.cos(phase / 2.0),
            0.2 * sign + 0.03 * (phase % 5.0),
            0.1 * np.cos(phase) - 0.05 * sign,
        ]
    ).astype(np.float32)
    return X, labels


def _write_embedding_artifacts(root: Path) -> tuple[dict[str, Path], dict[str, Path]]:
    split_rows = {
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
                    "seed_bundle": {"numpy": 0, "python": 0},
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


# ---------------------------------------------------------------------------
# CLI smoke tests
# ---------------------------------------------------------------------------


def _load_script(name: str) -> object:
    """Import a script from scripts/ without relying on it being a package."""
    scripts_dir = Path(__file__).resolve().parent.parent / "scripts"
    spec = importlib.util.spec_from_file_location(name, scripts_dir / f"{name}.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def test_run_phase_cli_parses_all_flags() -> None:
    """run_phase build_parser recognises every documented flag."""
    run_phase = _load_script("run_phase")
    parser = run_phase.build_parser()  # type: ignore[attr-defined]
    args = parser.parse_args(
        [
            "--phase",
            "phase5_classical",
            "--config",
            "phase5_classical.yaml",
            "--run-id",
            "test_run_abc",
            "--dataset",
            "nsl_kdd",
            "--seed",
            "123",
            "--release",
        ]
    )
    assert args.phase == "phase5_classical"
    assert args.config == "phase5_classical.yaml"
    assert args.run_id == "test_run_abc"
    assert args.dataset == "nsl_kdd"
    assert args.seed == 123
    assert args.mode == "release"


def test_run_phase_cli_dev_is_default() -> None:
    run_phase = _load_script("run_phase")
    parser = run_phase.build_parser()  # type: ignore[attr-defined]
    args = parser.parse_args(["--phase", "phase0_smoke"])
    assert args.mode == "dev"


def test_run_phase_cli_resolves_config_and_writes_artifacts(tmp_path: Path) -> None:
    """run_phase.main() writes resolved_config.yaml and metadata.json."""
    run_phase = _load_script("run_phase")
    runs_dir = tmp_path / "runs"
    code = run_phase.main(  # type: ignore[attr-defined]
        [
            "--phase",
            "phase5_classical",
            "--run-id",
            "smoke_test_run",
            "--runs-dir",
            str(runs_dir),
            "--dev",
        ]
    )
    # Exit 2 means "requires real dataset" in dev mode — that is expected here.
    assert code in (0, 2), f"unexpected exit code {code}"
    run_root = runs_dir / "smoke_test_run"
    assert (run_root / "resolved_config.yaml").is_file(), "resolved_config.yaml must be written"
    assert (run_root / "metadata.json").is_file(), "metadata.json must be written"


def test_run_phase_unknown_phase_returns_error(tmp_path: Path) -> None:
    run_phase = _load_script("run_phase")
    code = run_phase.main(  # type: ignore[attr-defined]
        [
            "--phase",
            "phase999_does_not_exist",
            "--run-id",
            "bad_phase_run",
            "--runs-dir",
            str(tmp_path / "runs"),
            "--dev",
        ]
    )
    assert code == 1


def test_verify_run_pass_on_complete_run(tmp_path: Path) -> None:
    """verify_run exits 0 for a run that has all required files and dirs."""
    verify_run_mod = _load_script("verify_run")
    from idsq.artifacts.layout import ensure_run_layout
    from idsq.artifacts.metadata import build_run_metadata, write_run_metadata
    from idsq.config.loader import export_resolved_config
    from idsq.utils.paths import repo_root

    run_root = tmp_path / "run_complete"
    ensure_run_layout(run_root)

    # Write resolved_config.yaml
    export_resolved_config({"phase": "smoke", "version": "0.1"}, run_root / "resolved_config.yaml")

    # Write metadata.json
    meta = build_run_metadata(
        run_id="run_complete",
        resolved_config_hash="a" * 64,
        release_mode=False,
        repo=repo_root(),
    )
    write_run_metadata(run_root / "metadata.json", meta)

    code = verify_run_mod.verify_run(run_root, strict=True)  # type: ignore[attr-defined]
    assert code == 0


def test_verify_run_fail_on_missing_required_files(tmp_path: Path) -> None:
    """verify_run exits 1 when resolved_config.yaml is absent."""
    verify_run_mod = _load_script("verify_run")
    run_root = tmp_path / "run_empty"
    run_root.mkdir()
    code = verify_run_mod.verify_run(run_root)  # type: ignore[attr-defined]
    assert code == 1


def test_verify_run_incomplete_returns_2(tmp_path: Path) -> None:
    """verify_run exits 2 (non-strict) when dirs are missing but files present."""
    verify_run_mod = _load_script("verify_run")
    from idsq.artifacts.metadata import build_run_metadata, write_run_metadata
    from idsq.config.loader import export_resolved_config
    from idsq.utils.paths import repo_root

    run_root = tmp_path / "run_partial"
    run_root.mkdir()

    export_resolved_config({"phase": "smoke"}, run_root / "resolved_config.yaml")
    meta = build_run_metadata(
        run_id="run_partial",
        resolved_config_hash="b" * 64,
        release_mode=False,
        repo=repo_root(),
    )
    write_run_metadata(run_root / "metadata.json", meta)
    # Note: no ensure_run_layout, so subdirs are missing.

    code = verify_run_mod.verify_run(run_root, strict=False)  # type: ignore[attr-defined]
    assert code == 2
