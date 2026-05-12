from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from idsq.calibration.log_odds import CalibrationError
from idsq.data.splits import SplitBundle, SplitIndices
from idsq.experiments.phase3_crossfit import run_phase3_crossfit
from idsq.linear.crossfit import CrossFitConfig, crossfit_margin_frame
from idsq.linear.train import LinearTrainingConfig, fit_linear_ids


def test_every_train_model_row_has_exactly_one_oof_score() -> None:
    rows = np.arange(20, dtype=np.int64)
    x, y = _split_matrix(rows)

    result = crossfit_margin_frame(
        x,
        y,
        row_ids=rows,
        tau_linear=0.42,
        selected_c=1.0,
        linear_config=LinearTrainingConfig(),
        crossfit_config=CrossFitConfig(n_splits=5, random_state=7),
    )

    frame = result.frame
    assert frame["row_id"].tolist() == rows.tolist()
    assert frame["row_id"].is_unique
    assert frame["linear_oof_probability"].notna().all()
    assert frame["linear_oof_logit"].notna().all()
    assert sorted(frame["crossfit_fold"].unique().tolist()) == [0, 1, 2, 3, 4]
    assert sorted(row for fold in result.folds for row in fold.heldout_rows) == rows.tolist()


def test_no_fold_trains_or_calibrates_on_heldout_rows() -> None:
    rows = np.arange(100, 120, dtype=np.int64)
    x, y = _split_matrix(rows)

    result = crossfit_margin_frame(
        x,
        y,
        row_ids=rows,
        tau_linear=0.5,
        selected_c=1.0,
        crossfit_config=CrossFitConfig(n_splits=5, random_state=11),
    )

    for fold in result.folds:
        heldout = set(fold.heldout_rows)
        assert heldout.isdisjoint(fold.train_rows)
        assert heldout.isdisjoint(fold.calibration_fit_rows)
        assert set(fold.calibration_fit_rows) == set(fold.train_rows)


def test_fallback_path_uses_raw_logit_probability(monkeypatch) -> None:
    rows = np.arange(20, dtype=np.int64)
    x, y = _split_matrix(rows)

    def unstable_calibrator(_probabilities, _labels):
        raise CalibrationError("forced instability")

    monkeypatch.setattr("idsq.linear.crossfit.fit_platt_calibrator", unstable_calibrator)

    result = crossfit_margin_frame(
        x,
        y,
        row_ids=rows,
        tau_linear=0.25,
        selected_c=1.0,
        crossfit_config=CrossFitConfig(n_splits=5, random_state=13),
    )

    frame = result.frame
    assert frame["crossfit_calibration_fallback"].all()
    assert set(frame["crossfit_fallback_reason"]) == {"forced instability"}
    np.testing.assert_allclose(
        frame["linear_oof_logit"].to_numpy(),
        frame["linear_oof_raw_logit"].to_numpy(),
        rtol=1e-6,
        atol=1e-6,
    )


def test_phase3_uses_phase2_tau_linear_not_fold_local_tau(tmp_path: Path) -> None:
    bundle = _bundle()
    embedding_paths, sidecar_paths = _write_embedding_artifacts(tmp_path / "embeddings")
    frozen = _frozen_linear()
    frozen = replace(frozen, tau_linear=0.73)

    result = run_phase3_crossfit(
        run_root=tmp_path / "run",
        split_bundle=bundle,
        embedding_paths=embedding_paths,
        sidecar_paths=sidecar_paths,
        frozen_linear=frozen,
        seed_bundle={"python": 3, "numpy": 3},
        crossfit_config=CrossFitConfig(n_splits=5, random_state=17),
    )

    frame = pd.read_parquet(result.prediction_path)
    sidecar = json.loads(result.prediction_sidecar_path.read_text(encoding="utf-8"))
    assert frame["tau_linear"].unique().tolist() == [0.73]
    np.testing.assert_allclose(
        frame["margin_oof_probability"].to_numpy(),
        np.abs(frame["linear_oof_probability"].to_numpy() - 0.73),
    )
    assert sidecar["tau_linear"] == 0.73
    assert sidecar["train_only"] is True
    assert sidecar["hard_slice_definition_allowed"] is False
    assert frame["split"].unique().tolist() == ["train_model"]


def _bundle() -> SplitBundle:
    return SplitBundle(
        train_model=SplitIndices("train_model", np.arange(0, 20, dtype=np.int64)),
        validation_select=SplitIndices("validation_select", np.arange(20, 30, dtype=np.int64)),
        validation_calibration_threshold=SplitIndices(
            "validation_calibration_threshold",
            np.arange(30, 40, dtype=np.int64),
        ),
        seed=123,
        source_n=40,
    )


def _frozen_linear():
    x_train, y_train = _split_matrix(np.arange(0, 20, dtype=np.int64))
    x_val, y_val = _split_matrix(np.arange(20, 30, dtype=np.int64))
    x_cal, y_cal = _split_matrix(np.arange(30, 40, dtype=np.int64))
    return fit_linear_ids(
        x_train,
        y_train,
        x_val,
        y_val,
        x_cal,
        y_cal,
        validation_select_rows=np.arange(20, 30, dtype=np.int64),
        validation_calibration_threshold_rows=np.arange(30, 40, dtype=np.int64),
        config=LinearTrainingConfig(),
    )


def _split_matrix(row_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    labels = (row_ids % 2).astype(np.int8)
    sign = np.where(labels == 1, 1.0, -1.0).astype(np.float32)
    offset = (row_ids.astype(np.float32) % 5.0) * 0.02
    x = np.column_stack(
        [
            sign + offset,
            0.5 * sign - offset,
            np.sin(row_ids).astype(np.float32) * 0.05,
            np.cos(row_ids).astype(np.float32) * 0.05,
        ]
    ).astype(np.float32)
    return x, labels


def _write_embedding_artifacts(root: Path) -> tuple[dict[str, Path], dict[str, Path]]:
    split_rows = {
        "train_model": np.arange(0, 20, dtype=np.int64),
        "validation_select": np.arange(20, 30, dtype=np.int64),
        "validation_calibration_threshold": np.arange(30, 40, dtype=np.int64),
        "test": np.arange(100, 110, dtype=np.int64),
    }
    embedding_paths: dict[str, Path] = {}
    sidecar_paths: dict[str, Path] = {}
    root.mkdir(parents=True, exist_ok=True)
    for split, rows in split_rows.items():
        x, y = _split_matrix(rows)
        emb_path = root / f"u_{split}.npy"
        np.save(emb_path, x)
        metadata_path = emb_path.with_suffix(".json")
        metadata_path.write_text(
            json.dumps(
                {
                    "dataset": "nsl_kdd",
                    "split": split,
                    "seed_bundle": {"python": 1, "numpy": 1},
                    "config_hash": "c" * 64,
                    "row_ids": rows.tolist(),
                    "labels": y.tolist(),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        embedding_paths[split] = emb_path
        sidecar_paths[split] = metadata_path
    return embedding_paths, sidecar_paths
