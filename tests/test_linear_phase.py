from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from idsq.data.splits import SplitBundle, SplitIndices
from idsq.experiments.phase2_linear import run_phase2_linear
from idsq.linear.train import LinearTrainingConfig, fit_linear_ids


def test_c_selection_uses_validation_select_only(monkeypatch: pytest.MonkeyPatch) -> None:
    X_train, y_train = _split_matrix(np.arange(8))
    X_val, y_val = _split_matrix(np.arange(8, 12))
    X_cal, y_cal = _split_matrix(np.arange(12, 16))
    seen_labels: list[tuple[int, ...]] = []

    def fake_auprc(y_true: np.ndarray, _scores: np.ndarray) -> float:
        seen_labels.append(tuple(int(v) for v in y_true.tolist()))
        return float(len(seen_labels))

    monkeypatch.setattr("idsq.linear.train.average_precision_score", fake_auprc)

    result = fit_linear_ids(
        X_train,
        y_train,
        X_val,
        y_val,
        X_cal,
        y_cal,
        validation_select_rows=np.array([8, 9, 10, 11]),
        validation_calibration_threshold_rows=np.array([12, 13, 14, 15]),
    )

    assert seen_labels == [tuple(y_val.tolist())] * 5
    assert result.selection_rows == (8, 9, 10, 11)
    assert result.selected_c == 100.0


def test_calibrator_and_tau_rows_are_validation_calibration_threshold_only(tmp_path: Path) -> None:
    bundle = _bundle()
    embedding_paths, sidecar_paths = _write_embedding_artifacts(tmp_path / "embeddings")

    result = run_phase2_linear(
        run_root=tmp_path / "run",
        split_bundle=bundle,
        embedding_paths=embedding_paths,
        sidecar_paths=sidecar_paths,
        seed_bundle={"python": 1, "numpy": 1},
        config=LinearTrainingConfig(),
    )

    expected = tuple(bundle.validation_calibration_threshold.indices.tolist())
    assert result.frozen.calibration_fit_rows == expected
    assert result.frozen.threshold_selection_rows == expected

    calibrator_meta = json.loads(result.calibrator_metadata_path.read_text(encoding="utf-8"))
    threshold_meta = json.loads(result.threshold_path.read_text(encoding="utf-8"))
    assert calibrator_meta["fit_rows"] == list(expected)
    assert threshold_meta["selection_rows"] == list(expected)
    assert calibrator_meta["split"] == "validation_calibration_threshold"
    assert threshold_meta["split"] == "validation_calibration_threshold"


def test_linear_scores_exported_for_all_splits_with_row_alignment(tmp_path: Path) -> None:
    embedding_paths, sidecar_paths = _write_embedding_artifacts(tmp_path / "embeddings")

    result = run_phase2_linear(
        run_root=tmp_path / "run",
        split_bundle=_bundle(),
        embedding_paths=embedding_paths,
        sidecar_paths=sidecar_paths,
        seed_bundle={"python": 2, "numpy": 2},
    )

    assert set(result.prediction_paths) == {
        "train_model",
        "validation_select",
        "validation_calibration_threshold",
        "validation_total",
        "test",
    }
    for split, parquet_path in result.prediction_paths.items():
        sidecar = json.loads(sidecar_paths[split].read_text(encoding="utf-8"))
        frame = pd.read_parquet(parquet_path)
        assert frame["row_id"].tolist() == sidecar["row_ids"]
        assert frame["split"].tolist() == [split] * len(sidecar["row_ids"])
        assert frame["y_true"].tolist() == sidecar["labels"]
        assert set(
            [
                "linear_raw_score",
                "linear_calibrated_probability",
                "linear_calibrated_log_odds",
                "linear_prediction",
                "linear_margin",
            ]
        ).issubset(frame.columns)


def _bundle() -> SplitBundle:
    return SplitBundle(
        train_model=SplitIndices("train_model", np.arange(0, 8, dtype=np.int64)),
        validation_select=SplitIndices("validation_select", np.arange(8, 12, dtype=np.int64)),
        validation_calibration_threshold=SplitIndices(
            "validation_calibration_threshold",
            np.arange(12, 16, dtype=np.int64),
        ),
        seed=123,
        source_n=16,
    )


def _split_matrix(row_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    labels = (row_ids % 2).astype(np.int8)
    sign = np.where(labels == 1, 1.0, -1.0).astype(np.float32)
    offset = (row_ids.astype(np.float32) % 3.0) * 0.03
    X = np.column_stack(
        [
            sign + offset,
            0.5 * sign - offset,
            np.sin(row_ids).astype(np.float32) * 0.05,
            np.cos(row_ids).astype(np.float32) * 0.05,
        ]
    ).astype(np.float32)
    return X, labels


def _write_embedding_artifacts(root: Path) -> tuple[dict[str, Path], dict[str, Path]]:
    split_rows = {
        "train_model": np.arange(0, 8, dtype=np.int64),
        "validation_select": np.arange(8, 12, dtype=np.int64),
        "validation_calibration_threshold": np.arange(12, 16, dtype=np.int64),
        "validation_total": np.arange(8, 16, dtype=np.int64),
        "test": np.arange(100, 104, dtype=np.int64),
    }
    embedding_paths: dict[str, Path] = {}
    sidecar_paths: dict[str, Path] = {}
    root.mkdir(parents=True, exist_ok=True)
    for split, rows in split_rows.items():
        X, y = _split_matrix(rows)
        emb_path = root / f"u_{split}.npy"
        np.save(emb_path, X)
        sidecar_path = emb_path.with_suffix(".json")
        sidecar_path.write_text(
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
        sidecar_paths[split] = sidecar_path
    return embedding_paths, sidecar_paths
