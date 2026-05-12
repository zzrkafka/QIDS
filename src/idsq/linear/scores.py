"""Score generation and Parquet exports for the frozen linear IDS."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from idsq.calibration.log_odds import (
    clip_probabilities,
    log_odds_to_probabilities,
    probabilities_to_log_odds,
)
from idsq.linear.train import FrozenLinearIDS, raw_decision_scores


@dataclass(frozen=True)
class LinearScoreExport:
    """Locations and in-memory table for one split score export."""

    split: str
    parquet_path: Path
    sidecar_path: Path
    frame: pd.DataFrame


def linear_score_frame(
    frozen: FrozenLinearIDS,
    embeddings: np.ndarray,
    *,
    row_ids: Sequence[Any] | np.ndarray,
    labels: Sequence[int] | np.ndarray,
    split: str,
) -> pd.DataFrame:
    """Build an aligned score table for one split."""
    X = np.asarray(embeddings, dtype=np.float32)
    rows = np.asarray(row_ids)
    y = np.asarray(labels, dtype=np.int8).reshape(-1)
    if X.ndim != 2 or X.shape[1] < 1:
        msg = "embeddings must be a 2D matrix"
        raise ValueError(msg)
    if rows.reshape(-1).shape[0] != X.shape[0] or y.shape[0] != X.shape[0]:
        msg = f"row_ids and labels must align with embeddings for split {split!r}"
        raise ValueError(msg)

    raw = raw_decision_scores(frozen.model, X)
    calibrated_probability = clip_probabilities(
        frozen.calibrator.transform(log_odds_to_probabilities(raw))
    )
    calibrated_log_odds_arr = probabilities_to_log_odds(calibrated_probability)
    prediction = (calibrated_probability >= frozen.tau_linear).astype(np.int8)
    margin = calibrated_probability - frozen.tau_linear

    return pd.DataFrame(
        {
            "row_id": rows.reshape(-1).tolist(),
            "split": split,
            "y_true": y,
            "linear_raw_score": raw,
            "linear_calibrated_probability": calibrated_probability,
            "linear_calibrated_log_odds": calibrated_log_odds_arr,
            "linear_prediction": prediction,
            "linear_margin": margin,
        }
    )


def export_linear_scores(
    path: Path,
    frozen: FrozenLinearIDS,
    embeddings: np.ndarray,
    *,
    dataset: str,
    split: str,
    row_ids: Sequence[Any] | np.ndarray,
    labels: Sequence[int] | np.ndarray,
    seed_bundle: Mapping[str, Any],
    config_hash: str,
    code_version: Mapping[str, Any] | None = None,
) -> LinearScoreExport:
    """Write one split's linear predictions as pyarrow-backed Parquet plus JSON metadata."""
    frame = linear_score_frame(
        frozen,
        embeddings,
        row_ids=row_ids,
        labels=labels,
        split=split,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, engine="pyarrow", index=False)

    sidecar = prediction_sidecar_payload(
        frame,
        dataset=dataset,
        split=split,
        seed_bundle=seed_bundle,
        config_hash=config_hash,
        code_version=code_version,
        model_kind=frozen.model_kind,
        selected_c=frozen.selected_c,
        tau_linear=frozen.tau_linear,
    )
    sidecar_path = path.with_suffix(".json")
    sidecar_path.write_text(
        json.dumps(sidecar, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return LinearScoreExport(
        split=split,
        parquet_path=path,
        sidecar_path=sidecar_path,
        frame=frame,
    )


def prediction_sidecar_payload(
    frame: pd.DataFrame,
    *,
    dataset: str,
    split: str,
    seed_bundle: Mapping[str, Any],
    config_hash: str,
    model_kind: str,
    selected_c: float,
    tau_linear: float,
    code_version: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Metadata sidecar required for prediction artifacts."""
    required = {
        "row_id",
        "split",
        "y_true",
        "linear_raw_score",
        "linear_calibrated_probability",
        "linear_calibrated_log_odds",
        "linear_prediction",
        "linear_margin",
    }
    missing = required - set(frame.columns)
    if missing:
        msg = f"prediction frame missing columns: {sorted(missing)}"
        raise ValueError(msg)
    return {
        "dataset": dataset,
        "split": split,
        "seed_bundle": dict(seed_bundle),
        "config_hash": config_hash,
        "code_version": dict(code_version or {}),
        "n_rows": int(len(frame)),
        "row_ids": frame["row_id"].tolist(),
        "prediction_columns": sorted(required),
        "model_kind": model_kind,
        "selected_c": float(selected_c),
        "tau_linear": float(tau_linear),
    }

