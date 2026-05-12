"""Parquet prediction writers for Phase 5 classical heads."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class PredictionExport:
    """Locations and in-memory table for one prediction export."""

    split: str
    parquet_path: Path
    sidecar_path: Path
    frame: pd.DataFrame


PHASE5_PREDICTION_COLUMNS: tuple[str, ...] = (
    "row_id",
    "split",
    "y_true",
    "model",
    "score_log_odds",
    "calibrated_probability",
    "prediction",
    "threshold",
    "gate_invoked",
)


def phase5_prediction_frame(
    *,
    model: str,
    split: str,
    row_ids: Sequence[Any] | np.ndarray,
    labels: Sequence[int] | np.ndarray,
    score_log_odds: Sequence[float] | np.ndarray,
    calibrated_probability: Sequence[float] | np.ndarray,
    threshold: float,
    gate_invoked: Sequence[bool] | np.ndarray | None = None,
) -> pd.DataFrame:
    """Build the stable Phase 5 prediction schema."""
    rows = np.asarray(row_ids)
    y = np.asarray(labels, dtype=np.int8).reshape(-1)
    scores = np.asarray(score_log_odds, dtype=np.float64).reshape(-1)
    probs = np.asarray(calibrated_probability, dtype=np.float64).reshape(-1)
    if gate_invoked is None:
        gate = np.zeros(probs.shape[0], dtype=bool)
    else:
        gate = np.asarray(gate_invoked, dtype=bool).reshape(-1)
    lengths = {rows.reshape(-1).shape[0], y.shape[0], scores.shape[0], probs.shape[0], gate.shape[0]}
    if len(lengths) != 1:
        msg = f"prediction arrays must align for model {model!r} split {split!r}"
        raise ValueError(msg)
    if not np.all(np.isfinite(scores)) or not np.all(np.isfinite(probs)):
        msg = "prediction scores contain NaN or inf values"
        raise ValueError(msg)
    tau = float(threshold)
    if not np.isfinite(tau) or tau < 0.0 or tau > 1.0:
        msg = "threshold must be a finite probability threshold in [0, 1]"
        raise ValueError(msg)
    frame = pd.DataFrame(
        {
            "row_id": rows.reshape(-1).tolist(),
            "split": split,
            "y_true": y,
            "model": model,
            "score_log_odds": scores,
            "calibrated_probability": probs,
            "prediction": (probs >= tau).astype(np.int8),
            "threshold": tau,
            "gate_invoked": gate,
        }
    )
    validate_phase5_prediction_frame(frame)
    return frame


def export_phase5_predictions(
    path: Path,
    frame: pd.DataFrame,
    *,
    dataset: str,
    split: str,
    seed_bundle: Mapping[str, Any],
    config_hash: str,
    model_kind: str,
    code_version: Mapping[str, Any] | None = None,
    extra_metadata: Mapping[str, Any] | None = None,
) -> PredictionExport:
    """Write Phase 5 predictions as pyarrow-backed Parquet plus metadata."""
    validate_phase5_prediction_frame(frame)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, engine="pyarrow", index=False)
    sidecar_path = path.with_suffix(".json")
    sidecar = phase5_prediction_sidecar_payload(
        frame,
        dataset=dataset,
        split=split,
        seed_bundle=seed_bundle,
        config_hash=config_hash,
        model_kind=model_kind,
        code_version=code_version,
        extra_metadata=extra_metadata,
    )
    sidecar_path.write_text(
        json.dumps(sidecar, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return PredictionExport(split=split, parquet_path=path, sidecar_path=sidecar_path, frame=frame)


def phase5_prediction_sidecar_payload(
    frame: pd.DataFrame,
    *,
    dataset: str,
    split: str,
    seed_bundle: Mapping[str, Any],
    config_hash: str,
    model_kind: str,
    code_version: Mapping[str, Any] | None = None,
    extra_metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Metadata sidecar required for Phase 5 prediction artifacts."""
    validate_phase5_prediction_frame(frame)
    payload: dict[str, Any] = {
        "dataset": dataset,
        "split": split,
        "seed_bundle": dict(seed_bundle),
        "config_hash": config_hash,
        "code_version": dict(code_version or {}),
        "n_rows": int(len(frame)),
        "row_ids": frame["row_id"].tolist(),
        "prediction_columns": list(PHASE5_PREDICTION_COLUMNS),
        "model_kind": model_kind,
    }
    if extra_metadata:
        payload.update(dict(extra_metadata))
    return payload


def phase5_prediction_columns_present(frame: pd.DataFrame) -> bool:
    """Return True if *frame* has every column in :data:`PHASE5_PREDICTION_COLUMNS`.

    Used by discovery tools (e.g. Phase 10) to skip non-standard exports such as
    ``linear_test.parquet`` or ``phase9_vqc/*_test.parquet`` that share the
    ``*_test.parquet`` filename pattern but are not Phase-5 prediction tables.
    """
    return set(PHASE5_PREDICTION_COLUMNS).issubset(frame.columns)


def validate_phase5_prediction_frame(frame: pd.DataFrame) -> None:
    """Validate the required Phase 5 prediction schema."""
    missing = set(PHASE5_PREDICTION_COLUMNS) - set(frame.columns)
    if missing:
        msg = f"phase5 prediction frame missing columns: {sorted(missing)}"
        raise ValueError(msg)
    if frame["row_id"].isna().any():
        msg = "row_id must be preserved for every prediction row"
        raise ValueError(msg)
    if frame["split"].nunique(dropna=False) != 1:
        msg = "one prediction export must contain exactly one split"
        raise ValueError(msg)

