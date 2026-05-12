"""Anomaly score export: Parquet predictions + JSON metadata sidecars.

Row alignment is enforced by checking that ``row_ids`` length matches the
embedding array.  Each exported Parquet file includes ``row_id``, ``split``,
``y_true``, and ``anomaly_score`` columns.  A JSON sidecar with full
provenance metadata is written alongside each Parquet file.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from idsq.anomaly.detectors import AnomalyDetector, AnomalyFitMetadata
from idsq.anomaly.threshold import AnomalyThresholdResult


# ── Result dataclass ──────────────────────────────────────────────────────────


@dataclass(frozen=True)
class AnomalyScoreExport:
    """Locations and in-memory table for one split score export."""

    detector_name: str
    split: str
    parquet_path: Path
    sidecar_path: Path
    frame: pd.DataFrame


# ── Score frame builder ───────────────────────────────────────────────────────


def anomaly_score_frame(
    detector: AnomalyDetector,
    embeddings: np.ndarray,
    *,
    row_ids: Sequence[Any] | np.ndarray,
    labels: Sequence[int] | np.ndarray,
    split: str,
) -> pd.DataFrame:
    """Build an aligned score table for one split.

    Parameters
    ----------
    detector:
        A fitted :class:`~idsq.anomaly.detectors.AnomalyDetector`.
    embeddings:
        Float32 array ``[n, q]`` for the split (may be any split).
    row_ids:
        Row identifiers aligned with *embeddings*.
    labels:
        Binary labels aligned with *embeddings* (0 = normal, 1 = attack).
    split:
        Name of the split (e.g. ``"train_model"``, ``"validation_select"``).

    Returns
    -------
    pd.DataFrame
        Columns: ``row_id``, ``split``, ``y_true``, ``anomaly_score``.
    """
    X = np.asarray(embeddings, dtype=np.float32)
    rows = np.asarray(row_ids).reshape(-1)
    y = np.asarray(labels, dtype=np.int8).reshape(-1)

    if X.ndim != 2:
        msg = "embeddings must be a 2-D array"
        raise ValueError(msg)
    if rows.shape[0] != X.shape[0]:
        msg = (
            f"row_ids length {rows.shape[0]} does not match "
            f"embeddings length {X.shape[0]} for split {split!r}"
        )
        raise ValueError(msg)
    if y.shape[0] != X.shape[0]:
        msg = (
            f"labels length {y.shape[0]} does not match "
            f"embeddings length {X.shape[0]} for split {split!r}"
        )
        raise ValueError(msg)

    scores = detector.score(X)

    return pd.DataFrame(
        {
            "row_id": rows.tolist(),
            "split": split,
            "y_true": y.tolist(),
            "anomaly_score": scores.tolist(),
        }
    )


# ── Export function ───────────────────────────────────────────────────────────


def export_anomaly_scores(
    path: Path,
    detector: AnomalyDetector,
    embeddings: np.ndarray,
    *,
    dataset: str,
    split: str,
    row_ids: Sequence[Any] | np.ndarray,
    labels: Sequence[int] | np.ndarray,
    seed_bundle: Mapping[str, Any],
    config_hash: str | None = None,
    code_version: Mapping[str, Any] | None = None,
    threshold_result: AnomalyThresholdResult | None = None,
) -> AnomalyScoreExport:
    """Write anomaly scores as pyarrow-backed Parquet plus JSON sidecar.

    Parameters
    ----------
    path:
        Destination ``.parquet`` file path.  Parent directories are created.
    detector:
        A fitted :class:`~idsq.anomaly.detectors.AnomalyDetector`.
    embeddings:
        Float32 array ``[n, q]`` for *split*.
    dataset:
        Dataset name (e.g. ``"nsl_kdd"``).
    split:
        Split name (e.g. ``"train_model"``).
    row_ids:
        Row identifiers aligned with *embeddings*.
    labels:
        Binary labels aligned with *embeddings*.
    seed_bundle:
        Seed bundle mapping (stored in sidecar).
    config_hash:
        Resolved config hash (stored in sidecar).
    code_version:
        Package version mapping (stored in sidecar).
    threshold_result:
        Optional frozen threshold from threshold selection.  Embedded in
        sidecar when provided.

    Returns
    -------
    AnomalyScoreExport
        Paths and in-memory DataFrame.
    """
    frame = anomaly_score_frame(
        detector,
        embeddings,
        row_ids=row_ids,
        labels=labels,
        split=split,
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, engine="pyarrow", index=False)

    sidecar = _score_sidecar_payload(
        frame,
        fit_metadata=detector.fit_metadata,
        dataset=dataset,
        split=split,
        seed_bundle=seed_bundle,
        config_hash=config_hash,
        code_version=code_version,
        threshold_result=threshold_result,
    )
    sidecar_path = path.with_suffix(".json")
    sidecar_path.write_text(
        json.dumps(sidecar, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    return AnomalyScoreExport(
        detector_name=detector.detector_name,
        split=split,
        parquet_path=path,
        sidecar_path=sidecar_path,
        frame=frame,
    )


# ── Sidecar builder ───────────────────────────────────────────────────────────


def _score_sidecar_payload(
    frame: pd.DataFrame,
    *,
    fit_metadata: AnomalyFitMetadata,
    dataset: str,
    split: str,
    seed_bundle: Mapping[str, Any],
    config_hash: str | None,
    code_version: Mapping[str, Any] | None,
    threshold_result: AnomalyThresholdResult | None,
) -> dict[str, Any]:
    required_cols = {"row_id", "split", "y_true", "anomaly_score"}
    missing = required_cols - set(frame.columns)
    if missing:
        msg = f"score frame missing columns: {sorted(missing)}"
        raise ValueError(msg)

    payload: dict[str, Any] = {
        "dataset": dataset,
        "split": split,
        "seed_bundle": dict(seed_bundle),
        "config_hash": config_hash,
        "code_version": dict(code_version or {}),
        "n_rows": int(len(frame)),
        "row_ids": frame["row_id"].tolist(),
        "prediction_columns": sorted(required_cols),
        "detector_name": fit_metadata.detector_name,
        "fit_split": fit_metadata.fit_split,
        "fit_normal_only": fit_metadata.fit_normal_only,
        "n_fit_rows": fit_metadata.n_fit_rows,
        "embedding_dim": fit_metadata.embedding_dim,
        "hyperparameters": fit_metadata.hyperparameters,
        "score_direction": "higher_is_more_anomalous",
    }

    if threshold_result is not None:
        payload["threshold"] = {
            "value": threshold_result.threshold,
            "strategy": threshold_result.strategy,
            "split_used": threshold_result.split_used,
            "constraint_param": threshold_result.constraint_param,
            "n_candidates_evaluated": threshold_result.n_candidates_evaluated,
        }

    return payload


# ── Model artifact export ─────────────────────────────────────────────────────


def export_anomaly_model(
    path: Path,
    detector: AnomalyDetector,
    *,
    dataset: str,
    seed_bundle: Mapping[str, Any],
    config_hash: str | None = None,
    code_version: Mapping[str, Any] | None = None,
) -> Path:
    """Pickle the fitted detector and write a JSON metadata sidecar.

    Parameters
    ----------
    path:
        Destination ``.pkl`` file.  A ``.json`` sidecar is written alongside.
    detector:
        A fitted :class:`~idsq.anomaly.detectors.AnomalyDetector`.

    Returns
    -------
    Path
        Path to the written pickle file.
    """
    detector.save(path)

    meta = detector.fit_metadata
    model_meta: dict[str, Any] = {
        "artifact_kind": "anomaly_detector",
        "detector_name": meta.detector_name,
        "fit_split": meta.fit_split,
        "fit_normal_only": meta.fit_normal_only,
        "n_fit_rows": meta.n_fit_rows,
        "embedding_dim": meta.embedding_dim,
        "dataset": dataset,
        "seed_bundle": dict(seed_bundle),
        "config_hash": config_hash,
        "code_version": dict(code_version or {}),
        "hyperparameters": meta.hyperparameters,
        "score_direction": "higher_is_more_anomalous",
    }
    sidecar_path = path.with_suffix(".json")
    sidecar_path.write_text(
        json.dumps(model_meta, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return path
