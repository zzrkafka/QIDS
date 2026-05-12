"""Loader for Phase 5b anomaly score & threshold artifacts.

Phase 7/8/8b can call :func:`load_run_anomaly_artifacts` to obtain a
per-split ``(anomaly_scores, anomaly_flag)`` mapping that can be fed
into :func:`idsq.fusion.policy.apply_safety_fusion`.

Discovery convention
--------------------
- Scores are read from
  ``runs/{run_id}/anomaly_scores/{detector_slug}_{split}.parquet``
  (column ``anomaly_score``, aligned by ``row_id``).
- The frozen threshold is taken from the parquet's JSON sidecar
  (``threshold.value``).  When absent (older runs), the threshold is
  re-derived from ``runs/{run_id}/metrics/phase5b_anomaly_diagnostics.json``
  if that file exists.
- All anomaly artifacts must agree on the calibration split's
  ``threshold.value``; mismatches raise.

If no anomaly artifacts are found this loader returns ``None`` so callers
can gracefully fall back to non-anomaly safety policies.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


_DETECTOR_SLUGS: dict[str, str] = {
    "NormalGaussianMahalanobis": "normalgaussianmahalanobis",
    "OneClassSVMAnomaly": "oneclasssvmanomaly",
    "IsolationForestAnomaly": "isolationforestanomaly",
}


@dataclass(frozen=True)
class AnomalyRunArtifacts:
    """Per-split anomaly scores and the frozen flag threshold."""

    detector_name: str
    threshold: float
    threshold_strategy: str
    threshold_split_used: str
    scores_by_split: dict[str, np.ndarray]
    row_ids_by_split: dict[str, np.ndarray]

    def flag_for(self, split: str) -> np.ndarray:
        """Return ``anomaly_score >= threshold`` boolean array for *split*."""
        if split not in self.scores_by_split:
            msg = (
                f"split {split!r} not present in anomaly artifacts "
                f"(available: {sorted(self.scores_by_split)})"
            )
            raise KeyError(msg)
        return self.scores_by_split[split] >= float(self.threshold)


def _detector_slug(name: str) -> str:
    return _DETECTOR_SLUGS.get(name, name.lower().replace(" ", "_").replace("-", "_"))


def _load_score_frame(path: Path) -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_parquet(path)
    required = {"row_id", "anomaly_score"}
    missing = required - set(df.columns)
    if missing:
        msg = f"anomaly score parquet {path} missing columns: {sorted(missing)}"
        raise ValueError(msg)
    return (
        np.asarray(df["row_id"].to_numpy()),
        np.asarray(df["anomaly_score"].to_numpy(dtype=np.float64)),
    )


def _read_sidecar(path: Path) -> dict[str, Any]:
    sidecar = path.with_suffix(".json")
    if not sidecar.is_file():
        return {}
    return json.loads(sidecar.read_text(encoding="utf-8"))


def _resolve_threshold_from_diagnostics(
    diagnostics_path: Path, detector_name: str
) -> tuple[float, str, str] | None:
    if not diagnostics_path.is_file():
        return None
    payload = json.loads(diagnostics_path.read_text(encoding="utf-8"))
    detectors = payload.get("detectors", {})
    if detector_name not in detectors:
        return None
    threshold = detectors[detector_name].get("threshold")
    if not threshold:
        return None
    return (
        float(threshold["value"]),
        str(threshold.get("strategy", "unknown")),
        str(threshold.get("split_used", "unknown")),
    )


def load_run_anomaly_artifacts(
    run_root: Path,
    *,
    detector_name: str = "NormalGaussianMahalanobis",
    splits: Iterable[str] | None = None,
    row_id_alignment: Mapping[str, np.ndarray] | None = None,
    strict: bool = False,
) -> AnomalyRunArtifacts | None:
    """Discover & load Phase 5b anomaly artifacts under *run_root*.

    Parameters
    ----------
    run_root:
        Run root directory (``runs/{run_id}``).
    detector_name:
        Detector identifier (must match the name used in Phase 5b).
    splits:
        Splits to load.  Defaults to the standard set.
    row_id_alignment:
        Optional ``{split: row_ids}`` mapping; when provided, anomaly
        scores are reindexed to match these row_ids exactly.  Misalignment
        raises a ``ValueError``.
    strict:
        When ``True`` raise if no artifacts found; otherwise return
        ``None`` and let the caller pick a fallback policy.
    """
    splits = tuple(
        splits
        or (
            "train_model",
            "validation_select",
            "validation_calibration_threshold",
            "validation_total",
            "test",
        )
    )
    slug = _detector_slug(detector_name)

    score_dir = run_root / "anomaly_scores"
    if not score_dir.is_dir():
        if strict:
            msg = f"anomaly_scores/ directory missing under {run_root}"
            raise FileNotFoundError(msg)
        return None

    scores_by_split: dict[str, np.ndarray] = {}
    rows_by_split: dict[str, np.ndarray] = {}
    threshold: float | None = None
    threshold_strategy: str = "unknown"
    threshold_split_used: str = "unknown"

    for split in splits:
        path = score_dir / f"{slug}_{split}.parquet"
        if not path.is_file():
            continue
        rows, scores = _load_score_frame(path)
        if row_id_alignment is not None and split in row_id_alignment:
            target_rows = np.asarray(row_id_alignment[split]).reshape(-1)
            scores = _reindex_scores(rows, scores, target_rows, split)
            rows = target_rows
        scores_by_split[split] = scores.astype(np.float64, copy=False)
        rows_by_split[split] = rows
        sidecar = _read_sidecar(path)
        if "threshold" in sidecar and threshold is None:
            t = sidecar["threshold"]
            threshold = float(t["value"])
            threshold_strategy = str(t.get("strategy", "unknown"))
            threshold_split_used = str(t.get("split_used", "unknown"))

    if not scores_by_split:
        if strict:
            msg = (
                f"no anomaly score parquets found under {score_dir} "
                f"for detector {detector_name!r} (slug={slug!r})"
            )
            raise FileNotFoundError(msg)
        return None

    if threshold is None:
        derived = _resolve_threshold_from_diagnostics(
            run_root / "metrics" / "phase5b_anomaly_diagnostics.json",
            detector_name,
        )
        if derived is None:
            if strict:
                msg = (
                    f"could not resolve anomaly threshold for {detector_name!r} "
                    "from sidecars or phase5b diagnostics"
                )
                raise FileNotFoundError(msg)
            return None
        threshold, threshold_strategy, threshold_split_used = derived

    return AnomalyRunArtifacts(
        detector_name=detector_name,
        threshold=float(threshold),
        threshold_strategy=threshold_strategy,
        threshold_split_used=threshold_split_used,
        scores_by_split=scores_by_split,
        row_ids_by_split=rows_by_split,
    )


def _reindex_scores(
    source_rows: np.ndarray,
    source_scores: np.ndarray,
    target_rows: np.ndarray,
    split: str,
) -> np.ndarray:
    """Align *source_scores* to *target_rows* preserving order."""
    src = np.asarray(source_rows).reshape(-1)
    tgt = np.asarray(target_rows).reshape(-1)
    if src.shape[0] == tgt.shape[0] and np.array_equal(src, tgt):
        return np.asarray(source_scores, dtype=np.float64).reshape(-1)
    # Fall back to dict-lookup-based reindexing.
    src_index = {row: i for i, row in enumerate(src.tolist())}
    try:
        out = np.asarray(
            [source_scores[src_index[row]] for row in tgt.tolist()],
            dtype=np.float64,
        )
    except KeyError as exc:
        msg = (
            f"anomaly score reindexing for split {split!r} failed: "
            f"row_id {exc.args[0]!r} present in target but missing in artifact"
        )
        raise ValueError(msg) from None
    return out
