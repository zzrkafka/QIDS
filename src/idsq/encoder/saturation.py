"""Saturation diagnostics for tanh-bounded q=4 embeddings."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def saturation_diagnostics(
    embeddings: np.ndarray,
    *,
    dataset: str,
    split: str,
    bins: int = 20,
) -> dict[str, Any]:
    """Return protocol saturation diagnostics for one embedding split."""
    arr = np.asarray(embeddings, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] < 1:
        msg = "embeddings must be a 2D matrix"
        raise ValueError(msg)
    hist_counts, hist_edges = np.histogram(arr.reshape(-1), bins=bins, range=(-1.0, 1.0))
    abs_arr = np.abs(arr)
    return {
        "dataset": dataset,
        "split": split,
        "embedding_dim": int(arr.shape[1]),
        "n_rows": int(arr.shape[0]),
        "mean": float(arr.mean()) if arr.size else 0.0,
        "std": float(arr.std()) if arr.size else 0.0,
        "fraction_abs_gt_0_8": float(np.mean(abs_arr > 0.8)) if arr.size else 0.0,
        "fraction_abs_gt_0_95": float(np.mean(abs_arr > 0.95)) if arr.size else 0.0,
        "histogram": {
            "bins": int(bins),
            "range": [-1.0, 1.0],
            "counts": [int(v) for v in hist_counts.tolist()],
            "bin_edges": [float(v) for v in hist_edges.tolist()],
        },
    }


def write_saturation_diagnostics(
    path: Path,
    embeddings: np.ndarray,
    *,
    dataset: str,
    split: str,
    bins: int = 20,
) -> dict[str, Any]:
    """Write saturation diagnostics as stable JSON."""
    payload = saturation_diagnostics(
        embeddings,
        dataset=dataset,
        split=split,
        bins=bins,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return payload


def duplicate_label_conflict_diagnostics(
    features: np.ndarray,
    labels: np.ndarray,
    row_ids: np.ndarray,
    *,
    decimals: int = 8,
    preview_groups: int = 5,
    preview_members: int = 10,
) -> dict[str, Any]:
    """Summarize rounded duplicate feature rows with conflicting labels."""
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(labels).reshape(-1)
    rows = np.asarray(row_ids).reshape(-1)
    if x.ndim != 2:
        msg = "features must be a 2D matrix"
        raise ValueError(msg)
    if y.shape[0] != x.shape[0] or rows.shape[0] != x.shape[0]:
        msg = "features, labels, and row_ids must align"
        raise ValueError(msg)

    rounded = np.round(x, int(decimals))
    groups: dict[tuple[float, ...], list[int]] = {}
    for idx, row in enumerate(rounded):
        groups.setdefault(tuple(float(v) for v in row), []).append(idx)

    duplicate_groups = 0
    duplicates_removed = 0
    conflict_groups = 0
    conflict_members = 0
    preview: list[list[Any]] = []
    for members in groups.values():
        if len(members) <= 1:
            continue
        duplicate_groups += 1
        duplicates_removed += len(members) - 1
        member_labels = {int(y[i]) for i in members}
        if len(member_labels) > 1:
            conflict_groups += 1
            conflict_members += len(members)
            if len(preview) < preview_groups:
                preview.append([
                    rows[i].item() if hasattr(rows[i], "item") else rows[i]
                    for i in members[:preview_members]
                ])

    return {
        "rounding_decimals": int(decimals),
        "source_count": int(x.shape[0]),
        "feature_dim": int(x.shape[1]),
        "unique_count": int(len(groups)),
        "duplicate_groups": int(duplicate_groups),
        "duplicates_removed": int(duplicates_removed),
        "conflict_groups": int(conflict_groups),
        "conflict_members": int(conflict_members),
        "conflict_rate": float(conflict_members / x.shape[0]) if x.shape[0] else 0.0,
        "row_ids_preview_first_groups": preview,
    }


def write_duplicate_label_conflict_diagnostics(
    path: Path,
    features: np.ndarray,
    labels: np.ndarray,
    row_ids: np.ndarray,
    *,
    decimals: int = 8,
) -> dict[str, Any]:
    """Write rounded duplicate-label conflict diagnostics as JSON."""
    payload = duplicate_label_conflict_diagnostics(
        features,
        labels,
        row_ids,
        decimals=decimals,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return payload

