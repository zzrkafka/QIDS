"""Diagnostics for landmark selections."""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np

from idsq.landmarks.common import LandmarkSelection


def landmark_diagnostics(selection: LandmarkSelection) -> dict[str, Any]:
    """Return counts by bucket/class/category plus duplicate/refill metadata."""
    return {
        "counts_by_bucket": _counter(selection.buckets),
        "counts_by_class": {
            "normal": int(np.sum(selection.labels == 0)),
            "attack": int(np.sum(selection.labels == 1)),
        },
        "counts_by_category": _counter(selection.categories),
        "counts_by_bucket_class": _bucket_class_counts(selection),
        "counts_by_bucket_category": _bucket_category_counts(selection),
        "duplicates_removed": int(selection.duplicate_summary.duplicates_removed),
        "duplicate_groups": int(selection.duplicate_summary.duplicate_groups),
        "duplicate_conflict_groups": int(selection.duplicate_summary.conflict_groups),
        "duplicate_conflict_members_removed": int(
            selection.duplicate_summary.conflict_members_removed
        ),
        "duplicate_conflict_policy": selection.duplicate_summary.conflict_policy,
        "refill_count": int(selection.refill_count),
        "rare_exhausted": bool(selection.rare_exhausted),
    }


def _counter(values: np.ndarray) -> dict[str, int]:
    counts = Counter(str(v) for v in values.tolist())
    return {key: int(counts[key]) for key in sorted(counts)}


def _bucket_class_counts(selection: LandmarkSelection) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for bucket in sorted(str(v) for v in np.unique(selection.buckets)):
        mask = selection.buckets == bucket
        out[bucket] = {
            "normal": int(np.sum(selection.labels[mask] == 0)),
            "attack": int(np.sum(selection.labels[mask] == 1)),
        }
    return out


def _bucket_category_counts(selection: LandmarkSelection) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for bucket in sorted(str(v) for v in np.unique(selection.buckets)):
        mask = selection.buckets == bucket
        out[bucket] = _counter(selection.categories[mask])
    return out

