"""Gate diagnostics."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np


def gate_diagnostics(
    gate_mask: np.ndarray | list[bool],
    *,
    split: str,
    gate_name: str,
    extra: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Return JSON-ready invocation diagnostics for a gate mask."""
    mask = np.asarray(gate_mask, dtype=bool).reshape(-1)
    result: dict[str, object] = {
        "gate": gate_name,
        "split": split,
        "n_rows": int(mask.shape[0]),
        "invoked": int(np.sum(mask)),
        "invocation_rate": float(np.mean(mask)) if mask.size else 0.0,
    }
    if extra is not None:
        result.update(dict(extra))
    return result


def mask_overlap_diagnostics(
    left_mask: np.ndarray | list[bool],
    right_mask: np.ndarray | list[bool],
    *,
    left_name: str,
    right_name: str,
    split: str,
) -> dict[str, object]:
    """Return overlap diagnostics for two gate masks."""
    left = np.asarray(left_mask, dtype=bool).reshape(-1)
    right = np.asarray(right_mask, dtype=bool).reshape(-1)
    if left.shape[0] != right.shape[0]:
        msg = "gate masks must have the same length"
        raise ValueError(msg)
    overlap = left & right
    union = left | right
    return {
        "split": split,
        "left_gate": left_name,
        "right_gate": right_name,
        "n_rows": int(left.shape[0]),
        "overlap": int(np.sum(overlap)),
        "overlap_rate": float(np.mean(overlap)) if overlap.size else 0.0,
        "jaccard": (
            float(np.sum(overlap) / np.sum(union))
            if np.any(union)
            else 0.0
        ),
    }

