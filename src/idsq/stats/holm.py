"""Holm-Bonferroni step-down familywise error correction (Protocol v3.1).

Sort raw p-values ascending: ``p_(1) <= p_(2) <= ... <= p_(m)``.
Reject hypothesis at sorted rank ``i`` (1-indexed) when

    ``p_(i) <= alpha / (m - i + 1)``

and continue until the first failure; remaining hypotheses are not rejected.

Adjusted p-values follow the standard monotone definition

    ``p_adj_(i) = max_{j <= i} min(1, (m - j + 1) * p_(j))``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

DEFAULT_HOLM_METRICS: tuple[str, ...] = (
    "auprc",
    "fn_rate",
    "rare_attack_recall",
    "harmful_override_rate",
)
"""Holm-corrected primary metrics per Protocol v3.1."""


@dataclass(frozen=True)
class HolmCorrection:
    """Per-hypothesis Holm-Bonferroni outcome."""

    label: str
    raw_p: float
    rank: int
    adjusted_alpha: float
    adjusted_p: float
    rejected: bool

    def as_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "raw_p": float(self.raw_p),
            "rank": int(self.rank),
            "adjusted_alpha": float(self.adjusted_alpha),
            "adjusted_p": float(self.adjusted_p),
            "rejected": bool(self.rejected),
        }


def holm_bonferroni(
    p_values: Mapping[str, float] | Sequence[tuple[str, float]],
    *,
    alpha: float = 0.05,
) -> list[HolmCorrection]:
    """Run Holm-Bonferroni correction on a labeled family of p-values.

    Returns one :class:`HolmCorrection` per input label, in the same order as
    the input mapping/sequence.  Sorting and ranking happen internally.

    The function is *closed under monotone adjustment*: ``adjusted_p`` is the
    cumulative maximum of ``min(1, (m - j + 1) * p_(j))`` over the sorted order,
    so it is monotone non-decreasing in rank.
    """
    if isinstance(p_values, Mapping):
        items = list(p_values.items())
    else:
        items = list(p_values)

    m = len(items)
    if m == 0:
        return []

    for label, p in items:
        if not 0.0 <= float(p) <= 1.0:
            msg = f"p-value for {label!r} must be in [0, 1]; got {p}"
            raise ValueError(msg)

    sorted_iter = sorted(
        enumerate(items),
        key=lambda kv: (float(kv[1][1]), str(kv[1][0]), int(kv[0])),
    )

    out: list[HolmCorrection | None] = [None] * m
    fail_at: int | None = None
    cum_max_adj = 0.0
    for sorted_pos, (orig_idx, (label, p_raw)) in enumerate(sorted_iter):
        rank = sorted_pos + 1
        denom = m - rank + 1
        threshold = float(alpha) / denom
        adj = min(1.0, float(p_raw) * denom)
        if adj > cum_max_adj:
            cum_max_adj = adj

        if fail_at is None and float(p_raw) > threshold:
            fail_at = sorted_pos
        rejected = fail_at is None
        out[orig_idx] = HolmCorrection(
            label=str(label),
            raw_p=float(p_raw),
            rank=int(rank),
            adjusted_alpha=float(threshold),
            adjusted_p=float(cum_max_adj),
            rejected=bool(rejected),
        )

    return [c for c in out if c is not None]


def holm_per_dataset(
    p_values_by_dataset: Mapping[str, Mapping[str, float]],
    *,
    alpha: float = 0.05,
) -> dict[str, list[HolmCorrection]]:
    """Apply Holm-Bonferroni *per dataset* (Protocol v3.1).

    Each dataset has its own family of (pair, metric) hypotheses corrected
    independently.
    """
    return {
        dataset: holm_bonferroni(family, alpha=alpha)
        for dataset, family in p_values_by_dataset.items()
    }


__all__ = [
    "DEFAULT_HOLM_METRICS",
    "HolmCorrection",
    "holm_bonferroni",
    "holm_per_dataset",
]
