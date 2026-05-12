"""McNemar's paired test for two classifiers (Protocol v3.1).

The protocol specifies pooling paired contingencies across the primary seed
bundle, then choosing between an exact two-sided binomial test (when
``b + c < exact_threshold``) and the chi-square approximation with continuity
correction.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np


# ---------------------------------------------------------------------------
# Containers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class McNemarContingency:
    """Paired 2x2 contingency for ``correct_a`` vs ``correct_b``.

    Cells follow the standard convention:

    * ``n00`` — both wrong
    * ``n01`` — A wrong, B right
    * ``n10`` — A right, B wrong
    * ``n11`` — both right

    The discordant cells ``n01`` and ``n10`` drive the test.
    """

    n00: int
    n01: int
    n10: int
    n11: int

    @property
    def n_total(self) -> int:
        return self.n00 + self.n01 + self.n10 + self.n11

    @property
    def n_discordant(self) -> int:
        return self.n01 + self.n10

    def as_dict(self) -> dict[str, int]:
        return {
            "n00": int(self.n00),
            "n01": int(self.n01),
            "n10": int(self.n10),
            "n11": int(self.n11),
            "n_total": int(self.n_total),
            "n_discordant": int(self.n_discordant),
        }


@dataclass(frozen=True)
class McNemarResult:
    """McNemar test result with the chosen branch recorded."""

    contingency: McNemarContingency
    test: str  # "exact_binomial" | "chi2_continuity" | "chi2"
    statistic: float
    p_value: float
    n_discordant: int
    alpha: float
    significant: bool

    def as_dict(self) -> dict[str, Any]:
        return {
            "contingency": self.contingency.as_dict(),
            "test": self.test,
            "statistic": float(self.statistic),
            "p_value": float(self.p_value),
            "n_discordant": int(self.n_discordant),
            "alpha": float(self.alpha),
            "significant": bool(self.significant),
        }


# ---------------------------------------------------------------------------
# Contingency construction
# ---------------------------------------------------------------------------


def correctness_from_predictions(
    y_true: np.ndarray | Sequence[int],
    y_pred: np.ndarray | Sequence[int],
) -> np.ndarray:
    """Return a boolean correctness vector from raw predictions."""
    yt = np.asarray(y_true).reshape(-1)
    yp = np.asarray(y_pred).reshape(-1)
    if yt.shape != yp.shape:
        msg = "y_true and y_pred must have the same length"
        raise ValueError(msg)
    return (yt == yp).astype(bool)


def mcnemar_contingency(
    correct_a: np.ndarray | Sequence[bool],
    correct_b: np.ndarray | Sequence[bool],
) -> McNemarContingency:
    """Build the paired 2x2 contingency from two correctness vectors."""
    a = np.asarray(correct_a, dtype=bool).reshape(-1)
    b = np.asarray(correct_b, dtype=bool).reshape(-1)
    if a.shape != b.shape:
        msg = "correct_a and correct_b must have the same length"
        raise ValueError(msg)
    return McNemarContingency(
        n00=int(np.sum(~a & ~b)),
        n01=int(np.sum(~a & b)),
        n10=int(np.sum(a & ~b)),
        n11=int(np.sum(a & b)),
    )


def pooled_contingency(
    correct_a_per_seed: Sequence[np.ndarray | Sequence[bool]],
    correct_b_per_seed: Sequence[np.ndarray | Sequence[bool]],
) -> McNemarContingency:
    """Sum paired contingencies across seeds (Protocol v3.1: pooled across primary seeds)."""
    if len(correct_a_per_seed) != len(correct_b_per_seed):
        msg = "paired seed sequences must have equal length"
        raise ValueError(msg)
    if len(correct_a_per_seed) == 0:
        msg = "at least one seed required for pooled contingency"
        raise ValueError(msg)
    sums = [0, 0, 0, 0]
    for a_arr, b_arr in zip(correct_a_per_seed, correct_b_per_seed):
        c = mcnemar_contingency(a_arr, b_arr)
        sums[0] += c.n00
        sums[1] += c.n01
        sums[2] += c.n10
        sums[3] += c.n11
    return McNemarContingency(*sums)


# ---------------------------------------------------------------------------
# Test
# ---------------------------------------------------------------------------


def mcnemar_test(
    contingency: McNemarContingency,
    *,
    exact_threshold: int = 25,
    continuity_correction: bool = True,
    alpha: float = 0.05,
) -> McNemarResult:
    """McNemar's paired test on a precomputed contingency.

    * Uses exact two-sided binomial when ``b + c < exact_threshold``.
    * Otherwise chi-square (df=1), optionally with the continuity correction
      ``(|b - c| - 1)^2 / (b + c)``.

    When ``b + c == 0`` the test is degenerate; we report a p-value of 1.0.
    """
    b = contingency.n01
    c = contingency.n10
    n_disc = b + c

    if n_disc == 0:
        return McNemarResult(
            contingency=contingency,
            test="exact_binomial",
            statistic=0.0,
            p_value=1.0,
            n_discordant=0,
            alpha=float(alpha),
            significant=False,
        )

    if n_disc < int(exact_threshold):
        # Two-sided exact binomial on min(b, c) successes out of (b + c).
        from scipy.stats import binomtest

        k = int(min(b, c))
        res = binomtest(k=k, n=int(n_disc), p=0.5, alternative="two-sided")
        p_val = float(res.pvalue)
        return McNemarResult(
            contingency=contingency,
            test="exact_binomial",
            statistic=float(k),
            p_value=p_val,
            n_discordant=int(n_disc),
            alpha=float(alpha),
            significant=p_val < alpha,
        )

    if continuity_correction:
        stat = (abs(b - c) - 1.0) ** 2 / float(n_disc)
        test_name = "chi2_continuity"
    else:
        stat = (b - c) ** 2 / float(n_disc)
        test_name = "chi2"
    from scipy.stats import chi2

    p_val = float(chi2.sf(stat, df=1))
    return McNemarResult(
        contingency=contingency,
        test=test_name,
        statistic=float(stat),
        p_value=p_val,
        n_discordant=int(n_disc),
        alpha=float(alpha),
        significant=p_val < alpha,
    )


def mcnemar_from_predictions(
    y_true_per_seed: Sequence[np.ndarray | Sequence[int]],
    y_pred_a_per_seed: Sequence[np.ndarray | Sequence[int]],
    y_pred_b_per_seed: Sequence[np.ndarray | Sequence[int]],
    *,
    exact_threshold: int = 25,
    continuity_correction: bool = True,
    alpha: float = 0.05,
) -> McNemarResult:
    """High-level wrapper: pool across seeds and run McNemar's test."""
    if len(y_true_per_seed) != len(y_pred_a_per_seed) or len(y_true_per_seed) != len(
        y_pred_b_per_seed
    ):
        msg = "per-seed prediction sequences must have equal length"
        raise ValueError(msg)
    correct_a = [correctness_from_predictions(yt, ya) for yt, ya in zip(y_true_per_seed, y_pred_a_per_seed)]
    correct_b = [correctness_from_predictions(yt, yb) for yt, yb in zip(y_true_per_seed, y_pred_b_per_seed)]
    cont = pooled_contingency(correct_a, correct_b)
    return mcnemar_test(
        cont,
        exact_threshold=exact_threshold,
        continuity_correction=continuity_correction,
        alpha=alpha,
    )


__all__ = [
    "McNemarContingency",
    "McNemarResult",
    "correctness_from_predictions",
    "mcnemar_contingency",
    "mcnemar_from_predictions",
    "mcnemar_test",
    "pooled_contingency",
]
