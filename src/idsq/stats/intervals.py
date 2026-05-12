"""Confidence intervals for rare event proportions (Protocol v3.1).

Three estimators are exposed:

* :func:`clopper_pearson` — exact beta-distribution interval.
* :func:`wilson` — score interval (better small-sample coverage than Wald).
* :func:`stratified_bootstrap` — non-parametric percentile bootstrap with
  resampling **within strata**.

Sample-size warning levels follow the protocol:

* ``N < 30``  → ``descriptive_only``
* ``30 <= N < 100`` → ``cautious``
* ``N >= 100`` → ``stable``
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np


# ---------------------------------------------------------------------------
# Warning level
# ---------------------------------------------------------------------------


WARNING_LEVELS: tuple[str, ...] = ("descriptive_only", "cautious", "stable")


def warning_level(n: int) -> str:
    """Return ``"descriptive_only"``, ``"cautious"``, or ``"stable"`` for sample size *n*."""
    if n < 30:
        return "descriptive_only"
    if n < 100:
        return "cautious"
    return "stable"


# ---------------------------------------------------------------------------
# Containers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class IntervalResult:
    """Confidence interval estimate for a rare event proportion."""

    method: str
    n_successes: int
    n_total: int
    point: float
    lower: float
    upper: float
    ci_level: float
    warning_level: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "n_successes": int(self.n_successes),
            "n_total": int(self.n_total),
            "point": float(self.point),
            "lower": float(self.lower),
            "upper": float(self.upper),
            "ci_level": float(self.ci_level),
            "warning_level": self.warning_level,
        }


# ---------------------------------------------------------------------------
# Estimators
# ---------------------------------------------------------------------------


def _validate_kn(k: int, n: int) -> None:
    if n < 0:
        msg = f"n must be non-negative; got {n}"
        raise ValueError(msg)
    if k < 0 or k > n:
        msg = f"successes k must satisfy 0 <= k <= n; got k={k}, n={n}"
        raise ValueError(msg)


def clopper_pearson(k: int, n: int, *, ci_level: float = 0.95) -> IntervalResult:
    """Exact Clopper-Pearson (beta) interval for a binomial proportion."""
    _validate_kn(k, n)
    level = warning_level(n)
    if n == 0:
        return IntervalResult(
            method="clopper_pearson",
            n_successes=int(k),
            n_total=int(n),
            point=float("nan"),
            lower=0.0,
            upper=1.0,
            ci_level=float(ci_level),
            warning_level=level,
        )
    from scipy.stats import beta

    alpha = 1.0 - float(ci_level)
    if k == 0:
        lo = 0.0
    else:
        lo = float(beta.ppf(alpha / 2.0, k, n - k + 1))
    if k == n:
        hi = 1.0
    else:
        hi = float(beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return IntervalResult(
        method="clopper_pearson",
        n_successes=int(k),
        n_total=int(n),
        point=float(k) / float(n),
        lower=lo,
        upper=hi,
        ci_level=float(ci_level),
        warning_level=level,
    )


def wilson(k: int, n: int, *, ci_level: float = 0.95) -> IntervalResult:
    """Wilson score interval (no continuity correction)."""
    _validate_kn(k, n)
    level = warning_level(n)
    if n == 0:
        return IntervalResult(
            method="wilson",
            n_successes=int(k),
            n_total=int(n),
            point=float("nan"),
            lower=0.0,
            upper=1.0,
            ci_level=float(ci_level),
            warning_level=level,
        )
    from scipy.stats import norm

    alpha = 1.0 - float(ci_level)
    z = float(norm.ppf(1.0 - alpha / 2.0))
    p_hat = float(k) / float(n)
    denom = 1.0 + z * z / n
    center = (p_hat + z * z / (2.0 * n)) / denom
    radicand = p_hat * (1.0 - p_hat) / n + z * z / (4.0 * n * n)
    half = z * float(np.sqrt(max(radicand, 0.0))) / denom
    lo = max(0.0, center - half)
    hi = min(1.0, center + half)
    return IntervalResult(
        method="wilson",
        n_successes=int(k),
        n_total=int(n),
        point=p_hat,
        lower=lo,
        upper=hi,
        ci_level=float(ci_level),
        warning_level=level,
    )


def stratified_bootstrap(
    successes: np.ndarray | Sequence[bool],
    strata: np.ndarray | Sequence[Any],
    *,
    ci_level: float = 0.95,
    n_resamples: int = 1000,
    rng_seed: int = 0,
) -> IntervalResult:
    """Stratified percentile bootstrap for a proportion.

    The boolean ``successes`` vector is resampled *within each stratum* (with
    replacement, preserving the per-stratum sample size).  The pooled mean of
    each resample seeds the percentile interval.
    """
    s = np.asarray(successes, dtype=bool).reshape(-1)
    g = np.asarray(strata).reshape(-1)
    if s.shape[0] != g.shape[0]:
        msg = "successes and strata must have the same length"
        raise ValueError(msg)
    n = int(s.shape[0])
    level = warning_level(n)
    if n == 0:
        return IntervalResult(
            method="stratified_bootstrap",
            n_successes=0,
            n_total=0,
            point=float("nan"),
            lower=0.0,
            upper=1.0,
            ci_level=float(ci_level),
            warning_level=level,
        )

    rng = np.random.default_rng(rng_seed)
    unique_strata, inv = np.unique(g, return_inverse=True)
    indices_by_stratum = [np.where(inv == i)[0] for i in range(unique_strata.shape[0])]

    boot = np.empty(n_resamples, dtype=np.float64)
    for r in range(n_resamples):
        sampled_parts = []
        for idxs in indices_by_stratum:
            if idxs.size == 0:
                continue
            sampled_parts.append(rng.choice(idxs, size=idxs.size, replace=True))
        if not sampled_parts:
            boot[r] = float("nan")
            continue
        idx = np.concatenate(sampled_parts)
        boot[r] = float(np.mean(s[idx]))

    finite = boot[np.isfinite(boot)]
    alpha = 1.0 - float(ci_level)
    if finite.size == 0:
        lo = float("nan")
        hi = float("nan")
    else:
        lo = float(np.quantile(finite, alpha / 2.0))
        hi = float(np.quantile(finite, 1.0 - alpha / 2.0))
    point = float(np.mean(s))
    k = int(np.sum(s))
    return IntervalResult(
        method="stratified_bootstrap",
        n_successes=k,
        n_total=n,
        point=point,
        lower=lo,
        upper=hi,
        ci_level=float(ci_level),
        warning_level=level,
    )


# ---------------------------------------------------------------------------
# Convenience: all-three reporting bundle
# ---------------------------------------------------------------------------


def rare_proportion_intervals(
    successes: np.ndarray | Sequence[bool],
    *,
    strata: np.ndarray | Sequence[Any] | None = None,
    ci_level: float = 0.95,
    n_resamples: int = 1000,
    rng_seed: int = 0,
) -> dict[str, IntervalResult]:
    """Return all three protocol intervals for a rare-event proportion.

    The stratified bootstrap is computed only when a strata vector is provided;
    otherwise that key is omitted from the result.
    """
    s = np.asarray(successes, dtype=bool).reshape(-1)
    n = int(s.shape[0])
    k = int(np.sum(s))
    out: dict[str, IntervalResult] = {
        "clopper_pearson": clopper_pearson(k, n, ci_level=ci_level),
        "wilson": wilson(k, n, ci_level=ci_level),
    }
    if strata is not None:
        out["stratified_bootstrap"] = stratified_bootstrap(
            s,
            np.asarray(strata).reshape(-1),
            ci_level=ci_level,
            n_resamples=n_resamples,
            rng_seed=rng_seed,
        )
    return out


__all__ = [
    "IntervalResult",
    "WARNING_LEVELS",
    "clopper_pearson",
    "rare_proportion_intervals",
    "stratified_bootstrap",
    "warning_level",
    "wilson",
]
