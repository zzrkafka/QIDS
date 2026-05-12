"""Paired bootstrap confidence intervals (Protocol v3.1).

Resampling unit
---------------
Each bootstrap unit is a ``(seed_bundle, test_row_id)`` tuple from the
concatenation of test predictions across primary seeds.  Drawing with
replacement preserves pairing because the *same* index draw is used for both
methods in a paired comparison.

Supported metrics
-----------------
* ``auprc`` — area under precision-recall curve
* ``fn_rate`` — false-negative rate
* ``rare_attack_recall`` — recall on rare-attack subset (requires rare mask)
* ``hard_f1`` — F1 on the gate-invoked hard slice
* ``harmful_override_rate`` — count of harmful overrides / total rows

The percentile interval is the protocol default (``ci_level=0.95``,
``n_resamples=1000``).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

DEFAULT_PRIMARY_SEEDS: tuple[int, ...] = (7, 21, 42)
"""Primary seed tuple for mean ± std reporting (Protocol v3.1)."""

DEFAULT_EXTRA_CLASSICAL_SEEDS: tuple[int, ...] = (13, 31)
"""Extra classical seeds reported as variance only."""

SUPPORTED_METRICS: tuple[str, ...] = (
    "auprc",
    "fn_rate",
    "rare_attack_recall",
    "hard_f1",
    "harmful_override_rate",
)


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BootstrapInterval:
    """Percentile interval for one metric."""

    metric: str
    point: float
    lower: float
    upper: float
    ci_level: float
    n_resamples: int
    n_units: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "metric": self.metric,
            "point": float(self.point),
            "lower": float(self.lower),
            "upper": float(self.upper),
            "ci_level": float(self.ci_level),
            "n_resamples": int(self.n_resamples),
            "n_units": int(self.n_units),
        }


@dataclass(frozen=True)
class PairedBootstrapResult:
    """Paired bootstrap output for one model pair (or single model when ``b`` is ``None``)."""

    method_a: str
    method_b: str | None
    intervals_a: dict[str, BootstrapInterval]
    intervals_b: dict[str, BootstrapInterval] = field(default_factory=dict)
    diffs: dict[str, BootstrapInterval] = field(default_factory=dict)
    n_units: int = 0
    n_resamples: int = 0
    primary_seeds: tuple[int, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "method_a": self.method_a,
            "method_b": self.method_b,
            "intervals_a": {k: v.as_dict() for k, v in self.intervals_a.items()},
            "intervals_b": {k: v.as_dict() for k, v in self.intervals_b.items()},
            "diffs": {k: v.as_dict() for k, v in self.diffs.items()},
            "n_units": int(self.n_units),
            "n_resamples": int(self.n_resamples),
            "primary_seeds": list(self.primary_seeds),
        }


@dataclass(frozen=True)
class BootstrapModelInputs:
    """Aligned per-row inputs for one method.

    Arrays must have shape ``(N,)`` where ``N`` is the number of concatenated
    ``(seed_bundle, row_id)`` pairs across primary seeds.
    """

    name: str
    y_true: np.ndarray
    score: np.ndarray
    prediction: np.ndarray
    gate_invoked: np.ndarray
    seed_bundle: np.ndarray
    row_id: np.ndarray
    rare_mask: np.ndarray | None = None
    pred_linear: np.ndarray | None = None

    def __post_init__(self) -> None:
        n = self.y_true.shape[0]
        for arr_name in ("score", "prediction", "gate_invoked", "seed_bundle", "row_id"):
            arr = getattr(self, arr_name)
            if arr.shape[0] != n:
                msg = f"{arr_name} length {arr.shape[0]} != y_true length {n}"
                raise ValueError(msg)
        for arr_name in ("rare_mask", "pred_linear"):
            arr = getattr(self, arr_name)
            if arr is not None and arr.shape[0] != n:
                msg = f"{arr_name} length {arr.shape[0]} != y_true length {n}"
                raise ValueError(msg)


# ---------------------------------------------------------------------------
# Concatenation across primary seeds
# ---------------------------------------------------------------------------


def concatenate_primary_seed_predictions(
    name: str,
    *,
    by_seed: dict[int, dict[str, np.ndarray]],
    primary_seeds: Sequence[int] = DEFAULT_PRIMARY_SEEDS,
    rare_mask_by_seed: dict[int, np.ndarray] | None = None,
    pred_linear_by_seed: dict[int, np.ndarray] | None = None,
) -> BootstrapModelInputs:
    """Concatenate per-seed predictions into a :class:`BootstrapModelInputs` row vector.

    Parameters
    ----------
    name
        Method label (used in result containers).
    by_seed
        Mapping ``seed -> {"row_id", "y_true", "score", "prediction",
        "gate_invoked"}`` of equal-length 1-D arrays.
    primary_seeds
        Order of seeds to concatenate.  Missing seeds raise ``KeyError``.
    rare_mask_by_seed, pred_linear_by_seed
        Optional auxiliary arrays.  If provided, must cover all primary seeds.
    """
    if not primary_seeds:
        msg = "primary_seeds must be non-empty"
        raise ValueError(msg)

    parts_y = []
    parts_score = []
    parts_pred = []
    parts_gate = []
    parts_row = []
    parts_seed = []
    parts_rare: list[np.ndarray] = []
    parts_linear: list[np.ndarray] = []

    for s in primary_seeds:
        if s not in by_seed:
            msg = f"primary seed {s} missing from predictions"
            raise KeyError(msg)
        block = by_seed[s]
        for key in ("row_id", "y_true", "score", "prediction", "gate_invoked"):
            if key not in block:
                msg = f"seed {s} block missing required key {key!r}"
                raise KeyError(msg)
        n = np.asarray(block["y_true"]).shape[0]
        parts_y.append(np.asarray(block["y_true"], dtype=np.int8).reshape(-1))
        parts_score.append(np.asarray(block["score"], dtype=np.float64).reshape(-1))
        parts_pred.append(np.asarray(block["prediction"], dtype=np.int8).reshape(-1))
        parts_gate.append(np.asarray(block["gate_invoked"], dtype=bool).reshape(-1))
        parts_row.append(np.asarray(block["row_id"]).reshape(-1))
        parts_seed.append(np.full(n, int(s), dtype=np.int64))
        if rare_mask_by_seed is not None:
            if s not in rare_mask_by_seed:
                msg = f"rare_mask_by_seed missing seed {s}"
                raise KeyError(msg)
            parts_rare.append(np.asarray(rare_mask_by_seed[s], dtype=bool).reshape(-1))
        if pred_linear_by_seed is not None:
            if s not in pred_linear_by_seed:
                msg = f"pred_linear_by_seed missing seed {s}"
                raise KeyError(msg)
            parts_linear.append(np.asarray(pred_linear_by_seed[s], dtype=np.int8).reshape(-1))

    rare = np.concatenate(parts_rare) if parts_rare else None
    linear = np.concatenate(parts_linear) if parts_linear else None
    return BootstrapModelInputs(
        name=name,
        y_true=np.concatenate(parts_y),
        score=np.concatenate(parts_score),
        prediction=np.concatenate(parts_pred),
        gate_invoked=np.concatenate(parts_gate),
        seed_bundle=np.concatenate(parts_seed),
        row_id=np.concatenate(parts_row),
        rare_mask=rare,
        pred_linear=linear,
    )


# ---------------------------------------------------------------------------
# Index generation (exposed for testing pairing preservation)
# ---------------------------------------------------------------------------


def make_bootstrap_indices(
    n_units: int,
    n_resamples: int,
    *,
    rng_seed: int = 0,
) -> np.ndarray:
    """Return an ``(n_resamples, n_units)`` integer index matrix.

    The same matrix is reused for both methods of a paired comparison so that
    pairing is preserved exactly (each resample index references the same
    ``(seed_bundle, row_id)`` unit in both methods).
    """
    if n_units <= 0:
        msg = "n_units must be positive"
        raise ValueError(msg)
    if n_resamples <= 0:
        msg = "n_resamples must be positive"
        raise ValueError(msg)
    rng = np.random.default_rng(rng_seed)
    return rng.integers(low=0, high=n_units, size=(n_resamples, n_units), dtype=np.int64)


# ---------------------------------------------------------------------------
# Per-metric scalar evaluation on resampled indices
# ---------------------------------------------------------------------------


def _safe_div(num: float | int, den: float | int) -> float:
    return 0.0 if den == 0 else float(num) / float(den)


def _auprc(y_true: np.ndarray, scores: np.ndarray) -> float:
    if np.unique(y_true).size < 2:
        return float("nan")
    from sklearn.metrics import average_precision_score

    return float(average_precision_score(y_true, scores))


def _fn_rate(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    pos = y_true == 1
    if pos.sum() == 0:
        return 0.0
    return _safe_div(int(np.sum(pos & (y_pred == 0))), int(pos.sum()))


def _rare_attack_recall(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    rare_mask: np.ndarray,
) -> float:
    pos = (y_true == 1) & rare_mask
    if pos.sum() == 0:
        return float("nan")
    return _safe_div(int(np.sum(pos & (y_pred == 1))), int(pos.sum()))


def _hard_f1(y_true: np.ndarray, y_pred: np.ndarray, hard_mask: np.ndarray) -> float:
    if hard_mask.sum() == 0:
        return float("nan")
    yt = y_true[hard_mask]
    yp = y_pred[hard_mask]
    tp = int(np.sum((yt == 1) & (yp == 1)))
    fp = int(np.sum((yt == 0) & (yp == 1)))
    fn = int(np.sum((yt == 1) & (yp == 0)))
    p = _safe_div(tp, tp + fp)
    r = _safe_div(tp, tp + fn)
    denom = p + r
    return 0.0 if denom == 0 else 2.0 * p * r / denom


def _harmful_override_rate(
    y_true: np.ndarray,
    pred_linear: np.ndarray,
    pred_mixed: np.ndarray,
    gate_mask: np.ndarray,
) -> float:
    n = y_true.shape[0]
    if n == 0:
        return 0.0
    gate = gate_mask.astype(bool)
    linear_correct = pred_linear == y_true
    mixed_correct = pred_mixed == y_true
    harmful = gate & linear_correct & ~mixed_correct
    return _safe_div(int(harmful.sum()), n)


def _compute_metric(
    metric: str,
    inputs: BootstrapModelInputs,
    idx: np.ndarray,
) -> float:
    y = inputs.y_true[idx]
    pred = inputs.prediction[idx]
    if metric == "auprc":
        return _auprc(y, inputs.score[idx])
    if metric == "fn_rate":
        return _fn_rate(y, pred)
    if metric == "rare_attack_recall":
        if inputs.rare_mask is None:
            return float("nan")
        return _rare_attack_recall(y, pred, inputs.rare_mask[idx])
    if metric == "hard_f1":
        return _hard_f1(y, pred, inputs.gate_invoked[idx])
    if metric == "harmful_override_rate":
        if inputs.pred_linear is None:
            return float("nan")
        return _harmful_override_rate(
            y, inputs.pred_linear[idx], pred, inputs.gate_invoked[idx]
        )
    msg = f"unsupported bootstrap metric: {metric!r}"
    raise ValueError(msg)


def _percentile_ci(values: np.ndarray, ci_level: float) -> tuple[float, float]:
    if values.size == 0:
        return float("nan"), float("nan")
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return float("nan"), float("nan")
    alpha = 1.0 - ci_level
    lo = float(np.quantile(finite, alpha / 2.0))
    hi = float(np.quantile(finite, 1.0 - alpha / 2.0))
    return lo, hi


# ---------------------------------------------------------------------------
# Public bootstrap API
# ---------------------------------------------------------------------------


def _validate_paired(a: BootstrapModelInputs, b: BootstrapModelInputs) -> None:
    if a.y_true.shape != b.y_true.shape:
        msg = "paired models must have aligned y_true shapes"
        raise ValueError(msg)
    if not np.array_equal(a.y_true, b.y_true):
        msg = "paired models must share identical y_true (pairing assumption)"
        raise ValueError(msg)
    if not np.array_equal(a.seed_bundle, b.seed_bundle):
        msg = "paired models must share identical seed_bundle ordering"
        raise ValueError(msg)
    if not np.array_equal(a.row_id, b.row_id):
        msg = "paired models must share identical row_id ordering"
        raise ValueError(msg)


def paired_bootstrap_ci(
    inputs_a: BootstrapModelInputs,
    inputs_b: BootstrapModelInputs | None = None,
    *,
    metrics: Sequence[str] = SUPPORTED_METRICS,
    n_resamples: int = 1000,
    ci_level: float = 0.95,
    rng_seed: int = 0,
    primary_seeds: Sequence[int] = DEFAULT_PRIMARY_SEEDS,
    indices: np.ndarray | None = None,
) -> PairedBootstrapResult:
    """Compute percentile bootstrap CIs with preserved pairing.

    Parameters
    ----------
    inputs_a, inputs_b
        Aligned per-row inputs.  ``inputs_b`` may be ``None`` for a single-model
        CI estimate.
    metrics
        Metric labels (must be in :data:`SUPPORTED_METRICS`).
    n_resamples
        Number of bootstrap resamples (Protocol v3.1 default 1000).
    ci_level
        Confidence level for the percentile interval (default 0.95).
    rng_seed
        Seed for the resampling RNG.
    primary_seeds
        Recorded for provenance (does not affect numerics).
    indices
        Optional pre-built ``(n_resamples, n_units)`` index matrix.  When
        provided, ``rng_seed`` and ``n_resamples`` are ignored.
    """
    n = inputs_a.y_true.shape[0]
    if n == 0:
        msg = "bootstrap inputs must be non-empty"
        raise ValueError(msg)
    if inputs_b is not None:
        _validate_paired(inputs_a, inputs_b)

    if indices is None:
        idx_matrix = make_bootstrap_indices(n, n_resamples, rng_seed=rng_seed)
    else:
        idx_matrix = np.asarray(indices, dtype=np.int64)
        if idx_matrix.ndim != 2 or idx_matrix.shape[1] != n:
            msg = (
                f"indices must have shape (n_resamples, {n}); got {idx_matrix.shape}"
            )
            raise ValueError(msg)
        n_resamples = idx_matrix.shape[0]

    metric_list = [str(m) for m in metrics]
    for m in metric_list:
        if m not in SUPPORTED_METRICS:
            msg = f"unsupported bootstrap metric: {m!r}"
            raise ValueError(msg)

    full_idx = np.arange(n, dtype=np.int64)
    point_a = {m: _compute_metric(m, inputs_a, full_idx) for m in metric_list}
    point_b = (
        {} if inputs_b is None else {m: _compute_metric(m, inputs_b, full_idx) for m in metric_list}
    )

    boot_a = {m: np.empty(n_resamples, dtype=np.float64) for m in metric_list}
    boot_b = (
        {m: np.empty(n_resamples, dtype=np.float64) for m in metric_list}
        if inputs_b is not None
        else {}
    )
    boot_d = (
        {m: np.empty(n_resamples, dtype=np.float64) for m in metric_list}
        if inputs_b is not None
        else {}
    )

    for r in range(n_resamples):
        idx = idx_matrix[r]
        for m in metric_list:
            va = _compute_metric(m, inputs_a, idx)
            boot_a[m][r] = va
            if inputs_b is not None:
                vb = _compute_metric(m, inputs_b, idx)
                boot_b[m][r] = vb
                boot_d[m][r] = va - vb

    intervals_a: dict[str, BootstrapInterval] = {}
    for m in metric_list:
        lo, hi = _percentile_ci(boot_a[m], ci_level)
        intervals_a[m] = BootstrapInterval(
            metric=m,
            point=point_a[m],
            lower=lo,
            upper=hi,
            ci_level=ci_level,
            n_resamples=n_resamples,
            n_units=n,
        )

    intervals_b: dict[str, BootstrapInterval] = {}
    diffs: dict[str, BootstrapInterval] = {}
    if inputs_b is not None:
        for m in metric_list:
            lo, hi = _percentile_ci(boot_b[m], ci_level)
            intervals_b[m] = BootstrapInterval(
                metric=m,
                point=point_b[m],
                lower=lo,
                upper=hi,
                ci_level=ci_level,
                n_resamples=n_resamples,
                n_units=n,
            )
            lo, hi = _percentile_ci(boot_d[m], ci_level)
            diffs[m] = BootstrapInterval(
                metric=m,
                point=point_a[m] - point_b[m],
                lower=lo,
                upper=hi,
                ci_level=ci_level,
                n_resamples=n_resamples,
                n_units=n,
            )

    return PairedBootstrapResult(
        method_a=inputs_a.name,
        method_b=inputs_b.name if inputs_b is not None else None,
        intervals_a=intervals_a,
        intervals_b=intervals_b,
        diffs=diffs,
        n_units=n,
        n_resamples=n_resamples,
        primary_seeds=tuple(int(s) for s in primary_seeds),
    )


__all__ = [
    "BootstrapInterval",
    "BootstrapModelInputs",
    "DEFAULT_EXTRA_CLASSICAL_SEEDS",
    "DEFAULT_PRIMARY_SEEDS",
    "PairedBootstrapResult",
    "SUPPORTED_METRICS",
    "concatenate_primary_seed_predictions",
    "make_bootstrap_indices",
    "paired_bootstrap_ci",
]
