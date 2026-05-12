"""F-beta threshold selection on ``validation_calibration_threshold``.

Historically only F2 was supported (recall-favouring) — see
:func:`select_f2_threshold`.  :func:`select_fbeta_threshold` generalises to
any positive ``beta`` so callers can prefer precision (β<1, e.g. F0.5),
balanced (β=1, F1) or recall (β>1, F2)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from idsq.calibration.log_odds import clip_probabilities
from idsq.metrics.classification import (
    ConfusionCounts,
    binary_classification_metrics,
    confusion_counts,
    macro_f1_from_counts,
    precision_recall_fbeta,
)


@dataclass(frozen=True)
class ThresholdCandidate:
    """Metrics for one threshold candidate.

    ``f2`` is retained for backwards compatibility; ``fbeta`` records the
    actual β used during evaluation (defaults to 2.0).
    """

    threshold: float
    f2: float
    tpr_at_fpr_5: float
    macro_f1: float
    fn: int
    fp: int
    tp: int
    tn: int
    fbeta: float = 0.0
    beta: float = 2.0


@dataclass(frozen=True)
class ThresholdSelection:
    """Selected threshold plus the evaluated candidate table."""

    threshold: float
    candidate: ThresholdCandidate
    candidates: tuple[ThresholdCandidate, ...]


def threshold_candidates(probabilities: np.ndarray | list[float]) -> np.ndarray:
    """
    Build threshold candidates from unique probabilities plus protocol anchors.

    If fewer than 1001 unique probabilities are present, a 1001-point even grid
    is added.  ``0.0`` and ``1.0`` are always included.
    """
    probs = clip_probabilities(probabilities)
    unique = np.unique(probs)
    pieces = [unique, np.array([0.0, 1.0], dtype=np.float64)]
    if unique.size < 1001:
        pieces.append(np.linspace(0.0, 1.0, 1001, dtype=np.float64))
    return np.unique(np.concatenate(pieces))


def select_f2_threshold(
    probabilities: np.ndarray | list[float],
    y_true: np.ndarray | list[int],
) -> ThresholdSelection:
    """Select the F2-optimal threshold (β=2.0; recall-favouring)."""
    return select_fbeta_threshold(probabilities, y_true, beta=2.0)


def select_fbeta_threshold(
    probabilities: np.ndarray | list[float],
    y_true: np.ndarray | list[int],
    *,
    beta: float = 2.0,
) -> ThresholdSelection:
    """Select the F-beta-optimal threshold with protocol tie-breakers.

    ``beta=2.0`` reproduces the legacy F2 behaviour.  ``beta=1.0`` gives a
    balanced F1 (precision = recall weight) and ``beta=0.5`` (F0.5)
    favours precision.
    """
    if beta <= 0:
        msg = "beta must be strictly positive"
        raise ValueError(msg)
    probs = clip_probabilities(probabilities)
    y = np.asarray(y_true, dtype=np.int8)
    if y.ndim != 1:
        msg = f"Expected 1D labels, got shape {y.shape}"
        raise ValueError(msg)
    if len(probs) != len(y):
        msg = "Probabilities and labels must have the same length"
        raise ValueError(msg)

    evaluated = tuple(
        _evaluate_candidate(y, probs, float(threshold), beta=float(beta))
        for threshold in threshold_candidates(probs)
    )
    best = max(evaluated, key=threshold_candidate_sort_key)
    return ThresholdSelection(
        threshold=best.threshold,
        candidate=best,
        candidates=evaluated,
    )


_THRESHOLD_METRIC_BETAS: dict[str, float] = {
    "f0.5": 0.5,
    "f0_5": 0.5,
    "f1": 1.0,
    "f2": 2.0,
}


def select_threshold_by_metric(
    probabilities: np.ndarray | list[float],
    y_true: np.ndarray | list[int],
    *,
    metric: str = "f2",
) -> ThresholdSelection:
    """Dispatch to :func:`select_fbeta_threshold` based on ``metric`` name.

    Recognised values (case-insensitive):

    * ``f0.5`` / ``f0_5`` — β=0.5  (precision-favouring)
    * ``f1``              — β=1.0  (balanced)
    * ``f2``              — β=2.0  (recall-favouring; default & legacy)
    * ``fbeta:<value>``   — explicit β (e.g. ``fbeta:1.5``)
    """
    key = str(metric).strip().lower()
    if key.startswith("fbeta:"):
        try:
            beta = float(key.split(":", 1)[1])
        except (IndexError, ValueError) as exc:
            msg = f"Invalid fbeta threshold metric {metric!r}; expected 'fbeta:<float>'"
            raise ValueError(msg) from exc
        return select_fbeta_threshold(probabilities, y_true, beta=beta)
    if key not in _THRESHOLD_METRIC_BETAS:
        valid = sorted(_THRESHOLD_METRIC_BETAS) + ["fbeta:<value>"]
        msg = f"Unknown threshold metric {metric!r}; valid: {valid}"
        raise ValueError(msg)
    return select_fbeta_threshold(
        probabilities, y_true, beta=_THRESHOLD_METRIC_BETAS[key]
    )


def tpr_at_fpr(
    probabilities: np.ndarray | list[float],
    y_true: np.ndarray | list[int],
    *,
    max_fpr: float = 0.05,
) -> float:
    """Return max observed TPR among scanned thresholds with FPR <= max_fpr."""
    probs = clip_probabilities(probabilities)
    y = np.asarray(y_true, dtype=np.int8)
    if len(probs) != len(y):
        msg = "Probabilities and labels must have the same length"
        raise ValueError(msg)
    best = 0.0
    for threshold in threshold_candidates(probs):
        pred = (probs >= threshold).astype(np.int8)
        counts = confusion_counts(y, pred)
        fpr = _fpr(counts)
        if fpr <= max_fpr:
            best = max(best, _tpr(counts))
    return best


def _evaluate_candidate(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
    *,
    beta: float = 2.0,
) -> ThresholdCandidate:
    pred = (probabilities >= threshold).astype(np.int8)
    counts = confusion_counts(y_true, pred)
    _, _, f2 = precision_recall_fbeta(counts, beta=2.0)
    if abs(beta - 2.0) < 1e-12:
        fbeta = f2
    else:
        _, _, fbeta = precision_recall_fbeta(counts, beta=beta)
    fpr = _fpr(counts)
    observed_tpr = _tpr(counts) if fpr <= 0.05 else -1.0
    return ThresholdCandidate(
        threshold=threshold,
        f2=f2,
        tpr_at_fpr_5=observed_tpr,
        macro_f1=macro_f1_from_counts(counts),
        fn=counts.fn,
        fp=counts.fp,
        tp=counts.tp,
        tn=counts.tn,
        fbeta=fbeta,
        beta=float(beta),
    )


def metrics_at_threshold(
    probabilities: np.ndarray | list[float],
    y_true: np.ndarray | list[int],
    threshold: float,
) -> dict[str, float | int]:
    """Compute base metrics for ``probabilities >= threshold``."""
    probs = clip_probabilities(probabilities)
    pred = (probs >= threshold).astype(np.int8)
    return binary_classification_metrics(y_true, pred)


def threshold_candidate_sort_key(
    candidate: ThresholdCandidate,
) -> tuple[float, float, float, int, int, float]:
    """Return the protocol ranking key for F-beta threshold tie-breaking.

    Primary key uses ``fbeta`` when populated (β != 2 path) and falls back
    to ``f2`` to preserve the legacy F2 ordering for callers that build
    candidates with ``select_f2_threshold``.
    """
    primary = candidate.fbeta if candidate.fbeta > 0 else candidate.f2
    return (
        primary,
        candidate.tpr_at_fpr_5,
        candidate.macro_f1,
        -candidate.fn,
        -candidate.fp,
        candidate.threshold,
    )


def _tpr(counts: ConfusionCounts) -> float:
    den = counts.tp + counts.fn
    return 0.0 if den == 0 else counts.tp / den


def _fpr(counts: ConfusionCounts) -> float:
    den = counts.fp + counts.tn
    return 0.0 if den == 0 else counts.fp / den

