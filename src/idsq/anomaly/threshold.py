"""Anomaly threshold selection strategies.

Two strategies are provided:

``normal_fpr_constraint``
    Select the **lowest** threshold such that the False Positive Rate on
    normal-label rows of ``validation_calibration_threshold`` is at most
    ``max_fpr``.  A safe fallback (max observed score) is used when no
    threshold satisfies the constraint.

``benefit_constrained``
    Select the threshold maximising F-beta on ``validation_select`` using
    the provided anomaly scores and labels.  Never touches test labels.

Both strategies strictly prohibit use of test labels.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from idsq.metrics.classification import (
    ConfusionCounts,
    confusion_counts,
    precision_recall_fbeta,
)


# ── Result dataclasses ────────────────────────────────────────────────────────


@dataclass(frozen=True)
class AnomalyThresholdCandidate:
    """Metric summary at one threshold candidate."""

    threshold: float
    fpr_on_normal: float
    tpr_on_attack: float
    fbeta: float
    tp: int
    fp: int
    fn: int
    tn: int


@dataclass(frozen=True)
class AnomalyThresholdResult:
    """Frozen threshold with provenance."""

    threshold: float
    strategy: str
    split_used: str
    selected_candidate: AnomalyThresholdCandidate
    n_candidates_evaluated: int
    constraint_param: dict[str, Any]


# ── Candidate grid ────────────────────────────────────────────────────────────


def _build_candidates(scores: np.ndarray) -> np.ndarray:
    """Grid of unique score values + a 1001-point even grid."""
    unique = np.unique(scores)
    pieces = [unique]
    if unique.size < 1001:
        lo, hi = float(scores.min()), float(scores.max())
        pieces.append(np.linspace(lo, hi, 1001, dtype=np.float64))
    return np.unique(np.concatenate(pieces)).astype(np.float64)


def _evaluate_candidate(
    scores: np.ndarray,
    y_true: np.ndarray,
    threshold: float,
    *,
    beta: float = 2.0,
) -> AnomalyThresholdCandidate:
    pred = (scores >= threshold).astype(np.int8)
    counts: ConfusionCounts = confusion_counts(y_true, pred)
    _, _, fbeta = precision_recall_fbeta(counts, beta=beta)
    normal_total = counts.tn + counts.fp
    attack_total = counts.tp + counts.fn
    fpr = counts.fp / normal_total if normal_total > 0 else 0.0
    tpr = counts.tp / attack_total if attack_total > 0 else 0.0
    return AnomalyThresholdCandidate(
        threshold=float(threshold),
        fpr_on_normal=float(fpr),
        tpr_on_attack=float(tpr),
        fbeta=float(fbeta),
        tp=counts.tp,
        fp=counts.fp,
        fn=counts.fn,
        tn=counts.tn,
    )


# ── Strategy A: normal_fpr_constraint ────────────────────────────────────────


def select_normal_fpr_threshold(
    scores: np.ndarray,
    y_true: np.ndarray | list[int],
    *,
    max_fpr: float = 0.05,
) -> AnomalyThresholdResult:
    """Select the lowest threshold with FPR-on-normal <= *max_fpr*.

    This method must only be called with data from
    ``validation_calibration_threshold``; the caller is responsible for split
    isolation.

    Parameters
    ----------
    scores:
        Anomaly scores (higher = more anomalous) for the calibration split.
    y_true:
        Binary labels (0 = normal, 1 = attack) for the same rows.
    max_fpr:
        Upper-bound on the False Positive Rate on normal-class samples.

    Returns
    -------
    AnomalyThresholdResult
        Frozen threshold and evaluation summary.
    """
    sc = np.asarray(scores, dtype=np.float64).reshape(-1)
    y = np.asarray(y_true, dtype=np.int8).reshape(-1)
    if sc.shape[0] != y.shape[0]:
        msg = "scores and y_true must have the same length"
        raise ValueError(msg)
    if not (0.0 <= max_fpr <= 1.0):
        msg = "max_fpr must be in [0, 1]"
        raise ValueError(msg)

    candidates = _build_candidates(sc)
    evaluated = [
        _evaluate_candidate(sc, y, float(t)) for t in candidates
    ]

    # Keep candidates satisfying FPR constraint; pick the lowest threshold
    # (most permissive / highest recall) among those.
    valid = [c for c in evaluated if c.fpr_on_normal <= max_fpr]
    if valid:
        best = min(valid, key=lambda c: (c.threshold,))
    else:
        # Fallback: the threshold with the smallest FPR violation.
        best = min(evaluated, key=lambda c: (c.fpr_on_normal, -c.tpr_on_attack, c.threshold))

    return AnomalyThresholdResult(
        threshold=best.threshold,
        strategy="normal_fpr_constraint",
        split_used="validation_calibration_threshold",
        selected_candidate=best,
        n_candidates_evaluated=len(evaluated),
        constraint_param={"max_fpr": max_fpr},
    )


# ── Strategy B: benefit_constrained ──────────────────────────────────────────


def select_benefit_threshold(
    scores: np.ndarray,
    y_true: np.ndarray | list[int],
    *,
    beta: float = 2.0,
) -> AnomalyThresholdResult:
    """Select the F-beta-maximising threshold on ``validation_select``.

    This method must only be called with data from ``validation_select``;
    the caller is responsible for split isolation.

    Parameters
    ----------
    scores:
        Anomaly scores (higher = more anomalous) for the validation_select split.
    y_true:
        Binary labels (0 = normal, 1 = attack) for the same rows.
    beta:
        F-beta weight (default 2 → F2; emphasises recall over precision).

    Returns
    -------
    AnomalyThresholdResult
        Frozen threshold and evaluation summary.
    """
    sc = np.asarray(scores, dtype=np.float64).reshape(-1)
    y = np.asarray(y_true, dtype=np.int8).reshape(-1)
    if sc.shape[0] != y.shape[0]:
        msg = "scores and y_true must have the same length"
        raise ValueError(msg)

    candidates = _build_candidates(sc)
    evaluated = [
        _evaluate_candidate(sc, y, float(t), beta=beta) for t in candidates
    ]

    # Primary: max F-beta; tie-break: max TPR, then min threshold.
    best = max(
        evaluated,
        key=lambda c: (c.fbeta, c.tpr_on_attack, -c.threshold),
    )

    return AnomalyThresholdResult(
        threshold=best.threshold,
        strategy="benefit_constrained",
        split_used="validation_select",
        selected_candidate=best,
        n_candidates_evaluated=len(evaluated),
        constraint_param={"beta": beta},
    )
