"""Base binary classification metrics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ConfusionCounts:
    """Binary confusion counts for positive class ``1``."""

    tn: int
    fp: int
    fn: int
    tp: int


def confusion_counts(
    y_true: np.ndarray | list[int],
    y_pred: np.ndarray | list[int],
) -> ConfusionCounts:
    """Compute binary confusion counts."""
    y = np.asarray(y_true, dtype=np.int8)
    pred = np.asarray(y_pred, dtype=np.int8)
    if y.ndim != 1 or pred.ndim != 1:
        msg = "Labels and predictions must be 1D arrays"
        raise ValueError(msg)
    if len(y) != len(pred):
        msg = "Labels and predictions must have the same length"
        raise ValueError(msg)
    return ConfusionCounts(
        tn=int(np.sum((y == 0) & (pred == 0))),
        fp=int(np.sum((y == 0) & (pred == 1))),
        fn=int(np.sum((y == 1) & (pred == 0))),
        tp=int(np.sum((y == 1) & (pred == 1))),
    )


def precision_recall_fbeta(
    counts: ConfusionCounts,
    *,
    beta: float = 1.0,
) -> tuple[float, float, float]:
    """Return positive-class precision, recall, and F-beta."""
    precision = _safe_div(counts.tp, counts.tp + counts.fp)
    recall = _safe_div(counts.tp, counts.tp + counts.fn)
    beta_sq = beta * beta
    denom = beta_sq * precision + recall
    fbeta = 0.0 if denom == 0.0 else (1.0 + beta_sq) * precision * recall / denom
    return precision, recall, fbeta


def macro_f1_from_counts(counts: ConfusionCounts) -> float:
    """Compute binary macro F1 as the mean of negative and positive F1."""
    _, _, pos_f1 = precision_recall_fbeta(counts, beta=1.0)
    neg_precision = _safe_div(counts.tn, counts.tn + counts.fn)
    neg_recall = _safe_div(counts.tn, counts.tn + counts.fp)
    denom = neg_precision + neg_recall
    neg_f1 = 0.0 if denom == 0.0 else 2.0 * neg_precision * neg_recall / denom
    return 0.5 * (pos_f1 + neg_f1)


def binary_classification_metrics(
    y_true: np.ndarray | list[int],
    y_pred: np.ndarray | list[int],
) -> dict[str, float | int]:
    """Return common thresholded binary metrics."""
    counts = confusion_counts(y_true, y_pred)
    precision, recall, f1 = precision_recall_fbeta(counts, beta=1.0)
    _, _, f2 = precision_recall_fbeta(counts, beta=2.0)
    n = counts.tn + counts.fp + counts.fn + counts.tp
    return {
        "tn": counts.tn,
        "fp": counts.fp,
        "fn": counts.fn,
        "tp": counts.tp,
        "accuracy": _safe_div(counts.tp + counts.tn, n),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "f2": f2,
        "macro_f1": macro_f1_from_counts(counts),
        "fpr": _safe_div(counts.fp, counts.fp + counts.tn),
        "tpr": recall,
    }


def _safe_div(num: int | float, den: int | float) -> float:
    return 0.0 if den == 0 else float(num) / float(den)

