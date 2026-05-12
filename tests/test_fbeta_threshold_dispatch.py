"""Tests for the new F-beta threshold dispatch (F1 / F0.5 / F2 / fbeta:<v>)."""

from __future__ import annotations

import numpy as np
import pytest

from idsq.calibration.threshold import (
    select_f2_threshold,
    select_fbeta_threshold,
    select_threshold_by_metric,
)


def _toy_probs_labels() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    n_pos = 60
    n_neg = 200
    pos_scores = rng.uniform(0.4, 0.95, size=n_pos)
    neg_scores = rng.uniform(0.05, 0.6, size=n_neg)
    probs = np.concatenate([pos_scores, neg_scores])
    y = np.concatenate(
        [np.ones(n_pos, dtype=np.int8), np.zeros(n_neg, dtype=np.int8)]
    )
    return probs, y


def test_select_threshold_by_metric_f2_matches_legacy() -> None:
    probs, y = _toy_probs_labels()
    legacy = select_f2_threshold(probs, y)
    via_dispatch = select_threshold_by_metric(probs, y, metric="f2")
    assert legacy.threshold == pytest.approx(via_dispatch.threshold)


def test_f1_is_more_precise_than_f2() -> None:
    """F1 should pick a *higher* threshold than F2 on a typical imbalanced grid."""
    probs, y = _toy_probs_labels()
    sel_f1 = select_threshold_by_metric(probs, y, metric="f1")
    sel_f2 = select_threshold_by_metric(probs, y, metric="f2")
    assert sel_f1.threshold >= sel_f2.threshold


def test_fbeta_explicit_value_dispatch() -> None:
    probs, y = _toy_probs_labels()
    sel_05 = select_threshold_by_metric(probs, y, metric="fbeta:0.5")
    sel_via_func = select_fbeta_threshold(probs, y, beta=0.5)
    assert sel_05.threshold == pytest.approx(sel_via_func.threshold)


def test_invalid_metric_raises() -> None:
    probs, y = _toy_probs_labels()
    with pytest.raises(ValueError, match="Unknown threshold metric"):
        select_threshold_by_metric(probs, y, metric="bogus")


def test_negative_beta_raises() -> None:
    probs, y = _toy_probs_labels()
    with pytest.raises(ValueError, match="strictly positive"):
        select_fbeta_threshold(probs, y, beta=-1.0)
