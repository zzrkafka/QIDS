"""Calibration and threshold tests."""

from __future__ import annotations

import numpy as np
import pytest

from idsq.calibration import (
    CalibrationError,
    ThresholdCandidate,
    clip_probabilities,
    fit_isotonic_calibrator,
    fit_platt_calibrator,
    probabilities_to_log_odds,
    select_f2_threshold,
    threshold_candidate_sort_key,
    tpr_at_fpr,
)


def test_log_odds_clipping() -> None:
    probs = np.array([0.0, 1e-12, 0.5, 1.0 - 1e-12, 1.0])

    clipped = clip_probabilities(probs)
    log_odds = probabilities_to_log_odds(probs)

    assert clipped[0] == pytest.approx(1e-6)
    assert clipped[-1] == pytest.approx(1.0 - 1e-6)
    assert np.all(np.isfinite(log_odds))
    assert log_odds[2] == pytest.approx(0.0)


def test_calibration_failure_on_single_class_validation() -> None:
    probs = np.array([0.1, 0.2, 0.8, 0.9])
    y = np.array([1, 1, 1, 1], dtype=np.int8)

    with pytest.raises(CalibrationError, match="single class"):
        fit_platt_calibrator(probs, y)
    with pytest.raises(CalibrationError, match="single class"):
        fit_isotonic_calibrator(probs, y)


def test_calibration_failure_on_invalid_or_constant_probabilities() -> None:
    y = np.array([0, 1, 0, 1], dtype=np.int8)

    with pytest.raises(CalibrationError, match="NaN or inf"):
        fit_platt_calibrator(np.array([0.1, np.nan, 0.3, 0.4]), y)
    with pytest.raises(CalibrationError, match="constant"):
        fit_platt_calibrator(np.array([0.2, 0.2, 0.2, 0.2]), y)


def test_threshold_selection_toy_fixture() -> None:
    probs = np.array([0.9, 0.8, 0.7, 0.1])
    y = np.array([1, 1, 0, 0], dtype=np.int8)

    selected = select_f2_threshold(probs, y)

    assert selected.threshold == pytest.approx(0.8)
    assert selected.candidate.f2 == pytest.approx(1.0)
    assert selected.candidate.tp == 2
    assert selected.candidate.fp == 0
    assert selected.candidate.fn == 0


def test_threshold_tie_breaker_order() -> None:
    base = ThresholdCandidate(
        threshold=0.5,
        f2=0.7,
        tpr_at_fpr_5=0.2,
        macro_f1=0.7,
        fn=2,
        fp=2,
        tp=3,
        tn=3,
    )
    higher_tpr = ThresholdCandidate(
        threshold=0.4,
        f2=0.7,
        tpr_at_fpr_5=0.3,
        macro_f1=0.6,
        fn=3,
        fp=3,
        tp=2,
        tn=2,
    )
    higher_macro_f1 = ThresholdCandidate(
        threshold=0.3,
        f2=0.7,
        tpr_at_fpr_5=0.2,
        macro_f1=0.8,
        fn=3,
        fp=3,
        tp=2,
        tn=2,
    )
    lower_fn = ThresholdCandidate(
        threshold=0.2,
        f2=0.7,
        tpr_at_fpr_5=0.2,
        macro_f1=0.7,
        fn=1,
        fp=5,
        tp=4,
        tn=0,
    )
    lower_fp = ThresholdCandidate(
        threshold=0.1,
        f2=0.7,
        tpr_at_fpr_5=0.2,
        macro_f1=0.7,
        fn=2,
        fp=1,
        tp=3,
        tn=4,
    )
    higher_threshold = ThresholdCandidate(
        threshold=0.6,
        f2=0.7,
        tpr_at_fpr_5=0.2,
        macro_f1=0.7,
        fn=2,
        fp=2,
        tp=3,
        tn=3,
    )

    assert max([base, higher_tpr], key=threshold_candidate_sort_key) is higher_tpr
    assert max([base, higher_macro_f1], key=threshold_candidate_sort_key) is higher_macro_f1
    assert max([base, lower_fn], key=threshold_candidate_sort_key) is lower_fn
    assert max([base, lower_fp], key=threshold_candidate_sort_key) is lower_fp
    assert max([base, higher_threshold], key=threshold_candidate_sort_key) is higher_threshold


def test_tpr_at_fpr_5_percent_uses_observed_thresholds_without_interpolation() -> None:
    probs = np.array([0.99, 0.98, 0.97, 0.96, 0.95, 0.94])
    y = np.array([1, 0, 0, 0, 0, 1], dtype=np.int8)

    # At FPR <= 5%, the only allowed nonzero-FP operating point has zero FP,
    # so recall is 1/2. Linear interpolation between FPR 0 and 25% would be
    # higher, and is intentionally not used.
    assert tpr_at_fpr(probs, y, max_fpr=0.05) == pytest.approx(0.5)
