"""Calibration API."""

from idsq.calibration.isotonic import IsotonicCalibrator, fit_isotonic_calibrator
from idsq.calibration.log_odds import (
    PROBABILITY_EPSILON,
    CalibrationError,
    clip_probabilities,
    log_odds_to_probabilities,
    probabilities_to_log_odds,
)
from idsq.calibration.platt import PlattCalibrator, fit_platt_calibrator
from idsq.calibration.threshold import (
    ThresholdCandidate,
    ThresholdSelection,
    metrics_at_threshold,
    select_f2_threshold,
    threshold_candidate_sort_key,
    threshold_candidates,
    tpr_at_fpr,
)

__all__ = [
    "PROBABILITY_EPSILON",
    "CalibrationError",
    "IsotonicCalibrator",
    "PlattCalibrator",
    "ThresholdCandidate",
    "ThresholdSelection",
    "clip_probabilities",
    "fit_isotonic_calibrator",
    "fit_platt_calibrator",
    "log_odds_to_probabilities",
    "metrics_at_threshold",
    "probabilities_to_log_odds",
    "select_f2_threshold",
    "threshold_candidate_sort_key",
    "threshold_candidates",
    "tpr_at_fpr",
]
