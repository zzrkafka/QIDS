"""Isotonic regression calibration for binary probabilities."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.isotonic import IsotonicRegression

from idsq.calibration.log_odds import CalibrationError, clip_probabilities
from idsq.calibration.platt import _validate_calibration_inputs


@dataclass
class IsotonicCalibrator:
    """Fitted isotonic calibrator."""

    model: IsotonicRegression

    def transform(self, probabilities: np.ndarray | list[float]) -> np.ndarray:
        probs = clip_probabilities(probabilities)
        calibrated = self.model.transform(probs)
        return clip_probabilities(calibrated)


def fit_isotonic_calibrator(
    probabilities: np.ndarray | list[float],
    y_true: np.ndarray | list[int],
) -> IsotonicCalibrator:
    """Fit isotonic calibration after explicit protocol failure checks."""
    probs = _validate_calibration_inputs(probabilities, y_true)
    y = np.asarray(y_true, dtype=np.int8)

    try:
        model = IsotonicRegression(out_of_bounds="clip")
        model.fit(probs, y)
    except Exception as exc:
        msg = f"Isotonic calibration failure: {exc}"
        raise CalibrationError(msg) from exc
    return IsotonicCalibrator(model=model)

