"""Platt scaling for calibrated binary probabilities."""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from idsq.calibration.log_odds import (
    CalibrationError,
    clip_probabilities,
    probabilities_to_log_odds,
)


@dataclass
class PlattCalibrator:
    """Fitted Platt scaler backed by sklearn ``LogisticRegression``."""

    model: LogisticRegression

    def transform(self, probabilities: np.ndarray | list[float]) -> np.ndarray:
        features = probabilities_to_log_odds(probabilities).reshape(-1, 1)
        calibrated = self.model.predict_proba(features)[:, 1]
        return clip_probabilities(calibrated)


def fit_platt_calibrator(
    probabilities: np.ndarray | list[float],
    y_true: np.ndarray | list[int],
) -> PlattCalibrator:
    """Fit Platt scaling on ``validation_calibration_threshold`` outputs."""
    probs = _validate_calibration_inputs(probabilities, y_true)
    y = np.asarray(y_true, dtype=np.int8)

    model = LogisticRegression(
        C=1e6,
        solver="lbfgs",
        max_iter=5000,
        class_weight=None,
    )
    features = probabilities_to_log_odds(probs).reshape(-1, 1)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", category=ConvergenceWarning)
        try:
            model.fit(features, y)
        except ConvergenceWarning as exc:
            msg = "Platt calibration optimizer failed to converge"
            raise CalibrationError(msg) from exc
        except Exception as exc:
            msg = f"Platt calibration optimizer failure: {exc}"
            raise CalibrationError(msg) from exc

    if hasattr(model, "n_iter_") and int(np.max(model.n_iter_)) >= model.max_iter:
        msg = "Platt calibration optimizer reached max_iter"
        raise CalibrationError(msg)
    return PlattCalibrator(model=model)


def _validate_calibration_inputs(
    probabilities: np.ndarray | list[float],
    y_true: np.ndarray | list[int],
) -> np.ndarray:
    probs = clip_probabilities(probabilities)
    y = np.asarray(y_true, dtype=np.int8)
    if y.ndim != 1:
        msg = f"Expected 1D labels, got shape {y.shape}"
        raise ValueError(msg)
    if len(probs) != len(y):
        msg = "Probabilities and labels must have the same length"
        raise ValueError(msg)
    if np.unique(y).size < 2:
        msg = "Calibration validation labels contain a single class"
        raise CalibrationError(msg)
    if float(np.std(probs)) < 1e-8:
        msg = "Predicted probabilities are constant on calibration validation"
        raise CalibrationError(msg)
    return probs

