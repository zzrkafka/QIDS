"""Shared probability clipping and log-odds conversion utilities."""

from __future__ import annotations

import numpy as np

PROBABILITY_EPSILON = 1e-6


class CalibrationError(ValueError):
    """Raised when a calibration stage is ineligible for main claims."""


def as_probability_array(probabilities: np.ndarray | list[float]) -> np.ndarray:
    """Return a 1D float64 array after rejecting NaN/inf probabilities."""
    arr = np.asarray(probabilities, dtype=np.float64)
    if arr.ndim != 1:
        msg = f"Expected a 1D probability array, got shape {arr.shape}"
        raise ValueError(msg)
    if not np.all(np.isfinite(arr)):
        msg = "Predicted probabilities contain NaN or inf values"
        raise CalibrationError(msg)
    return arr


def clip_probabilities(
    probabilities: np.ndarray | list[float],
    *,
    epsilon: float = PROBABILITY_EPSILON,
) -> np.ndarray:
    """Clip probabilities to the protocol interval ``[1e-6, 1 - 1e-6]``."""
    arr = as_probability_array(probabilities)
    return np.clip(arr, epsilon, 1.0 - epsilon)


def probabilities_to_log_odds(
    probabilities: np.ndarray | list[float],
    *,
    epsilon: float = PROBABILITY_EPSILON,
) -> np.ndarray:
    """Convert probabilities to log-odds after protocol clipping."""
    clipped = clip_probabilities(probabilities, epsilon=epsilon)
    return np.log(clipped / (1.0 - clipped))


def log_odds_to_probabilities(log_odds: np.ndarray | list[float]) -> np.ndarray:
    """Convert log-odds to clipped probabilities."""
    arr = np.asarray(log_odds, dtype=np.float64)
    if arr.ndim != 1:
        msg = f"Expected a 1D log-odds array, got shape {arr.shape}"
        raise ValueError(msg)
    if not np.all(np.isfinite(arr)):
        msg = "Log-odds contain NaN or inf values"
        raise CalibrationError(msg)
    probs = 1.0 / (1.0 + np.exp(-arr))
    return clip_probabilities(probs)

