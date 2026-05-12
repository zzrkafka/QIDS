"""Low-margin gate frozen on ``validation_calibration_threshold``."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

DEFAULT_TARGET_RHOS: tuple[float, ...] = (0.10, 0.20, 0.30)


@dataclass(frozen=True)
class LowMarginGate:
    """Frozen low-margin gate parameters for one target invocation rate."""

    rho: float
    delta: float
    validation_row_ids: tuple[Any, ...]
    validation_invocation_rate: float
    split: str = "validation_calibration_threshold"

    def apply(self, probabilities: np.ndarray | list[float], tau_linear: float) -> np.ndarray:
        """Apply the frozen ``delta`` to any split without forcing its rate."""
        return apply_low_margin_gate(probabilities, tau_linear, self.delta)


@dataclass(frozen=True)
class LowMarginFit:
    """Low-margin fit result including exact validation tie handling."""

    gate: LowMarginGate
    validation_mask: np.ndarray


def linear_margins(
    probabilities: np.ndarray | list[float],
    tau_linear: float,
) -> np.ndarray:
    """Return ``|p_linear_cal - tau_linear|`` as float64."""
    probs = _as_1d_float(probabilities, name="probabilities")
    return np.abs(probs - float(tau_linear))


def fit_low_margin_gate(
    probabilities: np.ndarray | list[float],
    tau_linear: float,
    row_ids: np.ndarray | list[Any],
    *,
    rho: float,
) -> LowMarginFit:
    """
    Freeze ``delta_rho`` on validation_calibration_threshold.

    Validation ties are resolved by stable row-id ascending order until the target
    count is reached.  Test and other splits use only the frozen delta.
    """
    probs = _as_1d_float(probabilities, name="probabilities")
    rows = np.asarray(row_ids, dtype=object).reshape(-1)
    if probs.shape[0] != rows.shape[0]:
        msg = "probabilities and row_ids must have the same length"
        raise ValueError(msg)
    rho_value = _validate_rho(rho)
    target = _target_count(probs.shape[0], rho_value)
    margins = linear_margins(probs, tau_linear)
    selected = np.asarray(_stable_low_margin_indices(margins, rows)[:target], dtype=np.int64)

    mask = np.zeros(probs.shape[0], dtype=bool)
    if selected.size:
        mask[selected] = True
        delta = float(np.max(margins[selected]))
    else:
        delta = -np.inf

    gate = LowMarginGate(
        rho=rho_value,
        delta=delta,
        validation_row_ids=tuple(_python_scalar(v) for v in rows[selected].tolist()),
        validation_invocation_rate=float(np.mean(mask)) if mask.size else 0.0,
    )
    return LowMarginFit(gate=gate, validation_mask=mask)


def fit_low_margin_gates(
    probabilities: np.ndarray | list[float],
    tau_linear: float,
    row_ids: np.ndarray | list[Any],
    *,
    rhos: tuple[float, ...] | list[float] = DEFAULT_TARGET_RHOS,
) -> tuple[LowMarginFit, ...]:
    """Fit all configured low-margin target invocation rates."""
    return tuple(
        fit_low_margin_gate(probabilities, tau_linear, row_ids, rho=float(rho))
        for rho in rhos
    )


def apply_low_margin_gate(
    probabilities: np.ndarray | list[float],
    tau_linear: float,
    delta: float,
) -> np.ndarray:
    """Apply a frozen low-margin threshold."""
    if not np.isfinite(delta):
        return np.zeros_like(_as_1d_float(probabilities, name="probabilities"), dtype=bool)
    return linear_margins(probabilities, tau_linear) <= float(delta)


def _target_count(n_rows: int, rho: float) -> int:
    if n_rows < 0:
        msg = "n_rows must be non-negative"
        raise ValueError(msg)
    if n_rows == 0 or rho == 0.0:
        return 0
    return min(n_rows, int(np.ceil(float(rho) * n_rows)))


def _stable_low_margin_indices(margins: np.ndarray, row_ids: np.ndarray) -> list[int]:
    return sorted(
        range(margins.shape[0]),
        key=lambda idx: (float(margins[idx]), _row_sort_key(row_ids[idx]), idx),
    )


def _row_sort_key(value: Any) -> tuple[int, int | str]:
    scalar = _python_scalar(value)
    try:
        return (0, int(scalar))
    except (TypeError, ValueError):
        return (1, str(scalar))


def _python_scalar(value: Any) -> Any:
    return value.item() if hasattr(value, "item") else value


def _as_1d_float(values: np.ndarray | list[float], *, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if not np.isfinite(arr).all():
        msg = f"{name} must contain only finite values"
        raise ValueError(msg)
    return arr


def _validate_rho(rho: float) -> float:
    value = float(rho)
    if value < 0.0 or value > 1.0:
        msg = "rho must be in [0, 1]"
        raise ValueError(msg)
    return value

