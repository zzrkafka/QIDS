"""IDS-FN risk gate."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from idsq.gates.low_margin import linear_margins

DEFAULT_BETA_GRID: tuple[float, ...] = (0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
PRIORITY_EPS = 1e-6


@dataclass(frozen=True)
class IDSFNGate:
    """Frozen IDS-FN risk gate parameters."""

    beta: float
    risk_threshold: float
    validation_priority_scores: np.ndarray
    rho: float
    validation_row_ids: tuple[Any, ...]
    validation_invocation_rate: float
    split: str = "validation_calibration_threshold"

    def apply(
        self,
        probabilities: np.ndarray | list[float],
        tau_linear: float,
    ) -> np.ndarray:
        """Apply the frozen IDS-FN risk threshold to any split."""
        scores = ids_fn_risk_scores(
            probabilities,
            tau_linear,
            beta=self.beta,
            validation_priority_scores=self.validation_priority_scores,
        )
        return scores >= self.risk_threshold


@dataclass(frozen=True)
class IDSFNThresholdFit:
    """IDS-FN threshold fit result including exact validation tie handling."""

    gate: IDSFNGate
    validation_mask: np.ndarray
    validation_risk_scores: np.ndarray


def low_margin_priority(
    probabilities: np.ndarray | list[float],
    tau_linear: float,
) -> np.ndarray:
    """Return ``1 / (margin + 1e-6)``."""
    return 1.0 / (linear_margins(probabilities, tau_linear) + PRIORITY_EPS)


def rank_pct_from_validation(
    validation_priority_scores: np.ndarray | list[float],
    priority_scores: np.ndarray | list[float],
) -> np.ndarray:
    """Map scores to percentile ranks using the validation distribution."""
    validation = _as_1d_float(validation_priority_scores, name="validation_priority_scores")
    scores = _as_1d_float(priority_scores, name="priority_scores")
    if validation.size == 0:
        msg = "validation_priority_scores must not be empty"
        raise ValueError(msg)
    sorted_validation = np.sort(validation, kind="stable")
    counts = np.searchsorted(sorted_validation, scores, side="right")
    return counts.astype(np.float64) / float(validation.size)


def ids_fn_risk_scores(
    probabilities: np.ndarray | list[float],
    tau_linear: float,
    *,
    beta: float,
    validation_priority_scores: np.ndarray | list[float],
) -> np.ndarray:
    """Return ``rank_pct + beta * I[pred_linear = normal]``."""
    probs = _as_1d_float(probabilities, name="probabilities")
    priority = low_margin_priority(probs, tau_linear)
    rank_pct = rank_pct_from_validation(validation_priority_scores, priority)
    pred_linear = (probs >= float(tau_linear)).astype(np.int8)
    return rank_pct + float(beta) * (pred_linear == 0).astype(np.float64)


def fit_ids_fn_threshold(
    probabilities: np.ndarray | list[float],
    tau_linear: float,
    row_ids: np.ndarray | list[Any],
    *,
    beta: float,
    rho: float,
) -> IDSFNThresholdFit:
    """Freeze an IDS-FN risk threshold on validation_calibration_threshold."""
    probs = _as_1d_float(probabilities, name="probabilities")
    rows = np.asarray(row_ids, dtype=object).reshape(-1)
    if probs.shape[0] != rows.shape[0]:
        msg = "probabilities and row_ids must have the same length"
        raise ValueError(msg)
    rho_value = _validate_rho(rho)
    priority = low_margin_priority(probs, tau_linear)
    risk = ids_fn_risk_scores(
        probs,
        tau_linear,
        beta=beta,
        validation_priority_scores=priority,
    )
    target = _target_count(probs.shape[0], rho_value)
    selected = np.asarray(_stable_high_risk_indices(risk, rows)[:target], dtype=np.int64)

    mask = np.zeros(probs.shape[0], dtype=bool)
    if selected.size:
        mask[selected] = True
        threshold = float(np.min(risk[selected]))
    else:
        threshold = np.inf

    gate = IDSFNGate(
        beta=float(beta),
        risk_threshold=threshold,
        validation_priority_scores=priority.copy(),
        rho=rho_value,
        validation_row_ids=tuple(_python_scalar(v) for v in rows[selected].tolist()),
        validation_invocation_rate=float(np.mean(mask)) if mask.size else 0.0,
    )
    return IDSFNThresholdFit(gate=gate, validation_mask=mask, validation_risk_scores=risk)


def _target_count(n_rows: int, rho: float) -> int:
    if n_rows == 0 or rho == 0.0:
        return 0
    return min(n_rows, int(np.ceil(float(rho) * n_rows)))


def _stable_high_risk_indices(scores: np.ndarray, row_ids: np.ndarray) -> list[int]:
    return sorted(
        range(scores.shape[0]),
        key=lambda idx: (-float(scores[idx]), _row_sort_key(row_ids[idx]), idx),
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

