"""Gate parameter selection."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from idsq.gates.ids_fn import (
    DEFAULT_BETA_GRID,
    IDSFNGate,
    fit_ids_fn_threshold,
)
from idsq.metrics.correction_harm import (
    CorrectionHarmMetrics,
    correction_harm_metrics,
)

MAX_RELATIVE_INCREASE = 0.10


@dataclass(frozen=True)
class BetaCandidate:
    """Validation_select metrics for one IDS-FN beta."""

    beta: float
    gate: IDSFNGate
    metrics: CorrectionHarmMetrics
    invocation_rate: float
    primary_score: int
    harmful_relative_increase: float
    fp_introduced_relative_increase: float
    eligible: bool


@dataclass(frozen=True)
class BetaSelection:
    """Selected beta and all evaluated candidates."""

    selected: BetaCandidate
    candidates: tuple[BetaCandidate, ...]
    low_margin_reference: CorrectionHarmMetrics


def select_ids_fn_beta(
    *,
    validation_select_probabilities: np.ndarray | list[float],
    validation_select_y_true: np.ndarray | list[int],
    validation_select_pred_linear: np.ndarray | list[int],
    validation_select_pred_head: np.ndarray | list[int],
    validation_calibration_probabilities: np.ndarray | list[float],
    validation_calibration_row_ids: np.ndarray | list[object],
    tau_linear: float,
    rho: float,
    low_margin_validation_select_mask: np.ndarray | list[bool],
    beta_grid: tuple[float, ...] | list[float] = DEFAULT_BETA_GRID,
    rare_attack_mask: np.ndarray | list[bool] | None = None,
    novel_attack_mask: np.ndarray | list[bool] | None = None,
) -> BetaSelection:
    """
    Select IDS-FN beta on validation_select under low-margin harm constraints.

    Each candidate freezes its risk threshold on validation_calibration_threshold,
    then applies that frozen threshold to validation_select.
    """
    probs_select = _as_1d_float(
        validation_select_probabilities,
        name="validation_select_probabilities",
    )
    pred_linear = _as_binary(validation_select_pred_linear, name="validation_select_pred_linear")
    pred_head = _as_binary(validation_select_pred_head, name="validation_select_pred_head")
    low_margin_mask = np.asarray(low_margin_validation_select_mask, dtype=bool).reshape(-1)
    _require_length(probs_select, pred_linear, pred_head, low_margin_mask)

    low_margin_mixed = make_gated_predictions(pred_linear, pred_head, low_margin_mask)
    low_margin_reference = correction_harm_metrics(
        validation_select_y_true,
        pred_linear,
        low_margin_mixed,
        low_margin_mask,
        rare_attack_mask=rare_attack_mask,
        novel_attack_mask=novel_attack_mask,
    )

    candidates = tuple(
        _evaluate_beta(
            beta=float(beta),
            validation_select_probabilities=probs_select,
            validation_select_y_true=validation_select_y_true,
            validation_select_pred_linear=pred_linear,
            validation_select_pred_head=pred_head,
            validation_calibration_probabilities=validation_calibration_probabilities,
            validation_calibration_row_ids=validation_calibration_row_ids,
            tau_linear=tau_linear,
            rho=rho,
            low_margin_reference=low_margin_reference,
            rare_attack_mask=rare_attack_mask,
            novel_attack_mask=novel_attack_mask,
        )
        for beta in beta_grid
    )
    eligible = tuple(candidate for candidate in candidates if candidate.eligible)
    if not eligible:
        msg = "no IDS-FN beta satisfies low-margin harm constraints"
        raise ValueError(msg)
    return BetaSelection(
        selected=max(eligible, key=beta_candidate_sort_key),
        candidates=candidates,
        low_margin_reference=low_margin_reference,
    )


def beta_candidate_sort_key(candidate: BetaCandidate) -> tuple[int, int, int, float]:
    """Protocol beta tie-breakers."""
    return (
        candidate.primary_score,
        candidate.metrics.FN_recovered,
        -candidate.metrics.harmful_override,
        -candidate.beta,
    )


def make_gated_predictions(
    pred_linear: np.ndarray | list[int],
    pred_head: np.ndarray | list[int],
    gate_mask: np.ndarray | list[bool],
) -> np.ndarray:
    """Use head predictions only where the gate invokes the correction head."""
    linear = _as_binary(pred_linear, name="pred_linear")
    head = _as_binary(pred_head, name="pred_head")
    gate = np.asarray(gate_mask, dtype=bool).reshape(-1)
    _require_length(linear, head, gate)
    return np.where(gate, head, linear).astype(np.int8)


def _evaluate_beta(
    *,
    beta: float,
    validation_select_probabilities: np.ndarray,
    validation_select_y_true: np.ndarray | list[int],
    validation_select_pred_linear: np.ndarray,
    validation_select_pred_head: np.ndarray,
    validation_calibration_probabilities: np.ndarray | list[float],
    validation_calibration_row_ids: np.ndarray | list[object],
    tau_linear: float,
    rho: float,
    low_margin_reference: CorrectionHarmMetrics,
    rare_attack_mask: np.ndarray | list[bool] | None,
    novel_attack_mask: np.ndarray | list[bool] | None,
) -> BetaCandidate:
    threshold_fit = fit_ids_fn_threshold(
        validation_calibration_probabilities,
        tau_linear,
        validation_calibration_row_ids,
        beta=beta,
        rho=rho,
    )
    gate_mask = threshold_fit.gate.apply(validation_select_probabilities, tau_linear)
    mixed = make_gated_predictions(
        validation_select_pred_linear,
        validation_select_pred_head,
        gate_mask,
    )
    metrics = correction_harm_metrics(
        validation_select_y_true,
        validation_select_pred_linear,
        mixed,
        gate_mask,
        rare_attack_mask=rare_attack_mask,
        novel_attack_mask=novel_attack_mask,
    )
    harmful_increase = _relative_increase(
        metrics.harmful_override,
        low_margin_reference.harmful_override,
    )
    fp_increase = _relative_increase(
        metrics.FP_introduced,
        low_margin_reference.FP_introduced,
    )
    return BetaCandidate(
        beta=beta,
        gate=threshold_fit.gate,
        metrics=metrics,
        invocation_rate=float(np.mean(gate_mask)) if gate_mask.size else 0.0,
        primary_score=metrics.FN_recovered - metrics.harmful_override,
        harmful_relative_increase=harmful_increase,
        fp_introduced_relative_increase=fp_increase,
        eligible=(
            harmful_increase <= MAX_RELATIVE_INCREASE
            and fp_increase <= MAX_RELATIVE_INCREASE
        ),
    )


def _relative_increase(candidate: int, reference: int) -> float:
    if candidate <= reference:
        return 0.0
    if reference == 0:
        return np.inf
    return float(candidate - reference) / float(reference)


def _as_binary(values: np.ndarray | list[int], *, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.int8).reshape(-1)
    if not np.isin(arr, [0, 1]).all():
        msg = f"{name} must contain only binary labels 0/1"
        raise ValueError(msg)
    return arr


def _as_1d_float(values: np.ndarray | list[float], *, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if not np.isfinite(arr).all():
        msg = f"{name} must contain only finite values"
        raise ValueError(msg)
    return arr


def _require_length(*arrays: np.ndarray) -> None:
    lengths = {arr.shape[0] for arr in arrays}
    if len(lengths) != 1:
        msg = "selection inputs must have the same length"
        raise ValueError(msg)

