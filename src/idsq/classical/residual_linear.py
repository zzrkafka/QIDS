"""Classical residual linear head on q=4 embeddings."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score

from idsq.calibration.log_odds import (
    clip_probabilities,
    log_odds_to_probabilities,
    probabilities_to_log_odds,
)
from idsq.calibration.platt import fit_platt_calibrator
from idsq.calibration.threshold import ThresholdSelection, select_f2_threshold
from idsq.classical.rbf_svm import as_binary_labels, as_q4_matrix, rows_tuple
from idsq.gates.selection import MAX_RELATIVE_INCREASE
from idsq.metrics.correction_harm import CorrectionHarmMetrics, correction_harm_metrics

RESIDUAL_CLIP: float = 5.0
DEFAULT_ALPHA_GRID: tuple[float, ...] = (0.25, 0.5, 1.0)


class ResidualRegressor(Protocol):
    """Minimal protocol shared by linear and MLP residual regressors."""

    def predict(self, X: np.ndarray) -> np.ndarray: ...


@dataclass(frozen=True)
class ResidualTrainingConfig:
    """Resolved classical residual configuration."""

    alpha_grid: tuple[float, ...] = DEFAULT_ALPHA_GRID
    residual_clip: float = RESIDUAL_CLIP
    label_smoothing: float = 1e-3
    hard_weight_scale: float = 1.0
    hard_weight_cap: float = 10.0
    max_harmful_relative_increase: float = MAX_RELATIVE_INCREASE
    max_fp_relative_increase: float = MAX_RELATIVE_INCREASE
    # Absolute + relative allowance (mirrors VQC protocol).
    # Eligibility: harmful_override <= reference + max(absolute, ceil(relative * N))
    max_harmful_overrides_absolute_allowance: int = 5
    max_harmful_overrides_relative_allowance: float = 0.05
    max_fp_overrides_absolute_allowance: int = 5
    max_fp_overrides_relative_allowance: float = 0.05
    threshold_metric: str = "f2"
    calibration_method: str = "final_platt_on_mixed_score"


@dataclass(frozen=True)
class AlphaCandidate:
    """Validation-select constrained score for one residual alpha."""

    alpha: float
    validation_select_auprc: float
    metrics: CorrectionHarmMetrics
    harmful_relative_increase: float
    fp_introduced_relative_increase: float
    harmful_threshold: int
    fp_threshold: int
    eligible: bool


@dataclass(frozen=True)
class AlphaSelection:
    """Selected residual alpha and all evaluated candidates."""

    selected: AlphaCandidate
    candidates: tuple[AlphaCandidate, ...]
    linear_reference: CorrectionHarmMetrics


@dataclass(frozen=True)
class FrozenResidualHead:
    """Frozen residual model, selected alpha, final calibrator, and threshold."""

    model: ResidualRegressor
    alpha_selection: AlphaSelection
    final_calibrator: Any
    threshold: float
    threshold_selection: ThresholdSelection
    calibration_fit_rows: tuple[int, ...]
    threshold_selection_rows: tuple[int, ...]
    selection_rows: tuple[int, ...]
    train_rows: tuple[int, ...]
    config: ResidualTrainingConfig
    model_kind: str

    @property
    def selected_alpha(self) -> float:
        """Return the selected alpha value."""
        return self.alpha_selection.selected.alpha


def fit_residual_linear_head(
    X_train_model: np.ndarray,
    y_train_model: np.ndarray,
    linear_log_odds_train_model: np.ndarray,
    oof_margin_frame: pd.DataFrame,
    X_validation_select: np.ndarray,
    y_validation_select: np.ndarray,
    linear_log_odds_validation_select: np.ndarray,
    linear_probability_validation_select: np.ndarray,
    tau_linear: float,
    X_validation_calibration_threshold: np.ndarray,
    y_validation_calibration_threshold: np.ndarray,
    linear_log_odds_validation_calibration_threshold: np.ndarray,
    *,
    train_rows: np.ndarray | list[int] | None = None,
    validation_select_rows: np.ndarray | list[int] | None = None,
    validation_calibration_threshold_rows: np.ndarray | list[int] | None = None,
    config: ResidualTrainingConfig | None = None,
) -> FrozenResidualHead:
    """Fit the residual linear model and freeze alpha/final calibration."""
    cfg = config or ResidualTrainingConfig()
    X_train, y_train, s_train = _validate_residual_fit_inputs(
        X_train_model,
        y_train_model,
        linear_log_odds_train_model,
        "train_model",
    )
    rows_train = rows_tuple(train_rows, X_train.shape[0])
    weights = hard_weights_from_oof_margins(oof_margin_frame, rows_train, config=cfg)
    target = residual_targets(y_train, s_train, label_smoothing=cfg.label_smoothing)
    model = Ridge(alpha=1.0, random_state=0)
    model.fit(X_train, target, sample_weight=weights)
    return freeze_residual_head(
        model,
        model_kind="classical_residual_linear",
        X_validation_select=X_validation_select,
        y_validation_select=y_validation_select,
        linear_log_odds_validation_select=linear_log_odds_validation_select,
        linear_probability_validation_select=linear_probability_validation_select,
        tau_linear=tau_linear,
        X_validation_calibration_threshold=X_validation_calibration_threshold,
        y_validation_calibration_threshold=y_validation_calibration_threshold,
        linear_log_odds_validation_calibration_threshold=linear_log_odds_validation_calibration_threshold,
        train_rows=rows_train,
        validation_select_rows=validation_select_rows,
        validation_calibration_threshold_rows=validation_calibration_threshold_rows,
        config=cfg,
    )


def freeze_residual_head(
    model: ResidualRegressor,
    *,
    model_kind: str,
    X_validation_select: np.ndarray,
    y_validation_select: np.ndarray,
    linear_log_odds_validation_select: np.ndarray,
    linear_probability_validation_select: np.ndarray,
    tau_linear: float,
    X_validation_calibration_threshold: np.ndarray,
    y_validation_calibration_threshold: np.ndarray,
    linear_log_odds_validation_calibration_threshold: np.ndarray,
    train_rows: tuple[int, ...],
    validation_select_rows: np.ndarray | list[int] | None = None,
    validation_calibration_threshold_rows: np.ndarray | list[int] | None = None,
    config: ResidualTrainingConfig | None = None,
) -> FrozenResidualHead:
    """Select alpha on validation_select, then final-calibrate on calibration split."""
    cfg = config or ResidualTrainingConfig()
    X_val = as_q4_matrix(X_validation_select, "X_validation_select")
    y_val = as_binary_labels(y_validation_select, "y_validation_select")
    s_val = as_1d_float(linear_log_odds_validation_select, "linear_log_odds_validation_select")
    p_val = clip_probabilities(linear_probability_validation_select)
    _require_length(X_val.shape[0], y_val, s_val, p_val)
    alpha_selection = select_residual_alpha(
        residual_values(model, X_val, clip_value=cfg.residual_clip),
        y_val,
        linear_log_odds=s_val,
        linear_probabilities=p_val,
        tau_linear=tau_linear,
        config=cfg,
    )

    X_cal = as_q4_matrix(X_validation_calibration_threshold, "X_validation_calibration_threshold")
    y_cal = as_binary_labels(y_validation_calibration_threshold, "y_validation_calibration_threshold")
    s_cal = as_1d_float(
        linear_log_odds_validation_calibration_threshold,
        "linear_log_odds_validation_calibration_threshold",
    )
    _require_length(X_cal.shape[0], y_cal, s_cal)
    mixed_cal = residual_mixed_log_odds(
        s_cal,
        residual_values(model, X_cal, clip_value=cfg.residual_clip),
        alpha=alpha_selection.selected.alpha,
    )
    final_calibrator = fit_platt_calibrator(log_odds_to_probabilities(mixed_cal), y_cal)
    final_probs = clip_probabilities(final_calibrator.transform(log_odds_to_probabilities(mixed_cal)))
    threshold = select_f2_threshold(final_probs, y_cal)
    cal_rows = rows_tuple(validation_calibration_threshold_rows, X_cal.shape[0])
    return FrozenResidualHead(
        model=model,
        alpha_selection=alpha_selection,
        final_calibrator=final_calibrator,
        threshold=float(threshold.threshold),
        threshold_selection=threshold,
        calibration_fit_rows=cal_rows,
        threshold_selection_rows=cal_rows,
        selection_rows=rows_tuple(validation_select_rows, X_val.shape[0]),
        train_rows=train_rows,
        config=cfg,
        model_kind=model_kind,
    )


def select_residual_alpha(
    residual_validation_select: np.ndarray,
    y_validation_select: np.ndarray,
    *,
    linear_log_odds: np.ndarray,
    linear_probabilities: np.ndarray,
    tau_linear: float,
    config: ResidualTrainingConfig | None = None,
) -> AlphaSelection:
    """Select alpha on validation_select under harm constraints."""
    cfg = config or ResidualTrainingConfig()
    if not cfg.alpha_grid:
        msg = "Residual alpha grid must not be empty"
        raise ValueError(msg)
    residual = as_1d_float(residual_validation_select, "residual_validation_select")
    y = as_binary_labels(y_validation_select, "y_validation_select")
    s_linear = as_1d_float(linear_log_odds, "linear_log_odds")
    p_linear = clip_probabilities(linear_probabilities)
    _require_length(residual, y, s_linear, p_linear)
    n_val = int(y.shape[0])
    pred_linear = (p_linear >= float(tau_linear)).astype(np.int8)
    no_gate = np.zeros(n_val, dtype=bool)
    linear_reference = correction_harm_metrics(y, pred_linear, pred_linear, no_gate)

    harm_allowance = max(
        cfg.max_harmful_overrides_absolute_allowance,
        math.ceil(cfg.max_harmful_overrides_relative_allowance * n_val),
    )
    fp_allowance = max(
        cfg.max_fp_overrides_absolute_allowance,
        math.ceil(cfg.max_fp_overrides_relative_allowance * n_val),
    )
    harm_threshold = linear_reference.harmful_override + harm_allowance
    fp_threshold = linear_reference.FP_introduced + fp_allowance

    candidates = tuple(
        _alpha_candidate(
            alpha=float(alpha),
            residual=residual,
            y=y,
            linear_log_odds=s_linear,
            pred_linear=pred_linear,
            tau_linear=float(tau_linear),
            linear_reference=linear_reference,
            harm_threshold=harm_threshold,
            fp_threshold=fp_threshold,
            config=cfg,
        )
        for alpha in cfg.alpha_grid
    )
    eligible = tuple(candidate for candidate in candidates if candidate.eligible)
    if not eligible:
        msg = "no residual alpha satisfies validation_select harm constraints"
        raise ValueError(msg)
    return AlphaSelection(
        selected=max(eligible, key=alpha_candidate_sort_key),
        candidates=candidates,
        linear_reference=linear_reference,
    )


def alpha_candidate_sort_key(candidate: AlphaCandidate) -> tuple[float, int, int, float]:
    """Protocol-inspired alpha tie-breakers."""
    return (
        candidate.validation_select_auprc,
        candidate.metrics.FN_recovered,
        -candidate.metrics.harmful_override,
        -candidate.alpha,
    )


def residual_mixed_log_odds(
    linear_log_odds: np.ndarray,
    residual: np.ndarray,
    *,
    alpha: float,
) -> np.ndarray:
    """Return ``s_linear_cal + alpha * clip(r(u), -5, 5)``."""
    s_linear = as_1d_float(linear_log_odds, "linear_log_odds")
    r = np.clip(as_1d_float(residual, "residual"), -RESIDUAL_CLIP, RESIDUAL_CLIP)
    _require_length(s_linear, r)
    return s_linear + float(alpha) * r


def residual_values(
    model: ResidualRegressor,
    X: np.ndarray,
    *,
    clip_value: float = RESIDUAL_CLIP,
) -> np.ndarray:
    """Predict clipped residual logits for q=4 embeddings."""
    values = np.asarray(model.predict(as_q4_matrix(X, "X")), dtype=np.float64).reshape(-1)
    if not np.all(np.isfinite(values)):
        msg = "residual predictions contain NaN or inf values"
        raise ValueError(msg)
    return np.clip(values, -float(clip_value), float(clip_value))


def hard_weights_from_oof_margins(
    oof_margin_frame: pd.DataFrame,
    train_rows: tuple[int, ...],
    *,
    config: ResidualTrainingConfig | None = None,
) -> np.ndarray:
    """Build residual hard weights from TRAIN-ONLY OOF margins only."""
    cfg = config or ResidualTrainingConfig()
    required = {"row_id", "split", "margin_oof_probability"}
    missing = required - set(oof_margin_frame.columns)
    if missing:
        msg = f"OOF margin frame missing columns: {sorted(missing)}"
        raise ValueError(msg)
    if set(oof_margin_frame["split"].unique()) != {"train_model"}:
        msg = "hard weights must come from TRAIN-ONLY OOF margins"
        raise ValueError(msg)
    by_row = oof_margin_frame.set_index("row_id")
    try:
        margins = by_row.loc[list(train_rows), "margin_oof_probability"].to_numpy(dtype=np.float64)
    except KeyError as exc:
        msg = "OOF margins must cover every train_model row"
        raise ValueError(msg) from exc
    if not np.all(np.isfinite(margins)):
        msg = "OOF margins contain NaN or inf values"
        raise ValueError(msg)
    weights = 1.0 + float(cfg.hard_weight_scale) / (margins + 1e-6)
    weights = np.minimum(weights, float(cfg.hard_weight_cap))
    return weights / float(np.mean(weights))


def residual_targets(
    y_train: np.ndarray,
    linear_log_odds_train: np.ndarray,
    *,
    label_smoothing: float,
) -> np.ndarray:
    """Return residual regression targets in log-odds space."""
    y = as_binary_labels(y_train, "y_train")
    s_linear = as_1d_float(linear_log_odds_train, "linear_log_odds_train")
    _require_length(y, s_linear)
    eps = float(label_smoothing)
    if eps <= 0.0 or eps >= 0.5:
        msg = "label_smoothing must be in (0, 0.5)"
        raise ValueError(msg)
    target_prob = np.where(y == 1, 1.0 - eps, eps)
    return probabilities_to_log_odds(target_prob) - s_linear


def as_1d_float(values: np.ndarray, name: str) -> np.ndarray:
    """Return finite 1D float64 values."""
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if not np.all(np.isfinite(arr)):
        msg = f"{name} contains NaN or inf values"
        raise ValueError(msg)
    return arr


def residual_config_payload(config: ResidualTrainingConfig) -> dict[str, Any]:
    """JSON-serializable residual config."""
    return {
        "alpha_grid": list(config.alpha_grid),
        "residual_clip": config.residual_clip,
        "label_smoothing": config.label_smoothing,
        "hard_weight_scale": config.hard_weight_scale,
        "hard_weight_cap": config.hard_weight_cap,
        "max_harmful_relative_increase": config.max_harmful_relative_increase,
        "max_fp_relative_increase": config.max_fp_relative_increase,
        "max_harmful_overrides_absolute_allowance": config.max_harmful_overrides_absolute_allowance,
        "max_harmful_overrides_relative_allowance": config.max_harmful_overrides_relative_allowance,
        "max_fp_overrides_absolute_allowance": config.max_fp_overrides_absolute_allowance,
        "max_fp_overrides_relative_allowance": config.max_fp_overrides_relative_allowance,
        "threshold_metric": config.threshold_metric,
        "calibration_method": config.calibration_method,
    }


def _validate_residual_fit_inputs(
    X: np.ndarray,
    y: np.ndarray,
    linear_log_odds: np.ndarray,
    split: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x_arr = as_q4_matrix(X, f"X_{split}")
    y_arr = as_binary_labels(y, f"y_{split}")
    s_arr = as_1d_float(linear_log_odds, f"linear_log_odds_{split}")
    _require_length(x_arr.shape[0], y_arr, s_arr)
    return x_arr, y_arr, s_arr


def _alpha_candidate(
    *,
    alpha: float,
    residual: np.ndarray,
    y: np.ndarray,
    linear_log_odds: np.ndarray,
    pred_linear: np.ndarray,
    tau_linear: float,
    linear_reference: CorrectionHarmMetrics,
    harm_threshold: int,
    fp_threshold: int,
    config: ResidualTrainingConfig,
) -> AlphaCandidate:
    mixed = residual_mixed_log_odds(linear_log_odds, residual, alpha=alpha)
    probs = log_odds_to_probabilities(mixed)
    pred = (probs >= tau_linear).astype(np.int8)
    gate_mask = pred != pred_linear
    metrics = correction_harm_metrics(y, pred_linear, pred, gate_mask)
    harmful_increase = _relative_increase(metrics.harmful_override, linear_reference.harmful_override)
    fp_increase = _relative_increase(metrics.FP_introduced, linear_reference.FP_introduced)
    return AlphaCandidate(
        alpha=alpha,
        validation_select_auprc=float(average_precision_score(y, probs)),
        metrics=metrics,
        harmful_relative_increase=harmful_increase,
        fp_introduced_relative_increase=fp_increase,
        harmful_threshold=harm_threshold,
        fp_threshold=fp_threshold,
        eligible=(
            metrics.harmful_override <= harm_threshold
            and metrics.FP_introduced <= fp_threshold
        ),
    )


def _relative_increase(candidate: int, reference: int) -> float:
    if candidate <= reference:
        return 0.0
    if reference == 0:
        return np.inf
    return float(candidate - reference) / float(reference)


def _require_length(*arrays_or_lengths: object) -> None:
    lengths: set[int] = set()
    for value in arrays_or_lengths:
        if isinstance(value, int):
            lengths.add(value)
        else:
            lengths.add(np.asarray(value).reshape(-1).shape[0])
    if len(lengths) != 1:
        msg = "residual inputs must have the same length"
        raise ValueError(msg)

