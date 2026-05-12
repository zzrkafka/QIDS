"""VQC residual training objectives and VQC-specific alpha selection.

Backend: PennyLane (default.qubit, exact statevector).
Gradient: adjoint if available, else parameter-shift. No finite difference.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader, TensorDataset

from idsq.calibration.log_odds import (
    clip_probabilities,
    log_odds_to_probabilities,
    probabilities_to_log_odds,
)
from idsq.calibration.platt import fit_platt_calibrator
from idsq.calibration.threshold import ThresholdSelection, select_f2_threshold
from idsq.classical.rbf_svm import as_binary_labels, as_q4_matrix, rows_tuple
from idsq.classical.residual_linear import (
    RESIDUAL_CLIP,
    FrozenResidualHead,
    ResidualTrainingConfig,
    residual_mixed_log_odds,
)
from idsq.metrics.correction_harm import CorrectionHarmMetrics, correction_harm_metrics
from idsq.utils.logging import get_logger

_log = get_logger(__name__)

# ---------------------------------------------------------------------------
# Protocol constants
# ---------------------------------------------------------------------------

DEFAULT_VQC_ALPHA_GRID: tuple[float, ...] = (0.25, 0.5, 1.0)
_MONITOR_ALPHA: float = 1.0  # alpha used during training for AUPRC monitoring


# ---------------------------------------------------------------------------
# Config dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VQCBackendConfig:
    """PennyLane backend selection (not hardware-specific)."""

    device_name: str = "default.qubit"
    diff_method: str = "adjoint"
    fallback_diff_method: str = "parameter-shift"
    shots_eval: int = 1024
    n_shot_trials: int = 5


@dataclass(frozen=True)
class VQCTrainingConfig:
    """Resolved VQC training hyperparameters."""

    batch_size: int = 64
    max_epochs: int = 50
    quantum_parameter_lr: float = 0.0005
    readout_lr: float = 0.001
    gradient_clip_norm: float = 5.0
    early_stopping_patience: int = 8
    label_smoothing: float = 1e-3
    residual_clip: float = RESIDUAL_CLIP
    alpha_grid: tuple[float, ...] = DEFAULT_VQC_ALPHA_GRID
    torch_num_threads: int = 1
    seeds: tuple[int, ...] = (42,)
    # VQC-specific harm constraints (absolute counts)
    max_harmful_overrides_absolute_allowance: int = 5
    max_harmful_overrides_relative_allowance: float = 0.05
    # OOD-aware loss: boost gradient for samples the anomaly detector flags
    # as anomalous but the linear model predicts as normal.
    ood_weight: float = 3.0


# ---------------------------------------------------------------------------
# VQC alpha selection (absolute constraint protocol)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VQCAlphaCandidate:
    """Validation-select result for one VQC residual alpha."""

    alpha: float
    validation_select_auprc: float
    metrics: CorrectionHarmMetrics
    fn_linear: int
    harmful_linear: int
    fn_threshold: int
    harmful_threshold: int
    fn_ok: bool
    harm_ok: bool
    eligible: bool


@dataclass(frozen=True)
class VQCAlphaSelection:
    """Selected VQC alpha and all evaluated candidates."""

    selected: VQCAlphaCandidate
    candidates: tuple[VQCAlphaCandidate, ...]
    linear_reference: CorrectionHarmMetrics


def select_vqc_alpha(
    residual_validation_select: np.ndarray,
    y_validation_select: np.ndarray,
    *,
    linear_log_odds: np.ndarray,
    linear_probabilities: np.ndarray,
    tau_linear: float,
    config: VQCTrainingConfig | None = None,
) -> VQCAlphaSelection:
    """Select alpha on validation_select under VQC absolute harm constraints.

    Constraints (per protocol):
    - FN(mixed) <= FN(linear)
    - harmful_overrides(mixed) <= harmful_overrides(linear)
        + max(max_harmful_overrides_absolute_allowance, N * max_harmful_overrides_relative_allowance)
    Tie-breakers: higher AUPRC → lower FN → lower harmful_overrides → lower alpha.
    """
    cfg = config or VQCTrainingConfig()
    if not cfg.alpha_grid:
        msg = "VQC alpha grid must not be empty"
        raise ValueError(msg)

    residual = _as_1d_float(residual_validation_select, "residual_validation_select")
    y = as_binary_labels(y_validation_select, "y_validation_select")
    s_linear = _as_1d_float(linear_log_odds, "linear_log_odds")
    p_linear = clip_probabilities(linear_probabilities)
    _check_same_length(residual, y, s_linear, p_linear)

    n_val = int(y.shape[0])
    pred_linear = (p_linear >= float(tau_linear)).astype(np.int8)
    no_gate = np.zeros(n_val, dtype=bool)
    linear_reference = correction_harm_metrics(y, pred_linear, pred_linear, no_gate)
    fn_linear = int(np.sum((pred_linear == 0) & (y == 1)))

    harm_allowance = max(
        cfg.max_harmful_overrides_absolute_allowance,
        int(math.ceil(cfg.max_harmful_overrides_relative_allowance * n_val)),
    )
    harm_threshold = linear_reference.harmful_override + harm_allowance

    _log.info(
        "vqc_alpha_select | val_size=%d  fn_linear=%d  harm_allowance=%d  harm_threshold=%d",
        n_val,
        fn_linear,
        harm_allowance,
        harm_threshold,
    )
    candidates = tuple(
        _vqc_alpha_candidate(
            alpha=float(a),
            residual=residual,
            y=y,
            linear_log_odds=s_linear,
            pred_linear=pred_linear,
            tau_linear=float(tau_linear),
            linear_reference=linear_reference,
            fn_linear=fn_linear,
            harm_threshold=harm_threshold,
        )
        for a in cfg.alpha_grid
    )
    for c in candidates:
        _log.info(
            "vqc_alpha_select | alpha=%.3f  auprc=%.4f  fn=%d(ok=%s)  harm=%d(ok=%s)  eligible=%s",
            c.alpha,
            c.validation_select_auprc,
            c.fn_threshold,
            c.fn_ok,
            c.metrics.harmful_override,
            c.harm_ok,
            c.eligible,
        )
    eligible = tuple(c for c in candidates if c.eligible)
    if not eligible:
        msg = "no VQC alpha satisfies validation_select harm constraints"
        raise ValueError(msg)
    selected = max(eligible, key=_vqc_alpha_sort_key)
    _log.info(
        "vqc_alpha_select | SELECTED alpha=%.3f  auprc=%.4f",
        selected.alpha,
        selected.validation_select_auprc,
    )
    return VQCAlphaSelection(
        selected=selected,
        candidates=candidates,
        linear_reference=linear_reference,
    )


def _vqc_alpha_sort_key(c: VQCAlphaCandidate) -> tuple[float, int, int, float]:
    """Higher AUPRC → lower FN → lower harmful → lower alpha."""
    return (
        c.validation_select_auprc,
        -c.metrics.FN_recovered,  # negative because more recovered = better
        -c.metrics.harmful_override,
        -c.alpha,
    )


def _vqc_alpha_candidate(
    *,
    alpha: float,
    residual: np.ndarray,
    y: np.ndarray,
    linear_log_odds: np.ndarray,
    pred_linear: np.ndarray,
    tau_linear: float,
    linear_reference: CorrectionHarmMetrics,
    fn_linear: int,
    harm_threshold: int,
) -> VQCAlphaCandidate:
    mixed_log_odds = residual_mixed_log_odds(linear_log_odds, residual, alpha=alpha)
    probs = log_odds_to_probabilities(mixed_log_odds)
    pred = (probs >= tau_linear).astype(np.int8)
    gate_mask = pred != pred_linear
    metrics = correction_harm_metrics(y, pred_linear, pred, gate_mask)
    fn_mixed = int(np.sum((pred == 0) & (y == 1)))
    fn_ok = fn_mixed <= fn_linear
    harm_ok = metrics.harmful_override <= harm_threshold
    return VQCAlphaCandidate(
        alpha=alpha,
        validation_select_auprc=float(average_precision_score(y, probs)),
        metrics=metrics,
        fn_linear=fn_linear,
        harmful_linear=linear_reference.harmful_override,
        fn_threshold=fn_linear,
        harmful_threshold=harm_threshold,
        fn_ok=fn_ok,
        harm_ok=harm_ok,
        eligible=fn_ok and harm_ok,
    )


# ---------------------------------------------------------------------------
# Residual targets and training utilities
# ---------------------------------------------------------------------------


def vqc_residual_targets(
    y_train: torch.Tensor,
    linear_log_odds_train: torch.Tensor,
    *,
    label_smoothing: float = 1e-3,
) -> torch.Tensor:
    """Compute MSE regression targets in log-odds space (torch tensors)."""
    eps = float(label_smoothing)
    target_prob = torch.where(y_train > 0.5, 1.0 - eps, torch.tensor(eps))
    target_log_odds = torch.log(target_prob / (1.0 - target_prob))
    return target_log_odds - linear_log_odds_train


def weighted_mse_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    """Weighted mean-squared-error loss."""
    return (weights * (pred - target) ** 2).mean()


def ood_aware_weighted_mse_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    weights: torch.Tensor,
    anomaly_flags: torch.Tensor | None,
    *,
    ood_weight: float = 3.0,
) -> torch.Tensor:
    """Weighted MSE with an extra multiplier for OOD-flagged samples.

    Samples marked by *anomaly_flags* (bool or float, 1 = anomalous) that the
    linear model predicted as normal receive a weight boost of
    ``(1 + ood_weight)``.  This forces the VQC to learn meaningful corrections
    for the novel-attack region rather than only optimising in-distribution
    residuals.
    """
    if anomaly_flags is not None and ood_weight > 0.0:
        boost = 1.0 + float(ood_weight) * anomaly_flags.to(dtype=weights.dtype)
        weights = weights * boost
    return (weights * (pred - target) ** 2).mean()


# ---------------------------------------------------------------------------
# Early stopping
# ---------------------------------------------------------------------------


class EarlyStopping:
    """Patience-based early stopping on a monitored metric (higher = better)."""

    def __init__(self, patience: int = 8) -> None:
        self.patience = patience
        self._best: float = -math.inf
        self._wait: int = 0
        self.best_epoch: int = 0

    def step(self, metric: float, epoch: int) -> bool:
        """Return True if training should stop."""
        if metric > self._best:
            self._best = metric
            self._wait = 0
            self.best_epoch = epoch
        else:
            self._wait += 1
        return self._wait >= self.patience

    @property
    def best_value(self) -> float:
        return self._best


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------


def select_diff_method(backend_config: VQCBackendConfig) -> str:
    """Return 'adjoint' if supported by default.qubit, else 'parameter-shift'."""
    try:
        import pennylane as qml  # noqa: PLC0415

        dev = qml.device(backend_config.device_name, wires=1)

        @qml.qnode(dev, interface="torch", diff_method=backend_config.diff_method)
        def _probe(w: torch.Tensor) -> Any:
            qml.RY(w[0], wires=0)
            return qml.expval(qml.PauliZ(0))

        _probe(torch.tensor([0.0], dtype=torch.float64))
        return backend_config.diff_method
    except Exception:
        return backend_config.fallback_diff_method


_LOG_EPOCH_INTERVAL: int = 5  # log every N epochs to avoid spam


def train_vqc_one_seed(
    model: nn.Module,
    X_train: np.ndarray,
    y_train: np.ndarray,
    linear_log_odds_train: np.ndarray,
    sample_weights: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    linear_log_odds_val: np.ndarray,
    *,
    config: VQCTrainingConfig,
    seed: int,
    anomaly_flags_train: np.ndarray | None = None,
) -> tuple[nn.Module, list[float]]:
    """Train VQC model for one seed; return best-checkpoint model and AUPRC history."""
    torch.set_num_threads(config.torch_num_threads)
    torch.manual_seed(seed)
    np.random.seed(seed)

    n_train = X_train.shape[0]
    n_val = X_val.shape[0]
    _log.info(
        "vqc_train | seed=%d  n_train=%d  n_val=%d  max_epochs=%d  patience=%d  "
        "batch=%d  lr_q=%.4g  lr_r=%.4g",
        seed,
        n_train,
        n_val,
        config.max_epochs,
        config.early_stopping_patience,
        config.batch_size,
        config.quantum_parameter_lr,
        config.readout_lr,
    )

    X_t = torch.as_tensor(X_train, dtype=torch.float64)
    y_t = torch.as_tensor(y_train.astype(np.float64), dtype=torch.float64)
    s_t = torch.as_tensor(linear_log_odds_train, dtype=torch.float64)
    w_t = torch.as_tensor(sample_weights, dtype=torch.float64)
    targets_t = vqc_residual_targets(y_t, s_t, label_smoothing=config.label_smoothing)

    # OOD flags: anomaly-flagged samples that the linear model predicted normal.
    # Stored as float so DataLoader can batch them uniformly.
    if anomaly_flags_train is not None:
        flags_t = torch.as_tensor(
            np.asarray(anomaly_flags_train, dtype=np.float64), dtype=torch.float64
        )
    else:
        flags_t = torch.zeros(X_t.shape[0], dtype=torch.float64)

    dataset = TensorDataset(X_t, targets_t, w_t, flags_t)
    loader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True)

    quantum_params = [p for n, p in model.named_parameters() if "quantum_params" in n]
    readout_params = [p for n, p in model.named_parameters() if "quantum_params" not in n]
    optimizer = torch.optim.Adam(
        [
            {"params": quantum_params, "lr": config.quantum_parameter_lr},
            {"params": readout_params, "lr": config.readout_lr},
        ]
    )

    early_stopping = EarlyStopping(patience=config.early_stopping_patience)
    val_auprc_history: list[float] = []
    best_state: dict[str, Any] = copy.deepcopy(model.state_dict())
    best_auprc: float = -math.inf

    s_val_np = np.asarray(linear_log_odds_val, dtype=np.float64).reshape(-1)
    y_val_np = as_binary_labels(y_val, "y_val")

    epoch_stopped: int = -1
    for epoch in range(config.max_epochs):
        model.train()
        epoch_loss_sum = 0.0
        epoch_batches = 0
        for X_b, target_b, w_b, flags_b in loader:
            optimizer.zero_grad()
            pred = model(X_b)
            loss = ood_aware_weighted_mse_loss(
                pred, target_b, w_b, flags_b, ood_weight=config.ood_weight
            )
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip_norm)
            optimizer.step()
            epoch_loss_sum += float(loss.detach())
            epoch_batches += 1

        # Evaluate on validation_select
        model.eval()
        with torch.no_grad():
            X_val_t = torch.as_tensor(X_val, dtype=torch.float64)
            residual_val = model(X_val_t).detach().cpu().numpy().reshape(-1)

        mixed_val = s_val_np + _MONITOR_ALPHA * np.clip(
            residual_val, -config.residual_clip, config.residual_clip
        )
        val_probs = 1.0 / (1.0 + np.exp(-mixed_val))
        val_auprc = float(average_precision_score(y_val_np, val_probs))
        val_auprc_history.append(val_auprc)

        improved = val_auprc > best_auprc
        if improved:
            best_auprc = val_auprc
            best_state = copy.deepcopy(model.state_dict())

        avg_loss = epoch_loss_sum / max(epoch_batches, 1)
        should_stop = early_stopping.step(val_auprc, epoch)

        if (epoch % _LOG_EPOCH_INTERVAL == 0) or improved or should_stop:
            _log.info(
                "vqc_train | seed=%d  epoch=%3d/%d  loss=%.5f  val_auprc=%.4f  "
                "best=%.4f  wait=%d/%d%s",
                seed,
                epoch + 1,
                config.max_epochs,
                avg_loss,
                val_auprc,
                best_auprc,
                early_stopping._wait,
                config.early_stopping_patience,
                "  [improved]" if improved else "",
            )

        if should_stop:
            epoch_stopped = epoch + 1
            _log.info(
                "vqc_train | seed=%d  early_stop at epoch=%d  best_auprc=%.4f",
                seed,
                epoch_stopped,
                best_auprc,
            )
            break

    if epoch_stopped < 0:
        _log.info(
            "vqc_train | seed=%d  completed all %d epochs  best_auprc=%.4f",
            seed,
            config.max_epochs,
            best_auprc,
        )

    model.load_state_dict(best_state)
    model.eval()
    return model, val_auprc_history


def train_vqc_multi_seed(
    model_factory: Any,
    X_train: np.ndarray,
    y_train: np.ndarray,
    linear_log_odds_train: np.ndarray,
    sample_weights: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    linear_log_odds_val: np.ndarray,
    *,
    config: VQCTrainingConfig,
    anomaly_flags_train: np.ndarray | None = None,
) -> tuple[nn.Module, int, list[list[float]]]:
    """Train VQC over all seeds; return best model, best seed, and AUPRC histories."""
    _log.info(
        "vqc_multi_seed | seeds=%s  alpha_grid=%s",
        list(config.seeds),
        list(config.alpha_grid),
    )
    best_model: nn.Module | None = None
    best_seed: int = config.seeds[0]
    best_final_auprc: float = -math.inf
    all_histories: list[list[float]] = []
    seed_results: list[tuple[int, float, int]] = []  # (seed, best_auprc, n_epochs)

    for seed in config.seeds:
        _log.info("vqc_multi_seed | --- seed=%d start ---", seed)
        model = model_factory()
        model, history = train_vqc_one_seed(
            model=model,
            X_train=X_train,
            y_train=y_train,
            linear_log_odds_train=linear_log_odds_train,
            sample_weights=sample_weights,
            X_val=X_val,
            y_val=y_val,
            linear_log_odds_val=linear_log_odds_val,
            config=config,
            seed=seed,
            anomaly_flags_train=anomaly_flags_train,
        )
        seed_best_auprc = max(history) if history else -math.inf
        final_auprc = history[-1] if history else -math.inf
        seed_results.append((seed, seed_best_auprc, len(history)))
        _log.info(
            "vqc_multi_seed | seed=%d  best_auprc=%.4f  final_auprc=%.4f  n_epochs=%d",
            seed,
            seed_best_auprc,
            final_auprc,
            len(history),
        )
        all_histories.append(history)
        if final_auprc > best_final_auprc:
            best_final_auprc = final_auprc
            best_model = model
            best_seed = seed

    if best_model is None:
        msg = "VQC training failed for all seeds"
        raise RuntimeError(msg)

    _log.info(
        "vqc_multi_seed | BEST seed=%d  best_final_auprc=%.4f  "
        "seed_summary=%s",
        best_seed,
        best_final_auprc,
        [(s, f"{a:.4f}", f"{e}ep") for s, a, e in seed_results],
    )
    return best_model, best_seed, all_histories


# ---------------------------------------------------------------------------
# Freeze VQC head (calibration + threshold, VQC alpha constraints)
# ---------------------------------------------------------------------------


def freeze_vqc_head(
    model: nn.Module,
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
    config: VQCTrainingConfig | None = None,
) -> FrozenResidualHead:
    """Select VQC alpha under absolute constraints; fit Platt calibrator + F2 threshold."""
    cfg = config or VQCTrainingConfig()
    residual_cfg = ResidualTrainingConfig(
        alpha_grid=cfg.alpha_grid,
        residual_clip=cfg.residual_clip,
        label_smoothing=cfg.label_smoothing,
    )

    X_val = as_q4_matrix(X_validation_select, "X_validation_select")
    y_val = as_binary_labels(y_validation_select, "y_validation_select")
    s_val = _as_1d_float(linear_log_odds_validation_select, "linear_log_odds_validation_select")
    p_val = clip_probabilities(linear_probability_validation_select)
    _check_same_length(X_val.shape[0], y_val, s_val, p_val)

    _log.info(
        "freeze_vqc | model_kind=%s  tau_linear=%.4f  "
        "val_size=%d  cal_size=%d  alpha_grid=%s",
        model_kind,
        tau_linear,
        X_val.shape[0],
        X_validation_calibration_threshold.shape[0],
        list(cfg.alpha_grid),
    )

    # Get residual predictions on validation_select
    model.eval()
    with torch.no_grad():
        X_val_t = torch.as_tensor(X_val, dtype=torch.float64)
        residual_val = model(X_val_t).detach().cpu().numpy().reshape(-1)
    residual_val = np.clip(residual_val, -cfg.residual_clip, cfg.residual_clip)
    _log.info(
        "freeze_vqc | residual_val  mean=%.4f  std=%.4f  min=%.4f  max=%.4f",
        float(residual_val.mean()),
        float(residual_val.std()),
        float(residual_val.min()),
        float(residual_val.max()),
    )

    # VQC-specific alpha selection
    alpha_selection = select_vqc_alpha(
        residual_val,
        y_val,
        linear_log_odds=s_val,
        linear_probabilities=p_val,
        tau_linear=tau_linear,
        config=cfg,
    )

    n_val = int(X_val.shape[0])
    fp_allowance = max(
        residual_cfg.max_fp_overrides_absolute_allowance,
        int(math.ceil(residual_cfg.max_fp_overrides_relative_allowance * n_val)),
    )
    fp_threshold_cap = alpha_selection.linear_reference.FP_introduced + fp_allowance

    def _residual_rel_increase(candidate: int, reference: int) -> float:
        if candidate <= reference:
            return 0.0
        if reference == 0:
            return float("inf")
        return float(candidate - reference) / float(reference)

    # Calibrate on validation_calibration_threshold
    X_cal = as_q4_matrix(X_validation_calibration_threshold, "X_validation_calibration_threshold")
    y_cal = as_binary_labels(y_validation_calibration_threshold, "y_validation_calibration_threshold")
    s_cal = _as_1d_float(
        linear_log_odds_validation_calibration_threshold,
        "linear_log_odds_validation_calibration_threshold",
    )
    _check_same_length(X_cal.shape[0], y_cal, s_cal)

    with torch.no_grad():
        X_cal_t = torch.as_tensor(X_cal, dtype=torch.float64)
        residual_cal = model(X_cal_t).detach().cpu().numpy().reshape(-1)
    residual_cal = np.clip(residual_cal, -cfg.residual_clip, cfg.residual_clip)

    mixed_cal = s_cal + alpha_selection.selected.alpha * residual_cal
    final_calibrator = fit_platt_calibrator(log_odds_to_probabilities(mixed_cal), y_cal)
    final_probs = clip_probabilities(final_calibrator.transform(log_odds_to_probabilities(mixed_cal)))
    threshold = select_f2_threshold(final_probs, y_cal)
    _log.info(
        "freeze_vqc | Platt calibration done  cal_size=%d  "
        "F2-threshold=%.4f  (pos=%d  neg=%d)",
        int(y_cal.shape[0]),
        float(threshold.threshold),
        int(y_cal.sum()),
        int((1 - y_cal).sum()),
    )
    cal_rows = rows_tuple(validation_calibration_threshold_rows, X_cal.shape[0])

    # Wrap model in ResidualRegressor-protocol adapter
    predictor = _VQCPredictor(model, clip_value=cfg.residual_clip)

    # Build VQCAlphaSelection → ResidualTrainingConfig AlphaSelection adapter
    from idsq.classical.residual_linear import AlphaCandidate, AlphaSelection  # noqa: PLC0415

    def _adapt_candidate(vc: VQCAlphaCandidate) -> AlphaCandidate:
        ref = alpha_selection.linear_reference
        return AlphaCandidate(
            alpha=vc.alpha,
            validation_select_auprc=vc.validation_select_auprc,
            metrics=vc.metrics,
            harmful_relative_increase=_residual_rel_increase(
                vc.metrics.harmful_override, ref.harmful_override
            ),
            fp_introduced_relative_increase=_residual_rel_increase(
                vc.metrics.FP_introduced, ref.FP_introduced
            ),
            harmful_threshold=vc.harmful_threshold,
            fp_threshold=fp_threshold_cap,
            eligible=vc.eligible,
        )

    alpha_selection_adapted = AlphaSelection(
        selected=_adapt_candidate(alpha_selection.selected),
        candidates=tuple(_adapt_candidate(c) for c in alpha_selection.candidates),
        linear_reference=alpha_selection.linear_reference,
    )

    return FrozenResidualHead(
        model=predictor,
        alpha_selection=alpha_selection_adapted,
        final_calibrator=final_calibrator,
        threshold=float(threshold.threshold),
        threshold_selection=threshold,
        calibration_fit_rows=cal_rows,
        threshold_selection_rows=cal_rows,
        selection_rows=rows_tuple(validation_select_rows, X_val.shape[0]),
        train_rows=train_rows,
        config=residual_cfg,
        model_kind=model_kind,
    )


# ---------------------------------------------------------------------------
# VQC predictor adapter (ResidualRegressor protocol)
# ---------------------------------------------------------------------------


class _VQCPredictor:
    """Wraps a frozen nn.Module for ResidualRegressor.predict() interface."""

    def __init__(self, model: nn.Module, clip_value: float = RESIDUAL_CLIP) -> None:
        self._model = model
        self._clip = clip_value

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return clipped residual predictions for q=4 embeddings."""
        arr = as_q4_matrix(X, "X")
        self._model.eval()
        with torch.no_grad():
            t = torch.as_tensor(arr, dtype=torch.float64)
            out = self._model(t).detach().cpu().numpy().reshape(-1)
        return np.clip(out, -self._clip, self._clip)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _as_1d_float(values: Any, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if not np.all(np.isfinite(arr)):
        msg = f"{name} contains NaN or inf values"
        raise ValueError(msg)
    return arr


def _check_same_length(*args: Any) -> None:
    lengths: set[int] = set()
    for v in args:
        if isinstance(v, int):
            lengths.add(v)
        else:
            lengths.add(np.asarray(v).reshape(-1).shape[0])
    if len(lengths) != 1:
        msg = "VQC objective inputs must have the same length"
        raise ValueError(msg)
