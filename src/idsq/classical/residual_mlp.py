"""Classical residual MLP head on q=4 embeddings."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch import nn

from idsq.classical.rbf_svm import as_binary_labels, as_q4_matrix, rows_tuple
from idsq.classical.residual_linear import (
    FrozenResidualHead,
    ResidualTrainingConfig,
    freeze_residual_head,
    hard_weights_from_oof_margins,
    residual_targets,
)


@dataclass(frozen=True)
class ResidualMlpConfig:
    """Resolved residual MLP configuration."""

    residual: ResidualTrainingConfig = ResidualTrainingConfig()
    hidden_units: int = 16
    activation: str = "tanh"
    learning_rate: float = 0.01
    max_epochs: int = 250
    weight_decay: float = 1e-4
    torch_num_threads: int = 1


class TorchResidualMlp:
    """Small deterministic MLP regressor with [16] tanh hidden layer."""

    def __init__(self, model: nn.Module) -> None:
        self.model = model.eval()

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict residual logits for q=4 embeddings."""
        arr = as_q4_matrix(X, "X")
        with torch.no_grad():
            tensor = torch.as_tensor(arr, dtype=torch.float32)
            return self.model(tensor).detach().cpu().numpy().reshape(-1)


def fit_residual_mlp_head(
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
    config: ResidualMlpConfig | None = None,
) -> FrozenResidualHead:
    """Fit residual MLP [16] tanh and freeze alpha/final calibration."""
    cfg = config or ResidualMlpConfig()
    if cfg.activation != "tanh":
        msg = "Residual MLP protocol requires tanh activation"
        raise ValueError(msg)
    torch.set_num_threads(int(cfg.torch_num_threads))
    torch.manual_seed(0)
    X_train = as_q4_matrix(X_train_model, "X_train_model")
    y_train = as_binary_labels(y_train_model, "y_train_model")
    s_train = np.asarray(linear_log_odds_train_model, dtype=np.float64).reshape(-1)
    if X_train.shape[0] != y_train.shape[0] or X_train.shape[0] != s_train.shape[0]:
        msg = "train_model residual MLP inputs must align"
        raise ValueError(msg)
    rows_train = rows_tuple(train_rows, X_train.shape[0])
    weights = hard_weights_from_oof_margins(oof_margin_frame, rows_train, config=cfg.residual)
    targets = residual_targets(y_train, s_train, label_smoothing=cfg.residual.label_smoothing)
    model = nn.Sequential(
        nn.Linear(X_train.shape[1], int(cfg.hidden_units)),
        nn.Tanh(),
        nn.Linear(int(cfg.hidden_units), 1),
    )
    _fit_torch_regressor(
        model,
        X_train,
        targets,
        weights,
        learning_rate=cfg.learning_rate,
        max_epochs=cfg.max_epochs,
        weight_decay=cfg.weight_decay,
    )
    return freeze_residual_head(
        TorchResidualMlp(model),
        model_kind="classical_residual_mlp",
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
        config=cfg.residual,
    )


def residual_mlp_config_payload(config: ResidualMlpConfig) -> dict[str, object]:
    """JSON-serializable MLP residual config."""
    from idsq.classical.residual_linear import residual_config_payload

    return {
        "residual": residual_config_payload(config.residual),
        "hidden_units": config.hidden_units,
        "activation": config.activation,
        "learning_rate": config.learning_rate,
        "max_epochs": config.max_epochs,
        "weight_decay": config.weight_decay,
        "torch_num_threads": config.torch_num_threads,
    }


def _fit_torch_regressor(
    model: nn.Module,
    X: np.ndarray,
    y: np.ndarray,
    sample_weight: np.ndarray,
    *,
    learning_rate: float,
    max_epochs: int,
    weight_decay: float,
) -> None:
    x_tensor = torch.as_tensor(X, dtype=torch.float32)
    y_tensor = torch.as_tensor(y.reshape(-1, 1), dtype=torch.float32)
    w_tensor = torch.as_tensor(sample_weight.reshape(-1, 1), dtype=torch.float32)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(learning_rate),
        weight_decay=float(weight_decay),
    )
    model.train()
    for _ in range(int(max_epochs)):
        optimizer.zero_grad(set_to_none=True)
        pred = model(x_tensor)
        loss = torch.mean(w_tensor * (pred - y_tensor) ** 2)
        loss.backward()
        optimizer.step()
    model.eval()

