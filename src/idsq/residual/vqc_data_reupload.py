"""Data-reupload VQC residual head on q=6 embeddings.

Architecture (two repeated blocks):
  Block k (k=0,1):
    Encoding  : RY(pi*u_i), RZ(pi*u_i) per qubit  (data, not trainable)
    Ansatz    : RY(theta_{k,i}), RZ(phi_{k,i}) per qubit  (separate per block)
    Entangle  : linear CNOT chain 0->1->2->3->4->5
  Readout     : <Z0>..<Z5>,<Z0Z1>,<Z1Z2>,<Z2Z3>,<Z3Z4>,<Z4Z5>  (11 observables)
                trainable linear layer 11->1 with bias              (12 params)

Parameter counts (per protocol — no parameter parity claimed):
  quantum_params : 24  (12 per block × 2 blocks)
  readout        : 12  (11 weights + 1 bias)
  total          : 36

Backend: PennyLane default.qubit (exact statevector).
Gradient: adjoint diff (parameter-shift fallback).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from idsq.classical.rbf_svm import as_q4_matrix, rows_tuple
from idsq.classical.residual_linear import (
    FrozenResidualHead,
    hard_weights_from_oof_margins,
)
from idsq.residual.objective import (
    VQCBackendConfig,
    VQCTrainingConfig,
    _as_1d_float,
    freeze_vqc_head,
    select_diff_method,
    train_vqc_multi_seed,
)
from idsq.residual.vqc_standard import pennylane_version
from idsq.utils.logging import get_logger

_log = get_logger(__name__)

# ---------------------------------------------------------------------------
# Protocol constants
# ---------------------------------------------------------------------------

_N_QUBITS: int = 6
_N_BLOCKS: int = 2
_N_QUANTUM_PARAMS_PER_BLOCK: int = 12  # RY + RZ × 6 qubits
_N_QUANTUM_PARAMS: int = _N_QUANTUM_PARAMS_PER_BLOCK * _N_BLOCKS  # 24
_N_OBSERVABLES: int = 11
_READOUT_PARAMS: int = _N_OBSERVABLES + 1  # 12


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DataReuploadVQCConfig:
    """Resolved data-reupload VQC configuration."""

    backend: VQCBackendConfig = VQCBackendConfig()
    training: VQCTrainingConfig = VQCTrainingConfig()

    @property
    def n_quantum_params(self) -> int:
        return _N_QUANTUM_PARAMS

    @property
    def n_readout_params(self) -> int:
        return _READOUT_PARAMS

    @property
    def n_total_params(self) -> int:
        return _N_QUANTUM_PARAMS + _READOUT_PARAMS


# ---------------------------------------------------------------------------
# PennyLane QNode builder
# ---------------------------------------------------------------------------


def _build_data_reupload_qnode(diff_method: str) -> Any:
    """Return a PennyLane QNode for the data-reupload VQC (q=6, 2 blocks)."""
    try:
        import pennylane as qml  # noqa: PLC0415
    except ImportError as exc:
        msg = "PennyLane is required for VQC residual heads. Install with: pip install pennylane>=0.34"
        raise ImportError(msg) from exc

    dev = qml.device("default.qubit", wires=_N_QUBITS)

    @qml.qnode(dev, interface="torch", diff_method=diff_method)
    def circuit(inputs: torch.Tensor, weights: torch.Tensor) -> list[Any]:
        # weights layout: [block0_params (8), block1_params (8)]
        # Each block: weights[block*8 + 2i] = RY param for qubit i
        #             weights[block*8 + 2i+1] = RZ param for qubit i
        for block in range(_N_BLOCKS):
            block_offset = block * _N_QUANTUM_PARAMS_PER_BLOCK
            # Encoding: re-upload data in every block
            for i in range(_N_QUBITS):
                qml.RY(math.pi * inputs[i], wires=i)
                qml.RZ(math.pi * inputs[i], wires=i)
            # Trainable ansatz for this block
            for i in range(_N_QUBITS):
                qml.RY(weights[block_offset + 2 * i], wires=i)
                qml.RZ(weights[block_offset + 2 * i + 1], wires=i)
            # Linear CNOT entanglement chain
            for i in range(_N_QUBITS - 1):
                qml.CNOT(wires=[i, i + 1])
        # Readout: same 11 observables as standard VQC
        return [
            qml.expval(qml.PauliZ(0)),
            qml.expval(qml.PauliZ(1)),
            qml.expval(qml.PauliZ(2)),
            qml.expval(qml.PauliZ(3)),
            qml.expval(qml.PauliZ(4)),
            qml.expval(qml.PauliZ(5)),
            qml.expval(qml.PauliZ(0) @ qml.PauliZ(1)),
            qml.expval(qml.PauliZ(1) @ qml.PauliZ(2)),
            qml.expval(qml.PauliZ(2) @ qml.PauliZ(3)),
            qml.expval(qml.PauliZ(3) @ qml.PauliZ(4)),
            qml.expval(qml.PauliZ(4) @ qml.PauliZ(5)),
        ]

    return circuit


# ---------------------------------------------------------------------------
# PyTorch module
# ---------------------------------------------------------------------------


class DataReuploadVQCModel(nn.Module):
    """Data-reupload VQC residual head (q=6, 2 blocks, 11 observables).

    Parameter counts:
      quantum_params : 24  (12 per block × 2 blocks; separate weights per block)
      readout (Linear): 12  (11 weights + 1 bias)
      total           : 36

    Note: parameter parity with standard VQC is not claimed.
    """

    def __init__(self, diff_method: str = "adjoint") -> None:
        super().__init__()
        self.quantum_params = nn.Parameter(
            torch.zeros(_N_QUANTUM_PARAMS, dtype=torch.float64)
        )
        self.readout = nn.Linear(_N_OBSERVABLES, 1, dtype=torch.float64)
        nn.init.uniform_(self.readout.weight, -0.1, 0.1)
        nn.init.zeros_(self.readout.bias)
        self._qnode = _build_data_reupload_qnode(diff_method)

    @property
    def n_quantum_params(self) -> int:
        return _N_QUANTUM_PARAMS

    @property
    def n_readout_params(self) -> int:
        return _READOUT_PARAMS

    @property
    def n_total_params(self) -> int:
        return _N_QUANTUM_PARAMS + _READOUT_PARAMS

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass; x shape (batch, 6). Returns residual log-odds (batch,)."""
        x_f64 = x.to(torch.float64)
        batch_size = x_f64.shape[0]
        obs_list: list[torch.Tensor] = []
        for i in range(batch_size):
            raw = self._qnode(x_f64[i], self.quantum_params)
            obs_list.append(torch.stack(raw))  # (11,)
        obs_batch = torch.stack(obs_list)  # (batch, 11)
        return self.readout(obs_batch).squeeze(-1)  # (batch,)

    def predict_numpy(self, X: np.ndarray) -> np.ndarray:
        """Run inference on numpy q=6 array; returns residual log-odds."""
        self.eval()
        with torch.no_grad():
            t = torch.as_tensor(X.astype(np.float64), dtype=torch.float64)
            return self(t).detach().cpu().numpy().reshape(-1)


# ---------------------------------------------------------------------------
# High-level fit function
# ---------------------------------------------------------------------------


def fit_data_reupload_vqc_head(
    X_train_model: np.ndarray,
    y_train_model: np.ndarray,
    linear_log_odds_train_model: np.ndarray,
    oof_margin_frame: Any,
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
    config: DataReuploadVQCConfig | None = None,
) -> FrozenResidualHead:
    """Fit data-reupload VQC residual head and freeze alpha/calibration/threshold."""
    cfg = config or DataReuploadVQCConfig()

    X_train = as_q4_matrix(X_train_model, "X_train_model").astype(np.float64)
    y_train = np.asarray(y_train_model, dtype=np.int8).reshape(-1)
    s_train = _as_1d_float(linear_log_odds_train_model, "linear_log_odds_train_model")
    if X_train.shape[0] != y_train.shape[0] or X_train.shape[0] != s_train.shape[0]:
        msg = "train_model data-reupload VQC inputs must have the same length"
        raise ValueError(msg)

    rows_train = rows_tuple(train_rows, X_train.shape[0])
    sample_weights = hard_weights_from_oof_margins(oof_margin_frame, rows_train)

    y_train_float = y_train.astype(np.float64)
    diff_method = select_diff_method(cfg.backend)
    _log.info(
        "fit_data_reupload_vqc | n_train=%d  n_qubits=%d  n_blocks=%d  n_params=%d  "
        "diff_method=%s  seeds=%s",
        X_train.shape[0],
        _N_QUBITS,
        _N_BLOCKS,
        cfg.n_total_params,
        diff_method,
        list(cfg.training.seeds),
    )

    def _factory() -> DataReuploadVQCModel:
        return DataReuploadVQCModel(diff_method=diff_method)

    best_model, _best_seed, _histories = train_vqc_multi_seed(
        model_factory=_factory,
        X_train=X_train,
        y_train=y_train_float,
        linear_log_odds_train=s_train,
        sample_weights=sample_weights,
        X_val=as_q4_matrix(X_validation_select, "X_validation_select").astype(np.float64),
        y_val=y_validation_select,
        linear_log_odds_val=linear_log_odds_validation_select,
        config=cfg.training,
    )

    return freeze_vqc_head(
        best_model,
        model_kind="vqc_data_reupload",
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
        config=cfg.training,
    )


# ---------------------------------------------------------------------------
# Metadata
# ---------------------------------------------------------------------------


def data_reupload_vqc_metadata(config: DataReuploadVQCConfig) -> dict[str, Any]:
    """Return JSON-serializable metadata for the data-reupload VQC model."""
    return {
        "model_kind": "vqc_data_reupload",
        "backend": "pennylane",
        "backend_version": pennylane_version(),
        "device": config.backend.device_name,
        "diff_method": config.backend.diff_method,
        "n_qubits": _N_QUBITS,
        "n_blocks": _N_BLOCKS,
        "encoding": "RY_RZ_pi_per_block",
        "ansatz": "RY_RZ_trainable_per_block",
        "entanglement": "linear_cnot_per_block",
        "observables": ["Z0","Z1","Z2","Z3","Z4","Z5","Z0Z1","Z1Z2","Z2Z3","Z3Z4","Z4Z5"],
        "n_observables": _N_OBSERVABLES,
        "n_quantum_params": config.n_quantum_params,
        "n_readout_params": config.n_readout_params,
        "n_total_params": config.n_total_params,
        "parameter_parity_claimed": False,
        "training": {
            "batch_size": config.training.batch_size,
            "max_epochs": config.training.max_epochs,
            "quantum_parameter_lr": config.training.quantum_parameter_lr,
            "readout_lr": config.training.readout_lr,
            "gradient_clip_norm": config.training.gradient_clip_norm,
            "early_stopping_patience": config.training.early_stopping_patience,
            "seeds": list(config.training.seeds),
            "alpha_grid": list(config.training.alpha_grid),
        },
    }
