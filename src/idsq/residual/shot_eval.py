"""Shot-based evaluation for frozen VQC residual heads.

After freezing params, alpha, calibration, threshold, and gate:
  - Run five independent 1024-shot evaluations using PennyLane shot simulation.
  - Report exact-to-shot gap (mean |exact_prob - shot_prob|).
  - Report shot instability rate (fraction of samples with non-consensus across 5 runs).

Shot simulation uses PennyLane default.qubit with shots=1024, seeded independently
per trial via numpy.random.seed for reproducibility.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from idsq.calibration.log_odds import clip_probabilities, log_odds_to_probabilities

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

DEFAULT_N_SHOT_TRIALS: int = 5
DEFAULT_N_SHOTS: int = 1024
DEFAULT_SHOT_SEED_BASE: int = 9000  # seeds: 9000, 9001, 9002, 9003, 9004


@dataclass(frozen=True)
class ShotEvalConfig:
    """Configuration for VQC shot-based evaluation."""

    n_shot_trials: int = DEFAULT_N_SHOT_TRIALS
    n_shots: int = DEFAULT_N_SHOTS
    seed_base: int = DEFAULT_SHOT_SEED_BASE


# ---------------------------------------------------------------------------
# Result dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ShotTrialResult:
    """Result for one independent shot trial."""

    seed: int
    trial_index: int
    shot_residuals: np.ndarray        # shape (N,)  — residual predictions from shots
    shot_probs: np.ndarray            # shape (N,)  — calibrated probabilities
    hard_predictions: np.ndarray      # shape (N,)  — int8 labels after thresholding


@dataclass(frozen=True)
class ShotEvalResult:
    """Aggregated result across all shot trials.

    Attributes
    ----------
    exact_to_shot_gap :
        Mean absolute difference between exact calibrated probabilities and each
        trial's shot-based calibrated probabilities, averaged over all trials.
    shot_instability_rate :
        Fraction of evaluation samples where the hard prediction (>= threshold)
        is not unanimous across all ``n_shot_trials`` runs.
    per_trial_gaps :
        Per-trial mean |exact_prob - shot_prob|.
    n_trials :
        Number of independent shot trials run.
    n_shots_per_trial :
        Number of shots per trial.
    """

    exact_to_shot_gap: float
    shot_instability_rate: float
    per_trial_gaps: tuple[float, ...]
    n_trials: int
    n_shots_per_trial: int

    def as_dict(self) -> dict[str, Any]:
        """Return JSON-serializable summary."""
        return {
            "exact_to_shot_gap": self.exact_to_shot_gap,
            "shot_instability_rate": self.shot_instability_rate,
            "per_trial_gaps": list(self.per_trial_gaps),
            "n_trials": self.n_trials,
            "n_shots_per_trial": self.n_shots_per_trial,
        }


# ---------------------------------------------------------------------------
# Shot QNode builder
# ---------------------------------------------------------------------------


def _build_shot_qnode_for_model(model: nn.Module, n_shots: int, seed: int) -> Any:
    """Build a shot-based (callable, shots, weights) tuple for *model*.

    Returns a callable that accepts (inputs, weights, n_shots) and runs the
    circuit with the given number of shots.  Shots are injected at call time
    via keyword argument (PennyLane 0.38+ recommended pattern) to avoid the
    deprecated ``shots`` device constructor argument.

    The circuit structure is inferred from the model class; supports
    StandardVQCModel and DataReuploadVQCModel.
    """
    try:
        import pennylane as qml  # noqa: PLC0415
    except ImportError as exc:
        msg = "PennyLane is required for shot evaluation. Install with: pip install pennylane>=0.34"
        raise ImportError(msg) from exc

    from idsq.residual.vqc_data_reupload import (  # noqa: PLC0415
        DataReuploadVQCModel,
        _N_BLOCKS,
        _N_QUANTUM_PARAMS_PER_BLOCK,
    )
    from idsq.residual.vqc_standard import _N_QUBITS  # noqa: PLC0415

    n_qubits = _N_QUBITS
    is_reupload = isinstance(model, DataReuploadVQCModel)

    # Create a device without shots; shots are injected per-call via keyword.
    dev = qml.device("default.qubit", wires=n_qubits)

    if is_reupload:
        n_blocks = _N_BLOCKS
        params_per_block = _N_QUANTUM_PARAMS_PER_BLOCK

        @qml.qnode(dev, interface="numpy", diff_method="parameter-shift")
        def _circuit_reupload(inputs: np.ndarray, weights: np.ndarray) -> list[Any]:
            for block in range(n_blocks):
                offset = block * params_per_block
                for i in range(n_qubits):
                    qml.RY(math.pi * inputs[i], wires=i)
                    qml.RZ(math.pi * inputs[i], wires=i)
                for i in range(n_qubits):
                    qml.RY(weights[offset + 2 * i], wires=i)
                    qml.RZ(weights[offset + 2 * i + 1], wires=i)
                for i in range(n_qubits - 1):
                    qml.CNOT(wires=[i, i + 1])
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

        return _circuit_reupload

    # Standard VQC
    @qml.qnode(dev, interface="numpy", diff_method="parameter-shift")
    def _circuit_standard(inputs: np.ndarray, weights: np.ndarray) -> list[Any]:
        for i in range(n_qubits):
            qml.RY(math.pi * inputs[i], wires=i)
            qml.RZ(math.pi * inputs[i], wires=i)
        for i in range(n_qubits):
            qml.RY(weights[2 * i], wires=i)
            qml.RZ(weights[2 * i + 1], wires=i)
        for i in range(n_qubits - 1):
            qml.CNOT(wires=[i, i + 1])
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

    return _circuit_standard


# ---------------------------------------------------------------------------
# Shot residual evaluation
# ---------------------------------------------------------------------------


def _shot_residuals_for_trial(
    model: nn.Module,
    X_eval: np.ndarray,
    *,
    n_shots: int,
    seed: int,
) -> np.ndarray:
    """Run one shot-based forward pass; return residual predictions (numpy).

    Uses numpy interface (no gradient) so PennyLane's internal PRNG is seeded
    deterministically per trial via numpy.random.seed.  Shots are applied via
    qml.set_shots (PennyLane 0.38+ recommended pattern).
    """
    try:
        import pennylane as qml  # noqa: PLC0415
    except ImportError as exc:
        msg = "PennyLane is required for shot evaluation."
        raise ImportError(msg) from exc

    np.random.seed(seed)
    base_qnode = _build_shot_qnode_for_model(model, n_shots=n_shots, seed=seed)
    # Apply shots via qml.set_shots transform (avoids deprecated per-call kwarg).
    shot_qnode = qml.set_shots(n_shots)(base_qnode)

    frozen_weights = model.quantum_params.detach().cpu().numpy()
    readout_weight = model.readout.weight.detach().cpu().numpy().reshape(-1)
    readout_bias = float(model.readout.bias.detach().cpu().numpy().flat[0])   # scalar

    n_samples = X_eval.shape[0]
    residuals = np.zeros(n_samples, dtype=np.float64)
    for i in range(n_samples):
        obs_list = shot_qnode(X_eval[i].astype(np.float64), frozen_weights)
        obs = np.array([float(np.asarray(v).flat[0]) for v in obs_list], dtype=np.float64)
        if obs.shape[0] != readout_weight.shape[0]:
            msg = (
                "Shot observable dimension mismatch: "
                f"obs_dim={obs.shape[0]} vs readout_dim={readout_weight.shape[0]}"
            )
            raise ValueError(msg)
        residuals[i] = float(np.dot(readout_weight, obs)) + readout_bias
    return residuals


# ---------------------------------------------------------------------------
# Main evaluation function
# ---------------------------------------------------------------------------


def run_shot_evaluations(
    model: nn.Module,
    X_eval: np.ndarray,
    y_eval: np.ndarray,
    *,
    linear_log_odds_eval: np.ndarray,
    alpha: float,
    final_calibrator: Any,
    threshold: float,
    residual_clip: float = 5.0,
    config: ShotEvalConfig | None = None,
) -> ShotEvalResult:
    """Run N independent shot-based evaluations and report exact-to-shot diagnostics.

    Parameters
    ----------
    model :
        Frozen VQC model (StandardVQCModel or DataReuploadVQCModel).
    X_eval :
        q=6 embeddings, shape (N, 6).
    y_eval :
        Binary labels, shape (N,).
    linear_log_odds_eval :
        Linear model log-odds, shape (N,).
    alpha :
        Selected alpha for residual mixing.
    final_calibrator :
        Frozen Platt calibrator (PlattCalibrator.transform).
    threshold :
        Frozen decision threshold.
    residual_clip :
        Clip value for residual predictions.
    config :
        ShotEvalConfig.

    Returns
    -------
    ShotEvalResult with exact_to_shot_gap and shot_instability_rate.
    """
    cfg = config or ShotEvalConfig()
    X = np.asarray(X_eval, dtype=np.float64)
    s_linear = np.asarray(linear_log_odds_eval, dtype=np.float64).reshape(-1)

    # --- Exact predictions ---
    model.eval()
    with torch.no_grad():
        t = torch.as_tensor(X, dtype=torch.float64)
        exact_residuals = model(t).detach().cpu().numpy().reshape(-1)
    exact_residuals = np.clip(exact_residuals, -residual_clip, residual_clip)
    exact_mixed = s_linear + alpha * exact_residuals
    exact_raw_probs = log_odds_to_probabilities(exact_mixed)
    exact_probs = clip_probabilities(final_calibrator.transform(exact_raw_probs))
    exact_hard = (exact_probs >= threshold).astype(np.int8)

    # --- Shot trials ---
    per_trial_gaps: list[float] = []
    all_hard_preds: list[np.ndarray] = []

    for trial_idx in range(cfg.n_shot_trials):
        seed = cfg.seed_base + trial_idx
        shot_residuals = _shot_residuals_for_trial(
            model, X, n_shots=cfg.n_shots, seed=seed
        )
        shot_residuals = np.clip(shot_residuals, -residual_clip, residual_clip)
        shot_mixed = s_linear + alpha * shot_residuals
        shot_raw_probs = log_odds_to_probabilities(shot_mixed)
        shot_probs = clip_probabilities(final_calibrator.transform(shot_raw_probs))
        shot_hard = (shot_probs >= threshold).astype(np.int8)

        gap = float(np.mean(np.abs(exact_probs - shot_probs)))
        per_trial_gaps.append(gap)
        all_hard_preds.append(shot_hard)

    # Exact-to-shot gap: mean over all trials
    exact_to_shot_gap = float(np.mean(per_trial_gaps))

    # Shot instability rate: fraction of samples where shot runs disagree
    hard_matrix = np.stack(all_hard_preds, axis=0)  # (n_trials, N)
    all_same = np.all(hard_matrix == hard_matrix[0:1, :], axis=0)
    shot_instability_rate = float(1.0 - np.mean(all_same))

    return ShotEvalResult(
        exact_to_shot_gap=exact_to_shot_gap,
        shot_instability_rate=shot_instability_rate,
        per_trial_gaps=tuple(per_trial_gaps),
        n_trials=cfg.n_shot_trials,
        n_shots_per_trial=cfg.n_shots,
    )


# ---------------------------------------------------------------------------
# Helper: compute shot instability rate from pre-computed prediction arrays
# ---------------------------------------------------------------------------


def compute_shot_instability_rate(
    predictions_per_trial: list[np.ndarray] | np.ndarray,
) -> float:
    """Return fraction of samples where not all trials agree.

    Parameters
    ----------
    predictions_per_trial :
        List of length n_trials, each array of shape (N,) with binary predictions,
        OR a (n_trials, N) array.

    Returns
    -------
    float in [0, 1].
    """
    matrix = np.stack(list(predictions_per_trial), axis=0)  # (n_trials, N)
    if matrix.ndim != 2:
        msg = f"Expected 2D array (n_trials, N), got shape {matrix.shape}"
        raise ValueError(msg)
    if matrix.shape[0] < 2:
        return 0.0
    all_same = np.all(matrix == matrix[0:1, :], axis=0)
    return float(1.0 - np.mean(all_same))
