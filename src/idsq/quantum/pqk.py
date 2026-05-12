"""Projected Quantum Kernel (PQK) features and classical RBF classifier stage."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from idsq.quantum.feature_maps import FidelityZZFeatureMapConfig
from idsq.quantum.fidelity_kernel import fidelity_zz_statevector

PQKMode = Literal["exact", "shot"]

# Protocol-fixed Pauli feature order: X0,Y0,Z0,X1,Y1,Z1,X2,Y2,Z2,X3,Y3,Z3
PQK_FEATURE_ORDER: tuple[str, ...] = tuple(
    f"{pauli}{qubit}" for qubit in range(4) for pauli in ("X", "Y", "Z")
)

DEFAULT_PQK_GAMMA_GRID: tuple[float | str, ...] = ("scale", 0.1, 1.0, 10.0)
DEFAULT_PQK_C_GRID: tuple[float, ...] = (0.1, 1.0, 10.0, 100.0)


@dataclass(frozen=True)
class PQKConfig:
    """Configuration for PQK feature extraction."""

    feature_map: FidelityZZFeatureMapConfig = field(
        default_factory=FidelityZZFeatureMapConfig
    )
    mode: PQKMode = "exact"
    shots: int = 1024
    quantum_seed: int | None = None


@dataclass(frozen=True)
class PQKFeatureResult:
    """PQK expectation features and their protocol-fixed order."""

    features: np.ndarray  # shape [n, 3 * n_qubits], float32
    feature_order: tuple[str, ...]


@dataclass(frozen=True)
class PQKClassifierConfig:
    """Classical RBF SVM configuration for the PQK classifier stage."""

    gamma_grid: tuple[float | str, ...] = DEFAULT_PQK_GAMMA_GRID
    c_grid: tuple[float, ...] = DEFAULT_PQK_C_GRID
    class_weight: str = "balanced"
    max_iter: int = -1


@dataclass(frozen=True)
class PQKCandidate:
    """Validation-select AUPRC for one (gamma, C) candidate."""

    gamma: float | str
    c: float
    validation_select_auprc: float


@dataclass(frozen=True)
class FrozenPQKClassifier:
    """Frozen PQK SVM classifier with scaler and selection metadata."""

    model: SVC
    scaler: StandardScaler | None
    selected_gamma: float | str
    selected_c: float
    candidates: tuple[PQKCandidate, ...]
    train_rows: tuple[int, ...]
    validation_select_rows: tuple[int, ...]
    model_kind: str = "pqk_rbf_svm"

    def decision_scores(self, features: np.ndarray) -> np.ndarray:
        """Return raw SVM decision-function scores."""
        x = np.asarray(features, dtype=np.float64)
        if self.scaler is not None:
            x = self.scaler.transform(x)
        return self.model.decision_function(x).astype(np.float64)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def pqk_features(
    embeddings: np.ndarray,
    *,
    config: PQKConfig | None = None,
) -> PQKFeatureResult:
    """Compute PQK features for *n* embeddings.

    Returns a ``[n, 3 * n_qubits]`` float32 array in the protocol-fixed
    Pauli feature order ``X0,Y0,Z0,X1,Y1,Z1,...``.
    """
    cfg = config or PQKConfig()
    fmap = cfg.feature_map
    n_qubits = fmap.n_qubits
    x = np.asarray(embeddings, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != n_qubits:
        msg = f"embeddings must have shape [n, {n_qubits}]"
        raise ValueError(msg)
    if not np.isfinite(x).all():
        msg = "embeddings contain NaN or inf values"
        raise ValueError(msg)
    rng = np.random.default_rng(cfg.quantum_seed)
    n_features = 3 * n_qubits
    out = np.empty((x.shape[0], n_features), dtype=np.float32)
    for i, row in enumerate(x):
        state = fidelity_zz_statevector(row, fmap)
        if cfg.mode == "exact":
            out[i] = _pqk_exact_row(state, n_qubits)
        else:
            out[i] = _pqk_shot_row(state, n_qubits, cfg.shots, rng)
    order = tuple(
        f"{pauli}{qubit}" for qubit in range(n_qubits) for pauli in ("X", "Y", "Z")
    )
    return PQKFeatureResult(features=out, feature_order=order)


def fit_pqk_classifier(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    val_select_features: np.ndarray,
    val_select_labels: np.ndarray,
    *,
    train_rows: np.ndarray,
    val_select_rows: np.ndarray,
    config: PQKClassifierConfig | None = None,
) -> FrozenPQKClassifier:
    """Fit PQK SVM with grid search selected by ``validation_select`` AUPRC.

    ``StandardScaler`` is fit on ``train_features`` (TRAIN-ONLY).
    Hyper-parameter selection uses ``validation_select`` AUPRC only.
    """
    cfg = config or PQKClassifierConfig()
    x_tr = np.asarray(train_features, dtype=np.float64)
    y_tr = np.asarray(train_labels, dtype=np.int8).reshape(-1)
    x_val = np.asarray(val_select_features, dtype=np.float64)
    y_val = np.asarray(val_select_labels, dtype=np.int8).reshape(-1)

    scaler = StandardScaler()
    x_tr_sc = scaler.fit_transform(x_tr)
    x_val_sc = scaler.transform(x_val)

    candidates: list[PQKCandidate] = []
    best_auprc = -math.inf
    best_model: SVC | None = None
    best_gamma: float | str = cfg.gamma_grid[0]
    best_c: float = cfg.c_grid[0]

    for gamma in cfg.gamma_grid:
        for c in cfg.c_grid:
            model = SVC(
                kernel="rbf",
                gamma=gamma,
                C=float(c),
                class_weight=cfg.class_weight,
                max_iter=cfg.max_iter,
                probability=False,
            )
            model.fit(x_tr_sc, y_tr)
            scores = model.decision_function(x_val_sc)
            auprc = _safe_auprc(y_val, scores)
            candidates.append(
                PQKCandidate(gamma=gamma, c=float(c), validation_select_auprc=auprc)
            )
            if auprc > best_auprc:
                best_auprc = auprc
                best_model = model
                best_gamma = gamma
                best_c = float(c)

    if best_model is None:
        msg = "PQK grid search produced no valid candidates"
        raise RuntimeError(msg)

    return FrozenPQKClassifier(
        model=best_model,
        scaler=scaler,
        selected_gamma=best_gamma,
        selected_c=best_c,
        candidates=tuple(candidates),
        train_rows=tuple(
            int(v) for v in np.asarray(train_rows).reshape(-1).tolist()
        ),
        validation_select_rows=tuple(
            int(v) for v in np.asarray(val_select_rows).reshape(-1).tolist()
        ),
    )


def pqk_classifier_config_payload(config: PQKClassifierConfig) -> dict[str, Any]:
    """JSON-serializable PQK classifier config."""
    return {
        "gamma_grid": [str(g) if isinstance(g, str) else float(g) for g in config.gamma_grid],
        "c_grid": [float(c) for c in config.c_grid],
        "class_weight": config.class_weight,
        "max_iter": config.max_iter,
    }


# ---------------------------------------------------------------------------
# Internal helpers – Pauli expectation (exact mode)
# ---------------------------------------------------------------------------


def _pqk_exact_row(state: np.ndarray, n_qubits: int) -> np.ndarray:
    """Compute ``[X0,Y0,Z0,...]`` expectations exactly from a statevector."""
    dim = 1 << n_qubits
    basis = np.arange(dim, dtype=np.uint32)
    probs = (np.abs(state) ** 2).real
    features = np.empty(3 * n_qubits, dtype=np.float32)
    for qubit in range(n_qubits):
        bit_pos = n_qubits - qubit - 1
        bits = (basis >> bit_pos) & np.uint32(1)
        flip_basis = basis ^ np.uint32(1 << bit_pos)
        signs = (1.0 - 2.0 * bits.astype(np.float64))

        # X expectation: Re(<psi|X_q|psi>) = Re(conj(psi) · psi[flip])
        ex = float(np.real(np.dot(np.conj(state), state[flip_basis])))

        # Y expectation: Im(signs * conj(psi) · psi[flip])
        # Derivation: <Y_q> = -i * Σ_m sign_m * conj(ψ_m) * ψ_{m_flip}
        # The sum S = Σ signs * conj(psi) * psi[flip] is purely imaginary,
        # and <Y_q> = -i * S = Im(S).
        ey = float(np.imag(np.dot(signs * np.conj(state), state[flip_basis])))

        # Z expectation: P(bit=0) - P(bit=1) = probs · signs
        ez = float(np.dot(probs, signs))

        idx = qubit * 3
        features[idx] = float(np.clip(ex, -1.0, 1.0))
        features[idx + 1] = float(np.clip(ey, -1.0, 1.0))
        features[idx + 2] = float(np.clip(ez, -1.0, 1.0))
    return features


# ---------------------------------------------------------------------------
# Internal helpers – shot-based measurement simulation
# ---------------------------------------------------------------------------


def _pqk_shot_row(
    state: np.ndarray,
    n_qubits: int,
    shots: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Estimate ``[X0,Y0,Z0,...]`` via basis-rotation shot simulation."""
    features = np.empty(3 * n_qubits, dtype=np.float32)
    for qubit in range(n_qubits):
        # X: H then measure
        state_x = _apply_h_qubit(state, qubit, n_qubits)
        p0_x = _qubit_p0(state_x, qubit, n_qubits)
        ex = _binomial_expectation(p0_x, shots, rng)

        # Y: S† then H then measure
        state_y = _apply_h_qubit(_apply_sdag_qubit(state, qubit, n_qubits), qubit, n_qubits)
        p0_y = _qubit_p0(state_y, qubit, n_qubits)
        ey = _binomial_expectation(p0_y, shots, rng)

        # Z: direct measure
        p0_z = _qubit_p0(state, qubit, n_qubits)
        ez = _binomial_expectation(p0_z, shots, rng)

        idx = qubit * 3
        features[idx] = float(np.clip(ex, -1.0, 1.0))
        features[idx + 1] = float(np.clip(ey, -1.0, 1.0))
        features[idx + 2] = float(np.clip(ez, -1.0, 1.0))
    return features


def _apply_h_qubit(state: np.ndarray, qubit: int, n_qubits: int) -> np.ndarray:
    """Apply the H gate to qubit *qubit* of an n-qubit statevector."""
    new_state = state.copy()
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    bit_pos = n_qubits - qubit - 1
    for j in range(len(state)):
        if not ((j >> bit_pos) & 1):
            j_flip = j | (1 << bit_pos)
            a, b = state[j], state[j_flip]
            new_state[j] = inv_sqrt2 * (a + b)
            new_state[j_flip] = inv_sqrt2 * (a - b)
    return new_state


def _apply_sdag_qubit(state: np.ndarray, qubit: int, n_qubits: int) -> np.ndarray:
    """Apply the S† gate to qubit *qubit* of an n-qubit statevector.

    S†|0> = |0>,  S†|1> = -i|1>
    """
    bit_pos = n_qubits - qubit - 1
    bits = (np.arange(len(state), dtype=np.uint32) >> bit_pos) & np.uint32(1)
    phase = np.where(bits == 1, -1j, 1.0 + 0j)
    return state * phase


def _qubit_p0(state: np.ndarray, qubit: int, n_qubits: int) -> float:
    """Compute P(qubit *qubit* = 0) for the given statevector."""
    bit_pos = n_qubits - qubit - 1
    basis = np.arange(len(state), dtype=np.uint32)
    mask = ((basis >> bit_pos) & np.uint32(1)) == 0
    return float(np.sum((np.abs(state[mask]) ** 2).real))


def _binomial_expectation(p0: float, shots: int, rng: np.random.Generator) -> float:
    """Estimate P(0) - P(1) from a binomial shot draw."""
    n0 = int(rng.binomial(shots, float(np.clip(p0, 0.0, 1.0))))
    return (2.0 * n0 - shots) / float(shots)


def _safe_auprc(y: np.ndarray, scores: np.ndarray) -> float:
    if np.unique(y).size < 2:
        return 0.0
    return float(average_precision_score(y, scores))
