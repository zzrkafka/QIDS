"""Fidelity quantum kernel evaluation for Fidelity-ZZ feature maps."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from idsq.quantum.feature_maps import (
    FidelityZZFeatureMapConfig,
    linear_entanglement_pairs,
    map_angles,
)

KernelBackend = Literal["statevector", "shot"]


@dataclass(frozen=True)
class FidelityKernelConfig:
    """Execution configuration for exact and shot-based kernel evaluation."""

    feature_map: FidelityZZFeatureMapConfig = FidelityZZFeatureMapConfig()
    backend: KernelBackend = "statevector"
    shots: int | None = None
    quantum_seed: int | None = None
    transpiler_seed: int | None = None
    kernel_variant: str = "fidelity_zz"


def fidelity_kernel(
    embeddings: np.ndarray,
    references: np.ndarray | None = None,
    *,
    config: FidelityKernelConfig | None = None,
) -> np.ndarray:
    """Compute ``k_Q(x, r) = |<phi(x)|phi(r)>|^2`` as a float32 matrix."""
    cfg = config or FidelityKernelConfig()
    x = _as_embedding_matrix(embeddings, cfg.feature_map.n_qubits)
    r = x if references is None else _as_embedding_matrix(references, cfg.feature_map.n_qubits)
    if cfg.backend == "statevector":
        kernel = exact_fidelity_kernel(x, r, feature_map=cfg.feature_map)
    elif cfg.backend == "shot":
        kernel = shot_fidelity_kernel(
            x,
            r,
            feature_map=cfg.feature_map,
            shots=cfg.shots or 1024,
            quantum_seed=cfg.quantum_seed,
        )
    else:
        msg = f"unknown kernel backend: {cfg.backend!r}"
        raise ValueError(msg)
    if references is None or (x.shape == r.shape and np.array_equal(x, r)):
        np.fill_diagonal(kernel, 1.0)
    return kernel.astype(np.float32, copy=False)


def exact_fidelity_kernel(
    embeddings: np.ndarray,
    references: np.ndarray | None = None,
    *,
    feature_map: FidelityZZFeatureMapConfig | None = None,
) -> np.ndarray:
    """Evaluate the exact statevector Fidelity-ZZ kernel."""
    fmap = feature_map or FidelityZZFeatureMapConfig()
    x = _as_embedding_matrix(embeddings, fmap.n_qubits)
    r = x if references is None else _as_embedding_matrix(references, fmap.n_qubits)
    x_states = np.vstack([fidelity_zz_statevector(row, fmap) for row in x])
    r_states = x_states if references is None else np.vstack([fidelity_zz_statevector(row, fmap) for row in r])
    overlaps = x_states @ np.conjugate(r_states.T)
    kernel = np.abs(overlaps) ** 2
    kernel = np.clip(kernel.real, 0.0, 1.0).astype(np.float32)
    if references is None or (x.shape == r.shape and np.array_equal(x, r)):
        np.fill_diagonal(kernel, 1.0)
    return kernel


def shot_fidelity_kernel(
    embeddings: np.ndarray,
    references: np.ndarray | None = None,
    *,
    feature_map: FidelityZZFeatureMapConfig | None = None,
    shots: int = 1024,
    quantum_seed: int | None = None,
) -> np.ndarray:
    """Estimate the compute-uncompute kernel from all-zero counts."""
    if shots <= 0:
        msg = "shots must be positive"
        raise ValueError(msg)
    exact = exact_fidelity_kernel(embeddings, references, feature_map=feature_map)
    rng = np.random.default_rng(quantum_seed)
    counts = rng.binomial(int(shots), np.clip(exact.astype(np.float64), 0.0, 1.0))
    estimate = np.clip(counts.astype(np.float64) / float(shots), 0.0, 1.0).astype(np.float32)
    x = _as_embedding_matrix(embeddings, (feature_map or FidelityZZFeatureMapConfig()).n_qubits)
    if references is None:
        np.fill_diagonal(estimate, 1.0)
    else:
        r = _as_embedding_matrix(references, (feature_map or FidelityZZFeatureMapConfig()).n_qubits)
        if x.shape == r.shape and np.array_equal(x, r):
            np.fill_diagonal(estimate, 1.0)
    return estimate


def compute_uncompute_zero_probability(
    embedding: np.ndarray,
    reference: np.ndarray,
    *,
    feature_map: FidelityZZFeatureMapConfig | None = None,
) -> float:
    """Return the ideal all-zero probability after ``U(r)^dagger U(x)``."""
    fmap = feature_map or FidelityZZFeatureMapConfig()
    x_state = fidelity_zz_statevector(embedding, fmap)
    r_state = fidelity_zz_statevector(reference, fmap)
    return float(np.clip(np.abs(np.vdot(r_state, x_state)) ** 2, 0.0, 1.0))


def fidelity_zz_statevector(
    embedding: np.ndarray,
    feature_map: FidelityZZFeatureMapConfig | None = None,
) -> np.ndarray:
    """Return the statevector for a diagonal Fidelity-ZZ map."""
    fmap = feature_map or FidelityZZFeatureMapConfig()
    theta = map_angles(embedding, fmap).reshape(-1)
    n_qubits = fmap.n_qubits
    dim = 1 << n_qubits
    basis = np.arange(dim, dtype=np.uint32)
    state = np.full(dim, 1.0 / np.sqrt(dim), dtype=np.complex128)
    signs = np.empty((n_qubits, dim), dtype=np.float64)
    for qubit in range(n_qubits):
        bits = (basis >> (n_qubits - qubit - 1)) & 1
        signs[qubit] = 1.0 - 2.0 * bits.astype(np.float64)
    pair_indices = linear_entanglement_pairs(n_qubits)
    for _ in range(fmap.reps):
        phase = np.zeros(dim, dtype=np.float64)
        for qubit in range(n_qubits):
            phase += theta[qubit] * signs[qubit]
        for left, right in pair_indices:
            phase += fmap.gamma * theta[left] * theta[right] * signs[left] * signs[right]
        state *= np.exp(0.5j * phase)
    norm = np.linalg.norm(state)
    if norm == 0.0 or not np.isfinite(norm):
        msg = "invalid zero-norm Fidelity-ZZ state"
        raise ValueError(msg)
    return state / norm


def _as_embedding_matrix(values: np.ndarray, n_qubits: int) -> np.ndarray:
    x = np.asarray(values, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != n_qubits:
        msg = f"embeddings must have shape [n, {n_qubits}]"
        raise ValueError(msg)
    if not np.isfinite(x).all():
        msg = "embeddings contain NaN or inf values"
        raise ValueError(msg)
    return x

