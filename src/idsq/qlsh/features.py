"""Rectangular QLSH feature construction from Fidelity-ZZ references."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from idsq.quantum.diagnostics import kernel_diagnostics
from idsq.quantum.feature_maps import FidelityZZFeatureMapConfig
from idsq.quantum.fidelity_kernel import FidelityKernelConfig, fidelity_kernel


@dataclass(frozen=True)
class QLSHFeatureConfig:
    """Execution config for rectangular ``z_Q(x)`` feature generation."""

    backend: str = "statevector"
    shots: int | None = 1024
    quantum_seed: int | None = None
    transpiler_seed: int | None = None
    kernel_variant: str = "fidelity_zz"
    feature_map: FidelityZZFeatureMapConfig = FidelityZZFeatureMapConfig()
    near_zero_threshold: float = 1e-6
    near_one_threshold: float = 1.0 - 1e-6


@dataclass(frozen=True)
class QLSHFeatureResult:
    """Rectangular QLSH features and diagnostics."""

    Z: np.ndarray
    diagnostics: dict[str, Any]


def build_qlsh_features(
    embeddings: np.ndarray,
    references: np.ndarray,
    *,
    config: QLSHFeatureConfig | None = None,
) -> QLSHFeatureResult:
    """Return ``z_Q(x) = [k_Q(x,r_1), ..., k_Q(x,r_M)]`` as ``[n, M]``.

    This function intentionally treats QLSH output as a rectangular feature
    matrix.  It never applies square-kernel PSD repair or symmetrization.
    """

    cfg = config or QLSHFeatureConfig()
    x = _as_embedding_matrix(embeddings, cfg.feature_map.n_qubits, name="embeddings")
    r = _as_embedding_matrix(references, cfg.feature_map.n_qubits, name="references")
    kernel_cfg = _kernel_config(cfg)
    z = fidelity_kernel(x, r, config=kernel_cfg).astype(np.float32, copy=False)
    if z.shape != (x.shape[0], r.shape[0]):
        msg = f"QLSH features must have shape {(x.shape[0], r.shape[0])}, got {z.shape}"
        raise ValueError(msg)
    return QLSHFeatureResult(Z=z, diagnostics=rectangular_feature_diagnostics(z, config=cfg))


def compute_reference_kernel_diagnostics(
    references: np.ndarray,
    *,
    labels: np.ndarray | None = None,
    config: QLSHFeatureConfig | None = None,
) -> dict[str, Any]:
    """Compute square ``K_RR`` diagnostics for selected references."""

    cfg = config or QLSHFeatureConfig()
    r = _as_embedding_matrix(references, cfg.feature_map.n_qubits, name="references")
    k_rr = fidelity_kernel(r, config=_kernel_config(cfg)).astype(np.float32, copy=False)
    out = kernel_diagnostics(k_rr, labels=labels)
    out["duplicate_reference_count"] = duplicate_reference_count(r)
    out["shape"] = [int(v) for v in k_rr.shape]
    return out


def rectangular_feature_diagnostics(
    Z: np.ndarray,
    *,
    config: QLSHFeatureConfig | None = None,
) -> dict[str, Any]:
    """Return protocol diagnostics for rectangular QLSH features."""

    cfg = config or QLSHFeatureConfig()
    z = _as_feature_matrix(Z)
    return {
        "shape": [int(v) for v in z.shape],
        "zq_mean": float(np.mean(z)) if z.size else 0.0,
        "zq_std": float(np.std(z)) if z.size else 0.0,
        "zq_min": float(np.min(z)) if z.size else 0.0,
        "zq_max": float(np.max(z)) if z.size else 0.0,
        "fraction_near_zero": float(np.mean(z <= float(cfg.near_zero_threshold))) if z.size else 0.0,
        "fraction_near_one": float(np.mean(z >= float(cfg.near_one_threshold))) if z.size else 0.0,
        "centered_Z_condition_number": centered_z_condition_number(z),
    }


def centered_z_condition_number(Z: np.ndarray) -> float | None:
    """Return condition number of column-centered ``Z`` when defined."""

    z = _as_feature_matrix(Z).astype(np.float64)
    if z.shape[0] == 0 or z.shape[1] == 0:
        return None
    centered = z - np.mean(z, axis=0, keepdims=True)
    if not np.any(centered):
        return float("inf")
    return float(np.linalg.cond(centered))


def duplicate_reference_count(references: np.ndarray, *, decimals: int = 8) -> int:
    """Count duplicate rounded reference embeddings."""

    r = np.asarray(references, dtype=np.float32)
    if r.ndim != 2:
        msg = "references must be a 2D matrix"
        raise ValueError(msg)
    rounded = np.round(r.astype(np.float64), decimals)
    unique = np.unique(rounded, axis=0)
    return int(r.shape[0] - unique.shape[0])


def center_rectangular_features(Z: np.ndarray) -> np.ndarray:
    """Column-center rectangular QLSH features for diagnostics."""

    z = _as_feature_matrix(Z).astype(np.float64)
    return z - np.mean(z, axis=0, keepdims=True)


def _kernel_config(config: QLSHFeatureConfig) -> FidelityKernelConfig:
    return FidelityKernelConfig(
        feature_map=config.feature_map,
        backend=config.backend,  # type: ignore[arg-type]
        shots=config.shots,
        quantum_seed=config.quantum_seed,
        transpiler_seed=config.transpiler_seed,
        kernel_variant=config.kernel_variant,
    )


def _as_embedding_matrix(values: np.ndarray, n_qubits: int, *, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != n_qubits:
        msg = f"{name} must have shape [n, {n_qubits}]"
        raise ValueError(msg)
    if not np.all(np.isfinite(arr)):
        msg = f"{name} contains NaN or inf values"
        raise ValueError(msg)
    return arr


def _as_feature_matrix(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    if arr.ndim != 2:
        msg = "QLSH features must be a 2D matrix"
        raise ValueError(msg)
    if not np.all(np.isfinite(arr)):
        msg = "QLSH features contain NaN or inf values"
        raise ValueError(msg)
    return arr

