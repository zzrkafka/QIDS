"""Fidelity-ZZ feature maps for q=4 IDS embeddings."""

from __future__ import annotations

import importlib.metadata
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

AngleMapping = Literal["pi", "half_pi"]
Entanglement = Literal["linear"]


@dataclass(frozen=True)
class FidelityZZFeatureMapConfig:
    """Configuration for the protocol's Fidelity-ZZ feature map."""

    n_qubits: int = 6
    reps: int = 2
    entanglement: Entanglement = "linear"
    gamma: float = 1.0
    angle_mapping: AngleMapping = "pi"

    @property
    def name(self) -> str:
        return "Fidelity-ZZ"

    def metadata(self) -> dict[str, Any]:
        """Return JSON-serializable feature-map metadata."""
        return {
            "feature_map": self.name,
            "library": "qiskit",
            "library_version": qiskit_version(),
            "n_qubits": int(self.n_qubits),
            "reps": int(self.reps),
            "entanglement": self.entanglement,
            "gamma": float(self.gamma),
            "angle_mapping": self.angle_mapping,
        }


def qiskit_version() -> str:
    """Return the exact installed Qiskit version, or ``unavailable``."""
    try:
        return importlib.metadata.version("qiskit")
    except importlib.metadata.PackageNotFoundError:
        return "unavailable"


def map_angles(values: Sequence[float] | np.ndarray, config: FidelityZZFeatureMapConfig) -> np.ndarray:
    """Map q-dimensional normalized embeddings to feature-map angles."""
    x = np.asarray(values, dtype=np.float64)
    if x.ndim == 1:
        if x.shape[0] != config.n_qubits:
            msg = f"expected {config.n_qubits} features, got {x.shape[0]}"
            raise ValueError(msg)
    elif x.ndim == 2:
        if x.shape[1] != config.n_qubits:
            msg = f"expected matrix with {config.n_qubits} features, got {x.shape[1]}"
            raise ValueError(msg)
    else:
        msg = "feature values must be a vector or matrix"
        raise ValueError(msg)
    if not np.isfinite(x).all():
        msg = "feature values contain NaN or inf values"
        raise ValueError(msg)
    scale = np.pi if config.angle_mapping == "pi" else np.pi / 2.0
    if config.angle_mapping not in {"pi", "half_pi"}:
        msg = f"unknown angle mapping: {config.angle_mapping!r}"
        raise ValueError(msg)
    return scale * x


def linear_entanglement_pairs(n_qubits: int) -> tuple[tuple[int, int], ...]:
    """Return nearest-neighbor ZZ pairs for linear entanglement."""
    if n_qubits < 2:
        return ()
    return tuple((idx, idx + 1) for idx in range(n_qubits - 1))


def build_qiskit_zz_feature_map(config: FidelityZZFeatureMapConfig):
    """Build a Qiskit ``ZZFeatureMap`` when Qiskit is installed."""
    try:
        from qiskit.circuit.library import ZZFeatureMap
    except ImportError as exc:
        msg = "Qiskit is required to build the circuit representation"
        raise ImportError(msg) from exc
    return ZZFeatureMap(
        feature_dimension=config.n_qubits,
        reps=config.reps,
        entanglement=config.entanglement,
    )

