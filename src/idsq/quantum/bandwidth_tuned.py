"""Bandwidth-tuned Fidelity-ZZ kernel with gamma selected on validation_select."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score

from idsq.quantum.feature_maps import FidelityZZFeatureMapConfig
from idsq.qlsh.features import QLSHFeatureConfig, build_qlsh_features

# Protocol gamma grid: [π/4, π/2, π, 2π]
DEFAULT_BW_GAMMA_GRID: tuple[float, ...] = (
    math.pi / 4,
    math.pi / 2,
    math.pi,
    2.0 * math.pi,
)


@dataclass(frozen=True)
class BandwidthTunedZZConfig:
    """Configuration for bandwidth-tuned Fidelity-ZZ gamma selection."""

    gamma_grid: tuple[float, ...] = DEFAULT_BW_GAMMA_GRID
    base_feature_map: FidelityZZFeatureMapConfig = field(
        default_factory=FidelityZZFeatureMapConfig
    )
    backend: str = "statevector"
    shots: int | None = None
    quantum_seed: int | None = None


@dataclass(frozen=True)
class BandwidthGammaCandidate:
    """Validation-select AUPRC for one gamma candidate."""

    gamma: float
    validation_select_auprc: float


@dataclass(frozen=True)
class FitBandwidthResult:
    """Fitted bandwidth-tuned ZZ result with gamma selected on validation_select."""

    selected_gamma: float
    gamma_grid: tuple[float, ...]
    candidates: tuple[BandwidthGammaCandidate, ...]
    validation_select_rows: tuple[int, ...]
    selection_metric: str = "auprc"

    def metadata(self) -> dict[str, Any]:
        """Return JSON-serializable selection metadata."""
        return {
            "selected_gamma": float(self.selected_gamma),
            "gamma_grid": [float(g) for g in self.gamma_grid],
            "selection_metric": self.selection_metric,
            "candidates": [
                {
                    "gamma": float(c.gamma),
                    "validation_select_auprc": float(c.validation_select_auprc),
                }
                for c in self.candidates
            ],
            "n_validation_select_rows": len(self.validation_select_rows),
        }


def select_bandwidth_gamma(
    train_embeddings: np.ndarray,
    train_labels: np.ndarray,
    references: np.ndarray,
    val_select_embeddings: np.ndarray,
    val_select_labels: np.ndarray,
    val_select_rows: np.ndarray,
    *,
    config: BandwidthTunedZZConfig | None = None,
) -> FitBandwidthResult:
    """Select gamma by AUPRC on ``validation_select`` only (TRAIN-ONLY fit).

    For each gamma in the grid, QLSH features ``[val_select, M]`` are built
    against the training references.  The mean kernel similarity per row is
    used as a soft anomaly score.  The gamma yielding the highest AUPRC on
    ``validation_select`` is selected.

    Args:
        train_embeddings: ``[n_train, q]`` float32 training embeddings.
        train_labels:     ``[n_train]`` int8 binary labels (train_model).
        references:       ``[M, q]`` float32 landmark embeddings (train_model).
        val_select_embeddings: ``[n_val, q]`` float32 validation embeddings.
        val_select_labels:    ``[n_val]`` int8 binary labels (validation_select).
        val_select_rows:      row IDs for validation_select (metadata only).
        config:           Bandwidth-tuned config; uses defaults if *None*.

    Returns:
        :class:`FitBandwidthResult` with the selected gamma and diagnostics.
    """
    cfg = config or BandwidthTunedZZConfig()
    y_val = np.asarray(val_select_labels, dtype=np.int8).reshape(-1)

    candidates: list[BandwidthGammaCandidate] = []
    best_gamma = cfg.gamma_grid[0]
    best_auprc = -math.inf

    for gamma in cfg.gamma_grid:
        feature_map = _feature_map_with_gamma(cfg.base_feature_map, gamma)
        feature_cfg = QLSHFeatureConfig(
            backend=cfg.backend,
            shots=cfg.shots,
            quantum_seed=cfg.quantum_seed,
            kernel_variant=f"fidelity_zz_bw_g{gamma:.6f}",
            feature_map=feature_map,
        )
        val_result = build_qlsh_features(
            val_select_embeddings, references, config=feature_cfg
        )
        # Soft score: mean kernel similarity over references
        scores = val_result.Z.mean(axis=1).astype(np.float64)
        auprc = _safe_auprc(y_val, scores)
        candidates.append(BandwidthGammaCandidate(gamma=gamma, validation_select_auprc=auprc))
        if auprc > best_auprc:
            best_auprc = auprc
            best_gamma = gamma

    return FitBandwidthResult(
        selected_gamma=best_gamma,
        gamma_grid=cfg.gamma_grid,
        candidates=tuple(candidates),
        validation_select_rows=tuple(
            int(v) for v in np.asarray(val_select_rows).reshape(-1).tolist()
        ),
    )


def feature_map_for_bandwidth_result(
    result: FitBandwidthResult,
    base_feature_map: FidelityZZFeatureMapConfig | None = None,
) -> FidelityZZFeatureMapConfig:
    """Return the feature map with the selected bandwidth gamma."""
    base = base_feature_map or FidelityZZFeatureMapConfig()
    return _feature_map_with_gamma(base, result.selected_gamma)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _feature_map_with_gamma(
    base: FidelityZZFeatureMapConfig, gamma: float
) -> FidelityZZFeatureMapConfig:
    return FidelityZZFeatureMapConfig(
        n_qubits=base.n_qubits,
        reps=base.reps,
        entanglement=base.entanglement,
        gamma=float(gamma),
        angle_mapping=base.angle_mapping,
    )


def _safe_auprc(y: np.ndarray, scores: np.ndarray) -> float:
    if np.unique(y).size < 2:
        return 0.0
    return float(average_precision_score(y, scores))
