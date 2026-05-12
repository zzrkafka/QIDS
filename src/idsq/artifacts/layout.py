"""Run directory layout (protocol v3.1)."""

from __future__ import annotations

from pathlib import Path

# Relative paths under ``runs/{run_id}/`` (directories only unless noted).
RUN_SUBDIRECTORIES: tuple[str, ...] = (
    "data/split_indices",
    "data/split_diagnostics",
    "preprocessing",
    "embeddings",
    "models/encoder",
    "models/linear",
    "models/classical_heads",
    "models/residual_heads",
    "models/qlsh_classifiers",
    "calibrators",
    "thresholds",
    "gates",
    "landmarks",
    "quantum_cache_index",
    "diagnostics/encoder_saturation",
    "diagnostics/landmark",
    "diagnostics/kernel_concentration",
    "diagnostics/rectangular_features",
    "diagnostics/psd_repair",
    "diagnostics/vqc_exact_to_shot",
    "predictions",
    "metrics",
    "tables",
    "figures",
    "logs",
)


def ensure_run_layout(run_root: Path) -> None:
    """Create the full artifact directory tree under *run_root*."""
    run_root.mkdir(parents=True, exist_ok=True)
    for rel in RUN_SUBDIRECTORIES:
        (run_root / rel).mkdir(parents=True, exist_ok=True)
