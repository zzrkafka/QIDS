"""Experiment and model naming registry."""

from __future__ import annotations

from dataclasses import dataclass


QLSH_MAIN_KERNEL = "fidelity_zz_main"
QLSH_MAIN_M = 256
QLSH_MAIN_RATES: tuple[float, ...] = (0.10, 0.20, 0.30)


@dataclass(frozen=True)
class ModelRegistryEntry:
    """Canonical model name plus human-facing alias metadata."""

    canonical_name: str
    alias: str
    gate: str
    reference: str
    kernel: str
    M: int
    rho: float


def canonical_gated_qlsh_name(
    *,
    gate: str,
    reference: str,
    kernel: str = QLSH_MAIN_KERNEL,
    M: int = QLSH_MAIN_M,
    rho: float,
) -> str:
    """Return the expanded Phase 7 gated QLSH artifact/model name."""

    return (
        f"GatedQLSH__gate={gate}__ref={reference}__kernel={kernel}"
        f"__M={int(M)}__rho={float(rho):.2f}"
    )


def default_phase7_qlsh_registry(
    *,
    kernel: str = QLSH_MAIN_KERNEL,
    M: int = QLSH_MAIN_M,
    rates: tuple[float, ...] = QLSH_MAIN_RATES,
) -> tuple[ModelRegistryEntry, ...]:
    """Return default Phase 7 QLSH main registry entries."""

    variants = (
        ("Random-Gated-QLSH", "Random", "random_stratified"),
        ("KMeans-Gated-QLSH", "KMeans", "kmeans_balanced"),
        ("LowMargin-Gated-QLSH", "LowMargin", "random_stratified"),
        ("IDS-FN-Gated-QLSH", "IDS-FN", "random_stratified"),
        ("IDSRef-Gated-QLSH", "IDSRef", "ids_aware"),
    )
    entries: list[ModelRegistryEntry] = []
    for alias_base, gate, reference in variants:
        for rho in rates:
            entries.append(
                ModelRegistryEntry(
                    canonical_name=canonical_gated_qlsh_name(
                        gate=gate,
                        reference=reference,
                        kernel=kernel,
                        M=M,
                        rho=float(rho),
                    ),
                    alias=f"{alias_base}@rho={float(rho):.2f}",
                    gate=gate,
                    reference=reference,
                    kernel=kernel,
                    M=int(M),
                    rho=float(rho),
                )
            )
    return tuple(entries)


def phase7_qlsh_alias_mapping(
    *,
    kernel: str = QLSH_MAIN_KERNEL,
    M: int = QLSH_MAIN_M,
    rates: tuple[float, ...] = QLSH_MAIN_RATES,
) -> dict[str, str]:
    """Map public aliases to canonical expanded artifact names."""

    return {
        entry.alias: entry.canonical_name
        for entry in default_phase7_qlsh_registry(kernel=kernel, M=M, rates=rates)
    }

