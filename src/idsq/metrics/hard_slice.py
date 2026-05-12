"""Protocol-compliant hard-slice definitions."""

from __future__ import annotations

import numpy as np

from idsq.gates.ids_fn import IDSFNGate
from idsq.gates.low_margin import LowMarginGate


def low_margin_hard_slice(
    probabilities: np.ndarray | list[float],
    tau_linear: float,
    gate: LowMarginGate,
) -> np.ndarray:
    """Define the low-margin hard slice from the frozen delta gate only."""
    return gate.apply(probabilities, tau_linear)


def ids_fn_hard_slice(
    probabilities: np.ndarray | list[float],
    tau_linear: float,
    gate: IDSFNGate,
) -> np.ndarray:
    """Define the IDS-FN hard slice from the frozen risk threshold only."""
    return gate.apply(probabilities, tau_linear)


def hard_slice_rate(mask: np.ndarray | list[bool]) -> float:
    """Return invocation/slice rate for diagnostics."""
    arr = np.asarray(mask, dtype=bool).reshape(-1)
    return float(np.mean(arr)) if arr.size else 0.0

