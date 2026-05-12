"""Split diagnostics: per-partition counts, rare-class warnings, and test notes.

Public API
----------
- :func:`compute_train_split_diagnostics` — counts + rare warnings for train splits.
- :func:`compute_test_diagnostics` — descriptive counts for the test file.
- :class:`SplitCounts` — count summary for one partition.
- :class:`DiagnosticsReport` — aggregated report with warnings and notes.

Protocol thresholds
-------------------
- Validation split rare count < 10 → :class:`UserWarning` (actionable).
- Test split rare count < 30 → descriptive note only (not a warning).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np

from idsq.data.frame import DatasetFrame
from idsq.data.splits import SplitBundle, SplitIndices

# ---------------------------------------------------------------------------
# Protocol thresholds
# ---------------------------------------------------------------------------

#: Validation partitions with fewer rare samples than this emit a UserWarning.
VALIDATION_RARE_WARN_THRESHOLD: int = 10

#: Test partition with fewer rare samples than this produces a descriptive note.
TEST_RARE_NOTE_THRESHOLD: int = 30


# ---------------------------------------------------------------------------
# Report dataclasses
# ---------------------------------------------------------------------------


@dataclass
class SplitCounts:
    """Count summary for one named partition.

    Attributes
    ----------
    split_name:
        Protocol partition name (e.g. ``"train_model"``).
    n_total:
        Total number of rows in this partition.
    n_normal:
        Number of rows with binary label 0 (normal/benign).
    n_attack:
        Number of rows with binary label 1 (attack).
    n_rare:
        Number of rows belonging to a rare/high-cost class
        (``is_rare == True`` in the metadata, if the column exists).
    by_class:
        Count per family or category (e.g. ``{"DoS": 420, "R2L": 12}``).
        Keys come from *class_col* in the metadata DataFrame.
    """

    split_name: str
    n_total: int
    n_normal: int
    n_attack: int
    n_rare: int
    by_class: dict[str, int] = field(default_factory=dict)


@dataclass
class DiagnosticsReport:
    """Aggregated diagnostics for one or more partitions.

    Attributes
    ----------
    split_counts:
        One :class:`SplitCounts` per partition in declaration order.
    warnings:
        Human-readable warning messages that were emitted as
        :class:`UserWarning` during computation.
    notes:
        Descriptive-only messages (no warning raised), e.g. test rare count.
    """

    split_counts: list[SplitCounts] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _count_partition(
    name: str,
    indices: np.ndarray,
    frame: DatasetFrame,
    class_col: str,
) -> SplitCounts:
    """Build a :class:`SplitCounts` for ``frame`` rows at *indices*."""
    y_sub = frame.y[indices]
    meta_sub = frame.metadata.iloc[indices]

    n_total = int(len(indices))
    n_normal = int((y_sub == 0).sum())
    n_attack = int((y_sub == 1).sum())

    if "is_rare" in meta_sub.columns:
        n_rare = int(meta_sub["is_rare"].sum())
    else:
        n_rare = 0

    if class_col in meta_sub.columns:
        raw_counts = meta_sub[class_col].value_counts(sort=False)
        by_class: dict[str, int] = {
            str(k): int(v) for k, v in raw_counts.items()
        }
    else:
        by_class = {}

    return SplitCounts(
        split_name=name,
        n_total=n_total,
        n_normal=n_normal,
        n_attack=n_attack,
        n_rare=n_rare,
        by_class=by_class,
    )


# ---------------------------------------------------------------------------
# Public functions
# ---------------------------------------------------------------------------


def compute_train_split_diagnostics(
    bundle: SplitBundle,
    frame: DatasetFrame,
    class_col: str = "attack_family",
    *,
    emit_warnings: bool = True,
) -> DiagnosticsReport:
    """Compute per-partition counts for all three train/validation splits.

    Emits a :class:`UserWarning` for any validation partition whose rare-class
    count falls below :data:`VALIDATION_RARE_WARN_THRESHOLD` (10).

    Parameters
    ----------
    bundle:
        :class:`~idsq.data.splits.SplitBundle` generated from *frame*.
    frame:
        The same :class:`~idsq.data.frame.DatasetFrame` used to generate the
        bundle.
    class_col:
        Metadata column to use for class-level counts.
        Use ``"attack_family"`` for NSL-KDD and ``"attack_cat"`` for UNSW-NB15.
    emit_warnings:
        If ``True`` (default), emit :class:`UserWarning` for low rare counts.
        Set to ``False`` in tests that don't want side-effect warnings.

    Returns
    -------
    DiagnosticsReport
        ``split_counts`` contains one entry per partition in the order
        ``[train_model, validation_select, validation_calibration_threshold]``.
        ``warnings`` lists all messages that were emitted.
    """
    partitions: list[SplitIndices] = [
        bundle.train_model,
        bundle.validation_select,
        bundle.validation_calibration_threshold,
    ]

    counts = [
        _count_partition(sp.name, sp.indices, frame, class_col)
        for sp in partitions
    ]

    issued_warnings: list[str] = []

    for sc in counts:
        if sc.split_name.startswith("validation"):
            if sc.n_rare < VALIDATION_RARE_WARN_THRESHOLD:
                msg = (
                    f"Split '{sc.split_name}' contains only {sc.n_rare} rare-class "
                    f"sample(s) (protocol threshold: {VALIDATION_RARE_WARN_THRESHOLD}). "
                    "Calibration and gate diagnostics on rare classes may be unreliable."
                )
                if emit_warnings:
                    warnings.warn(msg, UserWarning, stacklevel=2)
                issued_warnings.append(msg)

    return DiagnosticsReport(split_counts=counts, warnings=issued_warnings)


def compute_test_diagnostics(
    test_frame: DatasetFrame,
    class_col: str = "attack_family",
) -> DiagnosticsReport:
    """Compute descriptive count diagnostics for the official test file.

    Unlike :func:`compute_train_split_diagnostics`, this function **never**
    raises a warning; rare-count observations are recorded as notes only.

    Parameters
    ----------
    test_frame:
        :class:`~idsq.data.frame.DatasetFrame` loaded from the official test
        file.  It is never resampled.
    class_col:
        Metadata column to use for class-level counts.

    Returns
    -------
    DiagnosticsReport
        ``split_counts`` has one entry named ``"test"``.
        ``notes`` may contain a low-rare-count observation.
    """
    all_indices = np.arange(len(test_frame.y), dtype=np.int64)
    test_counts = _count_partition("test", all_indices, test_frame, class_col)

    notes: list[str] = []
    if test_counts.n_rare < TEST_RARE_NOTE_THRESHOLD:
        notes.append(
            f"Test split has {test_counts.n_rare} rare-class sample(s) "
            f"(below descriptive threshold of {TEST_RARE_NOTE_THRESHOLD}). "
            "Rare-class test metrics should be interpreted with caution."
        )

    return DiagnosticsReport(split_counts=[test_counts], notes=notes)
