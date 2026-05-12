"""Protocol splits: stratified train/validation generation and no-leakage assertions.

Public API
----------
- :func:`load_split_config` — load :class:`SplitConfig` from YAML.
- :func:`generate_splits` — stratified 80/10/10 split of a train DatasetFrame.
- :class:`SplitBundle` — container for the three split index arrays.
- :class:`SplitIndices` — named index array for one partition.
- :class:`NoLeakageAssertion` — verifiable pipeline stage isolation.
- :class:`LeakageError` — raised on protocol violation.
- :class:`SeedBundle` — resolved seed configuration.
- :class:`SplitConfig` — resolved split configuration.

Protocol constraints
--------------------
- Official test files are **never** resampled; only ``train`` files are split.
- Stratification is always on the binary label (``y``).
- Every split choice (ratio, seed) must trace to a YAML config entry.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np
import yaml
from sklearn.model_selection import train_test_split

from idsq.data.frame import DatasetFrame
from idsq.utils.paths import repo_root

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class LeakageError(AssertionError):
    """Raised when a pipeline stage uses data outside its allowed split.

    Inherits from :class:`AssertionError` so that it can be caught by generic
    assertion handlers while still carrying a descriptive message.
    """


# ---------------------------------------------------------------------------
# Configuration dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SeedBundle:
    """Resolved random seeds from ``configs/splits.yaml``.

    Attributes
    ----------
    main_split_seed:
        Canonical seed for the single reported 80/10/10 split.
    primary_paired_seeds:
        Three seeds for paired robustness / variance estimation.
    extra_classical_seeds:
        Two additional seeds for extended classical-head ablations.
    """

    main_split_seed: int
    primary_paired_seeds: tuple[int, ...]
    extra_classical_seeds: tuple[int, ...]


@dataclass(frozen=True)
class SplitConfig:
    """Resolved split ratios and seeds.

    Attributes
    ----------
    train_model_ratio:
        Fraction of the train file reserved for model/preprocessor fitting.
    validation_select_ratio:
        Fraction reserved for hyperparameter / early-stopping selection.
    validation_calibration_threshold_ratio:
        Fraction reserved for calibrator fit and threshold selection.
    seeds:
        Resolved :class:`SeedBundle`.
    """

    train_model_ratio: float
    validation_select_ratio: float
    validation_calibration_threshold_ratio: float
    seeds: SeedBundle


# ---------------------------------------------------------------------------
# Split result containers
# ---------------------------------------------------------------------------


@dataclass
class SplitIndices:
    """0-based row positions within the source :class:`~idsq.data.frame.DatasetFrame`
    for one named partition.

    Attributes
    ----------
    name:
        Protocol-standard partition name:
        ``"train_model"``, ``"validation_select"``, or
        ``"validation_calibration_threshold"``.
    indices:
        Sorted ``int64`` array of row positions into the source DatasetFrame.
        Use ``frame.X_raw.iloc[split.indices]`` to select the data.
    """

    name: str
    indices: np.ndarray  # int64, sorted, 0-based

    @property
    def row_ids(self) -> np.ndarray:
        """Row IDs from the source DatasetFrame (equal to ``indices`` for 0-based frames)."""
        return self.indices

    def __len__(self) -> int:
        return len(self.indices)


@dataclass
class SplitBundle:
    """Three-way stratified split of the official train file.

    All index arrays are 0-based positions into the source
    :class:`~idsq.data.frame.DatasetFrame` that was passed to
    :func:`generate_splits`.

    The three partitions are **disjoint** and together cover every row of the
    source frame.

    Attributes
    ----------
    train_model:
        80 % of the source frame; used for fitting preprocessing, encoder,
        linear detector, and landmarks.
    validation_select:
        10 % of the source frame; used for hyperparameter selection and
        encoder early stopping.
    validation_calibration_threshold:
        10 % of the source frame; used for calibrator fit, threshold
        selection, and gate tuning.
    seed:
        Random seed actually used to produce this split.
    source_n:
        Total number of rows in the source DatasetFrame.
    """

    train_model: SplitIndices
    validation_select: SplitIndices
    validation_calibration_threshold: SplitIndices
    seed: int
    source_n: int


# ---------------------------------------------------------------------------
# Config loader
# ---------------------------------------------------------------------------


def _default_splits_config_path() -> Path:
    return repo_root() / "configs" / "splits.yaml"


def load_split_config(path: Path | None = None) -> SplitConfig:
    """Load :class:`SplitConfig` from YAML.

    Parameters
    ----------
    path:
        Override path for ``splits.yaml``.  If ``None``, uses
        ``<repo_root>/configs/splits.yaml``.

    Returns
    -------
    SplitConfig
    """
    p = path if path is not None else _default_splits_config_path()
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        msg = f"splits.yaml must be a YAML mapping: {p}"
        raise ValueError(msg)

    ratios = raw.get("ratios")
    seeds_raw = raw.get("seeds")
    if not isinstance(ratios, dict) or not isinstance(seeds_raw, dict):
        msg = f"splits.yaml must contain 'ratios' and 'seeds' mappings: {p}"
        raise ValueError(msg)

    seeds = SeedBundle(
        main_split_seed=int(seeds_raw["main_split_seed"]),
        primary_paired_seeds=tuple(int(s) for s in seeds_raw["primary_paired_seeds"]),
        extra_classical_seeds=tuple(int(s) for s in seeds_raw["extra_classical_seeds"]),
    )

    return SplitConfig(
        train_model_ratio=float(ratios["train_model"]),
        validation_select_ratio=float(ratios["validation_select"]),
        validation_calibration_threshold_ratio=float(
            ratios["validation_calibration_threshold"]
        ),
        seeds=seeds,
    )


# ---------------------------------------------------------------------------
# Split generation
# ---------------------------------------------------------------------------


def generate_splits(
    frame: DatasetFrame,
    *,
    config: SplitConfig | None = None,
    config_path: Path | None = None,
    seed: int | None = None,
) -> SplitBundle:
    """Stratified 80 / 10 / 10 split of a train :class:`~idsq.data.frame.DatasetFrame`.

    Implements the two-stage stratified split:

    1. Split all rows into ``train_model`` (80 %) and ``validation_total`` (20 %),
       stratified on the binary label ``y``.
    2. Split ``validation_total`` equally into ``validation_select`` (10 %) and
       ``validation_calibration_threshold`` (10 %), again stratified on ``y``.

    Parameters
    ----------
    frame:
        DatasetFrame loaded from the official **train** file.
        Must **not** be the test file (test is never resampled).
    config:
        Pre-loaded :class:`SplitConfig`.  If ``None``, loaded from
        ``configs/splits.yaml`` (or *config_path* if given).
    config_path:
        Override path for the config YAML; ignored when *config* is provided.
    seed:
        Random seed override.  If ``None``, uses
        ``config.seeds.main_split_seed``.

    Returns
    -------
    SplitBundle
        Disjoint index arrays for the three protocol partitions.
    """
    cfg = config if config is not None else load_split_config(config_path)
    rng_seed = seed if seed is not None else cfg.seeds.main_split_seed

    n = frame.n_samples
    all_indices = np.arange(n, dtype=np.int64)
    y = frame.y

    # ── Stage 1: train_model vs validation_total ───────────────────────
    val_total_ratio = (
        cfg.validation_select_ratio + cfg.validation_calibration_threshold_ratio
    )
    train_idx, val_total_idx = train_test_split(
        all_indices,
        test_size=val_total_ratio,
        stratify=y,
        random_state=rng_seed,
    )

    # ── Stage 2: validation_total → validation_select + validation_calibration_threshold
    # validation_total is split 50/50, so each half is 10% of the total.
    val_sel_idx, val_cal_idx = train_test_split(
        val_total_idx,
        test_size=0.5,
        stratify=y[val_total_idx],
        random_state=rng_seed,
    )

    return SplitBundle(
        train_model=SplitIndices(
            name="train_model",
            indices=np.sort(train_idx).astype(np.int64),
        ),
        validation_select=SplitIndices(
            name="validation_select",
            indices=np.sort(val_sel_idx).astype(np.int64),
        ),
        validation_calibration_threshold=SplitIndices(
            name="validation_calibration_threshold",
            indices=np.sort(val_cal_idx).astype(np.int64),
        ),
        seed=rng_seed,
        source_n=n,
    )


# ---------------------------------------------------------------------------
# No-leakage assertions
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NoLeakageAssertion:
    """Verifiable isolation guarantees for pipeline stages.

    Each method checks that a given set of row indices falls within the
    partition permitted for that stage.  On violation, :class:`LeakageError`
    is raised immediately.

    All row-index arguments are 0-based integer positions within the **train**
    :class:`~idsq.data.frame.DatasetFrame` (the same frame passed to
    :func:`generate_splits`).

    Use :meth:`from_bundle` to construct from a :class:`SplitBundle`.

    Allowed partition per stage
    ---------------------------
    - ``preprocessing_fit`` → ``train_model``
    - ``encoder_fit`` → ``train_model``
    - ``calibrator_fit`` → ``validation_calibration_threshold``
    - ``threshold_selection`` → ``validation_calibration_threshold``
    - ``landmark_selection`` → ``train_model``
    - ``test_isolation`` → must be empty (no test rows used in selection)
    """

    train_model_idx: frozenset[int]
    validation_select_idx: frozenset[int]
    validation_calibration_threshold_idx: frozenset[int]

    @classmethod
    def from_bundle(cls, bundle: SplitBundle) -> "NoLeakageAssertion":
        """Construct directly from a :class:`SplitBundle`."""
        return cls(
            train_model_idx=frozenset(
                int(i) for i in bundle.train_model.indices
            ),
            validation_select_idx=frozenset(
                int(i) for i in bundle.validation_select.indices
            ),
            validation_calibration_threshold_idx=frozenset(
                int(i) for i in bundle.validation_calibration_threshold.indices
            ),
        )

    # ------------------------------------------------------------------
    # Internal helper
    # ------------------------------------------------------------------

    def _assert_subset(
        self,
        stage: str,
        indices: np.ndarray | Sequence[int],
        allowed: frozenset[int],
        allowed_name: str,
    ) -> None:
        given: frozenset[int] = frozenset(int(i) for i in indices)
        leaked = given - allowed
        if leaked:
            n_leak = len(leaked)
            n_total = len(given)
            examples = sorted(leaked)[:5]
            msg = (
                f"Protocol leakage in '{stage}': {n_leak}/{n_total} row(s) "
                f"are not in the allowed partition '{allowed_name}'. "
                f"First leaked row IDs (up to 5): {examples}. "
                "All fit operations for this stage must use only the "
                f"'{allowed_name}' split."
            )
            raise LeakageError(msg)

    # ------------------------------------------------------------------
    # Stage-specific assertion methods
    # ------------------------------------------------------------------

    def assert_preprocessing_fit(
        self, indices: np.ndarray | Sequence[int]
    ) -> None:
        """Preprocessing fit must use only ``train_model`` rows.

        Raises :class:`LeakageError` if any index is outside ``train_model``.
        """
        self._assert_subset(
            "preprocessing_fit",
            indices,
            self.train_model_idx,
            "train_model",
        )

    def assert_encoder_fit(
        self, indices: np.ndarray | Sequence[int]
    ) -> None:
        """Encoder fit must use only ``train_model`` rows.

        Raises :class:`LeakageError` if any index is outside ``train_model``.
        """
        self._assert_subset(
            "encoder_fit",
            indices,
            self.train_model_idx,
            "train_model",
        )

    def assert_calibrator_fit(
        self, indices: np.ndarray | Sequence[int]
    ) -> None:
        """Calibrator fit must use only ``validation_calibration_threshold`` rows.

        Raises :class:`LeakageError` if any index is outside that partition.
        """
        self._assert_subset(
            "calibrator_fit",
            indices,
            self.validation_calibration_threshold_idx,
            "validation_calibration_threshold",
        )

    def assert_threshold_selection(
        self, indices: np.ndarray | Sequence[int]
    ) -> None:
        """Threshold selection must use only ``validation_calibration_threshold`` rows.

        Raises :class:`LeakageError` if any index is outside that partition.
        """
        self._assert_subset(
            "threshold_selection",
            indices,
            self.validation_calibration_threshold_idx,
            "validation_calibration_threshold",
        )

    def assert_landmark_selection(
        self, indices: np.ndarray | Sequence[int]
    ) -> None:
        """Landmark selection must use only ``train_model`` rows.

        Raises :class:`LeakageError` if any index is outside ``train_model``.
        """
        self._assert_subset(
            "landmark_selection",
            indices,
            self.train_model_idx,
            "train_model",
        )

    def assert_test_isolation(
        self, indices_from_test_used_in_selection: np.ndarray | Sequence[int]
    ) -> None:
        """Test rows must not appear in any fitting or selection stage.

        Parameters
        ----------
        indices_from_test_used_in_selection:
            Row positions from the **test** DatasetFrame that were used in any
            fitting, calibration, or selection operation.  Must be empty for
            protocol compliance.

        Raises :class:`LeakageError` if any test rows were used.
        """
        used = list(indices_from_test_used_in_selection)
        if used:
            n_leaked = len(used)
            examples = sorted(used)[:5]
            msg = (
                f"Test isolation violated: {n_leaked} test row(s) were used in "
                "a fitting or selection stage. Test data must remain unseen until "
                f"final evaluation. Example test row positions (up to 5): {examples}."
            )
            raise LeakageError(msg)
