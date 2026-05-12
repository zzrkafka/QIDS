"""DatasetFrame: unified output container returned by all dataset readers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class DatasetFrame:
    """Loaded dataset with raw features, binary labels, metadata, and row identifiers.

    This is the canonical output type for all ``idsq.data`` readers.  Downstream
    pipeline stages (preprocessing, encoding, …) consume this object exclusively.

    Attributes
    ----------
    X_raw:
        Raw (un-preprocessed) feature matrix, shape ``(n_samples, n_features)``.
        Columns match the schema ``feature_columns`` list in declaration order.
        Values are *string-typed* as read from disk; callers must cast as needed.
    y:
        Binary label vector, ``dtype=int8``, shape ``(n_samples,)``.
        ``0`` = normal/benign, ``1`` = attack.
    metadata:
        Dataset-specific metadata columns.

        - NSL-KDD: ``attack_subtype``, ``attack_family``, ``is_rare``, ``difficulty``.
        - UNSW-NB15: ``attack_cat``, ``is_rare``.
    row_ids:
        0-based integer index aligned with ``X_raw`` and ``metadata`` rows.
        Preserves original file row order; use for cross-referencing predictions.
    dataset:
        Dataset identifier string (e.g. ``"nsl_kdd"``, ``"unsw_nb15"``, ``"cicids_2017"``).
    split_name:
        File-level split label (e.g. ``"KDDTrain+"``, ``"UNSW_NB15_training-set"``).
    source_path:
        Absolute path of the source file that was loaded.
    """

    X_raw: pd.DataFrame
    y: np.ndarray
    metadata: pd.DataFrame
    row_ids: pd.Index
    dataset: str
    split_name: str
    source_path: Path

    def __post_init__(self) -> None:
        if self.y.dtype != np.dtype("int8"):
            object.__setattr__(self, "y", self.y.astype(np.int8))

    # ------------------------------------------------------------------
    # Convenience properties
    # ------------------------------------------------------------------

    @property
    def n_samples(self) -> int:
        """Number of rows."""
        return len(self.X_raw)

    @property
    def n_features(self) -> int:
        """Number of raw feature columns."""
        return self.X_raw.shape[1]
