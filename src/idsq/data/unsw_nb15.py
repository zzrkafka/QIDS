"""UNSW-NB15 ingest helpers.

Public API
----------
- :func:`load_unsw_nb15` — read a UNSW-NB15 CSV and return a
  :class:`~idsq.data.frame.DatasetFrame`.
- :func:`normalize_attack_cat` — normalize a single ``attack_cat`` string.
- :data:`RARE_CATEGORIES` — frozenset of rare/high-cost attack category names.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from idsq.data.frame import DatasetFrame
from idsq.data.schemas import UNSWNB15Schema, load_data_schema

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

#: Attack categories with elevated misclassification cost (IDS-FN gate).
#: Both "Backdoor" and "Backdoors" are included to handle minor naming
#: variations observed in released CSV files.
RARE_CATEGORIES: frozenset[str] = frozenset(
    {"Worms", "Shellcode", "Backdoors", "Backdoor", "Analysis"}
)


# ---------------------------------------------------------------------------
# attack_cat normalization
# ---------------------------------------------------------------------------


def normalize_attack_cat(val: object) -> str:
    """Normalize a single ``attack_cat`` cell value.

    Rules applied in order:

    1. If the value is ``None`` / NaN (pandas ``NA``, ``float('nan')``), return
       ``"Normal"``.
    2. Cast to string, strip leading/trailing whitespace.
    3. If the resulting string is empty, return ``"Normal"``.
    4. Otherwise return the stripped string as-is (case is preserved).

    Parameters
    ----------
    val:
        Raw cell value from ``pd.read_csv``; may be ``str``, ``float`` (NaN),
        or ``None``.

    Returns
    -------
    str
        Normalized category label, never empty.
    """
    if val is None:
        return "Normal"
    try:
        if pd.isna(val):  # type: ignore[arg-type]
            return "Normal"
    except (TypeError, ValueError):
        pass
    s = str(val).strip()
    return s if s else "Normal"


# ---------------------------------------------------------------------------
# Main reader
# ---------------------------------------------------------------------------


def load_unsw_nb15(
    path: Path,
    *,
    schema: UNSWNB15Schema | None = None,
    release: bool = False,  # noqa: ARG001  (reserved for future strict validation)
    split_name: str | None = None,
) -> DatasetFrame:
    """Load a UNSW-NB15 CSV file and return a :class:`~idsq.data.frame.DatasetFrame`.

    The file must have a header row matching the canonical column order defined
    in ``configs/data_schema.yaml``.

    Parameters
    ----------
    path:
        Path to the UNSW-NB15 ``.csv`` file (with header).
    schema:
        Pre-loaded :class:`~idsq.data.schemas.UNSWNB15Schema`.  If ``None``,
        loaded from ``configs/data_schema.yaml``.
    release:
        Reserved for future strict header / integrity validation.  Currently
        unused beyond column presence checking.
    split_name:
        Human-readable identifier for this data split (e.g.
        ``"UNSW_NB15_training-set"``).  Defaults to the file stem.

    Returns
    -------
    DatasetFrame
        - ``X_raw``: feature columns (all columns except ``label`` and
          ``attack_cat``), string-typed as read from disk.
        - ``y``: ``int8`` binary label from the ``label`` column;
          ``0`` = normal, ``1`` = attack.
        - ``metadata``: columns ``attack_cat`` (normalized string) and
          ``is_rare`` (bool).
        - ``row_ids``: 0-based :class:`pandas.RangeIndex`.
        - ``dataset``: ``"unsw_nb15"``.
        - ``split_name``: as provided or derived from file stem.
        - ``source_path``: resolved absolute path.

    Raises
    ------
    ValueError
        If required columns are absent from the CSV header.
    """
    sch = schema if schema is not None else load_data_schema().unsw_nb15
    sname = split_name if split_name is not None else path.stem

    # Read all columns as strings; avoid pandas dtype inference affecting values.
    df = pd.read_csv(path, dtype=str, engine="python")

    # ── Validate column presence ────────────────────────────────────────
    missing = [c for c in sch.columns if c not in df.columns]
    if missing:
        msg = f"UNSW-NB15 file {path} is missing required columns: {missing!r}"
        raise ValueError(msg)

    # ── Normalize attack_cat ────────────────────────────────────────────
    df["attack_cat"] = df["attack_cat"].apply(normalize_attack_cat)

    # ── Binary label ────────────────────────────────────────────────────
    y_int8 = pd.to_numeric(df[sch.target_column], errors="raise").to_numpy(
        dtype=np.int8
    )

    # ── Rare / high-cost flag ───────────────────────────────────────────
    is_rare: pd.Series = df["attack_cat"].isin(RARE_CATEGORIES)

    # ── Assemble outputs ────────────────────────────────────────────────
    n = len(df)
    row_ids = pd.RangeIndex(n)

    X_raw = df[list(sch.feature_columns)].copy()
    X_raw.index = row_ids

    meta = pd.DataFrame(
        {
            "attack_cat": df["attack_cat"].to_numpy(),
            "is_rare": is_rare.to_numpy(dtype=bool),
        },
        index=row_ids,
    )

    return DatasetFrame(
        X_raw=X_raw,
        y=y_int8,
        metadata=meta,
        row_ids=row_ids,
        dataset="unsw_nb15",
        split_name=sname,
        source_path=path.resolve(),
    )
