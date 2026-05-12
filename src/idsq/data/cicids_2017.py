"""CICIDS 2017 (MachineLearningCSV / ISCX) ingest helpers.

Public API
----------
- :func:`load_cicids_2017` — read one or more official CSV exports and return a
  :class:`~idsq.data.frame.DatasetFrame`.
- :data:`RARE_ATTACK_LABELS` — attack ``Label`` strings treated as rare /
  high-cost for IDS-aware landmarks (subset selection only).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from idsq.data.frame import DatasetFrame
from idsq.data.schemas import CICIDS2017Schema, load_data_schema

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

#: Rare / high-cost *multiclass* labels (exact strings as stored after CSV read).
#: Includes CICIDS ``Web Attack …`` rows where the separator character may be
#: corrupted to U+FFFD in released CSVs.
RARE_ATTACK_LABELS: frozenset[str] = frozenset(
    {
        "Heartbleed",
        "Infiltration",
        "FTP-Patator",
        "SSH-Patator",
        "Web Attack \ufffd Brute Force",
        "Web Attack \ufffd Sql Injection",
        "Web Attack \ufffd XSS",
    }
)


def normalize_cicids_label(val: object) -> str:
    """Normalize a ``Label`` cell: strip whitespace; empty → ``\"BENIGN\"``."""
    if val is None:
        return "BENIGN"
    try:
        if pd.isna(val):  # type: ignore[arg-type]
            return "BENIGN"
    except (TypeError, ValueError):
        pass
    s = str(val).strip()
    return s if s else "BENIGN"


def load_cicids_2017(
    paths: Sequence[Path],
    *,
    schema: CICIDS2017Schema | None = None,
    release: bool = False,  # noqa: ARG001  (reserved for strict manifest checks)
    split_name: str | None = None,
) -> DatasetFrame:
    """Load one or more CICIDS CSV files (same schema) into one :class:`~idsq.data.frame.DatasetFrame`.

    Column names are matched after stripping leading / trailing whitespace on the
    header row (official exports sometimes indent names). Rows from *paths* are
    concatenated in order.

    Parameters
    ----------
    paths:
        Ordered sequence of CSV paths sharing the canonical header defined in
        ``configs/data_schema.yaml`` (under ``cicids_2017``).
    schema:
        Pre-loaded :class:`~idsq.data.schemas.CICIDS2017Schema`.
    release:
        Reserved for strict integrity checks.
    split_name:
        Human-readable split identifier (e.g. ``\"cicids_2017_train_official\"``).
        Defaults to ``\"cicids_2017\"``.

    Returns
    -------
    DatasetFrame
        - ``X_raw``: feature columns only, read as strings (same convention as UNSW).
        - ``y``: binary ``int8`` from ``Label`` (``BENIGN`` → 0, else 1).
        - ``metadata``: ``attack_cat`` (multiclass label string) and ``is_rare``.
        - ``dataset``: ``\"cicids_2017\"``.
        - ``source_path``: resolved path of the **first** file in *paths*.

    Raises
    ------
    ValueError
        If *paths* is empty or required columns are missing.
    """
    if not paths:
        msg = "load_cicids_2017 requires at least one CSV path"
        raise ValueError(msg)

    sch = schema if schema is not None else load_data_schema().cicids_2017
    sname = split_name if split_name is not None else "cicids_2017"
    first = paths[0]

    frames: list[pd.DataFrame] = []
    for path in paths:
        df = pd.read_csv(path, dtype=str, engine="c")
        df.columns = df.columns.str.strip()
        missing = [c for c in sch.columns if c not in df.columns]
        if missing:
            msg = f"CICIDS 2017 file {path} is missing required columns: {missing!r}"
            raise ValueError(msg)
        frames.append(df)

    merged = pd.concat(frames, axis=0, ignore_index=True)
    n = len(merged)
    row_ids = pd.RangeIndex(n)

    labels_norm = merged[sch.target_column].map(normalize_cicids_label)
    benign = labels_norm.str.upper().eq("BENIGN")
    y_int8 = (~benign).astype("int8").to_numpy()

    is_rare = labels_norm.isin(RARE_ATTACK_LABELS)

    X_raw = merged[list(sch.feature_columns)].copy()
    X_raw.index = row_ids

    meta = pd.DataFrame(
        {
            "attack_cat": labels_norm.to_numpy(),
            "is_rare": is_rare.to_numpy(dtype=bool),
        },
        index=row_ids,
    )

    return DatasetFrame(
        X_raw=X_raw,
        y=y_int8,
        metadata=meta,
        row_ids=row_ids,
        dataset="cicids_2017",
        split_name=sname,
        source_path=first.resolve(),
    )
