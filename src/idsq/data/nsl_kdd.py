"""NSL-KDD ingest helpers.

Public API
----------
- :func:`load_attack_family_map` — load subtype→family dict from YAML.
- :func:`load_nsl_kdd` — read a headerless ``.txt`` file and return a
  :class:`~idsq.data.frame.DatasetFrame`.
- :class:`NSLKDDSubtypeError` — raised in release mode on unknown subtypes.
- :data:`RARE_FAMILIES` — frozenset of rare/high-cost family names.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from idsq.data.frame import DatasetFrame
from idsq.data.schemas import NSLKDDSchema, load_data_schema
from idsq.utils.paths import repo_root

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

#: Families classified as rare and high misclassification-cost (IDS-FN gate).
RARE_FAMILIES: frozenset[str] = frozenset({"R2L", "U2R"})


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class NSLKDDSubtypeError(ValueError):
    """Raised in release mode when an unknown attack subtype is encountered."""


# ---------------------------------------------------------------------------
# Family map loader
# ---------------------------------------------------------------------------


def _default_family_map_path() -> Path:
    return repo_root() / "configs" / "nsl_kdd_attack_family_map.yaml"


def load_attack_family_map(path: Path | None = None) -> dict[str, str]:
    """Load the attack subtype → family mapping from YAML.

    Parameters
    ----------
    path:
        Override path for the YAML file.  If ``None``, uses
        ``<repo_root>/configs/nsl_kdd_attack_family_map.yaml``.

    Returns
    -------
    dict[str, str]
        Keys are normalized (lowercase, stripped) subtype strings.
        Values are canonical family names (e.g. ``"DoS"``, ``"R2L"``).
    """
    p = path if path is not None else _default_family_map_path()
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or "families" not in raw:
        msg = f"nsl_kdd_attack_family_map.yaml must contain a 'families' mapping: {p}"
        raise ValueError(msg)
    families = raw["families"]
    if not isinstance(families, dict):
        msg = f"'families' in {p} must be a mapping"
        raise ValueError(msg)
    return {str(k): str(v) for k, v in families.items()}


# ---------------------------------------------------------------------------
# Subtype normalization
# ---------------------------------------------------------------------------


def normalize_subtype(raw: str) -> str:
    """Normalize an attack subtype string.

    Applies the following transformations in order:

    1. Lowercase.
    2. Strip leading/trailing whitespace.
    3. Strip a single trailing period (common in some NSL-KDD file variants).

    Parameters
    ----------
    raw:
        Raw subtype string as read from file.

    Returns
    -------
    str
        Normalized subtype string.
    """
    return raw.lower().strip().rstrip(".")


# ---------------------------------------------------------------------------
# Column layout helper
# ---------------------------------------------------------------------------


def _ordered_columns(schema: NSLKDDSchema) -> list[str]:
    """Full column name list for a headerless NSL-KDD file.

    Order: 41 feature columns → ``attack_subtype`` → ``difficulty``.
    """
    return [*schema.feature_columns, schema.target_column, *schema.metadata_columns]


# ---------------------------------------------------------------------------
# Main reader
# ---------------------------------------------------------------------------


def load_nsl_kdd(
    path: Path,
    *,
    schema: NSLKDDSchema | None = None,
    family_map: dict[str, str] | None = None,
    family_map_path: Path | None = None,
    release: bool = False,
    split_name: str | None = None,
) -> DatasetFrame:
    """Load a headerless NSL-KDD ``.txt`` file and return a :class:`~idsq.data.frame.DatasetFrame`.

    Parameters
    ----------
    path:
        Path to the NSL-KDD file (comma-separated, no header, 43 columns).
    schema:
        Pre-loaded :class:`~idsq.data.schemas.NSLKDDSchema`.  If ``None``,
        loaded from ``configs/data_schema.yaml``.
    family_map:
        Pre-loaded ``{normalized_subtype: family}`` dict.  If ``None``,
        loaded from ``configs/nsl_kdd_attack_family_map.yaml``
        (or *family_map_path* if given).
    family_map_path:
        Override path for the family map YAML; ignored when *family_map* is
        provided directly.
    release:
        When ``True``, encountering any unknown subtype raises
        :class:`NSLKDDSubtypeError` immediately.  When ``False``, emits a
        :class:`UserWarning` and sets ``attack_family`` to ``"Unknown"`` for
        affected rows.
    split_name:
        Human-readable identifier for this data split (e.g.
        ``"KDDTrain+"``, ``"KDDTest+_20Percent"``).  Defaults to the file
        stem.

    Returns
    -------
    DatasetFrame
        - ``X_raw``: 41 feature columns, string-typed as read from disk.
        - ``y``: ``int8`` binary label; ``0`` = normal, ``1`` = attack.
        - ``metadata``: columns ``attack_subtype``, ``attack_family``,
          ``is_rare`` (bool), ``difficulty`` (string).
        - ``row_ids``: 0-based :class:`pandas.RangeIndex`.
        - ``dataset``: ``"nsl_kdd"``.
        - ``split_name``: as provided or derived from file stem.
        - ``source_path``: resolved absolute path.

    Raises
    ------
    NSLKDDSubtypeError
        In release mode, if any row contains an unrecognized subtype.
    """
    sch = schema if schema is not None else load_data_schema().nsl_kdd
    fmap = (
        family_map
        if family_map is not None
        else load_attack_family_map(family_map_path)
    )
    sname = split_name if split_name is not None else path.stem

    col_names = _ordered_columns(sch)

    # Read as strings to avoid pandas dtype inference altering values.
    df = pd.read_csv(
        path,
        header=None,
        names=col_names,
        dtype=str,
        engine="python",
    )

    # ── Normalize attack subtypes ───────────────────────────────────────
    df["attack_subtype"] = df["attack_subtype"].apply(normalize_subtype)

    # ── Validate unknown subtypes ───────────────────────────────────────
    known: set[str] = set(fmap.keys())
    unknown_mask = ~df["attack_subtype"].isin(known)
    if unknown_mask.any():
        unknown_vals = sorted(df.loc[unknown_mask, "attack_subtype"].unique().tolist())
        msg = (
            f"Unknown NSL-KDD attack subtypes in {path}: {unknown_vals!r}. "
            "These rows will have attack_family='Unknown'."
        )
        if release:
            raise NSLKDDSubtypeError(msg)
        warnings.warn(msg, UserWarning, stacklevel=2)

    # ── Map attack family ───────────────────────────────────────────────
    attack_family: pd.Series = df["attack_subtype"].map(fmap).fillna("Unknown")

    # ── Binary label: 0 = normal, 1 = attack ───────────────────────────
    y_int8 = (df["attack_subtype"] != "normal").to_numpy(dtype=np.int8)

    # ── Rare / high-cost flag ───────────────────────────────────────────
    is_rare: pd.Series = attack_family.isin(RARE_FAMILIES)

    # ── Assemble outputs ────────────────────────────────────────────────
    n = len(df)
    row_ids = pd.RangeIndex(n)

    X_raw = df[list(sch.feature_columns)].copy()
    X_raw.index = row_ids

    meta = pd.DataFrame(
        {
            "attack_subtype": df["attack_subtype"].to_numpy(),
            "attack_family": attack_family.to_numpy(),
            "is_rare": is_rare.to_numpy(dtype=bool),
            "difficulty": df["difficulty"].to_numpy(),
        },
        index=row_ids,
    )

    return DatasetFrame(
        X_raw=X_raw,
        y=y_int8,
        metadata=meta,
        row_ids=row_ids,
        dataset="nsl_kdd",
        split_name=sname,
        source_path=path.resolve(),
    )
