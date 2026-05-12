"""Dataset column contracts loaded from ``configs/data_schema.yaml``."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import pandas as pd
import yaml

from idsq.utils.paths import repo_root


class DataSchemaError(ValueError):
    """Raised when the data schema file is missing required keys or types."""


@dataclass(frozen=True)
class NSLKDDSchema:
    """NSL-KDD: 41 features, ``attack_subtype`` target, ``difficulty`` metadata, three categorical symbols."""

    feature_columns: tuple[str, ...]
    target_column: str
    metadata_columns: tuple[str, ...]
    categorical_columns: tuple[str, ...]
    expected_column_count: int


@dataclass(frozen=True)
class UNSWNB15Schema:
    """UNSW-NB15: standard CSV layout, ``label`` target, ``attack_cat`` metadata, proto/service/state categorical."""

    columns: tuple[str, ...]
    target_column: str
    metadata_columns: tuple[str, ...]
    categorical_columns: tuple[str, ...]

    @property
    def feature_columns(self) -> tuple[str, ...]:
        skip = {self.target_column, *self.metadata_columns}
        return tuple(c for c in self.columns if c not in skip)


@dataclass(frozen=True)
class CICIDS2017Schema:
    """CICIDS 2017 MachineLearningCSV (ISCX): numeric flow features, ``Label`` target, no raw categoricals."""

    columns: tuple[str, ...]
    target_column: str
    metadata_columns: tuple[str, ...]
    categorical_columns: tuple[str, ...]

    @property
    def feature_columns(self) -> tuple[str, ...]:
        skip = {self.target_column, *self.metadata_columns}
        return tuple(c for c in self.columns if c not in skip)


@dataclass(frozen=True)
class DataSchemaBundle:
    """Resolved column roles for supported IDS corpora."""

    version: str
    nsl_kdd: NSLKDDSchema
    unsw_nb15: UNSWNB15Schema
    cicids_2017: CICIDS2017Schema


def _as_str_tuple(val: Any, *, ctx: str) -> tuple[str, ...]:
    if not isinstance(val, list) or not all(isinstance(x, str) for x in val):
        msg = f"{ctx} must be a list of strings"
        raise DataSchemaError(msg)
    return tuple(val)


def _require_positive_int(val: Any, *, ctx: str) -> int:
    if not isinstance(val, int) or isinstance(val, bool) or val < 1:
        msg = f"{ctx} must be a positive integer"
        raise DataSchemaError(msg)
    return val


def load_data_schema(path: Path | None = None) -> DataSchemaBundle:
    """
    Load ``DataSchemaBundle`` from YAML.

    If *path* is omitted, ``<repo_root>/configs/data_schema.yaml`` is used.
    """
    p = path if path is not None else repo_root() / "configs" / "data_schema.yaml"
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        msg = f"Data schema must be a mapping: {p}"
        raise DataSchemaError(msg)

    version = raw.get("version")
    if not isinstance(version, str) or not version.strip():
        msg = f"Missing string 'version' in {p}"
        raise DataSchemaError(msg)

    nk = raw.get("nsl_kdd")
    uw = raw.get("unsw_nb15")
    cic = raw.get("cicids_2017")
    if not isinstance(nk, dict) or not isinstance(uw, dict) or not isinstance(cic, dict):
        msg = f"Missing 'nsl_kdd' / 'unsw_nb15' / 'cicids_2017' objects in {p}"
        raise DataSchemaError(msg)

    nk_target = nk.get("target_column")
    uw_target = uw.get("target_column")
    cic_target = cic.get("target_column")
    if not isinstance(nk_target, str) or not isinstance(uw_target, str) or not isinstance(cic_target, str):
        msg = f"Invalid target_column in {p}"
        raise DataSchemaError(msg)

    nsl = NSLKDDSchema(
        feature_columns=_as_str_tuple(nk.get("feature_columns"), ctx="nsl_kdd.feature_columns"),
        target_column=nk_target,
        metadata_columns=_as_str_tuple(nk.get("metadata_columns"), ctx="nsl_kdd.metadata_columns"),
        categorical_columns=_as_str_tuple(nk.get("categorical_columns"), ctx="nsl_kdd.categorical_columns"),
        expected_column_count=_require_positive_int(nk.get("expected_column_count"), ctx="nsl_kdd.expected_column_count"),
    )

    unsw = UNSWNB15Schema(
        columns=_as_str_tuple(uw.get("columns"), ctx="unsw_nb15.columns"),
        target_column=uw_target,
        metadata_columns=_as_str_tuple(uw.get("metadata_columns"), ctx="unsw_nb15.metadata_columns"),
        categorical_columns=_as_str_tuple(uw.get("categorical_columns"), ctx="unsw_nb15.categorical_columns"),
    )

    cicids = CICIDS2017Schema(
        columns=_as_str_tuple(cic.get("columns"), ctx="cicids_2017.columns"),
        target_column=cic_target,
        metadata_columns=_as_str_tuple(cic.get("metadata_columns"), ctx="cicids_2017.metadata_columns"),
        categorical_columns=_as_str_tuple(cic.get("categorical_columns"), ctx="cicids_2017.categorical_columns"),
    )

    _validate_internal_consistency(nsl, unsw, cicids, path=p)

    return DataSchemaBundle(version=version.strip(), nsl_kdd=nsl, unsw_nb15=unsw, cicids_2017=cicids)


def _validate_internal_consistency(
    nsl: NSLKDDSchema,
    unsw: UNSWNB15Schema,
    cicids: CICIDS2017Schema,
    *,
    path: Path,
) -> None:
    if len(nsl.feature_columns) != 41:
        msg = f"NSL-KDD requires 41 feature columns, got {len(nsl.feature_columns)} ({path})"
        raise DataSchemaError(msg)
    if set(nsl.categorical_columns) - set(nsl.feature_columns):
        msg = f"NSL-KDD categorical columns must be a subset of feature columns ({path})"
        raise DataSchemaError(msg)
    if nsl.target_column in nsl.feature_columns:
        msg = f"NSL-KDD target must not appear in feature columns ({path})"
        raise DataSchemaError(msg)

    if unsw.target_column not in unsw.columns:
        msg = f"UNSW target {unsw.target_column!r} not in columns list ({path})"
        raise DataSchemaError(msg)
    for m in unsw.metadata_columns:
        if m not in unsw.columns:
            msg = f"UNSW metadata {m!r} not in columns list ({path})"
            raise DataSchemaError(msg)
    if set(unsw.categorical_columns) - set(unsw.feature_columns):
        msg = f"UNSW categorical columns must be among modeling features ({path})"
        raise DataSchemaError(msg)

    if cicids.target_column not in cicids.columns:
        msg = f"CICIDS target {cicids.target_column!r} not in columns list ({path})"
        raise DataSchemaError(msg)
    for m in cicids.metadata_columns:
        if m not in cicids.columns:
            msg = f"CICIDS metadata {m!r} not in columns list ({path})"
            raise DataSchemaError(msg)
    if set(cicids.categorical_columns) - set(cicids.feature_columns):
        msg = f"CICIDS categorical columns must be among modeling features ({path})"
        raise DataSchemaError(msg)


def validate_nsl_kdd_first_row_width(path: Path, schema: NSLKDDSchema | None = None) -> None:
    """
    Validate that the first row of a headerless NSL-KDD file splits to ``expected_column_count`` fields.

    Reads only the first physical line (no full-file load).
    """
    sch = schema or load_data_schema().nsl_kdd
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        try:
            row = next(reader)
        except StopIteration as exc:
            msg = f"Empty NSL-KDD file: {path}"
            raise DataSchemaError(msg) from exc
    if len(row) != sch.expected_column_count:
        msg = (
            f"NSL-KDD row width mismatch for {path}: expected {sch.expected_column_count} fields, got {len(row)}"
        )
        raise DataSchemaError(msg)


def validate_unsw_nb15_header(path: Path, schema: UNSWNB15Schema | None = None) -> None:
    """
    Validate that the CSV header matches the canonical column list (order-sensitive).

    Reads only the first row (no full dataset load).
    """
    sch = schema or load_data_schema().unsw_nb15
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        try:
            header = next(reader)
        except StopIteration as exc:
            msg = f"Empty UNSW-NB15 file: {path}"
            raise DataSchemaError(msg) from exc
    if header != list(sch.columns):
        msg = f"UNSW-NB15 header mismatch for {path}"
        raise DataSchemaError(msg)


def validate_cicids_2017_header(path: Path, schema: CICIDS2017Schema | None = None) -> None:
    """
    Validate that the CSV header matches the canonical column list (order-sensitive).

    Uses ``pandas.read_csv(..., nrows=0)`` so duplicate header cells match the loader:
    official exports repeat ``Fwd Header Length`` twice; pandas exposes the second as
    ``Fwd Header Length.1``, which is what ``configs/data_schema.yaml`` lists.

    Leading / trailing whitespace on raw header cells is stripped before comparison.
    """
    sch = schema if schema is not None else load_data_schema().cicids_2017
    try:
        df0 = pd.read_csv(path, nrows=0)
    except pd.errors.EmptyDataError as exc:
        msg = f"Empty CICIDS 2017 file: {path}"
        raise DataSchemaError(msg) from exc
    stripped = [str(c).strip() for c in df0.columns]
    if stripped != list(sch.columns):
        msg = f"CICIDS 2017 header mismatch for {path}"
        raise DataSchemaError(msg)


def dataset_kind_for_path(path: Path) -> Literal["nsl_kdd", "unsw_nb15", "cicids_2017"] | None:
    """Infer dataset kind from filename heuristics (for diagnostics only)."""
    name = path.name.lower()
    parts_lower = str(path).lower()
    if "kdd" in name and name.endswith(".txt"):
        return "nsl_kdd"
    if "unsw" in name and name.endswith(".csv"):
        return "unsw_nb15"
    if "cicids" in parts_lower or "iscx" in name:
        return "cicids_2017"
    return None


def validate_dataset_file_schema(
    path: Path,
    kind: Literal["nsl_kdd", "unsw_nb15", "cicids_2017"],
    schema: DataSchemaBundle | None = None,
) -> None:
    """Dispatch first-row / width validation without loading the full dataset."""
    bundle = schema or load_data_schema()
    if kind == "nsl_kdd":
        validate_nsl_kdd_first_row_width(path, bundle.nsl_kdd)
    elif kind == "unsw_nb15":
        validate_unsw_nb15_header(path, bundle.unsw_nb15)
    elif kind == "cicids_2017":
        validate_cicids_2017_header(path, bundle.cicids_2017)
    else:
        msg = f"Unknown dataset kind: {kind!r}"
        raise ValueError(msg)
