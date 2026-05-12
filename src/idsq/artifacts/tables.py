"""Protocol-table CSV writers with provenance footer and JSON sidecar.

Every table footer (and JSON sidecar) embeds the run-level provenance bundle
required by Protocol v3.1: ``run_id``, ``dataset_hash``, ``preprocessing_hash``,
``encoder_checkpoint_hash``, ``model_config_hash``, and the seed tuple.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

# ---------------------------------------------------------------------------
# Protocol table identifiers (15 best-effort artifacts)
# ---------------------------------------------------------------------------

PROTOCOL_TABLE_IDS: tuple[str, ...] = (
    "T01_main_metrics",
    "T02_paired_diff",
    "T03_holm_corrected",
    "T04_mcnemar_pairwise",
    "T05_rare_intervals",
    "T06_correction_harm",
    "T07_cost_decomposition",
    "T08_kernel_concentration",
    "T09_geometric_difference",
    "T10_qlsh_rectangular",
    "T11_psd_repair",
    "T12_landmark_diagnostics",
    "T13_encoder_saturation",
    "T14_vqc_exact_to_shot",
    "T15_drift_subset",
)


# ---------------------------------------------------------------------------
# Provenance container
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TableMetadata:
    """Provenance bundle embedded in every protocol table footer/sidecar."""

    run_id: str
    dataset: str
    dataset_hash: str
    preprocessing_hash: str
    encoder_checkpoint_hash: str
    model_config_hash: str
    seed_tuple: tuple[int, ...]
    extra: Mapping[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "run_id": self.run_id,
            "dataset": self.dataset,
            "dataset_hash": self.dataset_hash,
            "preprocessing_hash": self.preprocessing_hash,
            "encoder_checkpoint_hash": self.encoder_checkpoint_hash,
            "model_config_hash": self.model_config_hash,
            "seed_tuple": list(self.seed_tuple),
        }
        if self.extra:
            out["extra"] = dict(self.extra)
        return out


# ---------------------------------------------------------------------------
# Writers
# ---------------------------------------------------------------------------


def _validate_table_id(table_id: str, *, strict: bool = False) -> None:
    if table_id in PROTOCOL_TABLE_IDS:
        return
    if strict:
        msg = (
            f"unknown table id {table_id!r}; allowed: {PROTOCOL_TABLE_IDS}"
        )
        raise ValueError(msg)


def _footer_lines(table_id: str, metadata: TableMetadata) -> list[str]:
    return [
        f"# table_id: {table_id}",
        f"# run_id: {metadata.run_id}",
        f"# dataset: {metadata.dataset}",
        f"# dataset_hash: {metadata.dataset_hash}",
        f"# preprocessing_hash: {metadata.preprocessing_hash}",
        f"# encoder_checkpoint_hash: {metadata.encoder_checkpoint_hash}",
        f"# model_config_hash: {metadata.model_config_hash}",
        f"# seed_tuple: {list(metadata.seed_tuple)}",
    ]


def write_protocol_table(
    path: Path,
    table_id: str,
    frame: pd.DataFrame,
    *,
    metadata: TableMetadata,
    description: str = "",
    extra: Mapping[str, Any] | None = None,
    strict: bool = False,
) -> tuple[Path, Path]:
    """Write a CSV with provenance footer plus JSON sidecar.

    Returns ``(csv_path, sidecar_path)``.

    Parameters
    ----------
    path
        Destination CSV path; parent directories are created.
    table_id
        One of :data:`PROTOCOL_TABLE_IDS`.  Set ``strict=True`` to refuse
        unknown ids (default: warn-only via no-op).
    frame
        Table content.  Must be a non-empty DataFrame (zero rows are allowed,
        but the column header is always written).
    metadata
        Provenance bundle (run_id, dataset hashes, seed tuple).
    description
        Free-text caption written into the JSON sidecar.
    extra
        Additional sidecar fields (merged after fixed keys).
    strict
        Raise ``ValueError`` for unknown ``table_id`` instead of silent accept.
    """
    _validate_table_id(table_id, strict=strict)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    body = frame.to_csv(index=False)
    if not body.endswith("\n"):
        body += "\n"
    footer = "\n".join(_footer_lines(table_id, metadata)) + "\n"
    path.write_text(body + footer, encoding="utf-8")

    sidecar = path.with_suffix(".json")
    payload: dict[str, Any] = {
        "table_id": table_id,
        "description": description,
        "n_rows": int(len(frame)),
        "n_columns": int(len(frame.columns)),
        "columns": list(frame.columns),
    }
    payload.update(metadata.as_dict())
    if extra:
        payload.update(dict(extra))
    sidecar.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, default=str)
        + "\n",
        encoding="utf-8",
    )
    return path, sidecar


def write_protocol_table_set(
    out_dir: Path,
    frames_by_id: Mapping[str, pd.DataFrame],
    *,
    metadata: TableMetadata,
    descriptions: Mapping[str, str] | None = None,
    suffix: str = ".csv",
    strict: bool = False,
) -> dict[str, tuple[Path, Path]]:
    """Best-effort writer for a batch of protocol tables.

    Tables not in *frames_by_id* are silently skipped (the caller is responsible
    for producing whatever frames are available).
    """
    out: dict[str, tuple[Path, Path]] = {}
    descs = dict(descriptions or {})
    for table_id, frame in frames_by_id.items():
        path = Path(out_dir) / f"{table_id}{suffix}"
        out[table_id] = write_protocol_table(
            path,
            table_id,
            frame,
            metadata=metadata,
            description=descs.get(table_id, ""),
            strict=strict,
        )
    return out


def parse_table_footer(csv_path: Path) -> dict[str, Any]:
    """Parse the trailing ``# key: value`` provenance footer of a written table."""
    lines = Path(csv_path).read_text(encoding="utf-8").splitlines()
    out: dict[str, Any] = {}
    for line in lines:
        if not line.startswith("# "):
            continue
        if ":" not in line:
            continue
        key, _, value = line[2:].partition(":")
        out[key.strip()] = value.strip()
    return out


__all__ = [
    "PROTOCOL_TABLE_IDS",
    "TableMetadata",
    "parse_table_footer",
    "write_protocol_table",
    "write_protocol_table_set",
]
