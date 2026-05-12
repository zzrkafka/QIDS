"""Load and merge YAML configuration from ``configs/``."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

from idsq.config.hashing import hash_resolved_config


def load_yaml_file(path: Path) -> Any:
    """Parse a YAML file. Empty files are treated as an empty mapping."""
    text = path.read_text(encoding="utf-8")
    if not text.strip():
        return {}
    data = yaml.safe_load(text)
    if data is None:
        return {}
    return data


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """
    Deep-merge *override* into a copy of *base*.

    Mappings are merged recursively. Non-dict values (including lists) from
    *override* replace the corresponding value in *base*.
    """
    out: dict[str, Any] = dict(base)
    for key, val in override.items():
        sub_base = out.get(key)
        if isinstance(sub_base, dict) and isinstance(val, dict):
            out[key] = deep_merge(sub_base, val)
        else:
            out[key] = val
    return out


def discover_base_config_paths(configs_dir: Path) -> list[Path]:
    """
    Return sorted top-level ``*.yaml`` under *configs_dir* (non-recursive).

    Files directly under *configs_dir* are merged in lexicographic order, then
    the experiment override is applied last.
    """
    paths = sorted(configs_dir.glob("*.yaml"))
    return [p for p in paths if p.is_file()]


def resolve_config(
    configs_dir: Path,
    *,
    experiment_path: Path | None = None,
    base_paths: Sequence[Path | str] | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """
    Merge base YAML files, then optional experiment YAML.

    Returns the merged mapping and a list of absolute source paths in merge order.
    """
    if not configs_dir.is_dir():
        msg = f"configs_dir is not a directory: {configs_dir}"
        raise FileNotFoundError(msg)

    merged: dict[str, Any] = {}
    sources: list[str] = []

    bases: list[Path]
    if base_paths is not None:
        bases = [(configs_dir / Path(p)).resolve() if not Path(p).is_absolute() else Path(p).resolve() for p in base_paths]
    else:
        bases = [p.resolve() for p in discover_base_config_paths(configs_dir)]

    for p in bases:
        if not p.is_file():
            msg = f"Base config not found: {p}"
            raise FileNotFoundError(msg)
        doc = load_yaml_file(p)
        if not isinstance(doc, dict):
            msg = f"Base config must be a mapping at top level: {p}"
            raise TypeError(msg)
        merged = deep_merge(merged, doc)
        sources.append(str(p))

    if experiment_path is not None:
        exp = Path(experiment_path)
        if not exp.is_file():
            msg = f"Experiment config not found: {exp}"
            raise FileNotFoundError(msg)
        doc = load_yaml_file(exp)
        if not isinstance(doc, dict):
            msg = f"Experiment config must be a mapping at top level: {exp}"
            raise TypeError(msg)
        merged = deep_merge(merged, doc)
        sources.append(str(exp.resolve()))

    return merged, sources


def export_resolved_config(merged: Mapping[str, Any], dest: Path) -> None:
    """Write *merged* to *dest* as YAML with sorted keys (UTF-8)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    dumped = yaml.safe_dump(
        dict(merged),
        sort_keys=True,
        default_flow_style=False,
        allow_unicode=True,
    )
    dest.write_text(dumped, encoding="utf-8")


def load_resolved_config(path: Path | str) -> dict[str, Any]:
    """Load a previously exported resolved YAML config (e.g. under ``runs/<id>/``)."""
    p = Path(path)
    doc = load_yaml_file(p)
    if not isinstance(doc, dict):
        msg = f"Resolved config must be a mapping at top level: {p}"
        raise TypeError(msg)
    return doc


def resolve_export_hash(
    configs_dir: Path,
    resolved_path: Path,
    *,
    experiment_path: Path | None = None,
    base_paths: Sequence[Path | str] | None = None,
) -> tuple[dict[str, Any], str]:
    """
    Merge configs, write *resolved_path*, and return ``(merged, sha256_hex)``.

    The hash is computed from the merged dict (canonical JSON), not from the
    YAML file bytes, so it is stable for a given logical configuration.
    """
    merged, _sources = resolve_config(
        configs_dir,
        experiment_path=experiment_path,
        base_paths=base_paths,
    )
    export_resolved_config(merged, resolved_path)
    return merged, hash_resolved_config(merged)
