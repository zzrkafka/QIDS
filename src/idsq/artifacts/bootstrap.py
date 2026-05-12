"""Create a run directory with resolved config and metadata."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from idsq.artifacts.layout import ensure_run_layout
from idsq.artifacts.metadata import build_run_metadata, write_run_metadata
from idsq.config.loader import resolve_export_hash


def prepare_run_directory(
    run_root: Path,
    configs_dir: Path,
    *,
    run_id: str | None = None,
    experiment_yaml: Path | str | None = None,
    base_paths: Sequence[Path | str] | None = None,
    release_mode: bool = True,
    repo: Path | None = None,
) -> tuple[dict[str, Any], str]:
    """
    Create protocol layout, write ``resolved_config.yaml``, and ``metadata.json``.

    Parameters
    ----------
    run_root
        Directory ``runs/{run_id}/`` (created if missing).
    configs_dir
        Root containing top-level base YAML files and typically ``experiments/``.
    experiment_yaml
        Optional path to an experiment YAML. If relative, it is resolved against
        *configs_dir*.
    base_paths
        Optional explicit list of base YAML paths (relative to *configs_dir* or
        absolute). If ``None``, all ``*.yaml`` directly under *configs_dir* are
        merged in sorted order, then the experiment file is merged last.
    run_id
        Defaults to ``run_root.name``.

    Returns
    -------
    merged, resolved_config_hash
    """
    rid = run_id if run_id is not None else run_root.name
    ensure_run_layout(run_root)

    exp_path: Path | None = None
    if experiment_yaml is not None:
        exp_path = Path(experiment_yaml)
        if not exp_path.is_absolute():
            exp_path = (configs_dir / exp_path).resolve()

    merged, cfg_hash = resolve_export_hash(
        configs_dir,
        run_root / "resolved_config.yaml",
        experiment_path=exp_path,
        base_paths=base_paths,
    )
    meta = build_run_metadata(
        run_id=rid,
        resolved_config_hash=cfg_hash,
        release_mode=release_mode,
        repo=repo,
    )
    write_run_metadata(run_root / "metadata.json", meta)
    return merged, cfg_hash
