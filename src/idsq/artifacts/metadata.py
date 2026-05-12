"""Run-level ``metadata.json`` sidecar."""

from __future__ import annotations

import json
import socket
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

from idsq.utils.git import describe_working_copy


def _utc_created_at() -> str:
    dt = datetime.now(timezone.utc).replace(microsecond=0)
    return dt.isoformat().replace("+00:00", "Z")


def _collect_package_versions() -> dict[str, str]:
    """Best-effort versions for core dependencies (omit missing distributions)."""
    candidates = (
        "ids-quantum",
        "numpy",
        "pandas",
        "scipy",
        "scikit-learn",
        "torch",
        "xgboost",
        "pyarrow",
        "PyYAML",
    )
    out: dict[str, str] = {}
    for name in candidates:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return out


def build_run_metadata(
    *,
    run_id: str,
    resolved_config_hash: str,
    release_mode: bool,
    repo: Path | None = None,
) -> dict[str, Any]:
    """
    Build the run ``metadata.json`` payload.

    * ``device_summary`` is a placeholder until runtime device discovery exists.
    """
    git = describe_working_copy(repo)
    return {
        "run_id": run_id,
        "created_at_utc": _utc_created_at(),
        "git_commit": git.commit,
        "git_dirty": git.dirty,
        "python_version": sys.version.split()[0],
        "package_versions": _collect_package_versions(),
        "hostname": socket.gethostname(),
        "device_summary": "placeholder",
        "resolved_config_hash": resolved_config_hash,
        "release_mode": release_mode,
    }


def write_run_metadata(path: Path, payload: dict[str, Any]) -> None:
    """Write *payload* as UTF-8 JSON with stable indentation."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    path.write_text(text, encoding="utf-8")
