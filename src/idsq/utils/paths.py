"""Path helpers for locating the repository root."""

from __future__ import annotations

from pathlib import Path


def repo_root(anchor: Path | None = None) -> Path:
    """Return the repository root directory (directory containing ``pyproject.toml``)."""
    here = (anchor or Path(__file__)).resolve()
    for p in [here, *here.parents]:
        if (p / "pyproject.toml").is_file():
            return p
    msg = "Could not locate repository root (no pyproject.toml in parents)."
    raise FileNotFoundError(msg)
