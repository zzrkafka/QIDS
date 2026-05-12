"""Git commit metadata for provenance."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from idsq.utils.paths import repo_root

_GIT_CMD: Final[tuple[str, ...]] = ("git",)


@dataclass(frozen=True, slots=True)
class GitProvenance:
    """Optional git metadata when the working tree is a git checkout."""

    commit: str | None
    """Full ``HEAD`` commit SHA, or ``None`` if unavailable."""

    dirty: bool | None
    """``True`` if the working tree has uncommitted changes; ``None`` if unknown."""


def describe_working_copy(repo: Path | None = None) -> GitProvenance:
    """Return ``HEAD`` commit and dirty flag for ``repo`` (default: repository root)."""
    cwd = repo if repo is not None else repo_root()
    commit: str | None = None
    dirty: bool | None = None
    try:
        out = subprocess.run(
            (*_GIT_CMD, "rev-parse", "HEAD"),
            cwd=cwd,
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
        if out.returncode == 0 and out.stdout.strip():
            commit = out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return GitProvenance(None, None)

    try:
        st = subprocess.run(
            (*_GIT_CMD, "status", "--porcelain"),
            cwd=cwd,
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
        if st.returncode == 0:
            dirty = bool(st.stdout.strip())
        else:
            dirty = None
    except (OSError, subprocess.SubprocessError):
        dirty = None

    return GitProvenance(commit=commit, dirty=dirty)
