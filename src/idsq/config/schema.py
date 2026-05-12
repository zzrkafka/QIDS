"""Config schema definitions (minimal checks; extend for full protocol validation)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def validate_schema(config: object) -> None:
    """Ensure *config* is a top-level mapping (foundation-level check)."""
    if not isinstance(config, Mapping):
        msg = "config must be a mapping at top level"
        raise TypeError(msg)
