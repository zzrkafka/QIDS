"""Cross-field config validation (placeholder for full protocol rules)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def validate_protocol(config: Mapping[str, Any]) -> None:
    """
    Validate protocol-specific cross-field constraints.

    The foundation layer does not enforce the full experiment protocol; callers
    may extend validation in later milestones.
    """
    _ = config
