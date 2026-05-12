"""Stable SHA256 hashing for resolved configuration dicts."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any


def _json_default(obj: object) -> str:
    return str(obj)


def canonical_json_bytes(config: Mapping[str, Any]) -> bytes:
    """Serialize *config* to canonical UTF-8 JSON (sorted keys, minimal separators)."""
    return json.dumps(
        config,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=_json_default,
    ).encode("utf-8")


def hash_resolved_config(config: Mapping[str, Any]) -> str:
    """Return lowercase hex SHA256 of the canonical JSON representation of *config*."""
    digest = hashlib.sha256(canonical_json_bytes(config)).hexdigest()
    return digest


def config_hash(config: Mapping[str, Any]) -> str:
    """Alias for :func:`hash_resolved_config` (protocol / cache key naming)."""
    return hash_resolved_config(config)
