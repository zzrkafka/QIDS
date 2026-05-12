"""Dataset manifest: expected files under ``data/`` and SHA-256 integrity checks."""

from __future__ import annotations

import hashlib
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


class ManifestHashError(RuntimeError):
    """Raised in release mode when a manifest entry is missing a hash or the file digest mismatches."""


@dataclass(frozen=True)
class ManifestEntry:
    """One tracked artifact (path relative to the manifest's parent directory)."""

    id: str
    path: Path
    sha256: str | None


@dataclass(frozen=True)
class ManifestDocument:
    version: str
    entries: tuple[ManifestEntry, ...]
    manifest_path: Path


@dataclass
class ManifestVerifyResult:
    """Outcome of comparing on-disk files to manifest digests."""

    ok: bool
    release_eligible: bool
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def compute_file_sha256(path: Path, *, chunk_size: int = 1 << 20) -> str:
    """
    Compute lowercase hex SHA-256 of *path* by streaming chunks (full file read, not parsed as CSV).
    """
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _normalize_hex_sha256(value: str | None) -> str | None:
    if value is None:
        return None
    s = value.strip().lower()
    if not s:
        return None
    if len(s) != 64 or any(c not in "0123456789abcdef" for c in s):
        msg = f"Invalid sha256 (expected 64 hex chars): {value!r}"
        raise ManifestHashError(msg)
    return s


def load_manifest(path: Path | str) -> ManifestDocument:
    """Parse ``data/manifest.yaml`` (or a test copy). Paths in entries are relative to ``path.parent``."""
    mp = Path(path)
    raw = yaml.safe_load(mp.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        msg = f"Manifest must be a mapping: {mp}"
        raise TypeError(msg)
    version = raw.get("version")
    if not isinstance(version, str) or not version.strip():
        msg = f"Manifest missing string 'version': {mp}"
        raise ValueError(msg)
    entries_raw = raw.get("entries")
    if not isinstance(entries_raw, list):
        msg = f"Manifest missing list 'entries': {mp}"
        raise ValueError(msg)

    entries: list[ManifestEntry] = []
    for i, item in enumerate(entries_raw):
        if not isinstance(item, dict):
            msg = f"entries[{i}] must be a mapping"
            raise TypeError(msg)
        eid = item.get("id")
        rel = item.get("path")
        digest = item.get("sha256")
        if not isinstance(eid, str) or not eid.strip():
            msg = f"entries[{i}].id must be a non-empty string"
            raise ValueError(msg)
        if not isinstance(rel, str) or not rel.strip():
            msg = f"entries[{i}].path must be a non-empty string"
            raise ValueError(msg)
        if digest is not None and not isinstance(digest, str):
            msg = f"entries[{i}].sha256 must be string or null"
            raise TypeError(msg)
        norm = _normalize_hex_sha256(digest) if isinstance(digest, str) else None
        entries.append(
            ManifestEntry(
                id=eid.strip(),
                path=(mp.parent / rel.strip()).resolve(),
                sha256=norm,
            )
        )
    return ManifestDocument(version=version.strip(), entries=tuple(entries), manifest_path=mp.resolve())


def verify_manifest(
    manifest: ManifestDocument,
    *,
    release: bool,
) -> ManifestVerifyResult:
    """
    Verify each manifest entry: file exists and SHA-256 matches when required.

    - **release** ``True``: missing or mismatched hash raises ``ManifestHashError`` immediately.
    - **release** ``False``: missing or mismatched hash emits ``warnings.warn`` and sets ``release_eligible`` to
      ``False``. Missing hash only → ``ok`` remains ``True`` if the file exists. Mismatch → ``ok`` is ``False``.
    """
    warnings_list: list[str] = []
    errors_list: list[str] = []
    release_eligible = True
    all_ok = True

    for ent in manifest.entries:
        if not ent.path.is_file():
            msg = f"[{ent.id}] file not found: {ent.path}"
            errors_list.append(msg)
            all_ok = False
            release_eligible = False
            if release:
                raise ManifestHashError(msg)
            continue

        if ent.sha256 is None:
            w = f"[{ent.id}] manifest sha256 missing; run is not release-eligible."
            if release:
                raise ManifestHashError(w)
            warnings.warn(w, stacklevel=2)
            warnings_list.append(w)
            release_eligible = False
            continue

        actual = compute_file_sha256(ent.path)
        if actual != ent.sha256:
            msg = f"[{ent.id}] sha256 mismatch for {ent.path} (expected {ent.sha256}, got {actual})"
            if release:
                raise ManifestHashError(msg)
            warnings.warn(msg, stacklevel=2)
            warnings_list.append(msg)
            all_ok = False
            release_eligible = False

    return ManifestVerifyResult(ok=all_ok, release_eligible=release_eligible, warnings=warnings_list, errors=errors_list)


def load_and_verify_manifest(
    manifest_path: Path | str,
    *,
    release: bool,
) -> tuple[ManifestDocument, ManifestVerifyResult]:
    """Load YAML then verify hashes (convenience for runners)."""
    doc = load_manifest(manifest_path)
    result = verify_manifest(doc, release=release)
    return doc, result


def dump_manifest_template() -> dict[str, Any]:
    """Return a mapping suitable for documenting the manifest schema (not used at runtime)."""
    return {
        "version": "1.0",
        "entries": [
            {
                "id": "dataset.split",
                "path": "raw/namespace/filename.ext",
                "sha256": "64-char lowercase hex or null for local development",
            }
        ],
    }
