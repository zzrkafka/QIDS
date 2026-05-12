"""Metadata-addressed cache for quantum kernel artifacts."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

CACHE_ARRAY_KEY = "Z_or_K"
CACHE_VERSION = "quantum-cache-v1"


@dataclass(frozen=True)
class QuantumCacheMetadata:
    """Protocol-required metadata fields that determine cache identity."""

    dataset: str
    split: str
    row_ids_hash: str
    embedding_hash: str
    kernel_variant: str
    reference_strategy: str
    M: int
    feature_map: str
    library_version: str
    reps: int
    entanglement: str
    gamma: float
    backend: str
    shots: int | None
    quantum_seed: int | None
    transpiler_seed: int | None
    angle_mapping: str

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["M"] = int(self.M)
        payload["reps"] = int(self.reps)
        payload["gamma"] = float(self.gamma)
        payload["cache_version"] = CACHE_VERSION
        return payload

    @property
    def cache_key(self) -> str:
        return make_cache_key(self)


def make_cache_key(metadata: QuantumCacheMetadata | Mapping[str, Any]) -> str:
    """Hash every protocol field that can affect cached numerical values."""
    payload = metadata.to_dict() if isinstance(metadata, QuantumCacheMetadata) else dict(metadata)
    payload.pop("cache_key", None)
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=_json_default)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def row_ids_hash(row_ids: Sequence[Any] | np.ndarray) -> str:
    """Hash row IDs in their current order."""
    rows = np.asarray(row_ids, dtype=object).reshape(-1)
    payload = [_json_default(v) for v in rows.tolist()]
    encoded = json.dumps(payload, sort_keys=False, separators=(",", ":"), default=_json_default)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def embedding_hash(embeddings: np.ndarray) -> str:
    """Hash embedding values, shape, and dtype for cache identity."""
    x = np.asarray(embeddings, dtype=np.float32)
    if not np.isfinite(x).all():
        msg = "embeddings contain NaN or inf values"
        raise ValueError(msg)
    h = hashlib.sha256()
    h.update(str(tuple(x.shape)).encode("utf-8"))
    h.update(str(x.dtype).encode("utf-8"))
    h.update(np.ascontiguousarray(x).tobytes())
    return h.hexdigest()


def write_quantum_cache(path: Path, array: np.ndarray, metadata: QuantumCacheMetadata) -> tuple[Path, Path]:
    """Write a float32 ``.npz`` cache and JSON metadata sidecar."""
    path = Path(path)
    if path.suffix != ".npz":
        msg = "quantum cache arrays must be written as .npz files"
        raise ValueError(msg)
    path.parent.mkdir(parents=True, exist_ok=True)
    z_or_k = np.asarray(array, dtype=np.float32)
    if not np.isfinite(z_or_k).all():
        msg = "cached array contains NaN or inf values"
        raise ValueError(msg)
    np.savez_compressed(path, **{CACHE_ARRAY_KEY: z_or_k})
    sidecar = metadata_sidecar_path(path)
    payload = metadata.to_dict()
    payload.update(
        {
            "cache_key": metadata.cache_key,
            "array_key": CACHE_ARRAY_KEY,
            "array_dtype": "float32",
            "array_shape": [int(v) for v in z_or_k.shape],
        }
    )
    sidecar.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return path, sidecar


def load_quantum_cache(path: Path, expected_metadata: QuantumCacheMetadata) -> np.ndarray | None:
    """Load cached values only when metadata exactly matches expectations."""
    path = Path(path)
    sidecar = metadata_sidecar_path(path)
    if not path.is_file() or not sidecar.is_file():
        return None
    payload = read_quantum_cache_metadata(sidecar)
    if payload.get("cache_key") != expected_metadata.cache_key:
        return None
    for key, value in expected_metadata.to_dict().items():
        if payload.get(key) != value:
            return None
    with np.load(path) as data:
        if CACHE_ARRAY_KEY not in data:
            return None
        return np.asarray(data[CACHE_ARRAY_KEY], dtype=np.float32)


def read_quantum_cache_metadata(path: Path) -> dict[str, Any]:
    """Read a quantum cache JSON sidecar."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def metadata_sidecar_path(path: Path) -> Path:
    """Return the JSON sidecar path for a ``.npz`` quantum cache file."""
    return Path(path).with_suffix(".json")


def _json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value

