"""Export frozen q=6 embeddings and metadata sidecars."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from idsq.encoder.model import Q4Encoder


def export_embeddings(
    path: Path,
    model: Q4Encoder,
    X: np.ndarray,
    *,
    dataset: str,
    split: str,
    seed_bundle: Mapping[str, Any],
    row_ids: Sequence[Any] | np.ndarray,
    labels: Sequence[int] | np.ndarray,
    attack_metadata: Mapping[str, Sequence[Any]] | None,
    checkpoint_hash: str,
    preprocessing_hash: str,
    angle_mapping_policy: str,
    config_hash: str | None = None,
    code_version: Mapping[str, Any] | None = None,
    batch_size: int = 4096,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Write ``u_{split}.npy`` float32 embeddings and a JSON sidecar."""
    embeddings = encode_embeddings(
        model,
        X,
        batch_size=batch_size,
        device=device,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, embeddings.astype(np.float32, copy=False))

    payload = embedding_sidecar_payload(
        embeddings,
        dataset=dataset,
        split=split,
        seed_bundle=seed_bundle,
        row_ids=row_ids,
        labels=labels,
        attack_metadata=attack_metadata,
        checkpoint_hash=checkpoint_hash,
        preprocessing_hash=preprocessing_hash,
        angle_mapping_policy=angle_mapping_policy,
        config_hash=config_hash,
        code_version=code_version,
    )
    sidecar_path(path).write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return payload


@torch.no_grad()
def encode_embeddings(
    model: Q4Encoder,
    X: np.ndarray,
    *,
    batch_size: int = 4096,
    device: torch.device | str = "cpu",
) -> np.ndarray:
    """Return frozen u(x) as float32 with shape ``[n, q]``."""
    arr = np.asarray(X, dtype=np.float32)
    if arr.ndim != 2:
        msg = "X must be a 2D matrix"
        raise ValueError(msg)
    q = model.architecture.embedding_dim
    model = model.to(device)
    model.eval()
    chunks: list[np.ndarray] = []
    for start in range(0, arr.shape[0], batch_size):
        xb = torch.from_numpy(arr[start : start + batch_size]).to(device)
        chunks.append(model.embed(xb).detach().cpu().numpy().astype(np.float32, copy=False))
    out = np.vstack(chunks) if chunks else np.empty((0, q), dtype=np.float32)
    if out.shape != (arr.shape[0], q):
        msg = f"Expected embeddings with shape {(arr.shape[0], q)}, got {out.shape}"
        raise ValueError(msg)
    return out


def embedding_sidecar_payload(
    embeddings: np.ndarray,
    *,
    dataset: str,
    split: str,
    seed_bundle: Mapping[str, Any],
    row_ids: Sequence[Any] | np.ndarray,
    labels: Sequence[int] | np.ndarray,
    attack_metadata: Mapping[str, Sequence[Any]] | None,
    checkpoint_hash: str,
    preprocessing_hash: str,
    angle_mapping_policy: str,
    config_hash: str | None = None,
    code_version: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the JSON-serializable sidecar for an embedding artifact."""
    arr = np.asarray(embeddings, dtype=np.float32)
    rows = _json_list(row_ids)
    y = [int(v) for v in np.asarray(labels).reshape(-1).tolist()]
    if arr.ndim != 2:
        msg = "embeddings must be a 2D array"
        raise ValueError(msg)
    q = arr.shape[1]
    if len(rows) != arr.shape[0] or len(y) != arr.shape[0]:
        msg = "row_ids and labels must align with embeddings"
        raise ValueError(msg)

    metadata = {
        key: _json_list(values)
        for key, values in (attack_metadata or {}).items()
    }
    for key, values in metadata.items():
        if len(values) != arr.shape[0]:
            msg = f"attack metadata column {key!r} does not align with embeddings"
            raise ValueError(msg)

    return {
        "dataset": dataset,
        "split": split,
        "seed_bundle": dict(seed_bundle),
        "config_hash": config_hash,
        "code_version": dict(code_version or {}),
        "dtype": "float32",
        "shape": [int(arr.shape[0]), q],
        "embedding_dim": q,
        "row_ids": rows,
        "labels": y,
        "attack_metadata": metadata,
        "checkpoint_hash": checkpoint_hash,
        "preprocessing_hash": preprocessing_hash,
        "angle_mapping_policy": angle_mapping_policy,
    }


def sidecar_path(npy_path: Path) -> Path:
    """Return the JSON sidecar path for an embedding ``.npy`` file."""
    return npy_path.with_suffix(".json")


def _json_list(values: Sequence[Any] | np.ndarray) -> list[Any]:
    arr = np.asarray(values)
    out: list[Any] = []
    for value in arr.reshape(-1).tolist():
        if hasattr(value, "item"):
            value = value.item()
        out.append(value)
    return out

