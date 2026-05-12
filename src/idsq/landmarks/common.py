"""Shared utilities for TRAIN-ONLY landmark selection."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

ALGORITHM_VERSION = "landmarks-v1"
DUPLICATE_DECIMALS = 8
TRAIN_MODEL_SPLIT = "train_model"


@dataclass(frozen=True)
class DuplicateSummary:
    """Summary of q=6 duplicate removal before bucket allocation."""

    duplicate_decimals: int
    source_count: int
    unique_count: int
    duplicates_removed: int
    duplicate_groups: int
    conflict_groups: int = 0
    conflict_members_removed: int = 0
    conflict_policy: str = "fail"


@dataclass(frozen=True)
class LandmarkPool:
    """Deduplicated train_model candidates aligned across arrays."""

    embeddings: np.ndarray
    labels: np.ndarray
    row_ids: np.ndarray
    categories: np.ndarray
    is_rare: np.ndarray
    margins: np.ndarray | None
    source_indices: np.ndarray
    duplicate_summary: DuplicateSummary
    dataset: str
    split: str = TRAIN_MODEL_SPLIT


@dataclass(frozen=True)
class LandmarkSelection:
    """Selected landmarks and artifact metadata."""

    embeddings: np.ndarray
    labels: np.ndarray
    row_ids: np.ndarray
    categories: np.ndarray
    buckets: np.ndarray
    source_indices: np.ndarray
    strategy: str
    dataset: str
    split: str
    seed: int
    m: int
    embedding_hash: str
    algorithm_version: str
    artifact_id: str
    duplicate_summary: DuplicateSummary
    refill_count: int = 0
    rare_exhausted: bool = False

    def metadata(
        self,
        *,
        config_hash: str | None = None,
        seed_bundle: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Return JSON-serializable landmark sidecar metadata."""
        seeds = dict(seed_bundle or {})
        seeds.setdefault("landmark_seed", int(self.seed))
        return {
            "dataset": self.dataset,
            "split": self.split,
            "seed_bundle": seeds,
            "config_hash": config_hash,
            "code_version": {"algorithm_version": self.algorithm_version},
            "strategy": self.strategy,
            "M": int(self.m),
            "artifact_id": self.artifact_id,
            "embedding_hash": self.embedding_hash,
            "row_ids": _json_list(self.row_ids),
            "labels": [int(v) for v in self.labels.tolist()],
            "categories": _json_list(self.categories),
            "buckets": _json_list(self.buckets),
            "source_indices": [int(v) for v in self.source_indices.tolist()],
            "duplicates": self.duplicate_summary.__dict__,
            "refill_count": int(self.refill_count),
            "rare_exhausted": bool(self.rare_exhausted),
        }


def make_landmark_pool(
    embeddings: np.ndarray,
    labels: Sequence[int] | np.ndarray,
    row_ids: Sequence[Any] | np.ndarray,
    *,
    dataset: str,
    split: str = TRAIN_MODEL_SPLIT,
    categories: Sequence[Any] | np.ndarray | None = None,
    is_rare: Sequence[bool] | np.ndarray | None = None,
    margins: Sequence[float] | np.ndarray | None = None,
    strict: bool = True,
) -> LandmarkPool:
    """Validate train_model q=6 embeddings and remove rounded duplicates."""
    if split != TRAIN_MODEL_SPLIT:
        msg = "landmark selection may only use the train_model split"
        raise ValueError(msg)

    x = _as_embedding_matrix(embeddings)
    y = np.asarray(labels, dtype=np.int8).reshape(-1)
    rows = np.asarray(row_ids).reshape(-1)
    if x.shape[0] != y.shape[0] or x.shape[0] != rows.shape[0]:
        msg = "embeddings, labels, and row_ids must align"
        raise ValueError(msg)
    if not np.isin(y, [0, 1]).all():
        msg = "landmark labels must be binary 0/1"
        raise ValueError(msg)

    cats = (
        np.asarray(categories, dtype=object).reshape(-1)
        if categories is not None
        else np.full(x.shape[0], "", dtype=object)
    )
    rare = (
        np.asarray(is_rare, dtype=bool).reshape(-1)
        if is_rare is not None
        else np.zeros(x.shape[0], dtype=bool)
    )
    margin_arr = (
        np.asarray(margins, dtype=np.float64).reshape(-1)
        if margins is not None
        else None
    )
    if cats.shape[0] != x.shape[0] or rare.shape[0] != x.shape[0]:
        msg = "categories and is_rare must align with embeddings"
        raise ValueError(msg)
    if margin_arr is not None and margin_arr.shape[0] != x.shape[0]:
        msg = "margins must align with embeddings"
        raise ValueError(msg)

    keep, conflict_groups, conflict_members_removed = _deduplicate_keep_indices(
        x, y, rows, strict=strict
    )
    order = stable_row_order(rows[keep])
    keep = keep[order]
    duplicate_summary = DuplicateSummary(
        duplicate_decimals=DUPLICATE_DECIMALS,
        source_count=int(x.shape[0]),
        unique_count=int(keep.shape[0]),
        duplicates_removed=int(x.shape[0] - keep.shape[0]),
        duplicate_groups=_duplicate_group_count(x),
        conflict_groups=int(conflict_groups),
        conflict_members_removed=int(conflict_members_removed),
        conflict_policy="fail" if strict else "exclude_conflicts",
    )
    return LandmarkPool(
        embeddings=x[keep],
        labels=y[keep],
        row_ids=rows[keep],
        categories=cats[keep],
        is_rare=rare[keep],
        margins=margin_arr[keep] if margin_arr is not None else None,
        source_indices=keep.astype(np.int64),
        duplicate_summary=duplicate_summary,
        dataset=dataset,
        split=split,
    )


def build_selection(
    pool: LandmarkPool,
    positions: Sequence[int] | np.ndarray,
    *,
    strategy: str,
    seed: int,
    m: int,
    buckets: Sequence[str] | np.ndarray | None = None,
    refill_count: int = 0,
    rare_exhausted: bool = False,
    algorithm_version: str = ALGORITHM_VERSION,
) -> LandmarkSelection:
    """Create a unified selection object from deduplicated pool positions."""
    pos = np.asarray(positions, dtype=np.int64).reshape(-1)
    if len(np.unique(pos)) != len(pos):
        msg = "landmark selection contains duplicate positions"
        raise ValueError(msg)
    if pos.shape[0] != int(m):
        msg = f"expected {m} landmarks, got {pos.shape[0]}"
        raise ValueError(msg)
    if np.any(pos < 0) or np.any(pos >= pool.embeddings.shape[0]):
        msg = "landmark position out of bounds"
        raise ValueError(msg)
    bucket_arr = (
        np.asarray(buckets, dtype=object).reshape(-1)
        if buckets is not None
        else np.full(pos.shape[0], strategy, dtype=object)
    )
    if bucket_arr.shape[0] != pos.shape[0]:
        msg = "bucket labels must align with selected landmarks"
        raise ValueError(msg)
    embedding_digest = embedding_hash(pool.embeddings)
    artifact_id = make_artifact_id(
        dataset=pool.dataset,
        seed=seed,
        reference_strategy=strategy,
        m=m,
        embedding_hash_value=embedding_digest,
        algorithm_version=algorithm_version,
    )
    return LandmarkSelection(
        embeddings=pool.embeddings[pos].astype(np.float32, copy=False),
        labels=pool.labels[pos],
        row_ids=pool.row_ids[pos],
        categories=pool.categories[pos],
        buckets=bucket_arr,
        source_indices=pool.source_indices[pos],
        strategy=strategy,
        dataset=pool.dataset,
        split=pool.split,
        seed=int(seed),
        m=int(m),
        embedding_hash=embedding_digest,
        algorithm_version=algorithm_version,
        artifact_id=artifact_id,
        duplicate_summary=pool.duplicate_summary,
        refill_count=int(refill_count),
        rare_exhausted=bool(rare_exhausted),
    )


def export_landmarks(
    path: Path,
    selection: LandmarkSelection,
    *,
    config_hash: str | None = None,
    seed_bundle: Mapping[str, Any] | None = None,
    diagnostics: Mapping[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Write landmark embeddings and JSON sidecar metadata."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, selection.embeddings.astype(np.float32, copy=False))
    metadata = selection.metadata(config_hash=config_hash, seed_bundle=seed_bundle)
    if diagnostics is not None:
        metadata["diagnostics"] = dict(diagnostics)
    sidecar = path.with_suffix(".json")
    sidecar.write_text(
        json.dumps(metadata, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return path, sidecar


def make_artifact_id(
    *,
    dataset: str,
    seed: int,
    reference_strategy: str,
    m: int,
    embedding_hash_value: str,
    algorithm_version: str = ALGORITHM_VERSION,
) -> str:
    """Build a reproducible artifact ID from protocol-required fields."""
    payload = {
        "dataset": dataset,
        "seed": int(seed),
        "reference_strategy": reference_strategy,
        "M": int(m),
        "embedding_hash": embedding_hash_value,
        "algorithm_version": algorithm_version,
    }
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:16]
    return (
        f"{dataset}-{reference_strategy}-M{int(m)}-seed{int(seed)}-"
        f"{embedding_hash_value[:12]}-{algorithm_version}-{digest}"
    )


def embedding_hash(embeddings: np.ndarray) -> str:
    """Hash q=6 embedding values that affect landmark selection."""
    x = _as_embedding_matrix(embeddings)
    rounded = np.round(x.astype(np.float64), DUPLICATE_DECIMALS)
    return hashlib.sha256(np.ascontiguousarray(rounded).tobytes()).hexdigest()


def stable_row_order(row_ids: Sequence[Any] | np.ndarray) -> np.ndarray:
    """Return indices ordered by row ID ascending, stable for ties."""
    rows = np.asarray(row_ids).reshape(-1)
    try:
        numeric = rows.astype(np.int64)
        return np.argsort(numeric, kind="stable")
    except (TypeError, ValueError):
        return np.asarray(sorted(range(rows.shape[0]), key=lambda i: str(rows[i])), dtype=np.int64)


def require_enough(pool: LandmarkPool, m: int) -> None:
    """Fail fast when M unique landmarks are impossible."""
    if pool.embeddings.shape[0] < int(m):
        msg = f"not enough unique train_model embeddings for M={m}"
        raise ValueError(msg)


def _deduplicate_keep_indices(
    embeddings: np.ndarray,
    labels: np.ndarray,
    row_ids: np.ndarray,
    *,
    strict: bool = True,
) -> tuple[np.ndarray, int, int]:
    import warnings

    rounded = np.round(embeddings.astype(np.float64), DUPLICATE_DECIMALS)
    groups: dict[tuple[float, ...], list[int]] = {}
    for idx, row in enumerate(rounded):
        groups.setdefault(tuple(float(v) for v in row), []).append(idx)

    keep: list[int] = []
    conflict_groups = 0
    conflict_members_removed = 0
    conflict_preview: list[list[Any]] = []
    for members in groups.values():
        member_labels = {int(labels[i]) for i in members}
        if len(member_labels) > 1:
            conflict_groups += 1
            conflict_members_removed += len(members)
            member_rows = [row_ids[i].item() if hasattr(row_ids[i], "item") else row_ids[i] for i in members]
            if strict:
                preview = member_rows[:10]
                suffix = "" if len(member_rows) <= len(preview) else f", ... +{len(member_rows) - len(preview)} more"
                msg = (
                    f"duplicate q={embeddings.shape[1]} embeddings with conflicting labels after "
                    f"rounding to {DUPLICATE_DECIMALS} decimals: "
                    f"n_rows={len(member_rows)}, row_ids_preview={preview}{suffix}. "
                    "Set label_conflict_policy='exclude_conflicts' to exclude ambiguous groups."
                )
                raise ValueError(msg)
            if len(conflict_preview) < 5:
                conflict_preview.append(member_rows[:10])
            continue
        member_rows = row_ids[members]
        keep.append(int(members[stable_row_order(member_rows)[0]]))
    if conflict_groups and not strict:
        warnings.warn(
            "excluded duplicate q=%d embedding groups with conflicting labels "
            "after rounding to %d decimals: conflict_groups=%d, "
            "conflict_members_removed=%d, row_ids_preview_first_groups=%s"
            % (
                embeddings.shape[1],
                DUPLICATE_DECIMALS,
                conflict_groups,
                conflict_members_removed,
                conflict_preview,
            ),
            UserWarning,
            stacklevel=4,
        )
    return np.asarray(keep, dtype=np.int64), conflict_groups, conflict_members_removed


def _duplicate_group_count(embeddings: np.ndarray) -> int:
    rounded = np.round(embeddings.astype(np.float64), DUPLICATE_DECIMALS)
    counts: dict[tuple[float, ...], int] = {}
    for row in rounded:
        key = tuple(float(v) for v in row)
        counts[key] = counts.get(key, 0) + 1
    return sum(1 for count in counts.values() if count > 1)


def _as_embedding_matrix(embeddings: np.ndarray) -> np.ndarray:
    x = np.asarray(embeddings, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != 6:
        msg = "embeddings must have shape [n, 6]"
        raise ValueError(msg)
    if not np.isfinite(x).all():
        msg = "embeddings contain NaN or inf values"
        raise ValueError(msg)
    return x


def _json_list(values: Sequence[Any] | np.ndarray) -> list[Any]:
    out: list[Any] = []
    for value in np.asarray(values).reshape(-1).tolist():
        if hasattr(value, "item"):
            value = value.item()
        out.append(value)
    return out

