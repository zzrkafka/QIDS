"""Phase 4: TRAIN-ONLY landmark selection."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from idsq.artifacts.layout import ensure_run_layout
from idsq.config.hashing import config_hash
from idsq.data.splits import NoLeakageAssertion, SplitBundle
from idsq.encoder.export import sidecar_path
from idsq.landmarks.common import LandmarkSelection, export_landmarks
from idsq.landmarks.diagnostics import landmark_diagnostics
from idsq.landmarks.ids_aware import (
    DEFAULT_REFILL_HIERARCHY,
    merge_refill_hierarchy,
    select_ids_aware_landmarks,
)
from idsq.landmarks.kmeans_balanced import select_kmeans_balanced_landmarks
from idsq.landmarks.random_stratified import select_random_stratified_landmarks
from idsq.utils.logging import get_logger
from idsq.utils.paths import repo_root

_log = get_logger(__name__)


@dataclass(frozen=True)
class LandmarkConfig:
    """Resolved landmark selection config."""

    strategy: str = "ids_aware"
    m: int = 256
    seed: int = 1337
    algorithm_version: str = "landmarks-v1"
    label_conflict_policy: str = "exclude_conflicts"
    max_conflict_member_rate: float = 0.01
    refill_hierarchy: dict[str, tuple[str, ...]] = field(
        default_factory=lambda: {
            key: tuple(value) for key, value in DEFAULT_REFILL_HIERARCHY.items()
        }
    )


@dataclass(frozen=True)
class Phase4LandmarkResult:
    """Phase 4 landmark artifact locations and in-memory selection."""

    run_root: Path
    selection: LandmarkSelection
    landmark_path: Path
    metadata_path: Path
    diagnostics_path: Path
    config_hash: str


def load_landmark_config(path: Path | None = None) -> LandmarkConfig:
    """Load ``configs/landmarks.yaml``."""
    p = path or repo_root() / "configs" / "landmarks.yaml"
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        msg = f"landmarks.yaml must be a YAML mapping: {p}"
        raise ValueError(msg)
    hierarchy_raw = raw.get("refill_hierarchy")
    if hierarchy_raw is not None and not isinstance(hierarchy_raw, dict):
        msg = f"landmarks.yaml refill_hierarchy must be a mapping: {p}"
        raise ValueError(msg)
    hierarchy = merge_refill_hierarchy(hierarchy_raw if isinstance(hierarchy_raw, dict) else None)
    duplicates_raw = raw.get("duplicates") or {}
    if not isinstance(duplicates_raw, dict):
        msg = f"landmarks.yaml duplicates must be a mapping: {p}"
        raise ValueError(msg)
    label_conflict_policy = str(
        duplicates_raw.get("label_conflict_policy", "exclude_conflicts")
    )
    if label_conflict_policy not in {"fail", "exclude_conflicts"}:
        msg = (
            "landmarks.yaml duplicates.label_conflict_policy must be "
            "'fail' or 'exclude_conflicts'"
        )
        raise ValueError(msg)
    return LandmarkConfig(
        strategy=str(raw.get("strategy", "ids_aware")),
        m=int(raw.get("M", raw.get("m", 256))),
        seed=int(raw.get("seed", 1337)),
        algorithm_version=str(raw.get("algorithm_version", "landmarks-v1")),
        label_conflict_policy=label_conflict_policy,
        max_conflict_member_rate=float(
            duplicates_raw.get("max_conflict_member_rate", 0.01)
        ),
        refill_hierarchy=hierarchy,
    )


def run_phase4_landmarks(
    *,
    run_root: Path,
    split_bundle: SplitBundle,
    embedding_paths: dict[str, Path],
    sidecar_paths: dict[str, Path] | None = None,
    margins_path: Path | None = None,
    seed_bundle: dict[str, int] | None = None,
    config: LandmarkConfig | None = None,
    strict: bool = True,
) -> Phase4LandmarkResult:
    """Select landmarks from train_model only and export artifacts."""
    ensure_run_layout(run_root)
    cfg = config or load_landmark_config()
    cfg_hash = config_hash(
        {
            "landmarks": {
                "strategy": cfg.strategy,
                "M": cfg.m,
                "seed": cfg.seed,
                "algorithm_version": cfg.algorithm_version,
                "label_conflict_policy": cfg.label_conflict_policy,
                "max_conflict_member_rate": cfg.max_conflict_member_rate,
                "refill_hierarchy": cfg.refill_hierarchy,
            },
            "seed_bundle": seed_bundle or {"main_split_seed": split_bundle.seed},
        }
    )
    no_leakage = NoLeakageAssertion.from_bundle(split_bundle)
    no_leakage.assert_landmark_selection(split_bundle.train_model.indices)
    no_leakage.assert_test_isolation([])

    payload = _load_train_model_payload(embedding_paths, sidecar_paths)
    if list(map(int, payload["row_ids"])) != split_bundle.train_model.indices.tolist():
        msg = "train_model sidecar row_ids must align with SplitBundle.train_model indices"
        raise ValueError(msg)
    categories = _category_column(payload["attack_metadata"])
    is_rare = payload["attack_metadata"].get("is_rare")

    _log.info(
        "phase4 | selecting landmarks | strategy=%s  M=%d  n_train=%d  has_margins=%s",
        cfg.strategy,
        cfg.m,
        payload["embeddings"].shape[0],
        margins_path is not None,
    )
    effective_strict = bool(strict and cfg.label_conflict_policy == "fail")
    selection = _select(
        cfg,
        payload,
        categories,
        is_rare,
        margins_path,
        strict=effective_strict,
    )
    _assert_duplicate_quality(selection, cfg)
    no_leakage.assert_landmark_selection([int(v) for v in selection.row_ids.tolist()])

    diagnostics = landmark_diagnostics(selection)
    seeds = dict(seed_bundle or {"main_split_seed": split_bundle.seed})
    seeds.setdefault("landmark_seed", cfg.seed)
    landmark_path = run_root / "landmarks" / f"{selection.artifact_id}.npy"
    landmark_path, metadata_path = export_landmarks(
        landmark_path,
        selection,
        config_hash=cfg_hash,
        seed_bundle=seeds,
        diagnostics=diagnostics,
    )
    diagnostics_path = run_root / "diagnostics" / "landmark" / f"{selection.artifact_id}.json"
    diagnostics_path.write_text(
        json.dumps(diagnostics, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    _log.info(
        "phase4 | complete | M=%d  artifact_id=%s  path=%s",
        selection.m,
        selection.artifact_id,
        landmark_path.name,
    )
    return Phase4LandmarkResult(
        run_root=run_root,
        selection=selection,
        landmark_path=landmark_path,
        metadata_path=metadata_path,
        diagnostics_path=diagnostics_path,
        config_hash=cfg_hash,
    )


def _select(
    cfg: LandmarkConfig,
    payload: dict[str, Any],
    categories: list[Any] | None,
    is_rare: list[Any] | None,
    margins_path: Path | None,
    *,
    strict: bool = True,
) -> LandmarkSelection:
    kwargs = {
        "m": cfg.m,
        "seed": cfg.seed,
        "dataset": str(payload["dataset"]),
        "split": "train_model",
        "categories": categories,
        "is_rare": is_rare,
        "algorithm_version": cfg.algorithm_version,
        "strict": strict,
    }
    if cfg.strategy == "random_stratified":
        return select_random_stratified_landmarks(
            payload["embeddings"],
            payload["labels"],
            payload["row_ids"],
            **kwargs,
        )
    if cfg.strategy == "kmeans_balanced":
        return select_kmeans_balanced_landmarks(
            payload["embeddings"],
            payload["labels"],
            payload["row_ids"],
            **kwargs,
        )
    if cfg.strategy == "ids_aware":
        if margins_path is None:
            msg = "ids_aware landmark selection requires margins_path"
            raise ValueError(msg)
        margins = _load_margins(margins_path, payload["row_ids"])
        return select_ids_aware_landmarks(
            payload["embeddings"],
            payload["labels"],
            payload["row_ids"],
            margins=margins,
            refill_hierarchy=cfg.refill_hierarchy,
            **kwargs,
        )
    msg = f"unknown landmark strategy: {cfg.strategy!r}"
    raise ValueError(msg)


def _assert_duplicate_quality(
    selection: LandmarkSelection,
    cfg: LandmarkConfig,
) -> None:
    summary = selection.duplicate_summary
    if summary.source_count <= 0:
        return
    threshold = float(cfg.max_conflict_member_rate)
    if threshold < 0.0:
        return
    conflict_rate = float(summary.conflict_members_removed) / float(summary.source_count)
    if conflict_rate > threshold:
        msg = (
            "Phase 4 duplicate quality gate failed: conflicting duplicate "
            f"q=6 embeddings removed {summary.conflict_members_removed}/"
            f"{summary.source_count} train_model rows "
            f"({conflict_rate:.4%}), above max_conflict_member_rate="
            f"{threshold:.4%}. This indicates encoder saturation/collapse; "
            "rerun phase1_data_encoder with the updated encoder settings before "
            "selecting landmarks."
        )
        raise ValueError(msg)


def _load_train_model_payload(
    embedding_paths: dict[str, Path],
    sidecar_paths: dict[str, Path] | None,
) -> dict[str, Any]:
    if "train_model" not in embedding_paths:
        msg = "missing required train_model embedding split"
        raise ValueError(msg)
    emb_path = embedding_paths["train_model"]
    metadata_path = (
        sidecar_paths["train_model"]
        if sidecar_paths is not None and "train_model" in sidecar_paths
        else sidecar_path(emb_path)
    )
    sidecar = json.loads(metadata_path.read_text(encoding="utf-8"))
    embeddings = np.load(emb_path).astype(np.float32, copy=False)
    row_ids = np.asarray(sidecar["row_ids"])
    labels = np.asarray(sidecar["labels"], dtype=np.int8)
    if sidecar.get("split") != "train_model":
        msg = "phase4 landmarks may only load train_model embeddings"
        raise ValueError(msg)
    if embeddings.shape[0] != len(row_ids) or embeddings.shape[0] != len(labels):
        msg = "embedding sidecar alignment failure for split 'train_model'"
        raise ValueError(msg)
    return {
        "embeddings": embeddings,
        "row_ids": row_ids,
        "labels": labels,
        "dataset": sidecar["dataset"],
        "attack_metadata": dict(sidecar.get("attack_metadata") or {}),
    }


def _category_column(attack_metadata: dict[str, Any]) -> list[Any] | None:
    for key in ("attack_family", "attack_cat", "category"):
        if key in attack_metadata:
            return list(attack_metadata[key])
    return None


def _load_margins(path: Path, row_ids: np.ndarray) -> np.ndarray:
    frame = pd.read_parquet(path)
    if "split" in frame.columns and set(frame["split"].unique()) != {"train_model"}:
        msg = "IDS-aware landmark margins must be train_model only"
        raise ValueError(msg)
    _SCORE_CANDIDATES = ("margin", "score", "margin_oof_probability", "linear_margin")
    score_col = next((c for c in _SCORE_CANDIDATES if c in frame.columns), None)
    if score_col is None:
        msg = (
            "margins parquet must contain a 'margin', 'score', "
            "'margin_oof_probability', or 'linear_margin' column; "
            f"found: {frame.columns.tolist()}"
        )
        raise ValueError(msg)
    by_row = frame.set_index("row_id")[score_col]
    try:
        return by_row.loc[row_ids.tolist()].to_numpy(dtype=np.float64)
    except KeyError as exc:
        msg = "margins parquet does not cover every train_model row_id"
        raise ValueError(msg) from exc

