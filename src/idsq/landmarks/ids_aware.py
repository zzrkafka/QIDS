"""IDS-aware priority-bucket landmark selection."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from idsq.data.cicids_2017 import RARE_ATTACK_LABELS
from idsq.data.nsl_kdd import RARE_FAMILIES
from idsq.data.unsw_nb15 import RARE_CATEGORIES
from idsq.landmarks.common import (
    LandmarkSelection,
    build_selection,
    make_landmark_pool,
    require_enough,
    stable_row_order,
)

STRATEGY = "ids_aware"
BUCKET_ORDER = (
    "rare_or_high_cost_attack",
    "low_margin",
    "confident_benign",
    "common_attack",
    "anomalous_normal_predicted",
)
DEFAULT_COMPOSITION = {
    "low_margin": 0.3125,          # 80/256
    "confident_benign": 0.15625,   # 40/256
    "common_attack": 0.15625,      # 40/256
    "anomalous_normal_predicted": 0.21875,  # 56/256
}
DEFAULT_REFILL_HIERARCHY: dict[str, tuple[str, ...]] = {
    "rare_or_high_cost_attack": ("anomalous_normal_predicted", "common_attack", "low_margin", "confident_benign"),
    "low_margin": ("confident_benign", "common_attack", "rare_or_high_cost_attack", "anomalous_normal_predicted"),
    "confident_benign": ("low_margin", "common_attack", "rare_or_high_cost_attack", "anomalous_normal_predicted"),
    "common_attack": ("rare_or_high_cost_attack", "anomalous_normal_predicted", "low_margin", "confident_benign"),
    "anomalous_normal_predicted": ("low_margin", "rare_or_high_cost_attack", "common_attack", "confident_benign"),
}
HIGH_COST_CATEGORIES = frozenset(RARE_FAMILIES | RARE_CATEGORIES | RARE_ATTACK_LABELS)


def merge_refill_hierarchy(
    refill_hierarchy: Mapping[str, Sequence[str]] | None,
) -> dict[str, tuple[str, ...]]:
    """Merge caller YAML/config onto defaults so every ``BUCKET_ORDER`` key exists."""
    merged: dict[str, tuple[str, ...]] = {
        key: tuple(value) for key, value in DEFAULT_REFILL_HIERARCHY.items()
    }
    if refill_hierarchy:
        for key, value in refill_hierarchy.items():
            merged[str(key)] = tuple(str(v) for v in value)
    return merged


def ids_aware_bucket_counts(m: int) -> dict[str, int]:
    """Return protocol bucket counts; for M=256 this is 40/80/40/40/56.

    The fifth bucket (anomalous_normal_predicted) holds samples that the
    linear model predicts as normal but score high on an anomaly metric.
    These landmarks give QLSH features non-zero response for novel attacks.
    """
    low_margin = int(round(int(m) * DEFAULT_COMPOSITION["low_margin"]))
    confident = int(round(int(m) * DEFAULT_COMPOSITION["confident_benign"]))
    common = int(round(int(m) * DEFAULT_COMPOSITION["common_attack"]))
    anomalous = int(round(int(m) * DEFAULT_COMPOSITION["anomalous_normal_predicted"]))
    rare = int(m) - low_margin - confident - common - anomalous
    return {
        "rare_or_high_cost_attack": rare,
        "low_margin": low_margin,
        "confident_benign": confident,
        "common_attack": common,
        "anomalous_normal_predicted": anomalous,
    }


def select_ids_aware_landmarks(
    embeddings: np.ndarray,
    labels: Sequence[int] | np.ndarray,
    row_ids: Sequence[object] | np.ndarray,
    *,
    margins: Sequence[float] | np.ndarray,
    m: int,
    seed: int,
    dataset: str,
    split: str = "train_model",
    categories: Sequence[object] | np.ndarray | None = None,
    is_rare: Sequence[bool] | np.ndarray | None = None,
    high_cost_categories: Sequence[str] | None = None,
    refill_hierarchy: Mapping[str, Sequence[str]] | None = None,
    algorithm_version: str = "landmarks-v1",
    strict: bool = True,
    anomaly_scores: Sequence[float] | np.ndarray | None = None,
    anomaly_pct_threshold: float = 0.75,
) -> LandmarkSelection:
    """Select IDS-aware landmarks using mutually exclusive priority buckets.

    Parameters
    ----------
    anomaly_scores:
        Per-sample anomaly scores (higher = more anomalous) aligned with
        *embeddings*.  When provided, the top ``(1 - anomaly_pct_threshold)``
        fraction of normal-predicted samples are placed in the
        ``anomalous_normal_predicted`` bucket.  When *None*, Mahalanobis
        distance from the normal-class centroid is computed automatically
        from the embeddings.
    anomaly_pct_threshold:
        Percentile cutoff above which a normal-predicted sample is considered
        anomalous enough for the dedicated landmark bucket.
    """
    pool = make_landmark_pool(
        embeddings,
        labels,
        row_ids,
        dataset=dataset,
        split=split,
        categories=categories,
        is_rare=is_rare,
        margins=margins,
        strict=strict,
    )
    require_enough(pool, m)
    if pool.margins is None:
        msg = "IDS-aware landmark selection requires train_model margins"
        raise ValueError(msg)

    # Resolve anomaly scores: use provided values or fall back to Mahalanobis.
    if anomaly_scores is not None:
        anom = np.asarray(anomaly_scores, dtype=np.float64).reshape(-1)
        if anom.shape[0] != pool.embeddings.shape[0]:
            msg = "anomaly_scores must align with embeddings after deduplication"
            raise ValueError(msg)
    else:
        anom = _mahalanobis_from_normal(pool.embeddings, pool.labels)

    targets = ids_aware_bucket_counts(m)
    candidates = _candidate_positions(
        pool,
        high_cost_categories=high_cost_categories,
        anomaly_scores=anom,
        anomaly_pct_threshold=anomaly_pct_threshold,
    )
    hierarchy = merge_refill_hierarchy(refill_hierarchy)

    selected: list[int] = []
    bucket_labels: list[str] = []
    selected_set: set[int] = set()
    refill_count = 0
    rare_exhausted = False

    for bucket in BUCKET_ORDER:
        target = targets[bucket]
        primary = _available(candidates[bucket], selected_set)
        if bucket == "rare_or_high_cost_attack" and primary.shape[0] < target:
            rare_exhausted = True
        picked = primary[:target]
        selected.extend(int(p) for p in picked)
        bucket_labels.extend([bucket] * picked.shape[0])
        selected_set.update(int(p) for p in picked)
        needed = target - picked.shape[0]
        for refill_bucket in hierarchy[bucket]:
            if needed == 0:
                break
            refill_candidates = _available(candidates[refill_bucket], selected_set)
            refill = refill_candidates[:needed]
            selected.extend(int(p) for p in refill)
            bucket_labels.extend([bucket] * refill.shape[0])
            selected_set.update(int(p) for p in refill)
            refill_count += int(refill.shape[0])
            needed -= int(refill.shape[0])
        if needed:
            msg = f"not enough unique train_model candidates to fill IDS-aware bucket {bucket!r}"
            raise ValueError(msg)

    selected_arr = np.asarray(selected, dtype=np.int64)
    bucket_arr = np.asarray(bucket_labels, dtype=object)
    return build_selection(
        pool,
        selected_arr,
        strategy=STRATEGY,
        seed=seed,
        m=m,
        buckets=bucket_arr,
        refill_count=refill_count,
        rare_exhausted=rare_exhausted,
        algorithm_version=algorithm_version,
    )


def _candidate_positions(
    pool: object,
    *,
    high_cost_categories: Sequence[str] | None,
    anomaly_scores: np.ndarray,
    anomaly_pct_threshold: float,
) -> dict[str, np.ndarray]:
    labels = pool.labels
    row_ids = pool.row_ids
    margins = pool.margins
    categories = np.asarray([str(c) for c in pool.categories], dtype=object)
    high_cost = set(high_cost_categories or HIGH_COST_CATEGORIES)
    rare_mask = (labels == 1) & (
        pool.is_rare | np.asarray([str(c) in high_cost for c in categories], dtype=bool)
    )
    normal_mask = labels == 0
    common_attack_mask = (labels == 1) & ~rare_mask

    # Anomalous-normal bucket: normal-labelled samples whose anomaly score
    # exceeds the given percentile.  These proxy for novel attack patterns that
    # the linear model confidently predicts as normal.
    if normal_mask.any():
        threshold_value = np.percentile(anomaly_scores[normal_mask], anomaly_pct_threshold * 100.0)
    else:
        threshold_value = np.inf
    anomalous_normal_mask = normal_mask & (anomaly_scores >= threshold_value)
    # Confident-benign: normal samples NOT flagged as anomalous.
    confident_benign_mask = normal_mask & ~anomalous_normal_mask

    rare = np.flatnonzero(rare_mask)
    low_margin = np.flatnonzero(~rare_mask)
    confident = np.flatnonzero(confident_benign_mask)
    common = np.flatnonzero(common_attack_mask)
    anomalous_normal = np.flatnonzero(anomalous_normal_mask)

    # Order anomalous-normal candidates by descending anomaly score (most
    # anomalous first) so the bucket captures the strongest OOD examples.
    if anomalous_normal.size > 0:
        anom_order = np.argsort(-anomaly_scores[anomalous_normal], kind="stable")
        anomalous_normal = anomalous_normal[anom_order]

    return {
        "rare_or_high_cost_attack": rare[stable_row_order(row_ids[rare])],
        "low_margin": _margin_order(low_margin, margins, row_ids, mode="abs_ascending"),
        "confident_benign": _margin_order(confident, margins, row_ids, mode="ascending"),
        "common_attack": common[stable_row_order(row_ids[common])],
        "anomalous_normal_predicted": anomalous_normal,
    }


def _mahalanobis_from_normal(
    embeddings: np.ndarray,
    labels: np.ndarray,
    *,
    regularization: float = 1e-6,
) -> np.ndarray:
    """Squared Mahalanobis distance from the normal-class centroid.

    Computed entirely from the pool's own embeddings and labels, so it
    requires no external anomaly detector.  Higher value means further from
    the normal distribution and therefore more anomalous.
    """
    X = embeddings.astype(np.float64)
    y = np.asarray(labels, dtype=np.int8).reshape(-1)
    normal_mask = y == 0
    if not normal_mask.any():
        return np.zeros(X.shape[0], dtype=np.float64)
    X_normal = X[normal_mask]
    mean = X_normal.mean(axis=0)
    cov = np.cov(X_normal, rowvar=False)
    if cov.ndim == 0:
        cov = np.array([[float(cov)]])
    cov += regularization * np.eye(cov.shape[0])
    cov_inv = np.linalg.inv(cov)
    diff = X - mean
    left = diff @ cov_inv
    scores = np.einsum("ij,ij->i", left, diff)
    return scores.astype(np.float64)


def _margin_order(
    positions: np.ndarray,
    margins: np.ndarray,
    row_ids: np.ndarray,
    *,
    mode: str,
) -> np.ndarray:
    if positions.size == 0:
        return positions
    primary = np.abs(margins[positions]) if mode == "abs_ascending" else margins[positions]
    row_order = stable_row_order(row_ids[positions])
    row_rank = np.empty(row_order.shape[0], dtype=np.int64)
    row_rank[row_order] = np.arange(row_order.shape[0])
    return positions[np.lexsort((row_rank, primary))]


def _available(positions: np.ndarray, selected_set: set[int]) -> np.ndarray:
    return np.asarray(
        [int(p) for p in positions if int(p) not in selected_set],
        dtype=np.int64,
    )

