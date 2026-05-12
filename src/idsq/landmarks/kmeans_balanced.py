"""Class-balanced KMeans landmark selection."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from sklearn.cluster import KMeans

from idsq.landmarks.common import (
    LandmarkSelection,
    build_selection,
    make_landmark_pool,
    require_enough,
    stable_row_order,
)

STRATEGY = "kmeans_balanced"


def select_kmeans_balanced_landmarks(
    embeddings: np.ndarray,
    labels: Sequence[int] | np.ndarray,
    row_ids: Sequence[object] | np.ndarray,
    *,
    m: int,
    seed: int,
    dataset: str,
    split: str = "train_model",
    categories: Sequence[object] | np.ndarray | None = None,
    is_rare: Sequence[bool] | np.ndarray | None = None,
    algorithm_version: str = "landmarks-v1",
    strict: bool = True,
) -> LandmarkSelection:
    """Run separate KMeans on normal and attack subsets and select medoids."""
    pool = make_landmark_pool(
        embeddings,
        labels,
        row_ids,
        dataset=dataset,
        split=split,
        categories=categories,
        is_rare=is_rare,
        strict=strict,
    )
    require_enough(pool, m)
    normal_target = int(m) // 2
    attack_target = int(m) - normal_target
    normal_positions = np.flatnonzero(pool.labels == 0)
    attack_positions = np.flatnonzero(pool.labels == 1)
    if normal_positions.shape[0] < normal_target:
        msg = "not enough unique normal train_model embeddings for KMeans landmarks"
        raise ValueError(msg)
    if attack_positions.shape[0] < attack_target:
        msg = "not enough unique attack train_model embeddings for KMeans landmarks"
        raise ValueError(msg)

    selected = np.concatenate(
        [
            _select_class_medoids(pool.embeddings, pool.row_ids, normal_positions, normal_target, seed),
            _select_class_medoids(pool.embeddings, pool.row_ids, attack_positions, attack_target, seed),
        ]
    )
    selected = selected[stable_row_order(pool.row_ids[selected])]
    return build_selection(
        pool,
        selected,
        strategy=STRATEGY,
        seed=seed,
        m=m,
        buckets=np.full(selected.shape[0], STRATEGY, dtype=object),
        algorithm_version=algorithm_version,
    )


def _select_class_medoids(
    embeddings: np.ndarray,
    row_ids: np.ndarray,
    class_positions: np.ndarray,
    target: int,
    seed: int,
) -> np.ndarray:
    if target == 0:
        return np.empty(0, dtype=np.int64)
    x = embeddings[class_positions]
    if target == 1:
        centroid = x.mean(axis=0)
        distances = np.linalg.norm(x - centroid, axis=1)
        order = _distance_then_row_order(distances, row_ids[class_positions], ascending=True)
        return np.asarray([int(class_positions[order[0]])], dtype=np.int64)

    model = KMeans(
        n_clusters=target,
        init="k-means++",
        n_init=20,
        max_iter=300,
        random_state=int(seed),
    )
    assignments = model.fit_predict(x)
    selected: list[int] = []
    selected_set: set[int] = set()
    for cluster_idx in range(target):
        members = np.flatnonzero(assignments == cluster_idx)
        if members.size == 0:
            continue
        centroid = model.cluster_centers_[cluster_idx]
        distances = np.linalg.norm(x[members] - centroid, axis=1)
        order = _distance_then_row_order(
            distances,
            row_ids[class_positions[members]],
            ascending=True,
        )
        chosen = int(class_positions[members[order[0]]])
        selected.append(chosen)
        selected_set.add(chosen)

    if len(selected) < target:
        selected.extend(
            _empty_cluster_refill(
                embeddings,
                row_ids,
                class_positions,
                selected_set,
                target - len(selected),
            ).tolist()
        )
    return np.asarray(selected, dtype=np.int64)


def _empty_cluster_refill(
    embeddings: np.ndarray,
    row_ids: np.ndarray,
    class_positions: np.ndarray,
    selected_set: set[int],
    count: int,
) -> np.ndarray:
    remaining = np.asarray(
        [int(p) for p in class_positions if int(p) not in selected_set],
        dtype=np.int64,
    )
    class_centroid = embeddings[class_positions].mean(axis=0)
    distances = np.linalg.norm(embeddings[remaining] - class_centroid, axis=1)
    order = _distance_then_row_order(distances, row_ids[remaining], ascending=False)
    return remaining[order[:count]]


def _distance_then_row_order(
    distances: np.ndarray,
    row_ids: np.ndarray,
    *,
    ascending: bool,
) -> np.ndarray:
    row_order = stable_row_order(row_ids)
    row_rank = np.empty(row_order.shape[0], dtype=np.int64)
    row_rank[row_order] = np.arange(row_order.shape[0])
    primary = distances if ascending else -distances
    return np.lexsort((row_rank, primary))

