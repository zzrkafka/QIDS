"""Random class-balanced landmark selection from train_model embeddings."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

import numpy as np

from idsq.landmarks.common import (
    LandmarkSelection,
    build_selection,
    make_landmark_pool,
    require_enough,
    stable_row_order,
)

STRATEGY = "random_stratified"


def select_random_stratified_landmarks(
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
    """Select M landmarks with 0.5 normal / 0.5 attack balance."""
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
    rng = np.random.default_rng(seed)

    normal_positions = np.flatnonzero(pool.labels == 0)
    attack_positions = np.flatnonzero(pool.labels == 1)
    if normal_positions.shape[0] < normal_target:
        msg = "not enough unique normal train_model embeddings for class-balanced landmarks"
        raise ValueError(msg)
    if attack_positions.shape[0] < attack_target:
        msg = "not enough unique attack train_model embeddings for class-balanced landmarks"
        raise ValueError(msg)

    selected_normals = _sample_positions(normal_positions, normal_target, rng, pool.row_ids)
    selected_attacks = _sample_attacks_by_category(
        attack_positions,
        pool.categories[attack_positions],
        attack_target,
        rng,
        pool.row_ids,
    )
    selected = np.concatenate([selected_normals, selected_attacks])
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


def _sample_attacks_by_category(
    attack_positions: np.ndarray,
    categories: np.ndarray,
    target: int,
    rng: np.random.Generator,
    row_ids: np.ndarray,
) -> np.ndarray:
    if target == 0:
        return np.empty(0, dtype=np.int64)
    category_counts = Counter(str(c) for c in categories.tolist())
    quotas = _balanced_category_quotas(category_counts, target)
    selected: list[int] = []
    selected_set: set[int] = set()
    for category in sorted(quotas):
        positions = attack_positions[np.asarray([str(c) == category for c in categories])]
        take = min(quotas[category], positions.shape[0])
        picked = _sample_positions(positions, take, rng, row_ids)
        selected.extend(int(p) for p in picked)
        selected_set.update(int(p) for p in picked)

    if len(selected) < target:
        remaining = np.asarray(
            [int(p) for p in attack_positions if int(p) not in selected_set],
            dtype=np.int64,
        )
        picked = _sample_positions(remaining, target - len(selected), rng, row_ids)
        selected.extend(int(p) for p in picked)
    return np.asarray(selected, dtype=np.int64)


def _balanced_category_quotas(counts: Counter[str], target: int) -> dict[str, int]:
    total = sum(counts.values())
    raw = {cat: target * count / total for cat, count in counts.items()}
    quotas = {cat: min(counts[cat], int(np.floor(value))) for cat, value in raw.items()}
    remaining = target - sum(quotas.values())
    order = sorted(
        counts,
        key=lambda cat: (-(raw[cat] - np.floor(raw[cat])), str(cat)),
    )
    while remaining > 0:
        progressed = False
        for cat in order:
            if quotas[cat] < counts[cat]:
                quotas[cat] += 1
                remaining -= 1
                progressed = True
                if remaining == 0:
                    break
        if not progressed:
            break
    return quotas


def _sample_positions(
    positions: np.ndarray,
    count: int,
    rng: np.random.Generator,
    row_ids: np.ndarray,
) -> np.ndarray:
    if count == 0:
        return np.empty(0, dtype=np.int64)
    if positions.shape[0] < count:
        msg = "not enough positions to sample without replacement"
        raise ValueError(msg)
    picked = rng.choice(positions, size=count, replace=False)
    return picked[stable_row_order(row_ids[picked])]

