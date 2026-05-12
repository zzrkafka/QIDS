"""Landmark selection protocol tests."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from idsq.data.splits import SplitBundle, SplitIndices
from idsq.experiments.phase4_landmarks import (
    LandmarkConfig,
    load_landmark_config,
    run_phase4_landmarks,
)
from idsq.landmarks.ids_aware import (
    ids_aware_bucket_counts,
    merge_refill_hierarchy,
    select_ids_aware_landmarks,
)
from idsq.landmarks.kmeans_balanced import select_kmeans_balanced_landmarks
from idsq.landmarks.random_stratified import select_random_stratified_landmarks
from idsq.landmarks.common import make_landmark_pool


def test_ids_aware_bucket_exclusivity() -> None:
    embeddings, labels, row_ids, categories, is_rare, margins = _ids_aware_fixture()

    selection = select_ids_aware_landmarks(
        embeddings,
        labels,
        row_ids,
        margins=margins,
        m=256,
        seed=7,
        dataset="synthetic",
        categories=categories,
        is_rare=is_rare,
    )

    assert len(selection.row_ids) == len(set(selection.row_ids.tolist()))
    for bucket in ids_aware_bucket_counts(256):
        bucket_rows = set(selection.row_ids[selection.buckets == bucket].tolist())
        other_rows = set(selection.row_ids[selection.buckets != bucket].tolist())
        assert bucket_rows.isdisjoint(other_rows)


def test_ids_aware_m256_counts() -> None:
    assert ids_aware_bucket_counts(256) == {
        "rare_or_high_cost_attack": 40,
        "low_margin": 80,
        "confident_benign": 40,
        "common_attack": 40,
        "anomalous_normal_predicted": 56,
    }


def test_merge_refill_hierarchy_preserves_missing_bucket_keys() -> None:
    merged = merge_refill_hierarchy({"low_margin": ["common_attack"]})
    assert merged["low_margin"] == ("common_attack",)
    assert "anomalous_normal_predicted" in merged


def test_load_landmark_config_merges_missing_refill_buckets(tmp_path: Path) -> None:
    """Partial refill_hierarchy YAML must not omit keys required by ids_aware buckets."""
    p = tmp_path / "landmarks.yaml"
    p.write_text(
        yaml.safe_dump(
            {
                "strategy": "ids_aware",
                "M": 256,
                "seed": 1337,
                "refill_hierarchy": {
                    "common_attack": ["low_margin"],
                },
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    cfg = load_landmark_config(p)
    assert cfg.refill_hierarchy["common_attack"] == ("low_margin",)
    assert "anomalous_normal_predicted" in cfg.refill_hierarchy
    assert isinstance(cfg.refill_hierarchy["anomalous_normal_predicted"], tuple)


def test_ids_aware_refill_order() -> None:
    n = 30
    embeddings = _q4_rows(n)
    labels = np.asarray([1] + [1] * 10 + [0] * 19, dtype=np.int8)
    categories = np.asarray(["R2L"] + ["DoS"] * 10 + ["Normal"] * 19, dtype=object)
    is_rare = np.asarray([True] + [False] * 29)
    margins = np.linspace(-0.2, 0.2, n)

    selection = select_ids_aware_landmarks(
        embeddings,
        labels,
        np.arange(n),
        margins=margins,
        m=20,
        seed=5,
        dataset="synthetic",
        categories=categories,
        is_rare=is_rare,
    )

    rare_bucket = selection.buckets == "rare_or_high_cost_attack"
    assert selection.rare_exhausted is True
    assert selection.refill_count >= 1
    assert "R2L" in selection.categories[rare_bucket].tolist()
    assert int(np.sum(rare_bucket)) == ids_aware_bucket_counts(20)["rare_or_high_cost_attack"]


def test_kmeans_class_balanced_counts() -> None:
    n = 40
    labels = np.asarray([0] * 20 + [1] * 20, dtype=np.int8)
    selection = select_kmeans_balanced_landmarks(
        _q4_rows(n),
        labels,
        np.arange(n),
        m=12,
        seed=11,
        dataset="synthetic",
    )

    assert int(np.sum(selection.labels == 0)) == 6
    assert int(np.sum(selection.labels == 1)) == 6


def test_landmarks_are_train_model_only(tmp_path: Path) -> None:
    n = 40
    split = SplitBundle(
        train_model=SplitIndices("train_model", np.arange(n, dtype=np.int64)),
        validation_select=SplitIndices("validation_select", np.arange(n, n + 5)),
        validation_calibration_threshold=SplitIndices(
            "validation_calibration_threshold",
            np.arange(n + 5, n + 10),
        ),
        seed=123,
        source_n=n + 10,
    )
    emb_path, sidecar_path = _write_embedding_artifact(tmp_path, n)
    margins_path = tmp_path / "margins.parquet"
    pd.DataFrame(
        {
            "row_id": np.arange(n),
            "split": ["train_model"] * n,
            "margin": np.linspace(-1.0, 1.0, n),
        }
    ).to_parquet(margins_path)

    result = run_phase4_landmarks(
        run_root=tmp_path / "run",
        split_bundle=split,
        embedding_paths={"train_model": emb_path},
        sidecar_paths={"train_model": sidecar_path},
        margins_path=margins_path,
        config=LandmarkConfig(strategy="ids_aware", m=20, seed=3),
    )

    assert set(result.selection.row_ids.tolist()).issubset(set(range(n)))
    assert json.loads(result.metadata_path.read_text())["split"] == "train_model"


def test_no_duplicates_after_rounding() -> None:
    embeddings = _q4_rows(12)
    embeddings[5] = embeddings[4] + np.float32(1e-9)
    labels = np.asarray([0] * 6 + [1] * 6, dtype=np.int8)

    selection = select_random_stratified_landmarks(
        embeddings,
        labels,
        np.arange(12),
        m=8,
        seed=17,
        dataset="synthetic",
    )

    assert selection.duplicate_summary.duplicates_removed == 1
    rounded = np.round(selection.embeddings.astype(np.float64), 8)
    assert np.unique(rounded, axis=0).shape[0] == selection.embeddings.shape[0]


def test_duplicate_label_conflict_fails() -> None:
    embeddings = _q4_rows(6)
    embeddings[5] = embeddings[4] + np.float32(1e-9)
    labels = np.asarray([0, 0, 0, 1, 0, 1], dtype=np.int8)

    with pytest.raises(ValueError, match="conflicting labels"):
        select_random_stratified_landmarks(
            embeddings,
            labels,
            np.arange(6),
            m=4,
            seed=1,
            dataset="synthetic",
        )


def test_duplicate_label_conflict_excluded_when_not_strict() -> None:
    embeddings = _q6_rows(8)
    embeddings[6] = embeddings[2] + np.float32(1e-9)
    embeddings[7] = embeddings[2] + np.float32(2e-9)
    labels = np.asarray([0, 0, 0, 1, 1, 1, 1, 0], dtype=np.int8)
    row_ids = np.arange(8)

    pool = make_landmark_pool(
        embeddings,
        labels,
        row_ids,
        dataset="synthetic",
        strict=False,
    )

    assert pool.duplicate_summary.conflict_groups == 1
    assert pool.duplicate_summary.conflict_members_removed == 3
    assert pool.duplicate_summary.conflict_policy == "exclude_conflicts"
    assert not {2, 6, 7}.intersection(set(pool.row_ids.tolist()))


def _ids_aware_fixture() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    normal_n = 160
    rare_n = 60
    common_n = 100
    n = normal_n + rare_n + common_n
    labels = np.asarray([0] * normal_n + [1] * rare_n + [1] * common_n, dtype=np.int8)
    categories = np.asarray(
        ["Normal"] * normal_n + ["R2L"] * rare_n + ["DoS"] * common_n,
        dtype=object,
    )
    is_rare = np.asarray([False] * normal_n + [True] * rare_n + [False] * common_n)
    margins = np.concatenate(
        [
            np.linspace(-0.001, -2.0, normal_n),
            np.linspace(1.0, 2.0, rare_n),
            np.linspace(0.5, 1.5, common_n),
        ]
    )
    return _q4_rows(n), labels, np.arange(n), categories, is_rare, margins


def _write_embedding_artifact(root: Path, n: int) -> tuple[Path, Path]:
    root.mkdir(parents=True, exist_ok=True)
    embeddings = _q4_rows(n)
    labels = np.asarray([0] * (n // 2) + [1] * (n - n // 2), dtype=np.int8)
    categories = ["Normal"] * (n // 2) + ["DoS"] * (n - n // 2)
    emb_path = root / "u_train_model.npy"
    np.save(emb_path, embeddings)
    sidecar_path = root / "u_train_model.json"
    sidecar_path.write_text(
        json.dumps(
            {
                "dataset": "synthetic",
                "split": "train_model",
                "row_ids": list(range(n)),
                "labels": labels.tolist(),
                "attack_metadata": {
                    "attack_family": categories,
                    "is_rare": [False] * n,
                },
            }
        ),
        encoding="utf-8",
    )
    return emb_path, sidecar_path


def _q4_rows(n: int) -> np.ndarray:
    base = np.arange(n, dtype=np.float32)
    return np.column_stack(
        [
            base,
            base + np.float32(0.25),
            np.sin(base / np.float32(7.0)),
            np.cos(base / np.float32(5.0)),
            base / np.float32(11.0),
            np.sin(base / np.float32(13.0)),
        ]
    ).astype(np.float32)


def _q6_rows(n: int) -> np.ndarray:
    base = np.arange(n, dtype=np.float32)
    return np.column_stack(
        [
            base,
            base + np.float32(0.25),
            np.sin(base / np.float32(7.0)),
            np.cos(base / np.float32(5.0)),
            base / np.float32(11.0),
            np.sin(base / np.float32(13.0)),
        ]
    ).astype(np.float32)
