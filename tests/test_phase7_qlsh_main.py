"""Tests for Phase 7 gated QLSH main orchestration."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from idsq.data.splits import SplitBundle, SplitIndices
from idsq.experiments.phase7_qlsh_main import (
    Phase7QLSHMainConfig,
    qlsh_gated_cost_metrics,
    run_phase7_qlsh_main,
)
from idsq.experiments.registry import canonical_gated_qlsh_name, phase7_qlsh_alias_mapping
from idsq.qlsh.classifier import QLSHClassifierConfig, QLSHSubsampleConfig


def test_phase7_model_naming_registry() -> None:
    name = canonical_gated_qlsh_name(
        gate="IDS-FN",
        reference="random_stratified",
        kernel="fidelity_zz_main",
        M=256,
        rho=0.20,
    )

    assert name == "GatedQLSH__gate=IDS-FN__ref=random_stratified__kernel=fidelity_zz_main__M=256__rho=0.20"
    aliases = phase7_qlsh_alias_mapping()
    assert aliases["Random-Gated-QLSH@rho=0.10"] == (
        "GatedQLSH__gate=Random__ref=random_stratified__kernel=fidelity_zz_main__M=256__rho=0.10"
    )
    assert aliases["IDSRef-Gated-QLSH@rho=0.30"] == (
        "GatedQLSH__gate=IDSRef__ref=ids_aware__kernel=fidelity_zz_main__M=256__rho=0.30"
    )


def test_qlsh_cost_accounting_formulas() -> None:
    metrics = qlsh_gated_cost_metrics(n_rows=10, invoked=3, M=256, shots=1024)

    assert metrics["qlsh_logical_calls"] == 3 * 256
    assert metrics["qlsh_shots"] == 3 * 256 * 1024
    assert metrics["invocation_rate"] == pytest.approx(0.3)


def test_phase7_cache_reuse_and_miss_behavior(tmp_path: Path) -> None:
    bundle = _bundle()
    embedding_paths, sidecar_paths = _write_embedding_artifacts(tmp_path / "embeddings")
    linear_paths = _write_linear_scores(tmp_path / "linear_scores")
    config = _tiny_config(shots=32, gates=("Random",))
    cache_dir = tmp_path / "quantum_cache"

    first = run_phase7_qlsh_main(
        run_root=tmp_path / "run_first",
        split_bundle=bundle,
        embedding_paths=embedding_paths,
        sidecar_paths=sidecar_paths,
        linear_score_paths=linear_paths,
        config=config,
        cache_dir=cache_dir,
    )
    second = run_phase7_qlsh_main(
        run_root=tmp_path / "run_second",
        split_bundle=bundle,
        embedding_paths=embedding_paths,
        sidecar_paths=sidecar_paths,
        linear_score_paths=linear_paths,
        config=config,
        cache_dir=cache_dir,
    )
    miss = run_phase7_qlsh_main(
        run_root=tmp_path / "run_miss",
        split_bundle=bundle,
        embedding_paths=embedding_paths,
        sidecar_paths=sidecar_paths,
        linear_score_paths=linear_paths,
        config=_tiny_config(shots=64, gates=("Random",)),
        cache_dir=cache_dir,
    )

    assert first.cache_stats_by_reference["random_stratified"].misses == len(embedding_paths)
    assert second.cache_stats_by_reference["random_stratified"].hits == len(embedding_paths)
    assert miss.cache_stats_by_reference["random_stratified"].misses == len(embedding_paths)


def test_phase7_gated_prediction_row_alignment(tmp_path: Path) -> None:
    bundle = _bundle()
    embedding_paths, sidecar_paths = _write_embedding_artifacts(tmp_path / "embeddings")
    linear_paths = _write_linear_scores(tmp_path / "linear_scores")

    result = run_phase7_qlsh_main(
        run_root=tmp_path / "run",
        split_bundle=bundle,
        embedding_paths=embedding_paths,
        sidecar_paths=sidecar_paths,
        linear_score_paths=linear_paths,
        config=_tiny_config(gates=("Random", "KMeans", "LowMargin", "IDS-FN", "IDSRef")),
    )

    assert len(result.heads) == 5
    for head in result.heads.values():
        export = head.prediction_exports["validation_calibration_threshold"]
        assert export.frame["row_id"].tolist() == list(range(48, 64))
        assert export.frame["split"].unique().tolist() == ["validation_calibration_threshold"]
        assert export.parquet_path.exists()
        assert head.metrics_path.exists()
        assert head.diagnostics_path.exists()


def test_phase7_attack_preserving_no_attack_to_normal_flip() -> None:
    """attack_preserving safety fusion must prevent quantum head from flipping attack→normal.

    This is a unit test that directly verifies the attack-preserving constraint:
    if the linear model said attack (pred_lin=1) and the gate was invoked,
    the final prediction must remain attack regardless of what the QLSH head said.

    The _export_head_outputs function applies apply_safety_fusion with
    attack_preserving policy before computing metrics and exporting predictions.
    """
    from idsq.fusion.policy import apply_safety_fusion

    # Simulate a gated batch: 8 rows with various combinations.
    # Rows where linear=attack (1) must not be flipped to normal by the quantum head.
    pred_linear = np.array([1, 1, 1, 0, 0, 1, 0, 1], dtype=np.int8)
    # Quantum candidate: flips rows 0, 1, 5, 7 from attack(1) to normal(0) — all invalid.
    pred_candidate = np.array([0, 0, 1, 1, 0, 0, 1, 0], dtype=np.int8)
    gate_mask = np.array([True, True, True, True, True, True, False, True], dtype=bool)

    result = apply_safety_fusion(pred_linear, pred_candidate, policy="attack_preserving")
    final = result.final_pred

    # For every gated row where linear said attack, final must also be attack.
    gated_attack_rows = gate_mask & (pred_linear == 1)
    assert (final[gated_attack_rows] == 1).all(), (
        f"attack→normal flips remain after safety fusion: "
        f"{int((final[gated_attack_rows] == 0).sum())} violation(s)"
    )
    # Normal→attack flips (FN recovery) must NOT be blocked.
    gated_fn_rows = gate_mask & (pred_linear == 0) & (pred_candidate == 1)
    assert (final[gated_fn_rows] == 1).all(), "FN recovery must not be suppressed"
    # Non-gated rows must be unchanged.
    assert (final[~gate_mask] == pred_candidate[~gate_mask]).all()
    # Safety veto count must equal the number of blocked attack→normal flips.
    blocked = int(np.sum(gate_mask & (pred_linear == 1) & (pred_candidate == 0)))
    assert result.safety_veto_count == blocked


def _tiny_config(*, shots: int = 32, gates: tuple[str, ...] = ("Random",)) -> Phase7QLSHMainConfig:
    return Phase7QLSHMainConfig(
        M=4,
        shots=shots,
        invocation_rates=(0.25,),
        gates=gates,
        classifier=QLSHClassifierConfig(c_grid=(0.1,), standardize=True),
        subsample=QLSHSubsampleConfig(main_size=12, seed=5),
        quantum_seed=9,
        gate_seed=17,
        kmeans_gate_clusters=3,
    )


def _bundle() -> SplitBundle:
    return SplitBundle(
        train_model=SplitIndices("train_model", np.arange(0, 32, dtype=np.int64)),
        validation_select=SplitIndices("validation_select", np.arange(32, 48, dtype=np.int64)),
        validation_calibration_threshold=SplitIndices(
            "validation_calibration_threshold",
            np.arange(48, 64, dtype=np.int64),
        ),
        seed=123,
        source_n=76,
    )


def _write_embedding_artifacts(root: Path) -> tuple[dict[str, Path], dict[str, Path]]:
    split_rows = {
        "train_model": np.arange(0, 32, dtype=np.int64),
        "validation_select": np.arange(32, 48, dtype=np.int64),
        "validation_calibration_threshold": np.arange(48, 64, dtype=np.int64),
        "test": np.arange(64, 76, dtype=np.int64),
    }
    embedding_paths: dict[str, Path] = {}
    sidecar_paths: dict[str, Path] = {}
    root.mkdir(parents=True, exist_ok=True)
    for split, rows in split_rows.items():
        X = _q4_rows(rows)
        y = (rows % 2).astype(np.int8)
        emb_path = root / f"u_{split}.npy"
        np.save(emb_path, X)
        sidecar = emb_path.with_suffix(".json")
        sidecar.write_text(
            json.dumps(
                {
                    "dataset": "synthetic",
                    "split": split,
                    "seed_bundle": {"numpy": 0, "python": 0},
                    "config_hash": "c" * 64,
                    "row_ids": rows.tolist(),
                    "labels": y.tolist(),
                    "attack_metadata": {
                        "attack_family": np.where(y == 1, "RareAttack", "Normal").tolist(),
                        "is_rare": (y == 1).tolist(),
                    },
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        embedding_paths[split] = emb_path
        sidecar_paths[split] = sidecar
    return embedding_paths, sidecar_paths


def _write_linear_scores(root: Path) -> dict[str, Path]:
    split_rows = {
        "train_model": np.arange(0, 32, dtype=np.int64),
        "validation_select": np.arange(32, 48, dtype=np.int64),
        "validation_calibration_threshold": np.arange(48, 64, dtype=np.int64),
        "test": np.arange(64, 76, dtype=np.int64),
    }
    root.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    tau = 0.5
    for split, rows in split_rows.items():
        y = (rows % 2).astype(np.int8)
        sign = np.where(y == 1, 1.0, -1.0)
        p = np.clip(0.5 + 0.16 * sign + 0.06 * np.sin(rows / 3.0), 0.05, 0.95)
        frame = pd.DataFrame(
            {
                "row_id": rows.tolist(),
                "split": split,
                "y_true": y,
                "linear_raw_score": np.log(p / (1.0 - p)),
                "linear_calibrated_probability": p,
                "linear_calibrated_log_odds": np.log(p / (1.0 - p)),
                "linear_prediction": (p >= tau).astype(np.int8),
                "linear_margin": p - tau,
            }
        )
        path = root / f"linear_{split}.parquet"
        frame.to_parquet(path, engine="pyarrow", index=False)
        paths[split] = path
    return paths


def _q4_rows(row_ids: np.ndarray) -> np.ndarray:
    labels = (row_ids % 2).astype(np.float32)
    sign = np.where(labels == 1.0, 1.0, -1.0).astype(np.float32)
    phase = row_ids.astype(np.float32)
    return np.column_stack(
        [
            0.5 + 0.20 * sign + 0.01 * np.sin(phase),
            0.5 + 0.15 * sign + 0.01 * np.cos(phase / 2.0),
            0.5 + 0.10 * sign + 0.005 * (phase % 5.0),
            0.5 + 0.05 * np.cos(phase) - 0.04 * sign,
            0.5 + 0.08 * sign + 0.003 * (phase % 7.0),
            0.5 + 0.06 * np.sin(phase / 3.0) - 0.02 * sign,
        ]
    ).astype(np.float32)
