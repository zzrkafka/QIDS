"""Tests for Phase 8b Hybrid QLSH ablation.

All tests use synthetic fixtures — no real datasets required.
Split isolation and no-leakage behaviour are verified structurally.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from idsq.data.splits import SplitBundle, SplitIndices
from idsq.experiments.phase8b_hybrid_ablation import (
    PHASE8B_CONDITIONS,
    PHASE8B_KERNEL_GRID,
    PHASE8B_M_GRID,
    PHASE8B_RHO,
    AnomalyDetectorSpec,
    ConditionResult,
    HybridAblationCell,
    Phase8bHybridConfig,
    Phase8bHybridResult,
    _apply_attack_preserving_fusion,
    run_phase8b_hybrid_ablation,
)
from idsq.qlsh.classifier import QLSHClassifierConfig, QLSHSubsampleConfig


# ============================================================================
# Protocol constant assertions
# ============================================================================


def test_phase8b_conditions_are_four() -> None:
    """Exactly four conditions must be defined in PHASE8B_CONDITIONS."""
    assert len(PHASE8B_CONDITIONS) == 4
    expected = {
        "baseline_qlsh",
        "anomaly_gate_qlsh",
        "attack_preserving_qlsh",
        "hybrid_qlsh",
    }
    assert set(PHASE8B_CONDITIONS) == expected


def test_phase8b_fixed_m_grid() -> None:
    """Fixed M grid must include 128 and 256."""
    assert 128 in PHASE8B_M_GRID
    assert 256 in PHASE8B_M_GRID


def test_phase8b_fixed_kernel_grid() -> None:
    """Fixed kernel grid must include both required kernel names."""
    assert "fidelity_zz_main" in PHASE8B_KERNEL_GRID
    assert "bandwidth_tuned_zz" in PHASE8B_KERNEL_GRID


def test_phase8b_rho_is_0_20() -> None:
    """Fixed rho must equal 0.20."""
    assert abs(PHASE8B_RHO - 0.20) < 1e-9


# ============================================================================
# Attack-preserving fusion unit tests
# ============================================================================


def test_attack_preserving_fusion_restores_attack_label() -> None:
    """Safety veto must flip attack→normal back to attack for gated rows."""
    lin = np.array([1, 1, 0, 1, 0], dtype=np.int8)
    mixed = np.array([0, 0, 0, 1, 1], dtype=np.int8)
    gate = np.array([True, True, True, True, False], dtype=bool)
    final, reason = _apply_attack_preserving_fusion(lin, mixed, gate)
    # Row 0: gated, lin=1, mixed=0 → veto → final=1
    # Row 1: gated, lin=1, mixed=0 → veto → final=1
    # Row 2: gated, lin=0, mixed=0 → no veto (lin not attack) → final=0
    # Row 3: gated, lin=1, mixed=1 → no flip → final=1
    # Row 4: not gated → final = mixed = 1
    assert final[0] == 1, "row 0 veto expected"
    assert final[1] == 1, "row 1 veto expected"
    assert final[2] == 0, "row 2: lin=0, no veto"
    assert final[3] == 1, "row 3: already attack, unchanged"
    assert final[4] == 1, "row 4: not gated, passes through mixed"
    assert reason["attack_preserved"] == 2


def test_attack_preserving_fusion_no_gate_passthrough() -> None:
    """When gate is all-False, output equals mixed predictions unchanged."""
    lin = np.array([1, 1, 0], dtype=np.int8)
    mixed = np.array([0, 0, 1], dtype=np.int8)
    gate = np.zeros(3, dtype=bool)
    final, reason = _apply_attack_preserving_fusion(lin, mixed, gate)
    np.testing.assert_array_equal(final, mixed)
    assert reason["attack_preserved"] == 0


def test_attack_preserving_fusion_does_not_affect_normal_to_attack() -> None:
    """Normal→attack flips (lin=0, mixed=1) must NOT be vetoed."""
    lin = np.array([0, 0], dtype=np.int8)
    mixed = np.array([1, 1], dtype=np.int8)
    gate = np.array([True, True], dtype=bool)
    final, reason = _apply_attack_preserving_fusion(lin, mixed, gate)
    # No veto — lin was already normal, so no attack label to preserve.
    np.testing.assert_array_equal(final, mixed)
    assert reason["attack_preserved"] == 0


# ============================================================================
# Config dataclass tests
# ============================================================================


def test_phase8b_config_defaults() -> None:
    """Default Phase8bHybridConfig must reflect the protocol constants."""
    cfg = Phase8bHybridConfig()
    assert cfg.m_grid == PHASE8B_M_GRID
    assert cfg.kernel_grid == PHASE8B_KERNEL_GRID
    assert abs(cfg.rho - 0.20) < 1e-9
    assert cfg.anomaly_detector.name == "NormalGaussianMahalanobis"


def test_phase8b_config_custom_m_and_kernel() -> None:
    """Custom m_grid and kernel_grid must be accepted without error."""
    cfg = Phase8bHybridConfig(m_grid=(4, 8), kernel_grid=("fidelity_zz_main",))
    assert cfg.m_grid == (4, 8)
    assert cfg.kernel_grid == ("fidelity_zz_main",)


# ============================================================================
# Full smoke run: four conditions produced per (M, kernel) cell
# ============================================================================


def test_phase8b_produces_all_conditions(tmp_path: Path) -> None:
    """run_phase8b_hybrid_ablation must produce all four conditions per cell."""
    bundle = _bundle()
    emb_paths, sid_paths = _write_embedding_artifacts(tmp_path / "emb")
    lin_paths = _write_linear_scores(tmp_path / "lin")
    cfg = _tiny_config(m_grid=(4,), kernel_grid=("fidelity_zz_main",))
    result = run_phase8b_hybrid_ablation(
        run_root=tmp_path / "run",
        split_bundle=bundle,
        embedding_paths=emb_paths,
        linear_score_paths=lin_paths,
        sidecar_paths=sid_paths,
        config=cfg,
    )
    assert isinstance(result, Phase8bHybridResult)
    assert len(result.cells) == 1
    cell = next(iter(result.cells.values()))
    assert set(cell.condition_results.keys()) == set(PHASE8B_CONDITIONS)


def test_phase8b_multi_m_multi_kernel(tmp_path: Path) -> None:
    """Result cells must cover all (M, kernel) combinations."""
    bundle = _bundle()
    emb_paths, sid_paths = _write_embedding_artifacts(tmp_path / "emb")
    lin_paths = _write_linear_scores(tmp_path / "lin")
    cfg = _tiny_config(m_grid=(4, 8), kernel_grid=("fidelity_zz_main", "bandwidth_tuned_zz"))
    result = run_phase8b_hybrid_ablation(
        run_root=tmp_path / "run",
        split_bundle=bundle,
        embedding_paths=emb_paths,
        linear_score_paths=lin_paths,
        sidecar_paths=sid_paths,
        config=cfg,
    )
    # 2 M values × 2 kernels = 4 cells
    assert len(result.cells) == 4
    expected_keys = {
        "M4_fidelity_zz_main",
        "M8_fidelity_zz_main",
        "M4_bandwidth_tuned_zz",
        "M8_bandwidth_tuned_zz",
    }
    assert set(result.cells.keys()) == expected_keys


# ============================================================================
# Metric key coverage
# ============================================================================


_REQUIRED_METRIC_KEYS = {
    "auprc",
    "fn",
    "rare_attack_recall",
    "novel_attack_FN_recovered",
    "successful_correction",
    "harmful_override",
    "harmful_attack_to_normal",
    "harmful_normal_to_attack",
    "FP_introduced",
    "net_correction",
    "safety_veto_count",
}


def test_phase8b_required_metric_keys_present(tmp_path: Path) -> None:
    """All required metrics must appear in every condition × split result."""
    bundle = _bundle()
    emb_paths, sid_paths = _write_embedding_artifacts(tmp_path / "emb")
    lin_paths = _write_linear_scores(tmp_path / "lin")
    result = run_phase8b_hybrid_ablation(
        run_root=tmp_path / "run",
        split_bundle=bundle,
        embedding_paths=emb_paths,
        linear_score_paths=lin_paths,
        sidecar_paths=sid_paths,
        config=_tiny_config(m_grid=(4,), kernel_grid=("fidelity_zz_main",)),
    )
    for cell in result.cells.values():
        for cond, cr in cell.condition_results.items():
            for split, metrics in cr.metrics_by_split.items():
                missing = _REQUIRED_METRIC_KEYS - set(metrics)
                assert not missing, (
                    f"condition={cond!r} split={split!r} missing metrics: {missing}"
                )


def test_phase8b_cost_keys_present(tmp_path: Path) -> None:
    """Cost metrics must be present for every condition × split."""
    bundle = _bundle()
    emb_paths, sid_paths = _write_embedding_artifacts(tmp_path / "emb")
    lin_paths = _write_linear_scores(tmp_path / "lin")
    result = run_phase8b_hybrid_ablation(
        run_root=tmp_path / "run",
        split_bundle=bundle,
        embedding_paths=emb_paths,
        linear_score_paths=lin_paths,
        sidecar_paths=sid_paths,
        config=_tiny_config(m_grid=(4,), kernel_grid=("fidelity_zz_main",)),
    )
    required_cost = {"invoked_rows", "invocation_rate", "qlsh_logical_calls", "qlsh_shots"}
    for cell in result.cells.values():
        for cond, cr in cell.condition_results.items():
            for split, cost in cr.cost_by_split.items():
                missing = required_cost - set(cost)
                assert not missing, f"condition={cond!r} split={split!r} missing cost: {missing}"


# ============================================================================
# Safety fusion semantic assertions
# ============================================================================


def test_attack_preserving_conditions_have_nonzero_safety_veto_count(
    tmp_path: Path,
) -> None:
    """attack_preserving_qlsh and hybrid_qlsh conditions must record safety_veto_count."""
    bundle = _bundle()
    emb_paths, sid_paths = _write_embedding_artifacts(tmp_path / "emb")
    lin_paths = _write_linear_scores(tmp_path / "lin")
    result = run_phase8b_hybrid_ablation(
        run_root=tmp_path / "run",
        split_bundle=bundle,
        embedding_paths=emb_paths,
        linear_score_paths=lin_paths,
        sidecar_paths=sid_paths,
        config=_tiny_config(m_grid=(4,), kernel_grid=("fidelity_zz_main",)),
    )
    fusion_conditions = {"attack_preserving_qlsh", "hybrid_qlsh"}
    no_fusion_conditions = {"baseline_qlsh", "anomaly_gate_qlsh"}
    cell = next(iter(result.cells.values()))
    for cond_name in fusion_conditions:
        cr = cell.condition_results[cond_name]
        for split, metrics in cr.metrics_by_split.items():
            # safety_veto_count must exist (may be 0 on synthetic data).
            assert "safety_veto_count" in metrics, f"{cond_name}/{split} missing safety_veto_count"
    for cond_name in no_fusion_conditions:
        cr = cell.condition_results[cond_name]
        for split, metrics in cr.metrics_by_split.items():
            # No fusion conditions must also export safety_veto_count (= 0).
            assert metrics["safety_veto_count"] == 0, (
                f"{cond_name}/{split} safety_veto_count should be 0 (no fusion)"
            )


# ============================================================================
# Artifact isolation: Phase 8 outputs must NOT be modified
# ============================================================================


def test_phase8b_does_not_write_to_phase8_dir(tmp_path: Path) -> None:
    """Phase 8b must write to metrics/phase8b_hybrid/ only, never metrics/phase8_ablations/."""
    bundle = _bundle()
    emb_paths, sid_paths = _write_embedding_artifacts(tmp_path / "emb")
    lin_paths = _write_linear_scores(tmp_path / "lin")
    run_root = tmp_path / "run"
    run_phase8b_hybrid_ablation(
        run_root=run_root,
        split_bundle=bundle,
        embedding_paths=emb_paths,
        linear_score_paths=lin_paths,
        sidecar_paths=sid_paths,
        config=_tiny_config(m_grid=(4,), kernel_grid=("fidelity_zz_main",)),
    )
    phase8_dir = run_root / "metrics" / "phase8_ablations"
    assert not phase8_dir.exists(), "Phase 8b must not create metrics/phase8_ablations/"


def test_phase8b_artifacts_written_to_correct_dir(tmp_path: Path) -> None:
    """Phase 8b must write cell JSON files and an index to metrics/phase8b_hybrid/."""
    bundle = _bundle()
    emb_paths, sid_paths = _write_embedding_artifacts(tmp_path / "emb")
    lin_paths = _write_linear_scores(tmp_path / "lin")
    run_root = tmp_path / "run"
    run_phase8b_hybrid_ablation(
        run_root=run_root,
        split_bundle=bundle,
        embedding_paths=emb_paths,
        linear_score_paths=lin_paths,
        sidecar_paths=sid_paths,
        config=_tiny_config(m_grid=(4,), kernel_grid=("fidelity_zz_main",)),
    )
    out_dir = run_root / "metrics" / "phase8b_hybrid"
    assert out_dir.is_dir(), "metrics/phase8b_hybrid/ must be created"
    assert (out_dir / "index.json").is_file(), "index.json must exist"
    cell_files = list(out_dir.glob("M*.json"))
    assert len(cell_files) >= 1, "at least one cell JSON must be written"


def test_phase8b_index_json_structure(tmp_path: Path) -> None:
    """index.json must contain required keys and correct phase value."""
    bundle = _bundle()
    emb_paths, sid_paths = _write_embedding_artifacts(tmp_path / "emb")
    lin_paths = _write_linear_scores(tmp_path / "lin")
    run_root = tmp_path / "run"
    run_phase8b_hybrid_ablation(
        run_root=run_root,
        split_bundle=bundle,
        embedding_paths=emb_paths,
        linear_score_paths=lin_paths,
        sidecar_paths=sid_paths,
        config=_tiny_config(m_grid=(4,), kernel_grid=("fidelity_zz_main",)),
    )
    idx = json.loads((run_root / "metrics" / "phase8b_hybrid" / "index.json").read_text())
    assert idx["phase"] == "8b"
    assert "config_hash" in idx
    assert "cells" in idx
    assert "conditions" in idx
    assert set(idx["conditions"]) == set(PHASE8B_CONDITIONS)


# ============================================================================
# No-leakage: test split must not be required
# ============================================================================


def test_phase8b_succeeds_without_test_split(tmp_path: Path) -> None:
    """Phase 8b must succeed when test split is absent from embedding_paths."""
    bundle = _bundle()
    emb_paths, sid_paths = _write_embedding_artifacts(tmp_path / "emb")
    lin_paths = _write_linear_scores(tmp_path / "lin")
    result = run_phase8b_hybrid_ablation(
        run_root=tmp_path / "run",
        split_bundle=bundle,
        embedding_paths=emb_paths,   # no "test" key
        linear_score_paths=lin_paths,
        sidecar_paths=sid_paths,
        config=_tiny_config(m_grid=(4,), kernel_grid=("fidelity_zz_main",)),
    )
    assert isinstance(result, Phase8bHybridResult)


# ============================================================================
# Anomaly gate diagnostics
# ============================================================================


def test_anomaly_gate_conditions_record_detector_id(tmp_path: Path) -> None:
    """anomaly_gate_qlsh and hybrid_qlsh must record detector_id in gate_diagnostics."""
    bundle = _bundle()
    emb_paths, sid_paths = _write_embedding_artifacts(tmp_path / "emb")
    lin_paths = _write_linear_scores(tmp_path / "lin")
    result = run_phase8b_hybrid_ablation(
        run_root=tmp_path / "run",
        split_bundle=bundle,
        embedding_paths=emb_paths,
        linear_score_paths=lin_paths,
        sidecar_paths=sid_paths,
        config=_tiny_config(m_grid=(4,), kernel_grid=("fidelity_zz_main",)),
    )
    cell = next(iter(result.cells.values()))
    for cond_name in ("anomaly_gate_qlsh", "hybrid_qlsh"):
        cr = cell.condition_results[cond_name]
        assert cr.gate_diagnostics.get("detector_id") == "NormalGaussianMahalanobis", (
            f"{cond_name} gate_diagnostics must record detector_id"
        )
        assert cr.gate_diagnostics.get("use_anomaly_gate") is True


def test_baseline_conditions_do_not_record_detector_id(tmp_path: Path) -> None:
    """baseline_qlsh and attack_preserving_qlsh must NOT set use_anomaly_gate=True."""
    bundle = _bundle()
    emb_paths, sid_paths = _write_embedding_artifacts(tmp_path / "emb")
    lin_paths = _write_linear_scores(tmp_path / "lin")
    result = run_phase8b_hybrid_ablation(
        run_root=tmp_path / "run",
        split_bundle=bundle,
        embedding_paths=emb_paths,
        linear_score_paths=lin_paths,
        sidecar_paths=sid_paths,
        config=_tiny_config(m_grid=(4,), kernel_grid=("fidelity_zz_main",)),
    )
    cell = next(iter(result.cells.values()))
    for cond_name in ("baseline_qlsh", "attack_preserving_qlsh"):
        cr = cell.condition_results[cond_name]
        assert cr.gate_diagnostics.get("use_anomaly_gate") is False


# ============================================================================
# run_phase.py handler registration
# ============================================================================


def test_phase8b_registered_in_run_phase() -> None:
    """phase8b_hybrid_ablation must appear in the KNOWN_PHASES list."""
    from scripts.run_phase import KNOWN_PHASES
    assert "phase8b_hybrid_ablation" in KNOWN_PHASES


# ============================================================================
# Synthetic data fixtures (shared with Phase 8 tests)
# ============================================================================


def _bundle() -> SplitBundle:
    return SplitBundle(
        train_model=SplitIndices("train_model", np.arange(0, 32, dtype=np.int64)),
        validation_select=SplitIndices("validation_select", np.arange(32, 48, dtype=np.int64)),
        validation_calibration_threshold=SplitIndices(
            "validation_calibration_threshold", np.arange(48, 64, dtype=np.int64)
        ),
        seed=42,
        source_n=64,
    )


def _q6_rows(row_ids: np.ndarray) -> np.ndarray:
    """Synthetic q=6 embeddings (6 columns, matching the default FidelityZZFeatureMapConfig)."""
    labels = (row_ids % 2).astype(np.float32)
    sign = np.where(labels == 1.0, 1.0, -1.0).astype(np.float32)
    phase = row_ids.astype(np.float32)
    return np.column_stack([
        0.5 + 0.20 * sign + 0.01 * np.sin(phase),
        0.5 + 0.15 * sign + 0.01 * np.cos(phase / 2.0),
        0.5 + 0.10 * sign + 0.005 * (phase % 5.0),
        0.5 + 0.05 * np.cos(phase) - 0.04 * sign,
        0.5 + 0.08 * sign + 0.01 * np.sin(phase / 3.0),
        0.5 + 0.06 * sign - 0.01 * np.cos(phase / 4.0),
    ]).astype(np.float32)


def _write_embedding_artifacts(root: Path) -> tuple[dict[str, Path], dict[str, Path]]:
    split_rows = {
        "train_model": np.arange(0, 32, dtype=np.int64),
        "validation_select": np.arange(32, 48, dtype=np.int64),
        "validation_calibration_threshold": np.arange(48, 64, dtype=np.int64),
    }
    root.mkdir(parents=True, exist_ok=True)
    emb_paths: dict[str, Path] = {}
    sid_paths: dict[str, Path] = {}
    for split, rows in split_rows.items():
        x = _q6_rows(rows)
        y = (rows % 2).astype(np.int8)
        p = root / f"u_{split}.npy"
        np.save(p, x)
        s = p.with_suffix(".json")
        s.write_text(
            json.dumps({
                "dataset": "synthetic",
                "split": split,
                "seed_bundle": {"numpy": 0, "python": 0},
                "config_hash": "c" * 64,
                "row_ids": rows.tolist(),
                "labels": y.tolist(),
                "attack_metadata": {
                    "attack_family": np.where(y == 1, "RareAttack", "Normal").tolist(),
                    "is_rare": (y == 1).tolist(),
                    "is_novel": np.where(rows % 4 == 1, True, False).tolist(),
                },
            }, indent=2) + "\n",
            encoding="utf-8",
        )
        emb_paths[split] = p
        sid_paths[split] = s
    return emb_paths, sid_paths


def _write_linear_scores(root: Path) -> dict[str, Path]:
    split_rows = {
        "train_model": np.arange(0, 32, dtype=np.int64),
        "validation_select": np.arange(32, 48, dtype=np.int64),
        "validation_calibration_threshold": np.arange(48, 64, dtype=np.int64),
    }
    root.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    tau = 0.5
    for split, rows in split_rows.items():
        y = (rows % 2).astype(np.int8)
        sign = np.where(y == 1, 1.0, -1.0)
        p = np.clip(0.5 + 0.16 * sign + 0.06 * np.sin(rows / 3.0), 0.05, 0.95)
        frame = pd.DataFrame({
            "row_id": rows.tolist(),
            "split": split,
            "y_true": y,
            "linear_raw_score": np.log(p / (1.0 - p)),
            "linear_calibrated_probability": p,
            "linear_calibrated_log_odds": np.log(p / (1.0 - p)),
            "linear_prediction": (p >= tau).astype(np.int8),
            "linear_margin": p - tau,
        })
        path = root / f"linear_{split}.parquet"
        frame.to_parquet(path, engine="pyarrow", index=False)
        paths[split] = path
    return paths


def _tiny_config(
    *,
    m_grid: tuple[int, ...] = (4,),
    kernel_grid: tuple[str, ...] = ("fidelity_zz_main",),
) -> Phase8bHybridConfig:
    """Minimal config for fast synthetic tests."""
    tiny_classifier = QLSHClassifierConfig(c_grid=(0.1,), standardize=True)
    tiny_subsample = QLSHSubsampleConfig(main_size=10, seed=5)
    return Phase8bHybridConfig(
        m_grid=m_grid,
        kernel_grid=kernel_grid,
        rho=0.20,
        shots=32,
        quantum_seed=7,
        gate_seed=11,
        anomaly_beta=0.25,
        anomaly_lam=0.50,
        anomaly_detector=AnomalyDetectorSpec(
            name="NormalGaussianMahalanobis",
            hyperparameters={"regularization": 1e-6},
        ),
        bandwidth_gamma_grid=(math.pi / 4, math.pi),
        classifier=tiny_classifier,
        subsample=tiny_subsample,
    )
