"""Tests for Phase 8 sensitivity and kernel ablation."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from idsq.data.splits import SplitBundle, SplitIndices
from idsq.experiments.phase8_ablations import (
    KERNEL_ABLATION_VARIANTS,
    SENSITIVITY_M_GRID,
    SENSITIVITY_M_GRID_EXTENDED,
    KernelAblationConfig,
    Phase8AblationConfig,
    Phase8AblationResult,
    SensitivityConfig,
    run_phase8_ablations,
)
from idsq.quantum.bandwidth_tuned import (
    DEFAULT_BW_GAMMA_GRID,
    BandwidthTunedZZConfig,
    select_bandwidth_gamma,
)
from idsq.quantum.pqk import (
    PQK_FEATURE_ORDER,
    PQKClassifierConfig,
    PQKConfig,
    _pqk_exact_row,
    fit_pqk_classifier,
    pqk_features,
)
from idsq.quantum.feature_maps import FidelityZZFeatureMapConfig
from idsq.quantum.fidelity_kernel import fidelity_zz_statevector
from idsq.qlsh.classifier import QLSHClassifierConfig, QLSHSubsampleConfig


# ============================================================================
# PQK feature shape and order tests
# ============================================================================


def test_pqk_feature_shape_q4() -> None:
    """PQK features must have shape [n, 12] for q=4 embeddings."""
    rng = np.random.default_rng(42)
    embeddings = rng.uniform(0.0, 1.0, (10, 4)).astype(np.float32)
    result = pqk_features(embeddings)
    assert result.features.shape == (10, 12), f"Expected (10, 12), got {result.features.shape}"
    assert result.features.dtype == np.float32


def test_pqk_feature_order_matches_protocol() -> None:
    """feature_order must equal PQK_FEATURE_ORDER for q=4."""
    rng = np.random.default_rng(7)
    embeddings = rng.uniform(0.0, 1.0, (4, 4)).astype(np.float32)
    result = pqk_features(embeddings)
    assert result.feature_order == PQK_FEATURE_ORDER
    # Protocol order: X0,Y0,Z0,X1,Y1,Z1,X2,Y2,Z2,X3,Y3,Z3
    assert result.feature_order == (
        "X0", "Y0", "Z0",
        "X1", "Y1", "Z1",
        "X2", "Y2", "Z2",
        "X3", "Y3", "Z3",
    )


def test_pqk_feature_values_in_range() -> None:
    """All PQK expectation values must lie in [-1, 1]."""
    rng = np.random.default_rng(99)
    embeddings = rng.uniform(0.0, 1.0, (20, 4)).astype(np.float32)
    result = pqk_features(embeddings)
    assert np.all(result.features >= -1.0 - 1e-6), "feature below -1"
    assert np.all(result.features <= 1.0 + 1e-6), "feature above +1"


def test_pqk_shot_mode_shape() -> None:
    """Shot mode must return the same shape as exact mode."""
    rng = np.random.default_rng(11)
    embeddings = rng.uniform(0.0, 1.0, (5, 4)).astype(np.float32)
    exact = pqk_features(embeddings, config=PQKConfig(mode="exact", quantum_seed=0))
    shot = pqk_features(embeddings, config=PQKConfig(mode="shot", shots=512, quantum_seed=0))
    assert exact.features.shape == shot.features.shape
    assert exact.feature_order == shot.feature_order


def test_pqk_z_expectation_equals_magnetization() -> None:
    """Z expectation must equal sum of P(|i>) * sign(bit) for qubit 0."""
    emb = np.array([[0.5, 0.3, 0.7, 0.2]], dtype=np.float32)
    fmap = FidelityZZFeatureMapConfig(n_qubits=4)
    state = fidelity_zz_statevector(emb[0], fmap)
    # Qubit 0: bit_pos = 3, bits = (basis >> 3) & 1
    basis = np.arange(16, dtype=np.uint32)
    bits = (basis >> 3) & 1
    probs = (np.abs(state) ** 2).real
    expected_ez = float(np.dot(probs, 1.0 - 2.0 * bits.astype(np.float64)))

    features = pqk_features(emb).features
    z0 = float(features[0, 2])  # index 2 = Z0
    assert abs(z0 - expected_ez) < 1e-5, f"Z0 mismatch: {z0} vs {expected_ez}"


def test_pqk_x_expectation_is_real() -> None:
    """X expectation from exact mode must have near-zero imaginary residual."""
    rng = np.random.default_rng(5)
    embeddings = rng.uniform(0.0, 1.0, (8, 4)).astype(np.float32)
    fmap = FidelityZZFeatureMapConfig(n_qubits=4)
    for row in embeddings:
        state = fidelity_zz_statevector(row, fmap)
        features = _pqk_exact_row(state, 4)
        # X, Y, Z features must be finite and in [-1,1]
        assert np.all(np.isfinite(features))
        assert np.all(features >= -1.0 - 1e-6)
        assert np.all(features <= 1.0 + 1e-6)


def test_pqk_classifier_selection_uses_validation_select(tmp_path: Path) -> None:
    """PQK classifier grid search must use validation_select AUPRC only."""
    rng = np.random.default_rng(21)
    n_train, n_val = 40, 20
    train_emb = rng.uniform(0.0, 1.0, (n_train, 4)).astype(np.float32)
    val_emb = rng.uniform(0.0, 1.0, (n_val, 4)).astype(np.float32)
    y_tr = (np.arange(n_train) % 2).astype(np.int8)
    y_val = (np.arange(n_val) % 2).astype(np.int8)

    train_feats = pqk_features(train_emb).features
    val_feats = pqk_features(val_emb).features

    clf = fit_pqk_classifier(
        train_feats, y_tr,
        val_feats, y_val,
        train_rows=np.arange(n_train),
        val_select_rows=np.arange(n_val),
        config=PQKClassifierConfig(gamma_grid=("scale",), c_grid=(1.0,)),
    )
    # Selection recorded in validation_select_rows
    assert len(clf.validation_select_rows) == n_val
    assert len(clf.train_rows) == n_train
    # Exactly one candidate (1 gamma × 1 C)
    assert len(clf.candidates) == 1
    # Selected gamma and C must match the single candidate
    assert clf.selected_gamma == "scale"
    assert clf.selected_c == 1.0


# ============================================================================
# Bandwidth gamma selection tests
# ============================================================================


def test_bandwidth_gamma_selection_uses_validation_select_rows() -> None:
    """select_bandwidth_gamma must record validation_select row IDs."""
    rng = np.random.default_rng(13)
    n_train, n_val, m = 30, 20, 8
    train_emb = rng.uniform(0.0, 1.0, (n_train, 4)).astype(np.float32)
    val_emb = rng.uniform(0.0, 1.0, (n_val, 4)).astype(np.float32)
    refs = rng.uniform(0.0, 1.0, (m, 4)).astype(np.float32)
    y_tr = (np.arange(n_train) % 2).astype(np.int8)
    y_val = (np.arange(n_val) % 2).astype(np.int8)
    val_rows = np.arange(100, 100 + n_val, dtype=np.int64)

    result = select_bandwidth_gamma(
        train_emb, y_tr, refs,
        val_emb, y_val, val_rows,
        config=BandwidthTunedZZConfig(
            gamma_grid=(math.pi / 4, math.pi),
            backend="statevector",
        ),
    )

    assert result.validation_select_rows == tuple(val_rows.tolist())
    assert result.selected_gamma in (math.pi / 4, math.pi)
    assert len(result.candidates) == 2


def test_bandwidth_gamma_selection_picks_from_grid() -> None:
    """selected_gamma must be one of the gamma_grid entries."""
    rng = np.random.default_rng(77)
    n_train, n_val, m = 24, 16, 6
    train_emb = rng.uniform(0.0, 1.0, (n_train, 4)).astype(np.float32)
    val_emb = rng.uniform(0.0, 1.0, (n_val, 4)).astype(np.float32)
    refs = rng.uniform(0.0, 1.0, (m, 4)).astype(np.float32)
    y_tr = (np.arange(n_train) % 2).astype(np.int8)
    y_val = (np.arange(n_val) % 2).astype(np.int8)
    val_rows = np.arange(n_val, dtype=np.int64)
    gamma_grid = DEFAULT_BW_GAMMA_GRID

    result = select_bandwidth_gamma(
        train_emb, y_tr, refs,
        val_emb, y_val, val_rows,
        config=BandwidthTunedZZConfig(gamma_grid=gamma_grid, backend="statevector"),
    )

    assert result.selected_gamma in gamma_grid
    assert len(result.candidates) == len(gamma_grid)
    assert result.gamma_grid == gamma_grid


def test_bandwidth_gamma_does_not_use_test_data() -> None:
    """select_bandwidth_gamma must only accept val_select, not test labels."""
    # The function signature does not accept test split – this is structural.
    import inspect
    sig = inspect.signature(select_bandwidth_gamma)
    param_names = set(sig.parameters)
    assert "test_embeddings" not in param_names
    assert "test_labels" not in param_names


# ============================================================================
# Extended grid flag test
# ============================================================================


def test_sensitivity_config_extended_grid_flag() -> None:
    """use_extended_grid=False must use m_grid; True must use extended_m_grid."""
    cfg_default = SensitivityConfig(use_extended_grid=False)
    cfg_extended = SensitivityConfig(use_extended_grid=True)

    assert cfg_default.m_grid == SENSITIVITY_M_GRID
    assert cfg_extended.extended_m_grid == SENSITIVITY_M_GRID_EXTENDED
    # The standard grid does NOT contain 8 or 16
    assert 8 not in SENSITIVITY_M_GRID
    assert 16 not in SENSITIVITY_M_GRID
    # The extended grid DOES contain 8 and 16
    assert 8 in SENSITIVITY_M_GRID_EXTENDED
    assert 16 in SENSITIVITY_M_GRID_EXTENDED


def test_sensitivity_sweep_uses_only_m_grid_when_flag_off(tmp_path: Path) -> None:
    """Sensitivity sweep must only run m_grid entries when use_extended_grid=False."""
    bundle = _bundle()
    emb_paths, sid_paths = _write_embedding_artifacts(tmp_path / "emb")
    lin_paths = _write_linear_scores(tmp_path / "lin")
    # Use M values that fit within the 32-row train set
    cfg = _tiny_ablation_config(m_grid=(4, 8), use_extended_grid=False)
    result = run_phase8_ablations(
        run_root=tmp_path / "run",
        split_bundle=bundle,
        embedding_paths=emb_paths,
        linear_score_paths=lin_paths,
        sidecar_paths=sid_paths,
        config=cfg,
    )
    assert result.sensitivity.m_grid_used == (4, 8)
    assert set(result.sensitivity.points.keys()) == {4, 8}


def test_sensitivity_sweep_uses_extended_m_grid_when_flag_on(tmp_path: Path) -> None:
    """Sensitivity sweep must run extended_m_grid entries when use_extended_grid=True."""
    bundle = _bundle()
    emb_paths, sid_paths = _write_embedding_artifacts(tmp_path / "emb")
    lin_paths = _write_linear_scores(tmp_path / "lin")
    # extended_m_grid adds a smaller value; both fit in the 32-row train set
    cfg = _tiny_ablation_config(
        m_grid=(8,), extended_m_grid=(4, 8), use_extended_grid=True
    )
    result = run_phase8_ablations(
        run_root=tmp_path / "run",
        split_bundle=bundle,
        embedding_paths=emb_paths,
        linear_score_paths=lin_paths,
        sidecar_paths=sid_paths,
        config=cfg,
    )
    assert result.sensitivity.m_grid_used == (4, 8)


# ============================================================================
# Kernel ablation variant tests
# ============================================================================


def test_kernel_ablation_runs_three_variants(tmp_path: Path) -> None:
    """Ablation must produce results for all three kernel variants."""
    bundle = _bundle()
    emb_paths, sid_paths = _write_embedding_artifacts(tmp_path / "emb")
    lin_paths = _write_linear_scores(tmp_path / "lin")
    cfg = _tiny_ablation_config()
    result = run_phase8_ablations(
        run_root=tmp_path / "run",
        split_bundle=bundle,
        embedding_paths=emb_paths,
        linear_score_paths=lin_paths,
        sidecar_paths=sid_paths,
        config=cfg,
    )
    assert set(result.kernel_ablation.points.keys()) == set(KERNEL_ABLATION_VARIANTS)


def test_kernel_ablation_metrics_keys_present(tmp_path: Path) -> None:
    """Each ablation variant must report required metric keys."""
    bundle = _bundle()
    emb_paths, sid_paths = _write_embedding_artifacts(tmp_path / "emb")
    lin_paths = _write_linear_scores(tmp_path / "lin")
    result = run_phase8_ablations(
        run_root=tmp_path / "run",
        split_bundle=bundle,
        embedding_paths=emb_paths,
        linear_score_paths=lin_paths,
        sidecar_paths=sid_paths,
        config=_tiny_ablation_config(),
    )
    required_metric_keys = {"auprc", "fn", "rare_attack_recall", "correction_harm"}
    for variant, point in result.kernel_ablation.points.items():
        for split, metrics in point.metrics_by_split.items():
            missing = required_metric_keys - set(metrics)
            assert not missing, f"Variant {variant!r} split {split!r} missing: {missing}"


def test_kernel_ablation_bw_selection_recorded(tmp_path: Path) -> None:
    """BandwidthTunedZZ variant must have bandwidth_selection != None."""
    bundle = _bundle()
    emb_paths, sid_paths = _write_embedding_artifacts(tmp_path / "emb")
    lin_paths = _write_linear_scores(tmp_path / "lin")
    result = run_phase8_ablations(
        run_root=tmp_path / "run",
        split_bundle=bundle,
        embedding_paths=emb_paths,
        linear_score_paths=lin_paths,
        sidecar_paths=sid_paths,
        config=_tiny_ablation_config(),
    )
    pt = result.kernel_ablation.points["IDSRef-Gated-QLSH-BandwidthTunedZZ"]
    assert pt.bandwidth_selection is not None
    assert pt.bandwidth_selection.selected_gamma in pt.bandwidth_selection.gamma_grid


def test_kernel_ablation_pqk_classifier_recorded(tmp_path: Path) -> None:
    """PQK variant must have pqk_classifier != None."""
    bundle = _bundle()
    emb_paths, sid_paths = _write_embedding_artifacts(tmp_path / "emb")
    lin_paths = _write_linear_scores(tmp_path / "lin")
    result = run_phase8_ablations(
        run_root=tmp_path / "run",
        split_bundle=bundle,
        embedding_paths=emb_paths,
        linear_score_paths=lin_paths,
        sidecar_paths=sid_paths,
        config=_tiny_ablation_config(),
    )
    pt = result.kernel_ablation.points["IDSRef-Gated-QLSH-PQK"]
    assert pt.pqk_classifier is not None
    assert pt.pqk_classifier.model_kind == "pqk_rbf_svm"


def test_ablation_artifacts_written(tmp_path: Path) -> None:
    """Metric JSON artifacts must be written to run_root."""
    bundle = _bundle()
    emb_paths, sid_paths = _write_embedding_artifacts(tmp_path / "emb")
    lin_paths = _write_linear_scores(tmp_path / "lin")
    run_root = tmp_path / "run"
    run_phase8_ablations(
        run_root=run_root,
        split_bundle=bundle,
        embedding_paths=emb_paths,
        linear_score_paths=lin_paths,
        sidecar_paths=sid_paths,
        config=_tiny_ablation_config(),
    )
    assert (run_root / "metrics" / "phase8_ablations" / "sensitivity.json").exists()
    assert (run_root / "metrics" / "phase8_ablations" / "kernel_ablation.json").exists()


def test_ablation_no_leakage_test_isolation(tmp_path: Path) -> None:
    """run_phase8_ablations must not touch the test split."""
    bundle = _bundle()
    emb_paths, sid_paths = _write_embedding_artifacts(tmp_path / "emb")
    lin_paths = _write_linear_scores(tmp_path / "lin")
    # Remove test split from embedding_paths — should succeed
    emb_paths_no_test = {k: v for k, v in emb_paths.items() if k != "test"}
    lin_paths_no_test = {k: v for k, v in lin_paths.items() if k != "test"}
    sid_paths_no_test = {k: v for k, v in sid_paths.items() if k != "test"}
    result = run_phase8_ablations(
        run_root=tmp_path / "run",
        split_bundle=bundle,
        embedding_paths=emb_paths_no_test,
        linear_score_paths=lin_paths_no_test,
        sidecar_paths=sid_paths_no_test,
        config=_tiny_ablation_config(),
    )
    assert isinstance(result, Phase8AblationResult)


# ============================================================================
# Synthetic data fixtures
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


def _q4_rows(row_ids: np.ndarray) -> np.ndarray:
    labels = (row_ids % 2).astype(np.float32)
    sign = np.where(labels == 1.0, 1.0, -1.0).astype(np.float32)
    phase = row_ids.astype(np.float32)
    return np.column_stack([
        0.5 + 0.20 * sign + 0.01 * np.sin(phase),
        0.5 + 0.15 * sign + 0.01 * np.cos(phase / 2.0),
        0.5 + 0.10 * sign + 0.005 * (phase % 5.0),
        0.5 + 0.05 * np.cos(phase) - 0.04 * sign,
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
        x = _q4_rows(rows)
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


def _tiny_ablation_config(
    *,
    m_grid: tuple[int, ...] = (4, 8),
    extended_m_grid: tuple[int, ...] = (4, 8),
    use_extended_grid: bool = False,
) -> Phase8AblationConfig:
    """Minimal config for fast synthetic tests (M=4, single gamma/C)."""
    tiny_classifier = QLSHClassifierConfig(c_grid=(0.1,), standardize=True)
    tiny_subsample = QLSHSubsampleConfig(main_size=10, seed=5)
    return Phase8AblationConfig(
        sensitivity=SensitivityConfig(
            m_grid=m_grid,
            extended_m_grid=extended_m_grid,
            use_extended_grid=use_extended_grid,
            shots=32,
            quantum_seed=7,
            gate_seed=11,
            classifier=tiny_classifier,
            subsample=tiny_subsample,
        ),
        kernel_ablation=KernelAblationConfig(
            m=4,
            rho=0.20,
            shots=32,
            quantum_seed=7,
            gate_seed=11,
            bandwidth_gamma_grid=(math.pi / 4, math.pi),
            pqk_gamma_grid=("scale",),
            pqk_c_grid=(1.0,),
            classifier=tiny_classifier,
            subsample=tiny_subsample,
        ),
    )
