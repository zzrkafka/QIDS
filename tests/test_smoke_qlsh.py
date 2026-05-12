"""Smoke tests for rectangular QLSH features and Phase 6 pilot."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from idsq.data.splits import SplitBundle, SplitIndices
from idsq.experiments.phase6_qlsh_pilot import Phase6QLSHPilotConfig, run_phase6_qlsh_pilot
from idsq.metrics.classification import binary_classification_metrics
from idsq.qlsh.classifier import (
    QLSHClassifierConfig,
    QLSHSubsampleConfig,
    calibrated_probabilities,
    fit_qlsh_classifier,
    select_classifier_subsample,
)
from idsq.qlsh.features import QLSHFeatureConfig, build_qlsh_features
from idsq.quantum.cache import (
    QuantumCacheMetadata,
    embedding_hash,
    load_quantum_cache,
    make_cache_key,
    row_ids_hash,
    write_quantum_cache,
)
from idsq.quantum.feature_maps import FidelityZZFeatureMapConfig


def test_rectangular_feature_shape() -> None:
    embeddings = _q4_rows(np.arange(6))
    references = _q4_rows(np.arange(100, 104))

    result = build_qlsh_features(
        embeddings,
        references,
        config=QLSHFeatureConfig(
            backend="shot",
            shots=128,
            quantum_seed=7,
            feature_map=FidelityZZFeatureMapConfig(n_qubits=6),
        ),
    )

    assert result.Z.shape == (6, 4)
    assert result.Z.dtype == np.float32
    assert "centered_Z_condition_number" in result.diagnostics


def test_standardizer_fit_scope_is_classifier_subsample_only() -> None:
    Z_train, y_train = _qlsh_like_matrix(np.arange(0, 20))
    Z_val, y_val = _qlsh_like_matrix(np.arange(20, 30))
    Z_cal, y_cal = _qlsh_like_matrix(np.arange(30, 40))
    rows = np.arange(100, 120, dtype=np.int64)

    frozen = fit_qlsh_classifier(
        Z_train,
        y_train,
        Z_val,
        y_val,
        Z_cal,
        y_cal,
        train_rows=rows,
        validation_select_rows=np.arange(200, 210, dtype=np.int64),
        validation_calibration_threshold_rows=np.arange(300, 310, dtype=np.int64),
        categories_train_model=np.where(y_train == 1, "DoS", "Normal"),
        classifier_config=QLSHClassifierConfig(c_grid=(0.1,), standardize=True),
        subsample_config=QLSHSubsampleConfig(main_size=8, seed=11),
    )

    assert frozen.scaler is not None
    expected_mean = Z_train[frozen.subsample.positions].mean(axis=0)
    np.testing.assert_allclose(frozen.scaler.mean_, expected_mean)
    assert set(frozen.standardizer_fit_rows).issubset(set(rows.tolist()))
    assert len(frozen.standardizer_fit_rows) == 8


def test_classifier_subsample_is_train_model_only() -> None:
    y = np.asarray([0, 1] * 6, dtype=np.int8)
    with pytest.raises(ValueError, match="train_model"):
        select_classifier_subsample(
            y,
            np.arange(12),
            split="validation_select",
            config=QLSHSubsampleConfig(main_size=6),
        )

    subsample = select_classifier_subsample(
        y,
        np.arange(12),
        categories=np.where(y == 1, ["DoS", "Probe", "DoS", "Probe", "DoS", "Probe"] * 2, "Normal"),
        split="train_model",
        config=QLSHSubsampleConfig(main_size=6, seed=3),
    )

    assert set(subsample.row_ids.tolist()).issubset(set(range(12)))
    assert int(np.sum(subsample.labels == 0)) == int(np.sum(subsample.labels == 1))


def test_tiny_qlsh_phase6_smoke_m4_shots128(tmp_path: Path) -> None:
    bundle = _bundle()
    embedding_paths, sidecar_paths = _write_embedding_artifacts(tmp_path / "embeddings")

    result = run_phase6_qlsh_pilot(
        run_root=tmp_path / "run",
        split_bundle=bundle,
        embedding_paths=embedding_paths,
        sidecar_paths=sidecar_paths,
        seed_bundle={"numpy": 0, "python": 0},
        config=Phase6QLSHPilotConfig(
            m_values=(4,),
            shots_values=(128,),
            strategies=("random",),
            classifier=QLSHClassifierConfig(c_grid=(0.1,), standardize=True),
            subsample=QLSHSubsampleConfig(main_size=8, seed=5),
            quantum_seed=9,
        ),
    )

    assert set(result.runs) == {"qlsh_random_M4_shot_shots128"}
    run = result.runs["qlsh_random_M4_shot_shots128"]
    assert run.pipeline.features_by_split["train_model"].shape == (24, 4)
    assert run.model_path.exists()
    assert run.diagnostics_path.exists()
    assert run.prediction_exports["validation_select"].parquet_path.exists()


def _bundle() -> SplitBundle:
    return SplitBundle(
        train_model=SplitIndices("train_model", np.arange(0, 24, dtype=np.int64)),
        validation_select=SplitIndices("validation_select", np.arange(24, 36, dtype=np.int64)),
        validation_calibration_threshold=SplitIndices(
            "validation_calibration_threshold",
            np.arange(36, 48, dtype=np.int64),
        ),
        seed=123,
        source_n=48,
    )


def _write_embedding_artifacts(root: Path) -> tuple[dict[str, Path], dict[str, Path]]:
    split_rows = {
        "train_model": np.arange(0, 24, dtype=np.int64),
        "validation_select": np.arange(24, 36, dtype=np.int64),
        "validation_calibration_threshold": np.arange(36, 48, dtype=np.int64),
        "test": np.arange(100, 112, dtype=np.int64),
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
                        "attack_family": np.where(y == 1, "DoS", "Normal").tolist(),
                        "is_rare": [False] * len(rows),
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


def _qlsh_like_matrix(row_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y = (row_ids % 2).astype(np.int8)
    sign = np.where(y == 1, 1.0, -1.0).astype(np.float32)
    phase = row_ids.astype(np.float32)
    Z = np.column_stack(
        [
            0.5 + 0.2 * sign + 0.01 * np.sin(phase),
            0.4 + 0.1 * sign + 0.01 * np.cos(phase),
            0.3 - 0.1 * sign + 0.02 * (phase % 3),
            0.2 + 0.05 * sign,
        ]
    ).astype(np.float32)
    return Z, y


# ---------------------------------------------------------------------------
# q=2 helpers  (two-qubit synthetic embeddings, M=4, shots=128)
# ---------------------------------------------------------------------------


def _q2_rows(row_ids: np.ndarray) -> np.ndarray:
    """Generate 2-dimensional synthetic embeddings in [-1, 1]."""
    labels = (row_ids % 2).astype(np.float32)
    sign = np.where(labels == 1.0, 1.0, -1.0).astype(np.float32)
    phase = row_ids.astype(np.float32)
    return np.column_stack(
        [
            0.5 + 0.30 * sign + 0.02 * np.sin(phase),
            0.5 + 0.20 * sign + 0.02 * np.cos(phase / 2.0),
        ]
    ).astype(np.float32)


def _q2_feature_config(shots: int = 128, seed: int = 7) -> QLSHFeatureConfig:
    return QLSHFeatureConfig(
        backend="shot",
        shots=shots,
        quantum_seed=seed,
        feature_map=FidelityZZFeatureMapConfig(n_qubits=2),
    )


def _make_cache_meta(
    embeddings: np.ndarray,
    row_ids: np.ndarray,
    *,
    split: str = "train_model",
    M: int = 4,
    shots: int = 128,
    seed: int = 7,
) -> QuantumCacheMetadata:
    return QuantumCacheMetadata(
        dataset="synthetic",
        split=split,
        row_ids_hash=row_ids_hash(row_ids),
        embedding_hash=embedding_hash(embeddings),
        kernel_variant="fidelity_zz",
        reference_strategy="random",
        M=M,
        feature_map="Fidelity-ZZ",
        library_version="unavailable",
        reps=2,
        entanglement="linear",
        gamma=1.0,
        backend="shot",
        shots=shots,
        quantum_seed=seed,
        transpiler_seed=None,
        angle_mapping="pi",
    )


# ---------------------------------------------------------------------------
# q=2 smoke: cache write / hit / miss
# ---------------------------------------------------------------------------


def test_q2_qlsh_cache_write_hit_and_miss_on_metadata_change(tmp_path: Path) -> None:
    """Cache lifecycle: write → hit with same metadata → miss on any field change."""
    row_ids = np.arange(8, dtype=np.int64)
    embeddings = _q2_rows(row_ids)
    M = 4

    # Build a tiny Z matrix to cache
    references = _q2_rows(np.arange(100, 104, dtype=np.int64))
    cfg = _q2_feature_config(shots=128)
    result = build_qlsh_features(embeddings, references, config=cfg)
    Z = result.Z
    assert Z.shape == (8, M)

    meta = _make_cache_meta(embeddings, row_ids, M=M)

    # --- Write ---
    cache_path = tmp_path / "Z_train.npz"
    written_path, sidecar_path = write_quantum_cache(cache_path, Z, meta)
    assert written_path.is_file()
    assert sidecar_path.is_file()

    # --- Hit: exact same metadata ---
    loaded = load_quantum_cache(cache_path, meta)
    assert loaded is not None, "cache should hit with identical metadata"
    np.testing.assert_array_equal(loaded, Z)

    # --- Miss: any metadata field changed ---
    meta_different_split = _make_cache_meta(
        embeddings, row_ids, split="validation_select", M=M
    )
    miss_result = load_quantum_cache(cache_path, meta_different_split)
    assert miss_result is None, "cache should miss when split differs"

    meta_different_seed = _make_cache_meta(embeddings, row_ids, M=M, seed=99)
    miss_seed = load_quantum_cache(cache_path, meta_different_seed)
    assert miss_seed is None, "cache should miss when quantum_seed differs"

    meta_different_rows = _make_cache_meta(
        embeddings, np.arange(100, 108, dtype=np.int64), M=M
    )
    miss_rows = load_quantum_cache(cache_path, meta_different_rows)
    assert miss_rows is None, "cache should miss when row_ids differ"


def test_q2_cache_key_changes_on_every_protocol_field() -> None:
    """make_cache_key must produce different hashes for every protocol field."""
    row_ids = np.arange(4, dtype=np.int64)
    embeddings = _q2_rows(row_ids)
    base = _make_cache_meta(embeddings, row_ids)
    base_key = make_cache_key(base)

    from dataclasses import replace

    variants = [
        replace(base, split="validation_select"),
        replace(base, M=8),
        replace(base, shots=1024),
        replace(base, quantum_seed=999),
        replace(base, backend="statevector", shots=None),
        replace(base, reps=3),
        replace(base, gamma=2.0),
        replace(base, angle_mapping="half_pi"),
    ]
    for variant in variants:
        assert make_cache_key(variant) != base_key, (
            f"cache key must differ from base for: {variant}"
        )


# ---------------------------------------------------------------------------
# q=2 smoke: QLSH features → classifier → gate → metrics
# ---------------------------------------------------------------------------


def test_q2_qlsh_features_shape_and_range() -> None:
    """q=2 embeddings produce [n, M] float32 features, values in [0, 1]."""
    n_emb = 10
    M = 4
    embeddings = _q2_rows(np.arange(n_emb, dtype=np.int64))
    references = _q2_rows(np.arange(100, 100 + M, dtype=np.int64))

    result = build_qlsh_features(
        embeddings,
        references,
        config=_q2_feature_config(shots=128),
    )

    assert result.Z.shape == (n_emb, M), f"expected ({n_emb}, {M}), got {result.Z.shape}"
    assert result.Z.dtype == np.float32
    assert np.all(result.Z >= 0.0) and np.all(result.Z <= 1.0), (
        "fidelity values must be in [0, 1]"
    )
    assert "centered_Z_condition_number" in result.diagnostics


def test_q2_qlsh_similarity_diagonal_is_one() -> None:
    """Self-similarity k_Q(x, x) must equal 1 (within shot noise tolerance)."""
    from idsq.quantum.fidelity_kernel import FidelityKernelConfig, fidelity_kernel

    embeddings = _q2_rows(np.arange(6, dtype=np.int64))
    K = fidelity_kernel(
        embeddings,
        config=FidelityKernelConfig(
            feature_map=FidelityZZFeatureMapConfig(n_qubits=2),
            backend="statevector",
        ),
    )
    np.testing.assert_allclose(np.diag(K), 1.0, atol=1e-5)


def test_q2_qlsh_classifier_smoke_m4_shots128() -> None:
    """End-to-end: q=2, M=4, shots=128 → fit classifier → calibrated probabilities."""
    M = 4
    shots = 128
    train_ids = np.arange(0, 24, dtype=np.int64)
    val_ids = np.arange(24, 36, dtype=np.int64)
    cal_ids = np.arange(36, 48, dtype=np.int64)
    ref_ids = np.arange(100, 100 + M, dtype=np.int64)

    cfg = _q2_feature_config(shots=shots, seed=13)
    references = _q2_rows(ref_ids)

    def _features(ids: np.ndarray) -> np.ndarray:
        emb = _q2_rows(ids)
        return build_qlsh_features(emb, references, config=cfg).Z

    Z_train = _features(train_ids)
    Z_val = _features(val_ids)
    Z_cal = _features(cal_ids)

    y_train = (train_ids % 2).astype(np.int8)
    y_val = (val_ids % 2).astype(np.int8)
    y_cal = (cal_ids % 2).astype(np.int8)

    assert Z_train.shape == (24, M)
    assert Z_val.shape == (12, M)

    frozen = fit_qlsh_classifier(
        Z_train,
        y_train,
        Z_val,
        y_val,
        Z_cal,
        y_cal,
        train_rows=train_ids,
        validation_select_rows=val_ids,
        validation_calibration_threshold_rows=cal_ids,
        categories_train_model=np.where(y_train == 1, "DoS", "Normal"),
        classifier_config=QLSHClassifierConfig(c_grid=(0.1,), standardize=True),
        subsample_config=QLSHSubsampleConfig(main_size=8, seed=17),
    )

    assert frozen.scaler is not None, "scaler must be fitted when standardize=True"
    assert len(frozen.standardizer_fit_rows) == 8

    # Calibrated probabilities must be in [0, 1]
    probs = calibrated_probabilities(frozen, Z_cal)
    assert probs.shape == (len(Z_cal),)
    assert np.all(probs >= 0.0) and np.all(probs <= 1.0)


def test_q2_qlsh_gate_and_metrics_integration() -> None:
    """Gate + metrics: verify correction_harm and binary_classification_metrics fire."""
    from idsq.calibration.log_odds import log_odds_to_probabilities
    from idsq.gates.low_margin import fit_low_margin_gate
    from idsq.linear.train import LinearTrainingConfig, fit_linear_ids, raw_decision_scores
    from idsq.metrics.correction_harm import correction_harm_metrics

    M = 4
    shots = 128
    seed_cfg = _q2_feature_config(shots=shots, seed=19)

    # Synthetic split indices
    train_ids = np.arange(0, 32, dtype=np.int64)
    val_ids = np.arange(32, 44, dtype=np.int64)
    cal_ids = np.arange(44, 56, dtype=np.int64)
    test_ids = np.arange(56, 68, dtype=np.int64)
    ref_ids = np.arange(200, 200 + M, dtype=np.int64)

    references = _q2_rows(ref_ids)

    def _feat(ids: np.ndarray) -> np.ndarray:
        return build_qlsh_features(_q2_rows(ids), references, config=seed_cfg).Z

    # QLSH features in [0, 1] — use as embeddings for the linear detector too.
    Z_train = _feat(train_ids)
    Z_val = _feat(val_ids)
    Z_cal = _feat(cal_ids)
    Z_test = _feat(test_ids)

    y_train = (train_ids % 2).astype(np.int8)
    y_val = (val_ids % 2).astype(np.int8)
    y_cal = (cal_ids % 2).astype(np.int8)
    y_test = (test_ids % 2).astype(np.int8)

    # Fit linear detector on QLSH features (no real encoder needed for smoke test)
    linear = fit_linear_ids(
        Z_train,
        y_train,
        Z_val,
        y_val,
        Z_cal,
        y_cal,
        validation_select_rows=val_ids,
        validation_calibration_threshold_rows=cal_ids,
        config=LinearTrainingConfig(c_grid=(0.1, 1.0)),
    )

    # Fit QLSH classifier
    frozen_qlsh = fit_qlsh_classifier(
        Z_train,
        y_train,
        Z_val,
        y_val,
        Z_cal,
        y_cal,
        train_rows=train_ids,
        validation_select_rows=val_ids,
        validation_calibration_threshold_rows=cal_ids,
        categories_train_model=np.where(y_train == 1, "DoS", "Normal"),
        classifier_config=QLSHClassifierConfig(c_grid=(0.1,), standardize=False),
        subsample_config=QLSHSubsampleConfig(main_size=8, seed=21),
    )

    # Calibrated linear probabilities via calibrator (FrozenLinearIDS dataclass)
    raw_cal = raw_decision_scores(linear.model, Z_cal)
    linear_probs_cal = linear.calibrator.transform(log_odds_to_probabilities(raw_cal))

    raw_test = raw_decision_scores(linear.model, Z_test)
    linear_probs_test = linear.calibrator.transform(log_odds_to_probabilities(raw_test))
    linear_preds_test = (linear_probs_test >= linear.tau_linear).astype(np.int8)

    assert linear_probs_test.shape == (len(Z_test),)

    # QLSH calibrated probabilities on test set
    qlsh_probs_test = calibrated_probabilities(frozen_qlsh, Z_test)
    assert qlsh_probs_test.shape == (len(Z_test),)

    # Fit low-margin gate on calibration split
    lm_fit = fit_low_margin_gate(
        linear_probs_cal,
        linear.tau_linear,
        row_ids=cal_ids,
        rho=0.3,
    )
    gate_mask_test = lm_fit.gate.apply(linear_probs_test, linear.tau_linear)

    qlsh_preds_test = (qlsh_probs_test >= 0.5).astype(np.int8)
    final_preds = np.where(gate_mask_test, qlsh_preds_test, linear_preds_test).astype(np.int8)

    # Binary classification metrics must return a valid dict
    metrics = binary_classification_metrics(y_test, final_preds)
    assert "accuracy" in metrics
    assert "f1" in metrics
    assert 0.0 <= metrics["accuracy"] <= 1.0

    # Correction/harm metrics relative to linear baseline
    harm = correction_harm_metrics(
        y_true=y_test,
        pred_linear=linear_preds_test,
        pred_mixed=final_preds,
        gate_mask=gate_mask_test,
    )
    harm_dict = harm.as_dict()
    assert "successful_correction" in harm_dict
    assert "harmful_override" in harm_dict
    assert "net_correction" in harm_dict
    # successful + harmful ≤ gate_invocations (equal only when every invoked row
    # produces a strictly different prediction)
    assert harm_dict["successful_correction"] >= 0
    assert harm_dict["harmful_override"] >= 0
    assert harm_dict["net_correction"] == (
        harm_dict["successful_correction"] - harm_dict["harmful_override"]
    )
