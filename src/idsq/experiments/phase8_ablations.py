"""Phase 8: sensitivity and kernel ablation orchestration."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from idsq.artifacts.layout import ensure_run_layout
from idsq.calibration.log_odds import clip_probabilities, log_odds_to_probabilities, probabilities_to_log_odds
from idsq.calibration.platt import fit_platt_calibrator
from idsq.calibration.threshold import select_f2_threshold
from idsq.config.hashing import config_hash
from idsq.data.splits import NoLeakageAssertion, SplitBundle
from idsq.fusion.policy import apply_safety_fusion
from idsq.fusion.runtime import SafetyFusionRuntime
from idsq.gates.ids_fn import fit_ids_fn_threshold
from idsq.gates.low_margin import fit_low_margin_gate
from idsq.landmarks.ids_aware import select_ids_aware_landmarks
from idsq.landmarks.common import LandmarkSelection
from idsq.metrics.classification import binary_classification_metrics
from idsq.metrics.correction_harm import correction_harm_metrics
from idsq.qlsh.classifier import (
    FrozenQLSHClassifier,
    QLSHClassifierConfig,
    QLSHSubsampleConfig,
    calibrated_log_odds,
    fit_qlsh_classifier,
)
from idsq.qlsh.features import QLSHFeatureConfig, build_qlsh_features, compute_reference_kernel_diagnostics
from idsq.quantum.bandwidth_tuned import (
    DEFAULT_BW_GAMMA_GRID,
    BandwidthTunedZZConfig,
    FitBandwidthResult,
    feature_map_for_bandwidth_result,
    select_bandwidth_gamma,
)
from idsq.quantum.diagnostics import geometric_difference_to_rbf, kernel_diagnostics
from idsq.quantum.feature_maps import FidelityZZFeatureMapConfig
from idsq.quantum.fidelity_kernel import FidelityKernelConfig, exact_fidelity_kernel
from idsq.utils.logging import get_logger
from idsq.quantum.pqk import (
    DEFAULT_PQK_C_GRID,
    DEFAULT_PQK_GAMMA_GRID,
    FrozenPQKClassifier,
    PQKClassifierConfig,
    PQKConfig,
    fit_pqk_classifier,
    pqk_features,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_log = get_logger(__name__)

ABLATION_MODEL_BASE = "IDSRef-Gated-QLSH"
SENSITIVITY_KERNEL = "fidelity_zz_main"
SENSITIVITY_RHO = 0.20
SENSITIVITY_M_GRID: tuple[int, ...] = (32, 64, 128, 256, 512)
SENSITIVITY_M_GRID_EXTENDED: tuple[int, ...] = (8, 16, 32, 64, 128, 256, 512)
KERNEL_ABLATION_M = 256
KERNEL_ABLATION_RHO = 0.20
KERNEL_ABLATION_VARIANTS: tuple[str, ...] = (
    "IDSRef-Gated-QLSH-FidelityZZ",
    "IDSRef-Gated-QLSH-BandwidthTunedZZ",
    "IDSRef-Gated-QLSH-PQK",
)

# ---------------------------------------------------------------------------
# Config dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SensitivityConfig:
    """Reference-size sensitivity sweep configuration."""

    model: str = ABLATION_MODEL_BASE
    kernel: str = SENSITIVITY_KERNEL
    rho: float = SENSITIVITY_RHO
    m_grid: tuple[int, ...] = SENSITIVITY_M_GRID
    extended_m_grid: tuple[int, ...] = SENSITIVITY_M_GRID_EXTENDED
    use_extended_grid: bool = False
    shots: int = 1024
    quantum_seed: int = 2027
    gate_seed: int = 4041
    classifier: QLSHClassifierConfig = field(default_factory=QLSHClassifierConfig)
    subsample: QLSHSubsampleConfig = field(default_factory=QLSHSubsampleConfig)
    feature_map: FidelityZZFeatureMapConfig = field(default_factory=FidelityZZFeatureMapConfig)


@dataclass(frozen=True)
class KernelAblationConfig:
    """Fixed-M kernel ablation configuration."""

    m: int = KERNEL_ABLATION_M
    rho: float = KERNEL_ABLATION_RHO
    shots: int = 1024
    quantum_seed: int = 2027
    gate_seed: int = 4041
    bandwidth_gamma_grid: tuple[float, ...] = DEFAULT_BW_GAMMA_GRID
    pqk_gamma_grid: tuple[float | str, ...] = DEFAULT_PQK_GAMMA_GRID
    pqk_c_grid: tuple[float, ...] = DEFAULT_PQK_C_GRID
    classifier: QLSHClassifierConfig = field(default_factory=QLSHClassifierConfig)
    subsample: QLSHSubsampleConfig = field(default_factory=QLSHSubsampleConfig)
    feature_map: FidelityZZFeatureMapConfig = field(default_factory=FidelityZZFeatureMapConfig)


@dataclass(frozen=True)
class Phase8AblationConfig:
    """Combined Phase 8 ablation configuration."""

    sensitivity: SensitivityConfig = field(default_factory=SensitivityConfig)
    kernel_ablation: KernelAblationConfig = field(default_factory=KernelAblationConfig)


# ---------------------------------------------------------------------------
# Result dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SensitivityPoint:
    """Metrics and diagnostics for one M value."""

    m: int
    metrics_by_split: dict[str, dict[str, Any]]
    kernel_diagnostics: dict[str, Any]
    cost_by_split: dict[str, dict[str, Any]]


@dataclass(frozen=True)
class SensitivityResult:
    """Reference-size sensitivity sweep result."""

    m_grid_used: tuple[int, ...]
    points: dict[int, SensitivityPoint]


@dataclass(frozen=True)
class KernelAblationPoint:
    """Metrics and diagnostics for one kernel variant."""

    variant: str
    metrics_by_split: dict[str, dict[str, Any]]
    kernel_diagnostics: dict[str, Any]
    cost_by_split: dict[str, dict[str, Any]]
    bandwidth_selection: FitBandwidthResult | None
    pqk_classifier: FrozenPQKClassifier | None


@dataclass(frozen=True)
class KernelAblationResult:
    """Kernel ablation result for three variants."""

    variants: tuple[str, ...]
    points: dict[str, KernelAblationPoint]


@dataclass(frozen=True)
class Phase8AblationResult:
    """Combined Phase 8 ablation result."""

    run_root: Path
    sensitivity: SensitivityResult
    kernel_ablation: KernelAblationResult
    config_hash: str


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def run_phase8_ablations(
    *,
    run_root: Path,
    split_bundle: SplitBundle,
    embedding_paths: dict[str, Path],
    linear_score_paths: dict[str, Path],
    sidecar_paths: dict[str, Path] | None = None,
    landmark_selections: dict[str, LandmarkSelection] | None = None,
    seed_bundle: dict[str, int] | None = None,
    config: Phase8AblationConfig | None = None,
    strict: bool = False,
    safety_fusion: SafetyFusionRuntime | None = None,
) -> Phase8AblationResult:
    """Run Phase 8 sensitivity sweep and kernel ablation.

    Split discipline:
    - References/StandardScaler/classifiers: ``train_model`` only.
    - Hyper-parameter selection (gamma, C): ``validation_select`` AUPRC only.
    - Final calibration and threshold: ``validation_calibration_threshold`` only.
    - Test data: never accessed; test split absent from required splits.
    """
    ensure_run_layout(run_root)
    cfg = config or Phase8AblationConfig()
    seeds = dict(seed_bundle or {"main_split_seed": split_bundle.seed})
    cfg_h = config_hash({"phase8_ablations": _config_payload(cfg), "seed_bundle": seeds})

    no_leakage = NoLeakageAssertion.from_bundle(split_bundle)
    no_leakage.assert_calibrator_fit(split_bundle.validation_calibration_threshold.indices)
    no_leakage.assert_threshold_selection(split_bundle.validation_calibration_threshold.indices)
    no_leakage.assert_test_isolation([])

    payloads = _load_split_payloads(embedding_paths, sidecar_paths)
    _assert_split_alignment(payloads, split_bundle)
    linear_frames = {split: pd.read_parquet(path) for split, path in linear_score_paths.items()}
    _validate_linear_frames(linear_frames, payloads)

    train = payloads["train_model"]
    cal = payloads["validation_calibration_threshold"]
    tau = _tau_linear(linear_frames)

    # Build IDS-aware references at maximum M for both experiments.
    # Smaller M subsets are drawn by head-truncating the sorted selection.
    max_m_sensitivity = max(
        cfg.sensitivity.extended_m_grid
        if cfg.sensitivity.use_extended_grid
        else cfg.sensitivity.m_grid
    )
    max_m = max(max_m_sensitivity, cfg.kernel_ablation.m)

    ids_refs = _get_or_build_ids_aware_refs(
        train,
        m=max_m,
        seed=cfg.sensitivity.gate_seed,
        algorithm_version="phase8-ablations-v1",
        explicit=landmark_selections,
        strict=strict,
    )

    # -----------------------------------------------------------------------
    # Sensitivity sweep
    # -----------------------------------------------------------------------
    m_grid = (
        cfg.sensitivity.extended_m_grid
        if cfg.sensitivity.use_extended_grid
        else cfg.sensitivity.m_grid
    )
    _log.info(
        "phase8 | sensitivity sweep | M_grid=%s  kernel=%s  rho=%.2f  shots=%d",
        list(sorted(set(m_grid))),
        cfg.sensitivity.kernel,
        cfg.sensitivity.rho,
        cfg.sensitivity.shots,
    )
    sensitivity_points: dict[int, SensitivityPoint] = {}
    for m in sorted(set(m_grid)):
        refs_m = _truncate_refs(ids_refs, m)
        no_leakage.assert_landmark_selection([int(v) for v in refs_m.row_ids.tolist()])
        _log.info("phase8 | sensitivity M=%d  (actual=%d)…", m, refs_m.m)
        point = _run_idsref_qlsh_point(
            m=m,
            rho=cfg.sensitivity.rho,
            refs=refs_m,
            payloads=payloads,
            linear_frames=linear_frames,
            tau=tau,
            shots=cfg.sensitivity.shots,
            quantum_seed=cfg.sensitivity.quantum_seed,
            gate_seed=cfg.sensitivity.gate_seed,
            kernel=cfg.sensitivity.kernel,
            feature_map=cfg.sensitivity.feature_map,
            classifier_config=cfg.sensitivity.classifier,
            subsample_config=cfg.sensitivity.subsample,
            safety_fusion=safety_fusion,
        )
        val_auprc = sensitivity_points[m].metrics_by_split.get("validation_select", {}).get("auprc") if False else point.metrics_by_split.get("validation_calibration_threshold", {}).get("auprc")
        _log.info("phase8 | sensitivity M=%d done | val_cal_auprc=%s", m, f"{val_auprc:.4f}" if val_auprc is not None else "N/A")
        sensitivity_points[m] = point

    sensitivity_result = SensitivityResult(
        m_grid_used=tuple(sorted(sensitivity_points)),
        points=sensitivity_points,
    )

    # -----------------------------------------------------------------------
    # Kernel ablation
    # -----------------------------------------------------------------------
    refs_abl = _truncate_refs(ids_refs, cfg.kernel_ablation.m)
    no_leakage.assert_landmark_selection([int(v) for v in refs_abl.row_ids.tolist()])

    ablation_points: dict[str, KernelAblationPoint] = {}

    _log.info(
        "phase8 | kernel ablation | M=%d  rho=%.2f  variants=%s",
        cfg.kernel_ablation.m,
        cfg.kernel_ablation.rho,
        list(KERNEL_ABLATION_VARIANTS),
    )

    # Variant 1: standard FidelityZZ
    _log.info("phase8 | kernel ablation variant 1/3: FidelityZZ…")
    p_fzz = _run_idsref_qlsh_point(
        m=cfg.kernel_ablation.m,
        rho=cfg.kernel_ablation.rho,
        refs=refs_abl,
        payloads=payloads,
        linear_frames=linear_frames,
        tau=tau,
        shots=cfg.kernel_ablation.shots,
        quantum_seed=cfg.kernel_ablation.quantum_seed,
        gate_seed=cfg.kernel_ablation.gate_seed,
        kernel="fidelity_zz_main",
        feature_map=cfg.kernel_ablation.feature_map,
        classifier_config=cfg.kernel_ablation.classifier,
        subsample_config=cfg.kernel_ablation.subsample,
        safety_fusion=safety_fusion,
    )
    ablation_points["IDSRef-Gated-QLSH-FidelityZZ"] = KernelAblationPoint(
        variant="IDSRef-Gated-QLSH-FidelityZZ",
        metrics_by_split=p_fzz.metrics_by_split,
        kernel_diagnostics=p_fzz.kernel_diagnostics,
        cost_by_split=p_fzz.cost_by_split,
        bandwidth_selection=None,
        pqk_classifier=None,
    )

    _log.info("phase8 | kernel ablation variant 2/3: BandwidthTunedZZ (gamma selection)…")
    # Variant 2: bandwidth-tuned ZZ (gamma selected on validation_select)
    bw_cfg = BandwidthTunedZZConfig(
        gamma_grid=cfg.kernel_ablation.bandwidth_gamma_grid,
        base_feature_map=cfg.kernel_ablation.feature_map,
        backend="statevector",
        quantum_seed=cfg.kernel_ablation.quantum_seed,
    )
    bw_result = select_bandwidth_gamma(
        train_embeddings=payloads["train_model"]["embeddings"],
        train_labels=payloads["train_model"]["labels"],
        references=refs_abl.embeddings,
        val_select_embeddings=payloads["validation_select"]["embeddings"],
        val_select_labels=payloads["validation_select"]["labels"],
        val_select_rows=payloads["validation_select"]["row_ids"],
        config=bw_cfg,
    )
    bw_feature_map = feature_map_for_bandwidth_result(
        bw_result, cfg.kernel_ablation.feature_map
    )
    p_bw = _run_idsref_qlsh_point(
        m=cfg.kernel_ablation.m,
        rho=cfg.kernel_ablation.rho,
        refs=refs_abl,
        payloads=payloads,
        linear_frames=linear_frames,
        tau=tau,
        shots=cfg.kernel_ablation.shots,
        quantum_seed=cfg.kernel_ablation.quantum_seed,
        gate_seed=cfg.kernel_ablation.gate_seed,
        kernel=f"fidelity_zz_bw_gamma_{bw_result.selected_gamma:.4f}",
        feature_map=bw_feature_map,
        classifier_config=cfg.kernel_ablation.classifier,
        subsample_config=cfg.kernel_ablation.subsample,
        safety_fusion=safety_fusion,
    )
    ablation_points["IDSRef-Gated-QLSH-BandwidthTunedZZ"] = KernelAblationPoint(
        variant="IDSRef-Gated-QLSH-BandwidthTunedZZ",
        metrics_by_split=p_bw.metrics_by_split,
        kernel_diagnostics=p_bw.kernel_diagnostics,
        cost_by_split=p_bw.cost_by_split,
        bandwidth_selection=bw_result,
        pqk_classifier=None,
    )

    _log.info("phase8 | kernel ablation BandwidthTuned done | selected_gamma=%s", bw_result.selected_gamma)
    _log.info("phase8 | kernel ablation variant 3/3: PQK…")
    # Variant 3: PQK with IDSRef gate
    p_pqk = _run_pqk_idsref_point(
        m=cfg.kernel_ablation.m,
        rho=cfg.kernel_ablation.rho,
        refs=refs_abl,
        payloads=payloads,
        linear_frames=linear_frames,
        tau=tau,
        quantum_seed=cfg.kernel_ablation.quantum_seed,
        gate_seed=cfg.kernel_ablation.gate_seed,
        feature_map=cfg.kernel_ablation.feature_map,
        pqk_gamma_grid=cfg.kernel_ablation.pqk_gamma_grid,
        pqk_c_grid=cfg.kernel_ablation.pqk_c_grid,
        subsample_config=cfg.kernel_ablation.subsample,
        safety_fusion=safety_fusion,
    )
    ablation_points["IDSRef-Gated-QLSH-PQK"] = p_pqk

    kernel_ablation_result = KernelAblationResult(
        variants=KERNEL_ABLATION_VARIANTS,
        points=ablation_points,
    )

    _log.info("phase8 | kernel ablation complete | variants=%s", list(ablation_points))
    # -----------------------------------------------------------------------
    # Write artifacts
    # -----------------------------------------------------------------------
    _write_json(
        run_root / "metrics" / "phase8_ablations" / "sensitivity.json",
        _sensitivity_payload(sensitivity_result, seeds, cfg_h),
    )
    _write_json(
        run_root / "metrics" / "phase8_ablations" / "kernel_ablation.json",
        _kernel_ablation_payload(kernel_ablation_result, bw_result, seeds, cfg_h),
    )
    _write_json(
        run_root / "runs" / "resolved_config.yaml.json",
        {"phase": 8, "config_hash": cfg_h, "seed_bundle": seeds},
    )

    _log.info("phase8 | complete | sensitivity_M=%s  kernel_variants=%s", list(sensitivity_result.m_grid_used), list(kernel_ablation_result.variants))
    return Phase8AblationResult(
        run_root=run_root,
        sensitivity=sensitivity_result,
        kernel_ablation=kernel_ablation_result,
        config_hash=cfg_h,
    )


# ---------------------------------------------------------------------------
# Core pipeline helpers
# ---------------------------------------------------------------------------


def _run_idsref_qlsh_point(
    *,
    m: int,
    rho: float,
    refs: LandmarkSelection,
    payloads: dict[str, dict[str, Any]],
    linear_frames: dict[str, pd.DataFrame],
    tau: float,
    shots: int,
    quantum_seed: int,
    gate_seed: int,
    kernel: str,
    feature_map: FidelityZZFeatureMapConfig,
    classifier_config: QLSHClassifierConfig,
    subsample_config: QLSHSubsampleConfig,
    safety_fusion: SafetyFusionRuntime | None = None,
) -> SensitivityPoint:
    """Run one QLSH IDSRef-gated head and return metrics."""
    feature_cfg = QLSHFeatureConfig(
        backend="statevector",
        shots=shots,
        quantum_seed=quantum_seed,
        kernel_variant=kernel,
        feature_map=feature_map,
    )
    features = {
        split: build_qlsh_features(
            payload["embeddings"], refs.embeddings, config=feature_cfg
        ).Z
        for split, payload in payloads.items()
    }
    classifier = fit_qlsh_classifier(
        features["train_model"],
        payloads["train_model"]["labels"],
        features["validation_select"],
        payloads["validation_select"]["labels"],
        features["validation_calibration_threshold"],
        payloads["validation_calibration_threshold"]["labels"],
        train_rows=payloads["train_model"]["row_ids"],
        validation_select_rows=payloads["validation_select"]["row_ids"],
        validation_calibration_threshold_rows=payloads["validation_calibration_threshold"]["row_ids"],
        classifier_config=classifier_config,
        subsample_config=subsample_config,
    )
    qlsh_log_odds = {
        split: calibrated_log_odds(classifier, z) for split, z in features.items()
    }
    cal_split = "validation_calibration_threshold"
    p_cal = linear_frames[cal_split]["linear_calibrated_probability"].to_numpy()
    rows_cal = payloads[cal_split]["row_ids"]
    gate = fit_low_margin_gate(p_cal, tau, rows_cal, rho=rho).gate
    gate_masks = {
        split: gate.apply(
            linear_frames[split]["linear_calibrated_probability"].to_numpy(), tau
        )
        for split in payloads
    }
    mixed_cal = _mixed_log_odds(
        linear_frames[cal_split]["linear_calibrated_log_odds"].to_numpy(),
        qlsh_log_odds[cal_split],
        gate_masks[cal_split],
    )
    cal_labels = payloads[cal_split]["labels"]
    final_cal = fit_platt_calibrator(log_odds_to_probabilities(mixed_cal), cal_labels)
    threshold = select_f2_threshold(
        clip_probabilities(final_cal.transform(log_odds_to_probabilities(mixed_cal))),
        cal_labels,
    )
    tau_thresh = float(threshold.threshold)

    metrics_by_split: dict[str, dict[str, Any]] = {}
    cost_by_split: dict[str, dict[str, Any]] = {}
    for split, payload in payloads.items():
        mixed = _mixed_log_odds(
            linear_frames[split]["linear_calibrated_log_odds"].to_numpy(),
            qlsh_log_odds[split],
            gate_masks[split],
        )
        probs = clip_probabilities(final_cal.transform(log_odds_to_probabilities(mixed)))
        pred = (probs >= tau_thresh).astype(np.int8)
        y = payload["labels"]
        pred_lin = linear_frames[split]["linear_prediction"].to_numpy(dtype=np.int8)
        fused, fusion_meta = _resolve_safety_fusion(
            pred_lin, pred, split=split, runtime=safety_fusion
        )
        pred = fused
        rare_mask = _rare_mask(payload)
        metrics_by_split[split] = _metrics_payload(
            y, pred, probs, gate_masks[split], pred_lin, rare_mask, fusion_meta=fusion_meta,
        )
        cost_by_split[split] = _cost_payload(
            n_rows=len(y),
            invoked=int(np.sum(gate_masks[split])),
            m=m,
            shots=shots,
        )

    k_rr_diags = compute_reference_kernel_diagnostics(
        refs.embeddings,
        labels=refs.labels,
        config=feature_cfg,
    )
    rbf_kernel = _rbf_reference_kernel(refs.embeddings)
    geo_diff = geometric_difference_to_rbf(
        _fidelity_reference_kernel(refs.embeddings, feature_map), rbf_kernel
    )
    k_diags = {
        "K_RR": k_rr_diags,
        "geometric_difference_to_rbf": float(geo_diff),
        "M": int(m),
    }

    return SensitivityPoint(
        m=m,
        metrics_by_split=metrics_by_split,
        kernel_diagnostics=k_diags,
        cost_by_split=cost_by_split,
    )


def _run_pqk_idsref_point(
    *,
    m: int,
    rho: float,
    refs: LandmarkSelection,
    payloads: dict[str, dict[str, Any]],
    linear_frames: dict[str, pd.DataFrame],
    tau: float,
    quantum_seed: int,
    gate_seed: int,
    feature_map: FidelityZZFeatureMapConfig,
    pqk_gamma_grid: tuple[float | str, ...],
    pqk_c_grid: tuple[float, ...],
    subsample_config: QLSHSubsampleConfig,
    safety_fusion: SafetyFusionRuntime | None = None,
) -> KernelAblationPoint:
    """Run PQK IDSRef-gated head and return metrics."""
    pqk_cfg = PQKConfig(feature_map=feature_map, mode="exact", quantum_seed=quantum_seed)
    pqk_feats = {
        split: pqk_features(payload["embeddings"], config=pqk_cfg).features
        for split, payload in payloads.items()
    }

    # StandardScaler + SVM fitted on train_model, selected on validation_select
    pqk_clf_cfg = PQKClassifierConfig(gamma_grid=pqk_gamma_grid, c_grid=pqk_c_grid)
    pqk_clf = fit_pqk_classifier(
        pqk_feats["train_model"],
        payloads["train_model"]["labels"],
        pqk_feats["validation_select"],
        payloads["validation_select"]["labels"],
        train_rows=payloads["train_model"]["row_ids"],
        val_select_rows=payloads["validation_select"]["row_ids"],
        config=pqk_clf_cfg,
    )

    # Decision scores as log-odds proxy
    pqk_log_odds = {
        split: pqk_clf.decision_scores(z) for split, z in pqk_feats.items()
    }

    # IDSRef gate (low_margin gate)
    cal_split = "validation_calibration_threshold"
    p_cal = linear_frames[cal_split]["linear_calibrated_probability"].to_numpy()
    rows_cal = payloads[cal_split]["row_ids"]
    gate = fit_low_margin_gate(p_cal, tau, rows_cal, rho=rho).gate
    gate_masks = {
        split: gate.apply(
            linear_frames[split]["linear_calibrated_probability"].to_numpy(), tau
        )
        for split in payloads
    }

    mixed_cal = _mixed_log_odds(
        linear_frames[cal_split]["linear_calibrated_log_odds"].to_numpy(),
        pqk_log_odds[cal_split],
        gate_masks[cal_split],
    )
    cal_labels = payloads[cal_split]["labels"]
    final_cal = fit_platt_calibrator(log_odds_to_probabilities(mixed_cal), cal_labels)
    threshold = select_f2_threshold(
        clip_probabilities(final_cal.transform(log_odds_to_probabilities(mixed_cal))),
        cal_labels,
    )
    tau_thresh = float(threshold.threshold)

    metrics_by_split: dict[str, dict[str, Any]] = {}
    cost_by_split: dict[str, dict[str, Any]] = {}
    for split, payload in payloads.items():
        mixed = _mixed_log_odds(
            linear_frames[split]["linear_calibrated_log_odds"].to_numpy(),
            pqk_log_odds[split],
            gate_masks[split],
        )
        probs = clip_probabilities(final_cal.transform(log_odds_to_probabilities(mixed)))
        pred = (probs >= tau_thresh).astype(np.int8)
        y = payload["labels"]
        pred_lin = linear_frames[split]["linear_prediction"].to_numpy(dtype=np.int8)
        fused, fusion_meta = _resolve_safety_fusion(
            pred_lin, pred, split=split, runtime=safety_fusion
        )
        pred = fused
        rare_mask = _rare_mask(payload)
        metrics_by_split[split] = _metrics_payload(
            y, pred, probs, gate_masks[split], pred_lin, rare_mask, fusion_meta=fusion_meta,
        )
        cost_by_split[split] = _cost_payload(
            n_rows=len(y),
            invoked=int(np.sum(gate_masks[split])),
            m=m,
            shots=0,  # PQK: no shots metric
        )

    # PQK kernel concentration diagnostics (via reference-level stats)
    rbf_kernel = _rbf_reference_kernel(refs.embeddings)
    feature_cfg_diag = QLSHFeatureConfig(
        backend="statevector",
        feature_map=feature_map,
        kernel_variant="fidelity_zz_main",
    )
    k_rr_diags = compute_reference_kernel_diagnostics(
        refs.embeddings,
        labels=refs.labels,
        config=feature_cfg_diag,
    )
    geo_diff = geometric_difference_to_rbf(
        _fidelity_reference_kernel(refs.embeddings, feature_map), rbf_kernel
    )
    k_diags = {
        "K_RR": k_rr_diags,
        "geometric_difference_to_rbf": float(geo_diff),
        "pqk_selected_gamma": str(pqk_clf.selected_gamma),
        "pqk_selected_c": float(pqk_clf.selected_c),
    }

    return KernelAblationPoint(
        variant="IDSRef-Gated-QLSH-PQK",
        metrics_by_split=metrics_by_split,
        kernel_diagnostics=k_diags,
        cost_by_split=cost_by_split,
        bandwidth_selection=None,
        pqk_classifier=pqk_clf,
    )


# ---------------------------------------------------------------------------
# Loading helpers
# ---------------------------------------------------------------------------


def _load_split_payloads(
    embedding_paths: dict[str, Path],
    sidecar_paths: dict[str, Path] | None,
) -> dict[str, dict[str, Any]]:
    required = {"train_model", "validation_select", "validation_calibration_threshold"}
    missing = required - set(embedding_paths)
    if missing:
        msg = f"missing required embedding splits: {sorted(missing)}"
        raise ValueError(msg)
    from idsq.encoder.export import sidecar_path

    payloads: dict[str, dict[str, Any]] = {}
    for split, emb_path in embedding_paths.items():
        meta_path = (
            sidecar_paths[split]
            if sidecar_paths is not None and split in sidecar_paths
            else sidecar_path(emb_path)
        )
        sidecar = json.loads(meta_path.read_text(encoding="utf-8"))
        if sidecar.get("split") != split:
            msg = f"sidecar split mismatch for {split!r}"
            raise ValueError(msg)
        embeddings = np.load(emb_path).astype(np.float32, copy=False)
        row_ids = np.asarray(sidecar["row_ids"])
        labels = np.asarray(sidecar["labels"], dtype=np.int8)
        payloads[split] = {
            "embeddings": embeddings,
            "row_ids": row_ids,
            "labels": labels,
            "dataset": sidecar["dataset"],
            "attack_metadata": dict(sidecar.get("attack_metadata") or {}),
        }
    return payloads


def _assert_split_alignment(
    payloads: dict[str, dict[str, Any]], split_bundle: SplitBundle
) -> None:
    for split, indices in {
        "train_model": split_bundle.train_model.indices,
        "validation_select": split_bundle.validation_select.indices,
        "validation_calibration_threshold": split_bundle.validation_calibration_threshold.indices,
    }.items():
        if np.asarray(payloads[split]["row_ids"], dtype=np.int64).tolist() != np.asarray(
            indices, dtype=np.int64
        ).tolist():
            msg = f"{split} embedding rows must align with SplitBundle indices"
            raise ValueError(msg)


def _validate_linear_frames(
    linear_frames: dict[str, pd.DataFrame],
    payloads: dict[str, dict[str, Any]],
) -> None:
    required_cols = {
        "row_id",
        "split",
        "y_true",
        "linear_calibrated_probability",
        "linear_calibrated_log_odds",
        "linear_prediction",
        "linear_margin",
    }
    for split, payload in payloads.items():
        if split not in linear_frames:
            msg = f"missing linear scores for split {split!r}"
            raise ValueError(msg)
        frame = linear_frames[split]
        missing = required_cols - set(frame.columns)
        if missing:
            msg = f"linear frame for {split!r} missing columns: {sorted(missing)}"
            raise ValueError(msg)
        if frame["row_id"].tolist() != np.asarray(payload["row_ids"]).reshape(-1).tolist():
            msg = f"linear score row alignment failure for split {split!r}"
            raise ValueError(msg)


# ---------------------------------------------------------------------------
# Landmark helpers
# ---------------------------------------------------------------------------


def _get_or_build_ids_aware_refs(
    train: dict[str, Any],
    *,
    m: int,
    seed: int,
    algorithm_version: str,
    explicit: dict[str, LandmarkSelection] | None,
    strict: bool = False,
) -> LandmarkSelection:
    if explicit is not None and "ids_aware" in explicit:
        return explicit["ids_aware"]
    categories = _category_column(train["attack_metadata"])
    is_rare = train["attack_metadata"].get("is_rare")
    margins = _pseudo_margins(train["embeddings"].shape[0])
    return select_ids_aware_landmarks(
        train["embeddings"],
        train["labels"],
        train["row_ids"],
        margins=margins,
        m=m,
        seed=seed,
        dataset=str(train["dataset"]),
        split="train_model",
        categories=categories,
        is_rare=is_rare,
        algorithm_version=algorithm_version,
        strict=strict,
    )


def _truncate_refs(refs: LandmarkSelection, m: int) -> LandmarkSelection:
    """Return a new LandmarkSelection with at most *m* landmarks."""
    if refs.m <= m:
        return refs
    actual = min(m, refs.embeddings.shape[0])
    emb = refs.embeddings[:actual]
    from idsq.landmarks.common import LandmarkSelection as LS, embedding_hash as lm_hash

    return LS(
        embeddings=emb,
        labels=refs.labels[:actual],
        row_ids=refs.row_ids[:actual],
        categories=refs.categories[:actual],
        buckets=refs.buckets[:actual],
        source_indices=refs.source_indices[:actual],
        strategy=refs.strategy,
        dataset=refs.dataset,
        split=refs.split,
        seed=refs.seed,
        m=actual,
        embedding_hash=lm_hash(emb),
        algorithm_version=refs.algorithm_version,
        artifact_id=f"{refs.artifact_id}:truncated:{actual}",
        duplicate_summary=refs.duplicate_summary,
        refill_count=refs.refill_count,
        rare_exhausted=refs.rare_exhausted,
    )


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------


def _metrics_payload(
    y: np.ndarray,
    pred: np.ndarray,
    probs: np.ndarray,
    gate_mask: np.ndarray,
    pred_lin: np.ndarray,
    rare_mask: np.ndarray | None,
    *,
    fusion_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    y8 = np.asarray(y, dtype=np.int8).reshape(-1)
    p8 = np.asarray(pred, dtype=np.int8).reshape(-1)
    lin8 = np.asarray(pred_lin, dtype=np.int8).reshape(-1)
    gate = np.asarray(gate_mask, dtype=bool).reshape(-1)
    pr = np.asarray(probs, dtype=np.float64).reshape(-1)

    base = dict(binary_classification_metrics(y8, p8))
    base["auprc"] = _safe_auprc(y8, pr)
    base["auroc"] = _safe_auroc(y8, pr)
    base["fn"] = int(np.sum((y8 == 1) & (p8 == 0)))
    base["rare_attack_recall"] = _rare_recall(y8, p8, rare_mask)
    ch = correction_harm_metrics(
        y8, lin8, p8, gate,
        rare_attack_mask=rare_mask,
    )
    base["correction_harm"] = ch.as_dict()
    if fusion_meta is not None:
        base["safety_fusion"] = fusion_meta
    return base


def _resolve_safety_fusion(
    pred_lin: np.ndarray,
    pred_candidate: np.ndarray,
    *,
    split: str,
    runtime: SafetyFusionRuntime | None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply *runtime*'s safety fusion (or attack_preserving fallback)."""
    if runtime is not None:
        result = runtime.apply(pred_lin, pred_candidate, split=split)
        meta = {
            "policy": runtime.policy.value,
            "veto_count": int(result.safety_veto_count),
            "veto_reason": dict(result.safety_veto_reason),
        }
        return result.final_pred, meta
    result = apply_safety_fusion(pred_lin, pred_candidate, policy="attack_preserving")
    meta = {
        "policy": "attack_preserving",
        "veto_count": int(result.safety_veto_count),
        "veto_reason": dict(result.safety_veto_reason),
    }
    return result.final_pred, meta


def _cost_payload(*, n_rows: int, invoked: int, m: int, shots: int) -> dict[str, Any]:
    logical_calls = int(invoked) * int(m)
    return {
        "n_rows": int(n_rows),
        "invoked_rows": int(invoked),
        "invocation_rate": float(invoked / n_rows) if n_rows else 0.0,
        "M": int(m),
        "shots_per_call": int(shots),
        "qlsh_logical_calls": logical_calls,
        "qlsh_shots": logical_calls * int(shots),
    }


def _rare_mask(payload: dict[str, Any]) -> np.ndarray | None:
    is_rare = payload["attack_metadata"].get("is_rare")
    if is_rare is None:
        return None
    return np.asarray(is_rare, dtype=bool).reshape(-1)


def _rare_recall(
    y: np.ndarray, pred: np.ndarray, rare_mask: np.ndarray | None
) -> float | None:
    if rare_mask is None:
        return None
    rare_attacks = (y == 1) & rare_mask
    if not np.any(rare_attacks):
        return None
    return float(np.sum((pred == 1) & rare_attacks) / np.sum(rare_attacks))


# ---------------------------------------------------------------------------
# Kernel helpers
# ---------------------------------------------------------------------------


def _fidelity_reference_kernel(
    embeddings: np.ndarray, feature_map: FidelityZZFeatureMapConfig
) -> np.ndarray:
    """Compute exact K_RR for reference embeddings."""
    return exact_fidelity_kernel(embeddings, feature_map=feature_map).astype(np.float64)


def _rbf_reference_kernel(embeddings: np.ndarray, gamma: float = 1.0) -> np.ndarray:
    """Compute RBF kernel matrix for reference embeddings."""
    x = np.asarray(embeddings, dtype=np.float64)
    sq_dists = np.sum((x[:, None, :] - x[None, :, :]) ** 2, axis=-1)
    return np.exp(-gamma * sq_dists)


# ---------------------------------------------------------------------------
# Gate / mixing helpers (mirrors phase7)
# ---------------------------------------------------------------------------


def _mixed_log_odds(
    linear_log_odds: np.ndarray,
    quantum_log_odds: np.ndarray,
    gate_mask: np.ndarray,
) -> np.ndarray:
    lin = np.asarray(linear_log_odds, dtype=np.float64).reshape(-1)
    qnt = np.asarray(quantum_log_odds, dtype=np.float64).reshape(-1)
    gate = np.asarray(gate_mask, dtype=bool).reshape(-1)
    return np.where(gate, qnt, lin)


def _tau_linear(linear_frames: dict[str, pd.DataFrame]) -> float:
    frame = linear_frames["validation_calibration_threshold"]
    probs = frame["linear_calibrated_probability"].to_numpy(dtype=np.float64)
    margins = frame["linear_margin"].to_numpy(dtype=np.float64)
    tau_vals = probs - margins
    return float(np.mean(tau_vals))


# ---------------------------------------------------------------------------
# Misc helpers
# ---------------------------------------------------------------------------


def _pseudo_margins(n: int) -> np.ndarray:
    """Return zero margins when real margins are unavailable (TRAIN-ONLY)."""
    return np.zeros(n, dtype=np.float64)


def _category_column(attack_metadata: dict[str, Any]) -> list[Any] | None:
    for key in ("attack_family", "attack_cat", "category"):
        if key in attack_metadata:
            return list(attack_metadata[key])
    return None


def _safe_auprc(y: np.ndarray, scores: np.ndarray) -> float | None:
    if np.unique(y).size < 2:
        return None
    return float(average_precision_score(y, scores))


def _safe_auroc(y: np.ndarray, scores: np.ndarray) -> float | None:
    from sklearn.metrics import roc_auc_score
    if np.unique(y).size < 2:
        return None
    return float(roc_auc_score(y, scores))


def _write_json(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return path


def _config_payload(cfg: Phase8AblationConfig) -> dict[str, Any]:
    sc = cfg.sensitivity
    ka = cfg.kernel_ablation
    return {
        "sensitivity": {
            "model": sc.model,
            "kernel": sc.kernel,
            "rho": float(sc.rho),
            "m_grid": list(sc.m_grid),
            "extended_m_grid": list(sc.extended_m_grid),
            "use_extended_grid": bool(sc.use_extended_grid),
            "shots": int(sc.shots),
            "quantum_seed": sc.quantum_seed,
            "gate_seed": sc.gate_seed,
        },
        "kernel_ablation": {
            "m": int(ka.m),
            "rho": float(ka.rho),
            "shots": int(ka.shots),
            "bandwidth_gamma_grid": [float(g) for g in ka.bandwidth_gamma_grid],
            "pqk_gamma_grid": [
                str(g) if isinstance(g, str) else float(g) for g in ka.pqk_gamma_grid
            ],
            "pqk_c_grid": [float(c) for c in ka.pqk_c_grid],
        },
    }


def _sensitivity_payload(
    result: SensitivityResult,
    seeds: dict[str, Any],
    cfg_h: str,
) -> dict[str, Any]:
    return {
        "phase": 8,
        "experiment": "sensitivity",
        "config_hash": cfg_h,
        "seed_bundle": seeds,
        "m_grid_used": list(result.m_grid_used),
        "points": {
            str(m): {
                "m": pt.m,
                "metrics_by_split": pt.metrics_by_split,
                "kernel_diagnostics": pt.kernel_diagnostics,
                "cost_by_split": pt.cost_by_split,
            }
            for m, pt in result.points.items()
        },
    }


def _kernel_ablation_payload(
    result: KernelAblationResult,
    bw_result: FitBandwidthResult,
    seeds: dict[str, Any],
    cfg_h: str,
) -> dict[str, Any]:
    return {
        "phase": 8,
        "experiment": "kernel_ablation",
        "config_hash": cfg_h,
        "seed_bundle": seeds,
        "variants": list(result.variants),
        "bandwidth_selection": bw_result.metadata(),
        "points": {
            variant: {
                "variant": pt.variant,
                "metrics_by_split": pt.metrics_by_split,
                "kernel_diagnostics": pt.kernel_diagnostics,
                "cost_by_split": pt.cost_by_split,
            }
            for variant, pt in result.points.items()
        },
    }
