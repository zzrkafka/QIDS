"""Phase 8b: Hybrid QLSH ablation — anomaly safety extensions.

Four conditions are evaluated per (M, kernel) cell:

1. ``baseline_qlsh``           — plain low-margin gate, no safety fusion.
2. ``anomaly_gate_qlsh``       — HybridIDSFNGate (anomaly-augmented gate), no fusion.
3. ``attack_preserving_qlsh``  — low-margin gate + attack-preserving fusion.
4. ``hybrid_qlsh``             — HybridIDSFNGate + attack-preserving fusion.

Fixed parameters:
- M in {128, 256}
- kernel in {fidelity_zz_main, bandwidth_tuned_zz}
- rho = 0.20

Artifact isolation:
- All outputs are written to ``{run_root}/metrics/phase8b_hybrid/``.
- Phase 8 artifacts in ``metrics/phase8_ablations/`` are never modified.

Split discipline:
- Anomaly detector: fit on ``train_model`` normal-only rows.
- Anomaly gate (beta, lam): fixed from config (not grid-searched); threshold
  frozen on ``validation_calibration_threshold``.
- Bandwidth gamma: selected on ``validation_select`` AUPRC (no test data).
- Calibrator + threshold: frozen on ``validation_calibration_threshold``.
- Test data: never accessed in this module.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from idsq.anomaly.detectors import AnomalyDetector, NormalGaussianMahalanobis, build_detector
from idsq.artifacts.layout import ensure_run_layout
from idsq.calibration.log_odds import clip_probabilities, log_odds_to_probabilities, probabilities_to_log_odds
from idsq.calibration.platt import fit_platt_calibrator
from idsq.calibration.threshold import select_f2_threshold
from idsq.config.hashing import config_hash
from idsq.data.splits import NoLeakageAssertion, SplitBundle
from idsq.gates.hybrid import (
    DEFAULT_LAMBDA_GRID,
    HybridIDSFNGate,
    fit_hybrid_threshold,
    select_hybrid_beta_lambda,
)
from idsq.gates.ids_fn import DEFAULT_BETA_GRID
from idsq.gates.low_margin import fit_low_margin_gate
from idsq.landmarks.ids_aware import select_ids_aware_landmarks
from idsq.landmarks.common import LandmarkSelection
from idsq.metrics.classification import binary_classification_metrics
from idsq.metrics.correction_harm import (
    CorrectionHarmMetrics,
    SafetyFusionMetrics,
    correction_harm_metrics,
    safety_fusion_metrics,
)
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
    feature_map_for_bandwidth_result,
    select_bandwidth_gamma,
)
from idsq.quantum.diagnostics import geometric_difference_to_rbf
from idsq.quantum.feature_maps import FidelityZZFeatureMapConfig
from idsq.quantum.fidelity_kernel import FidelityKernelConfig, exact_fidelity_kernel
from idsq.utils.logging import get_logger

_log = get_logger(__name__)

# ---------------------------------------------------------------------------
# Protocol constants
# ---------------------------------------------------------------------------

PHASE8B_CONDITIONS: tuple[str, ...] = (
    "baseline_qlsh",
    "anomaly_gate_qlsh",
    "attack_preserving_qlsh",
    "hybrid_qlsh",
)
PHASE8B_M_GRID: tuple[int, ...] = (128, 256)
PHASE8B_KERNEL_GRID: tuple[str, ...] = ("fidelity_zz_main", "bandwidth_tuned_zz")
PHASE8B_RHO: float = 0.20

_OUTPUT_DIR = "metrics/phase8b_hybrid"

# ---------------------------------------------------------------------------
# Config dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AnomalyDetectorSpec:
    """Anomaly detector name and hyperparameters for Phase 8b."""

    name: str = "NormalGaussianMahalanobis"
    hyperparameters: dict[str, Any] = field(default_factory=lambda: {"regularization": 1e-6})


@dataclass(frozen=True)
class Phase8bHybridConfig:
    """Full Phase 8b ablation configuration.

    Attributes
    ----------
    auto_select_beta_lam:
        When True, ``(beta, lam)`` for the anomaly gate is selected per
        (M, kernel) cell on ``validation_select`` via
        :func:`select_hybrid_beta_lambda`.  The fixed ``anomaly_beta`` /
        ``anomaly_lam`` then serve as a fallback when no candidate
        survives the harm constraints.  Defaults to ``False`` to
        preserve existing protocol-frozen behaviour.
    beta_grid / lambda_grid:
        Grids forwarded to :func:`select_hybrid_beta_lambda`.
    """

    m_grid: tuple[int, ...] = PHASE8B_M_GRID
    kernel_grid: tuple[str, ...] = PHASE8B_KERNEL_GRID
    rho: float = PHASE8B_RHO
    shots: int = 1024
    quantum_seed: int = 2027
    gate_seed: int = 4041
    # Fixed (beta, lam) for the anomaly gate — used as fallback when
    # auto_select_beta_lam is True or as the only setting otherwise.
    anomaly_beta: float = 0.25
    anomaly_lam: float = 0.50
    auto_select_beta_lam: bool = False
    beta_grid: tuple[float, ...] = DEFAULT_BETA_GRID
    lambda_grid: tuple[float, ...] = DEFAULT_LAMBDA_GRID
    anomaly_detector: AnomalyDetectorSpec = field(default_factory=AnomalyDetectorSpec)
    bandwidth_gamma_grid: tuple[float, ...] = DEFAULT_BW_GAMMA_GRID
    classifier: QLSHClassifierConfig = field(default_factory=QLSHClassifierConfig)
    subsample: QLSHSubsampleConfig = field(default_factory=QLSHSubsampleConfig)
    feature_map: FidelityZZFeatureMapConfig = field(default_factory=FidelityZZFeatureMapConfig)


# ---------------------------------------------------------------------------
# Result dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ConditionResult:
    """Metrics for one (condition, M, kernel) triplet."""

    condition: str
    metrics_by_split: dict[str, dict[str, Any]]
    gate_diagnostics: dict[str, Any]
    cost_by_split: dict[str, dict[str, Any]]


@dataclass(frozen=True)
class HybridAblationCell:
    """All condition results for one (M, kernel) cell."""

    m: int
    kernel: str
    condition_results: dict[str, ConditionResult]


@dataclass(frozen=True)
class Phase8bHybridResult:
    """Combined Phase 8b ablation result."""

    run_root: Path
    cells: dict[str, HybridAblationCell]
    config_hash: str
    anomaly_detector_name: str


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def run_phase8b_hybrid_ablation(
    *,
    run_root: Path,
    split_bundle: SplitBundle,
    embedding_paths: dict[str, Path],
    linear_score_paths: dict[str, Path],
    sidecar_paths: dict[str, Path] | None = None,
    landmark_selections: dict[str, LandmarkSelection] | None = None,
    seed_bundle: dict[str, int] | None = None,
    config: Phase8bHybridConfig | None = None,
    strict: bool = False,
) -> Phase8bHybridResult:
    """Run Phase 8b Hybrid QLSH ablation.

    Split discipline:
    - Anomaly detector: ``train_model`` normal-only (never touches test).
    - Bandwidth gamma: selected on ``validation_select`` AUPRC only.
    - Gate threshold / calibrator / decision threshold: ``validation_calibration_threshold``.
    - Test data: absent from required splits; never fitted or thresholded here.
    - Phase 8 artifacts: never read or modified.
    """
    ensure_run_layout(run_root)
    cfg = config or Phase8bHybridConfig()
    seeds = dict(seed_bundle or {"main_split_seed": split_bundle.seed})
    cfg_h = config_hash({"phase8b_hybrid_ablation": _config_payload(cfg), "seed_bundle": seeds})

    no_leakage = NoLeakageAssertion.from_bundle(split_bundle)
    no_leakage.assert_calibrator_fit(split_bundle.validation_calibration_threshold.indices)
    no_leakage.assert_threshold_selection(split_bundle.validation_calibration_threshold.indices)
    no_leakage.assert_test_isolation([])

    # Load payloads and linear scores (train/val_select/val_cal only).
    payloads = _load_split_payloads(embedding_paths, sidecar_paths)
    _assert_split_alignment(payloads, split_bundle)
    linear_frames = {split: pd.read_parquet(path) for split, path in linear_score_paths.items()}
    _validate_linear_frames(linear_frames, payloads)

    train = payloads["train_model"]
    cal_split = "validation_calibration_threshold"
    tau = _tau_linear(linear_frames)

    # Build IDS-aware references at max M.
    max_m = max(cfg.m_grid)
    ids_refs = _get_or_build_ids_aware_refs(
        train,
        m=max_m,
        seed=cfg.gate_seed,
        algorithm_version="phase8b-hybrid-v1",
        explicit=landmark_selections,
        strict=strict,
    )
    no_leakage.assert_landmark_selection([int(v) for v in ids_refs.row_ids.tolist()])

    # Fit anomaly detector on train_model normal-only rows (TRAIN-ONLY).
    detector = build_detector(cfg.anomaly_detector.name, dict(cfg.anomaly_detector.hyperparameters))
    detector.fit(
        train["embeddings"],
        train["labels"],
        dataset=str(train["dataset"]),
        seed_bundle=seeds,
        config_hash=cfg_h,
    )
    anomaly_scores: dict[str, np.ndarray] = {
        split: detector.score(payload["embeddings"])
        for split, payload in payloads.items()
    }
    _log.info(
        "phase8b | anomaly detector=%s  fit on train_model n_normal=%d",
        cfg.anomaly_detector.name,
        int(np.sum(train["labels"] == 0)),
    )

    # Pre-select bandwidth gamma for bandwidth_tuned_zz (on validation_select AUPRC).
    bw_feature_map: FidelityZZFeatureMapConfig | None = None
    bw_selected_gamma: float | None = None
    if "bandwidth_tuned_zz" in cfg.kernel_grid:
        bw_cfg = BandwidthTunedZZConfig(
            gamma_grid=cfg.bandwidth_gamma_grid,
            base_feature_map=cfg.feature_map,
            backend="statevector",
            quantum_seed=cfg.quantum_seed,
        )
        # Selection uses max M references; consistent with sensitivity sweep.
        bw_result = select_bandwidth_gamma(
            train_embeddings=payloads["train_model"]["embeddings"],
            train_labels=payloads["train_model"]["labels"],
            references=ids_refs.embeddings,
            val_select_embeddings=payloads["validation_select"]["embeddings"],
            val_select_labels=payloads["validation_select"]["labels"],
            val_select_rows=payloads["validation_select"]["row_ids"],
            config=bw_cfg,
        )
        bw_feature_map = feature_map_for_bandwidth_result(bw_result, cfg.feature_map)
        bw_selected_gamma = bw_result.selected_gamma
        _log.info("phase8b | bandwidth_tuned_zz gamma selected: %s", bw_selected_gamma)

    # -----------------------------------------------------------------------
    # Main ablation loop: (M, kernel) x conditions
    # -----------------------------------------------------------------------
    cells: dict[str, HybridAblationCell] = {}

    for m in sorted(set(cfg.m_grid)):
        refs_m = _truncate_refs(ids_refs, m)
        no_leakage.assert_landmark_selection([int(v) for v in refs_m.row_ids.tolist()])

        for kernel_name in cfg.kernel_grid:
            cell_key = f"M{m}_{kernel_name}"
            _log.info("phase8b | cell %s …", cell_key)

            feature_map = bw_feature_map if (kernel_name == "bandwidth_tuned_zz" and bw_feature_map is not None) else cfg.feature_map
            resolved_kernel = (
                f"fidelity_zz_bw_gamma_{bw_selected_gamma:.4f}"
                if kernel_name == "bandwidth_tuned_zz" and bw_selected_gamma is not None
                else kernel_name
            )

            # Build QLSH features for all splits.
            feature_cfg = QLSHFeatureConfig(
                backend="statevector",
                shots=cfg.shots,
                quantum_seed=cfg.quantum_seed,
                kernel_variant=resolved_kernel,
                feature_map=feature_map,
            )
            features = {
                split: build_qlsh_features(
                    payload["embeddings"], refs_m.embeddings, config=feature_cfg
                ).Z
                for split, payload in payloads.items()
            }

            # Fit QLSH classifier (train/val_select) and calibrate (val_cal).
            classifier = fit_qlsh_classifier(
                features["train_model"],
                payloads["train_model"]["labels"],
                features["validation_select"],
                payloads["validation_select"]["labels"],
                features[cal_split],
                payloads[cal_split]["labels"],
                train_rows=payloads["train_model"]["row_ids"],
                validation_select_rows=payloads["validation_select"]["row_ids"],
                validation_calibration_threshold_rows=payloads[cal_split]["row_ids"],
                classifier_config=cfg.classifier,
                subsample_config=cfg.subsample,
            )
            qlsh_log_odds = {
                split: calibrated_log_odds(classifier, z) for split, z in features.items()
            }

            # Build low-margin gate (baseline; also used in condition 3).
            p_cal = linear_frames[cal_split]["linear_calibrated_probability"].to_numpy()
            rows_cal = payloads[cal_split]["row_ids"]
            low_margin_fit = fit_low_margin_gate(p_cal, tau, rows_cal, rho=cfg.rho)
            lm_gate_masks = {
                split: low_margin_fit.gate.apply(
                    linear_frames[split]["linear_calibrated_probability"].to_numpy(), tau
                )
                for split in payloads
            }

            # Build anomaly-augmented hybrid gate (conditions 2 and 4).
            beta_used, lam_used, beta_lam_source = _select_beta_lambda(
                cfg=cfg,
                qlsh_log_odds_sel=qlsh_log_odds["validation_select"],
                payloads=payloads,
                linear_frames=linear_frames,
                anomaly_scores=anomaly_scores,
                tau=tau,
                low_margin_mask_sel=lm_gate_masks["validation_select"],
                cell_key=cell_key,
            )
            hybrid_fit = fit_hybrid_threshold(
                probabilities=p_cal,
                anomaly_scores=anomaly_scores[cal_split],
                tau_linear=tau,
                row_ids=rows_cal,
                beta=beta_used,
                lam=lam_used,
                rho=cfg.rho,
                detector_id=cfg.anomaly_detector.name,
            )
            hybrid_gate_masks = {
                split: hybrid_fit.gate.apply(
                    linear_frames[split]["linear_calibrated_probability"].to_numpy(),
                    anomaly_scores[split],
                    tau,
                )
                for split in payloads
            }

            # Kernel diagnostics (shared across all conditions in this cell).
            k_rr_diags = compute_reference_kernel_diagnostics(
                refs_m.embeddings, labels=refs_m.labels, config=feature_cfg,
            )
            rbf_K = _rbf_reference_kernel(refs_m.embeddings)
            fid_K = exact_fidelity_kernel(refs_m.embeddings, feature_map=feature_map).astype(np.float64)
            geo_diff = float(geometric_difference_to_rbf(fid_K, rbf_K))
            k_diags_shared = {
                "K_RR": k_rr_diags,
                "geometric_difference_to_rbf": geo_diff,
                "M": int(m),
                "kernel": resolved_kernel,
            }

            # ── Run each condition ──────────────────────────────────────────
            condition_results: dict[str, ConditionResult] = {}

            for condition in PHASE8B_CONDITIONS:
                use_anomaly_gate = condition in ("anomaly_gate_qlsh", "hybrid_qlsh")
                use_fusion = condition in ("attack_preserving_qlsh", "hybrid_qlsh")
                gate_masks = hybrid_gate_masks if use_anomaly_gate else lm_gate_masks

                # Calibrate on validation_calibration_threshold using mixed log-odds.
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

                # Compute per-split metrics.
                metrics_by_split: dict[str, dict[str, Any]] = {}
                cost_by_split: dict[str, dict[str, Any]] = {}
                for split, payload in payloads.items():
                    mixed = _mixed_log_odds(
                        linear_frames[split]["linear_calibrated_log_odds"].to_numpy(),
                        qlsh_log_odds[split],
                        gate_masks[split],
                    )
                    probs = clip_probabilities(final_cal.transform(log_odds_to_probabilities(mixed)))
                    pred_mixed = (probs >= tau_thresh).astype(np.int8)
                    pred_lin = linear_frames[split]["linear_prediction"].to_numpy(dtype=np.int8)
                    y = payload["labels"]

                    if use_fusion:
                        pred_final, veto_reason = _apply_attack_preserving_fusion(
                            pred_lin, pred_mixed, gate_masks[split]
                        )
                    else:
                        pred_final = pred_mixed
                        veto_reason = {"attack_preserved": 0}

                    rare_mask = _rare_mask(payload)
                    novel_mask = _novel_mask(payload)
                    metrics_by_split[split] = _metrics_payload(
                        y=y,
                        pred=pred_final,
                        probs=probs,
                        gate_mask=gate_masks[split],
                        pred_lin=pred_lin,
                        pred_mixed=pred_mixed,
                        pred_final=pred_final,
                        rare_mask=rare_mask,
                        novel_mask=novel_mask,
                        anomaly_scores_split=(
                            anomaly_scores[split] if use_anomaly_gate else None
                        ),
                        veto_reason=veto_reason,
                    )
                    cost_by_split[split] = _cost_payload(
                        n_rows=len(y),
                        invoked=int(np.sum(gate_masks[split])),
                        m=m,
                        shots=cfg.shots,
                    )

                gate_summary = {
                    "type": "HybridIDSFNGate" if use_anomaly_gate else "LowMarginGate",
                    "rho": cfg.rho,
                    "use_anomaly_gate": use_anomaly_gate,
                    "use_attack_preserving_fusion": use_fusion,
                }
                if use_anomaly_gate:
                    gate_summary.update({
                        "beta": float(beta_used),
                        "lam": float(lam_used),
                        "beta_lam_source": beta_lam_source,
                        "detector_id": cfg.anomaly_detector.name,
                        "anomaly_driven_rate_cal": float(hybrid_fit.gate.anomaly_driven_rate),
                    })
                gate_summary["kernel_diagnostics"] = k_diags_shared

                condition_results[condition] = ConditionResult(
                    condition=condition,
                    metrics_by_split=metrics_by_split,
                    gate_diagnostics=gate_summary,
                    cost_by_split=cost_by_split,
                )
                _log.info(
                    "phase8b | cell=%s  condition=%s  done",
                    cell_key, condition,
                )

            cells[cell_key] = HybridAblationCell(
                m=m, kernel=kernel_name, condition_results=condition_results
            )

    # -----------------------------------------------------------------------
    # Write artifacts (isolated to phase8b_hybrid/)
    # -----------------------------------------------------------------------
    result = Phase8bHybridResult(
        run_root=run_root,
        cells=cells,
        config_hash=cfg_h,
        anomaly_detector_name=cfg.anomaly_detector.name,
    )
    _write_artifacts(run_root, result, seeds, cfg)
    _log.info(
        "phase8b | complete | cells=%s  conditions=%s",
        list(cells),
        list(PHASE8B_CONDITIONS),
    )
    return result


# ---------------------------------------------------------------------------
# (beta, lambda) selection helper
# ---------------------------------------------------------------------------


def _select_beta_lambda(
    *,
    cfg: Phase8bHybridConfig,
    qlsh_log_odds_sel: np.ndarray,
    payloads: dict[str, dict[str, Any]],
    linear_frames: dict[str, pd.DataFrame],
    anomaly_scores: dict[str, np.ndarray],
    tau: float,
    low_margin_mask_sel: np.ndarray,
    cell_key: str,
) -> tuple[float, float, str]:
    """Return ``(beta, lam, source)`` for the hybrid gate.

    When ``cfg.auto_select_beta_lam`` is False, this returns the fixed
    pair from the config.  Otherwise it runs
    :func:`select_hybrid_beta_lambda` on ``validation_select`` using the
    QLSH head's standalone predictions and falls back to the fixed pair
    if no candidate satisfies the harm constraints.
    """
    if not cfg.auto_select_beta_lam:
        return float(cfg.anomaly_beta), float(cfg.anomaly_lam), "fixed_config"

    cal_split = "validation_calibration_threshold"
    p_sel = linear_frames["validation_select"]["linear_calibrated_probability"].to_numpy()
    p_cal = linear_frames[cal_split]["linear_calibrated_probability"].to_numpy()
    pred_lin_sel = linear_frames["validation_select"]["linear_prediction"].to_numpy(dtype=np.int8)
    head_probs_sel = log_odds_to_probabilities(qlsh_log_odds_sel)
    pred_head_sel = (head_probs_sel >= 0.5).astype(np.int8)
    y_sel = payloads["validation_select"]["labels"]
    rows_cal = payloads[cal_split]["row_ids"]

    try:
        selection = select_hybrid_beta_lambda(
            validation_select_probabilities=p_sel,
            validation_select_anomaly_scores=anomaly_scores["validation_select"],
            validation_select_y_true=y_sel,
            validation_select_pred_linear=pred_lin_sel,
            validation_select_pred_head=pred_head_sel,
            validation_calibration_probabilities=p_cal,
            validation_calibration_anomaly_scores=anomaly_scores[cal_split],
            validation_calibration_row_ids=rows_cal,
            tau_linear=tau,
            rho=cfg.rho,
            low_margin_validation_select_mask=low_margin_mask_sel,
            detector_id=cfg.anomaly_detector.name,
            beta_grid=list(cfg.beta_grid),
            lambda_grid=list(cfg.lambda_grid),
        )
        sel = selection.selected
        _log.info(
            "phase8b | cell=%s  hybrid (beta, lam) selected on val_select: "
            "beta=%.3f lam=%.3f primary_score=%.4f",
            cell_key, float(sel.beta), float(sel.lam), float(sel.primary_score),
        )
        return float(sel.beta), float(sel.lam), "select_hybrid_beta_lambda"
    except (ValueError, RuntimeError) as exc:
        _log.warning(
            "phase8b | cell=%s  select_hybrid_beta_lambda failed (%s); "
            "falling back to fixed (beta=%.3f, lam=%.3f)",
            cell_key, exc, cfg.anomaly_beta, cfg.anomaly_lam,
        )
        return float(cfg.anomaly_beta), float(cfg.anomaly_lam), "fixed_fallback"


# ---------------------------------------------------------------------------
# Attack-preserving fusion
# ---------------------------------------------------------------------------


def _apply_attack_preserving_fusion(
    pred_linear: np.ndarray,
    pred_mixed: np.ndarray,
    gate_mask: np.ndarray,
) -> tuple[np.ndarray, dict[str, int]]:
    """Veto attack→normal flips within gated rows.

    When the gate invoked the quantum head and the head would flip a linear
    attack prediction to normal, we revert to the linear attack label.
    This is the attack-preserving safety policy, semantically equivalent to
    ``apply_safety_fusion(pred_linear, pred_mixed, policy="attack_preserving")``
    from ``idsq.fusion.policy``.  Non-gated rows are never affected because
    ``pred_mixed == pred_linear`` for those rows by construction of
    ``_mixed_log_odds``, so the gate check is semantically redundant but
    kept for clarity.

    Returns
    -------
    pred_final:
        Predictions after safety fusion (vetoed attack→normal flips restored).
    veto_reason:
        Count dict with key ``"attack_preserved"``.
    """
    lin = np.asarray(pred_linear, dtype=np.int8).reshape(-1)
    mixed = np.asarray(pred_mixed, dtype=np.int8).reshape(-1)
    gate = np.asarray(gate_mask, dtype=bool).reshape(-1)
    # Veto: gate invoked, linear said attack(1), quantum mixed said normal(0).
    veto = gate & (lin == 1) & (mixed == 0)
    final = mixed.copy()
    final[veto] = np.int8(1)
    return final, {"attack_preserved": int(np.sum(veto))}


# ---------------------------------------------------------------------------
# Metrics assembly
# ---------------------------------------------------------------------------


def _metrics_payload(
    *,
    y: np.ndarray,
    pred: np.ndarray,
    probs: np.ndarray,
    gate_mask: np.ndarray,
    pred_lin: np.ndarray,
    pred_mixed: np.ndarray,
    pred_final: np.ndarray,
    rare_mask: np.ndarray | None,
    novel_mask: np.ndarray | None,
    anomaly_scores_split: np.ndarray | None,
    veto_reason: dict[str, int],
) -> dict[str, Any]:
    y8 = np.asarray(y, dtype=np.int8).reshape(-1)
    final8 = np.asarray(pred_final, dtype=np.int8).reshape(-1)
    lin8 = np.asarray(pred_lin, dtype=np.int8).reshape(-1)
    mixed8 = np.asarray(pred_mixed, dtype=np.int8).reshape(-1)
    gate = np.asarray(gate_mask, dtype=bool).reshape(-1)
    pr = np.asarray(probs, dtype=np.float64).reshape(-1)

    base = dict(binary_classification_metrics(y8, final8))
    base["auprc"] = _safe_auprc(y8, pr)
    base["auroc"] = _safe_auroc(y8, pr)
    base["fn"] = int(np.sum((y8 == 1) & (final8 == 0)))
    base["rare_attack_recall"] = _rare_recall(y8, final8, rare_mask)

    ch = correction_harm_metrics(
        y8, lin8, final8, gate,
        rare_attack_mask=rare_mask,
        novel_attack_mask=novel_mask,
    )
    ch_dict = ch.as_dict()
    base["novel_attack_FN_recovered"] = ch_dict["novel_attack_FN_recovered"]
    base["successful_correction"] = ch_dict["successful_correction"]
    base["harmful_override"] = ch_dict["harmful_override"]
    base["FP_introduced"] = ch_dict["FP_introduced"]
    base["net_correction"] = ch_dict["net_correction"]
    base["correction_harm"] = ch_dict

    # Safety fusion metrics (always computed; zero when fusion not applied).
    sf = safety_fusion_metrics(
        y8, lin8, mixed8, final8, gate,
        anomaly_flag=(anomaly_scores_split > float(np.median(anomaly_scores_split)))
        if anomaly_scores_split is not None
        else None,
        safety_veto_reason=veto_reason,
    )
    sf_dict = sf.as_dict()
    base["harmful_attack_to_normal"] = sf_dict["harmful_attack_to_normal"]
    base["harmful_normal_to_attack"] = sf_dict["harmful_normal_to_attack"]
    base["safety_veto_count"] = sf_dict["safety_veto_count"]
    base["safety_fusion"] = sf_dict

    return base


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


# ---------------------------------------------------------------------------
# Mask helpers
# ---------------------------------------------------------------------------


def _rare_mask(payload: dict[str, Any]) -> np.ndarray | None:
    is_rare = payload["attack_metadata"].get("is_rare")
    if is_rare is None:
        return None
    return np.asarray(is_rare, dtype=bool).reshape(-1)


def _novel_mask(payload: dict[str, Any]) -> np.ndarray | None:
    meta = payload["attack_metadata"]
    for key in ("is_novel", "novel", "is_unknown", "unknown_attack"):
        if key in meta:
            return np.asarray(meta[key], dtype=bool).reshape(-1)
    return None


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
# Loading helpers (mirror Phase 8 patterns)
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
        "row_id", "split", "y_true",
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
    margins = np.zeros(train["embeddings"].shape[0], dtype=np.float64)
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
# Gate / mixing helpers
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
    return float(np.mean(probs - margins))


def _rbf_reference_kernel(embeddings: np.ndarray, gamma: float = 1.0) -> np.ndarray:
    x = np.asarray(embeddings, dtype=np.float64)
    sq_dists = np.sum((x[:, None, :] - x[None, :, :]) ** 2, axis=-1)
    return np.exp(-gamma * sq_dists)


# ---------------------------------------------------------------------------
# Misc helpers
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# Artifact writing
# ---------------------------------------------------------------------------


def _write_artifacts(
    run_root: Path,
    result: Phase8bHybridResult,
    seeds: dict[str, Any],
    cfg: Phase8bHybridConfig,
) -> None:
    out_dir = run_root / _OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    # One JSON per (M, kernel) cell.
    for cell_key, cell in result.cells.items():
        payload = {
            "phase": "8b",
            "experiment": "hybrid_qlsh_ablation",
            "config_hash": result.config_hash,
            "seed_bundle": seeds,
            "cell": cell_key,
            "m": cell.m,
            "kernel": cell.kernel,
            "conditions": {
                cond_name: {
                    "condition": cr.condition,
                    "metrics_by_split": cr.metrics_by_split,
                    "gate_diagnostics": cr.gate_diagnostics,
                    "cost_by_split": cr.cost_by_split,
                }
                for cond_name, cr in cell.condition_results.items()
            },
        }
        _write_json(out_dir / f"{cell_key}.json", payload)

    # Summary index.
    index = {
        "phase": "8b",
        "config_hash": result.config_hash,
        "seed_bundle": seeds,
        "anomaly_detector": result.anomaly_detector_name,
        "cells": list(result.cells),
        "conditions": list(PHASE8B_CONDITIONS),
        "m_grid": sorted({cell.m for cell in result.cells.values()}),
        "kernel_grid": sorted({cell.kernel for cell in result.cells.values()}),
    }
    _write_json(out_dir / "index.json", index)

    # Resolved config sidecar.
    _write_json(
        run_root / "runs" / "resolved_config.yaml.json",
        {"phase": "8b", "config_hash": result.config_hash, "seed_bundle": seeds},
    )


def _write_json(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return path


def _config_payload(cfg: Phase8bHybridConfig) -> dict[str, Any]:
    return {
        "m_grid": list(cfg.m_grid),
        "kernel_grid": list(cfg.kernel_grid),
        "rho": float(cfg.rho),
        "shots": int(cfg.shots),
        "quantum_seed": cfg.quantum_seed,
        "gate_seed": cfg.gate_seed,
        "anomaly_beta": float(cfg.anomaly_beta),
        "anomaly_lam": float(cfg.anomaly_lam),
        "auto_select_beta_lam": bool(cfg.auto_select_beta_lam),
        "beta_grid": [float(b) for b in cfg.beta_grid],
        "lambda_grid": [float(l) for l in cfg.lambda_grid],
        "anomaly_detector": {
            "name": cfg.anomaly_detector.name,
            "hyperparameters": dict(cfg.anomaly_detector.hyperparameters),
        },
        "bandwidth_gamma_grid": [float(g) for g in cfg.bandwidth_gamma_grid],
    }
