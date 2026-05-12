"""Phase 7: gated QLSH main experiment orchestration."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import average_precision_score, roc_auc_score

from idsq.artifacts.layout import ensure_run_layout
from idsq.artifacts.predictions import PredictionExport, export_phase5_predictions, phase5_prediction_frame
from idsq.calibration.log_odds import clip_probabilities, log_odds_to_probabilities, probabilities_to_log_odds
from idsq.calibration.platt import fit_platt_calibrator
from idsq.calibration.threshold import ThresholdSelection, select_f2_threshold
from idsq.config.hashing import config_hash
from idsq.data.splits import NoLeakageAssertion, SplitBundle
from idsq.encoder.export import sidecar_path
from idsq.experiments.registry import (
    QLSH_MAIN_KERNEL,
    QLSH_MAIN_M,
    QLSH_MAIN_RATES,
    canonical_gated_qlsh_name,
    phase7_qlsh_alias_mapping,
)
from idsq.fusion.policy import apply_safety_fusion
from idsq.fusion.runtime import SafetyFusionRuntime
from idsq.gates.diagnostics import gate_diagnostics
from idsq.gates.ids_fn import fit_ids_fn_threshold
from idsq.gates.low_margin import fit_low_margin_gate
from idsq.landmarks.common import LandmarkSelection
from idsq.landmarks.ids_aware import select_ids_aware_landmarks
from idsq.landmarks.kmeans_balanced import select_kmeans_balanced_landmarks
from idsq.landmarks.random_stratified import select_random_stratified_landmarks
from idsq.linear.scores import linear_score_frame
from idsq.linear.train import FrozenLinearIDS
from idsq.metrics.classification import binary_classification_metrics
from idsq.metrics.correction_harm import correction_harm_metrics
from idsq.qlsh.classifier import (
    FrozenQLSHClassifier,
    QLSHClassifierConfig,
    QLSHSubsampleConfig,
    calibrated_log_odds,
    classifier_convergence_diagnostics,
    fit_qlsh_classifier,
    qlsh_classifier_config_payload,
    qlsh_subsample_config_payload,
)
from idsq.qlsh.features import QLSHFeatureConfig, QLSHFeatureResult, build_qlsh_features, compute_reference_kernel_diagnostics
from idsq.quantum.cache import (
    QuantumCacheMetadata,
    embedding_hash,
    load_quantum_cache,
    row_ids_hash,
    write_quantum_cache,
)
from idsq.quantum.feature_maps import FidelityZZFeatureMapConfig
from idsq.utils.logging import get_logger

_log = get_logger(__name__)


@dataclass(frozen=True)
class Phase7QLSHMainConfig:
    """Resolved Phase 7 QLSH main configuration."""

    M: int = QLSH_MAIN_M
    shots: int = 1024
    backend: str = "statevector"
    kernel: str = QLSH_MAIN_KERNEL
    invocation_rates: tuple[float, ...] = QLSH_MAIN_RATES
    gates: tuple[str, ...] = ("Random", "KMeans", "LowMargin", "IDS-FN", "IDSRef")
    quantum_seed: int = 2027
    transpiler_seed: int = 2028
    gate_seed: int = 4041
    ids_fn_beta: float = 0.5
    kmeans_gate_clusters: int = 8
    classifier: QLSHClassifierConfig = QLSHClassifierConfig()
    subsample: QLSHSubsampleConfig = QLSHSubsampleConfig()
    feature_map: FidelityZZFeatureMapConfig = FidelityZZFeatureMapConfig()


@dataclass(frozen=True)
class CacheStats:
    """Feature-cache accounting for one reference set."""

    hits: int
    misses: int
    paths: dict[str, Path]


@dataclass(frozen=True)
class FinalGatedQLSHHead:
    """Final-calibrated gated fusion head."""

    canonical_name: str
    alias: str
    gate: str
    reference: str
    rho: float
    classifier: FrozenQLSHClassifier
    final_calibrator: Any
    threshold: float
    threshold_selection: ThresholdSelection
    calibration_fit_rows: tuple[int, ...]
    threshold_selection_rows: tuple[int, ...]
    gate_diagnostics_by_split: dict[str, dict[str, object]]
    cost_by_split: dict[str, dict[str, int | float]]
    metrics_by_split: dict[str, dict[str, Any]]
    prediction_exports: dict[str, PredictionExport]
    calibrator_path: Path
    metrics_path: Path
    diagnostics_path: Path


@dataclass(frozen=True)
class Phase7QLSHMainResult:
    """Frozen Phase 7 QLSH heads and exported artifacts."""

    run_root: Path
    heads: dict[str, FinalGatedQLSHHead]
    alias_mapping: dict[str, str]
    cache_stats_by_reference: dict[str, CacheStats]
    config_hash: str


def run_phase7_qlsh_main(
    *,
    run_root: Path,
    split_bundle: SplitBundle,
    embedding_paths: dict[str, Path],
    linear_score_paths: dict[str, Path] | None = None,
    linear_frozen: FrozenLinearIDS | None = None,
    sidecar_paths: dict[str, Path] | None = None,
    landmark_selections: dict[str, LandmarkSelection] | None = None,
    margins_path: Path | None = None,
    seed_bundle: dict[str, int] | None = None,
    config: Phase7QLSHMainConfig | None = None,
    cache_dir: Path | None = None,
    strict: bool = True,
    safety_fusion: SafetyFusionRuntime | None = None,
) -> Phase7QLSHMainResult:
    """
    Run fixed Phase 7 gated QLSH variants.

    Fitting remains split-disciplined: references and the QLSH LR head use
    ``train_model``/``validation_select`` as appropriate, while final gated
    calibration and thresholding use ``validation_calibration_threshold`` only.
    """

    ensure_run_layout(run_root)
    cfg = config or Phase7QLSHMainConfig()
    seeds = dict(seed_bundle or {"main_split_seed": split_bundle.seed})
    cfg_hash = config_hash({"phase7_qlsh_main": phase7_config_payload(cfg), "seed_bundle": seeds})
    no_leakage = NoLeakageAssertion.from_bundle(split_bundle)
    no_leakage.assert_landmark_selection(split_bundle.train_model.indices)
    no_leakage.assert_calibrator_fit(split_bundle.validation_calibration_threshold.indices)
    no_leakage.assert_threshold_selection(split_bundle.validation_calibration_threshold.indices)
    no_leakage.assert_test_isolation([])

    payloads = _load_split_payloads(embedding_paths, sidecar_paths)
    _assert_split_alignment(payloads, split_bundle)
    linear_frames = _load_or_compute_linear_frames(
        payloads,
        linear_score_paths=linear_score_paths,
        linear_frozen=linear_frozen,
    )
    train = payloads["train_model"]
    cal = payloads["validation_calibration_threshold"]
    categories = _category_column(train["attack_metadata"])
    is_rare = train["attack_metadata"].get("is_rare")
    train_margins = linear_frames["train_model"]["linear_margin"].to_numpy(dtype=np.float64)

    alias_mapping = phase7_qlsh_alias_mapping(kernel=cfg.kernel, M=cfg.M, rates=cfg.invocation_rates)
    _write_json(run_root / "models" / "phase7_qlsh_alias_mapping.json", alias_mapping)

    _log.info(
        "phase7 | QLSH main | M=%d  shots=%d  kernel=%s  gates=%s  rho_values=%s",
        cfg.M,
        cfg.shots,
        cfg.kernel,
        list(cfg.gates),
        list(cfg.invocation_rates),
    )
    references = _reference_selections(
        cfg,
        train,
        categories=categories,
        is_rare=is_rare,
        train_margins=train_margins,
        explicit=landmark_selections,
        margins_path=margins_path,
        strict=strict,
    )
    cache_root = cache_dir or run_root / "cache" / "quantum"
    pipelines: dict[str, tuple[LandmarkSelection, FrozenQLSHClassifier, dict[str, np.ndarray], dict[str, Any], CacheStats]] = {}
    for ref_name, selection in references.items():
        _log.info("phase7 | building QLSH features | reference=%s  M=%d…", ref_name, selection.m)
        no_leakage.assert_landmark_selection([int(v) for v in selection.row_ids.tolist()])
        feature_cfg = QLSHFeatureConfig(
            backend=cfg.backend,
            shots=int(cfg.shots),
            quantum_seed=cfg.quantum_seed,
            transpiler_seed=cfg.transpiler_seed,
            kernel_variant=cfg.kernel,
            feature_map=cfg.feature_map,
        )
        features, feature_diags, cache_stats = _cached_features_by_split(
            cache_root=cache_root,
            payloads=payloads,
            references=selection,
            config=feature_cfg,
        )
        classifier = fit_qlsh_classifier(
            features["train_model"],
            payloads["train_model"]["labels"],
            features["validation_select"],
            payloads["validation_select"]["labels"],
            features["validation_calibration_threshold"],
            cal["labels"],
            train_rows=payloads["train_model"]["row_ids"],
            validation_select_rows=payloads["validation_select"]["row_ids"],
            validation_calibration_threshold_rows=cal["row_ids"],
            categories_train_model=np.asarray(categories, dtype=object) if categories is not None else None,
            classifier_config=cfg.classifier,
            subsample_config=cfg.subsample,
        )
        diagnostics = {
            "rectangular_features": feature_diags,
            "classifier_convergence": classifier_convergence_diagnostics(classifier),
            "K_RR": compute_reference_kernel_diagnostics(
                selection.embeddings,
                labels=selection.labels,
                config=feature_cfg,
            ),
            "cache": {
                "hits": cache_stats.hits,
                "misses": cache_stats.misses,
                "paths": {split: str(path) for split, path in cache_stats.paths.items()},
            },
        }
        _log.info(
            "phase7 | QLSH classifier fitted | reference=%s  cache_hits=%d  cache_misses=%d",
            ref_name,
            cache_stats.hits,
            cache_stats.misses,
        )
        _write_qlsh_classifier_artifact(run_root, ref_name, selection, classifier, cfg_hash, seeds)
        pipelines[ref_name] = (selection, classifier, features, diagnostics, cache_stats)

    total_heads = len(cfg.gates) * len(cfg.invocation_rates)
    head_idx = 0
    heads: dict[str, FinalGatedQLSHHead] = {}
    for gate_name in cfg.gates:
        ref_name = _reference_for_gate(gate_name)
        selection, classifier, features, diagnostics, _ = pipelines[ref_name]
        qlsh_log_odds_by_split = {
            split: calibrated_log_odds(classifier, Z)
            for split, Z in features.items()
        }
        for rho in cfg.invocation_rates:
            head_idx += 1
            canonical = canonical_gated_qlsh_name(
                gate=gate_name,
                reference=ref_name,
                kernel=cfg.kernel,
                M=cfg.M,
                rho=float(rho),
            )
            alias = _alias_for(gate_name, float(rho))
            _log.info(
                "phase7 | head %d/%d | gate=%s  rho=%.2f  ref=%s",
                head_idx, total_heads, gate_name, rho, ref_name,
            )
            gate_masks = _gate_masks(
                gate_name,
                rho=float(rho),
                cfg=cfg,
                payloads=payloads,
                linear_frames=linear_frames,
                tau_linear=_tau_linear(linear_frames, linear_frozen),
            )
            mixed_cal = _mixed_log_odds(
                linear_frames["validation_calibration_threshold"]["linear_calibrated_log_odds"].to_numpy(),
                qlsh_log_odds_by_split["validation_calibration_threshold"],
                gate_masks["validation_calibration_threshold"],
            )
            final_calibrator = fit_platt_calibrator(log_odds_to_probabilities(mixed_cal), cal["labels"])
            final_probs_cal = clip_probabilities(final_calibrator.transform(log_odds_to_probabilities(mixed_cal)))
            threshold = select_f2_threshold(final_probs_cal, cal["labels"])
            exports, metrics_by_split, gate_diags, cost_by_split = _export_head_outputs(
                run_root=run_root,
                canonical=canonical,
                alias=alias,
                gate_name=gate_name,
                reference=ref_name,
                cfg=cfg,
                payloads=payloads,
                linear_frames=linear_frames,
                qlsh_log_odds_by_split=qlsh_log_odds_by_split,
                gate_masks=gate_masks,
                final_calibrator=final_calibrator,
                threshold=float(threshold.threshold),
                seed_bundle=seeds,
                config_hash_value=cfg_hash,
                safety_fusion=safety_fusion,
            )
            calibrator_path = _write_final_calibrator(
                run_root,
                canonical,
                final_calibrator,
                dataset=str(cal["dataset"]),
                seed_bundle=seeds,
                config_hash_value=cfg_hash,
                rows=cal["row_ids"],
            )
            metrics_path = _write_json(
                run_root / "metrics" / "phase7_qlsh_main" / f"{canonical}.json",
                {
                    "model": canonical,
                    "alias": alias,
                    "gate": gate_name,
                    "reference": ref_name,
                    "kernel": cfg.kernel,
                    "M": int(cfg.M),
                    "rho": float(rho),
                    "metrics_by_split": metrics_by_split,
                    "cost_by_split": cost_by_split,
                },
            )
            diagnostics_path = _write_json(
                run_root / "diagnostics" / "phase7_qlsh_main" / f"{canonical}.json",
                {
                    "model": canonical,
                    "alias": alias,
                    "gate_diagnostics_by_split": gate_diags,
                    "qlsh_diagnostics": diagnostics,
                    "reference_artifact_id": selection.artifact_id,
                },
            )
            heads[canonical] = FinalGatedQLSHHead(
                canonical_name=canonical,
                alias=alias,
                gate=gate_name,
                reference=ref_name,
                rho=float(rho),
                classifier=classifier,
                final_calibrator=final_calibrator,
                threshold=float(threshold.threshold),
                threshold_selection=threshold,
                calibration_fit_rows=tuple(int(v) for v in np.asarray(cal["row_ids"], dtype=np.int64).tolist()),
                threshold_selection_rows=tuple(int(v) for v in np.asarray(cal["row_ids"], dtype=np.int64).tolist()),
                gate_diagnostics_by_split=gate_diags,
                cost_by_split=cost_by_split,
                metrics_by_split=metrics_by_split,
                prediction_exports=exports,
                calibrator_path=calibrator_path,
                metrics_path=metrics_path,
                diagnostics_path=diagnostics_path,
            )

    _log.info("phase7 | complete | heads=%d  keys=%s", len(heads), sorted(heads))
    return Phase7QLSHMainResult(
        run_root=run_root,
        heads=heads,
        alias_mapping=alias_mapping,
        cache_stats_by_reference={name: item[4] for name, item in pipelines.items()},
        config_hash=cfg_hash,
    )


def phase7_config_payload(config: Phase7QLSHMainConfig) -> dict[str, Any]:
    """JSON-serializable Phase 7 config."""

    return {
        "M": int(config.M),
        "shots": int(config.shots),
        "backend": config.backend,
        "kernel": config.kernel,
        "invocation_rates": [float(v) for v in config.invocation_rates],
        "gates": list(config.gates),
        "quantum_seed": config.quantum_seed,
        "transpiler_seed": config.transpiler_seed,
        "gate_seed": int(config.gate_seed),
        "ids_fn_beta": float(config.ids_fn_beta),
        "kmeans_gate_clusters": int(config.kmeans_gate_clusters),
        "classifier": qlsh_classifier_config_payload(config.classifier),
        "classifier_subsample": qlsh_subsample_config_payload(config.subsample),
        "feature_map": config.feature_map.metadata(),
    }


def qlsh_gated_cost_metrics(
    *,
    n_rows: int,
    invoked: int,
    M: int,
    shots: int,
) -> dict[str, int | float]:
    """Return logical QLSH inference-call and shot accounting."""

    if n_rows < 0 or invoked < 0 or invoked > n_rows:
        msg = "invalid n_rows/invoked cost inputs"
        raise ValueError(msg)
    if M <= 0 or shots <= 0:
        msg = "M and shots must be positive"
        raise ValueError(msg)
    logical_calls = int(invoked) * int(M)
    return {
        "n_rows": int(n_rows),
        "invoked_rows": int(invoked),
        "invocation_rate": float(invoked / n_rows) if n_rows else 0.0,
        "M": int(M),
        "shots_per_call": int(shots),
        "qlsh_logical_calls": logical_calls,
        "qlsh_shots": logical_calls * int(shots),
    }


def _cached_features_by_split(
    *,
    cache_root: Path,
    payloads: dict[str, dict[str, Any]],
    references: LandmarkSelection,
    config: QLSHFeatureConfig,
) -> tuple[dict[str, np.ndarray], dict[str, Any], CacheStats]:
    features: dict[str, np.ndarray] = {}
    diagnostics: dict[str, Any] = {}
    paths: dict[str, Path] = {}
    hits = 0
    misses = 0
    for split, payload in payloads.items():
        metadata = _cache_metadata(payload, split=split, references=references, config=config)
        path = cache_root / f"{metadata.cache_key}.npz"
        cached = load_quantum_cache(path, metadata)
        if cached is not None and cached.shape == (payload["embeddings"].shape[0], references.embeddings.shape[0]):
            result = QLSHFeatureResult(Z=cached, diagnostics={})
            hits += 1
        else:
            result = build_qlsh_features(payload["embeddings"], references.embeddings, config=config)
            write_quantum_cache(path, result.Z, metadata)
            misses += 1
        features[split] = result.Z
        diagnostics[split] = result.diagnostics
        paths[split] = path
    return features, diagnostics, CacheStats(hits=hits, misses=misses, paths=paths)


def _cache_metadata(
    payload: dict[str, Any],
    *,
    split: str,
    references: LandmarkSelection,
    config: QLSHFeatureConfig,
) -> QuantumCacheMetadata:
    fmap = config.feature_map
    return QuantumCacheMetadata(
        dataset=str(payload["dataset"]),
        split=split,
        row_ids_hash=row_ids_hash(payload["row_ids"]),
        embedding_hash=embedding_hash(payload["embeddings"]),
        kernel_variant=config.kernel_variant,
        reference_strategy=f"{references.strategy}:{references.artifact_id}",
        M=int(references.m),
        feature_map="FidelityZZFeatureMapConfig",
        library_version="idsq",
        reps=int(fmap.reps),
        entanglement=str(fmap.entanglement),
        gamma=float(fmap.gamma),
        backend=str(config.backend),
        shots=config.shots,
        quantum_seed=config.quantum_seed,
        transpiler_seed=config.transpiler_seed,
        angle_mapping=str(fmap.angle_mapping),
    )


def _reference_selections(
    cfg: Phase7QLSHMainConfig,
    train: dict[str, Any],
    *,
    categories: list[Any] | None,
    is_rare: list[Any] | None,
    train_margins: np.ndarray,
    explicit: dict[str, LandmarkSelection] | None,
    margins_path: Path | None,
    strict: bool = True,
) -> dict[str, LandmarkSelection]:
    out = dict(explicit or {})
    required = {_reference_for_gate(gate) for gate in cfg.gates}
    kwargs = {
        "m": int(cfg.M),
        "seed": int(cfg.gate_seed),
        "dataset": str(train["dataset"]),
        "split": "train_model",
        "categories": categories,
        "is_rare": is_rare,
        "algorithm_version": "qlsh-main-references-v1",
        "strict": strict,
    }
    if "random_stratified" in required and "random_stratified" not in out:
        out["random_stratified"] = select_random_stratified_landmarks(
            train["embeddings"],
            train["labels"],
            train["row_ids"],
            **kwargs,
        )
    if "kmeans_balanced" in required and "kmeans_balanced" not in out:
        out["kmeans_balanced"] = select_kmeans_balanced_landmarks(
            train["embeddings"],
            train["labels"],
            train["row_ids"],
            **kwargs,
        )
    if "ids_aware" in required and "ids_aware" not in out:
        margins = _load_train_margins(margins_path, train["row_ids"]) if margins_path is not None else train_margins
        out["ids_aware"] = select_ids_aware_landmarks(
            train["embeddings"],
            train["labels"],
            train["row_ids"],
            margins=margins,
            **kwargs,
        )
    missing = required - set(out)
    if missing:
        msg = f"missing landmark selections for references: {sorted(missing)}"
        raise ValueError(msg)
    return {key: out[key] for key in sorted(required)}


def _gate_masks(
    gate_name: str,
    *,
    rho: float,
    cfg: Phase7QLSHMainConfig,
    payloads: dict[str, dict[str, Any]],
    linear_frames: dict[str, pd.DataFrame],
    tau_linear: float,
) -> dict[str, np.ndarray]:
    cal_split = "validation_calibration_threshold"
    p_cal = linear_frames[cal_split]["linear_calibrated_probability"].to_numpy()
    rows_cal = payloads[cal_split]["row_ids"]
    normalized = gate_name.lower().replace("_", "-")
    if normalized in {"lowmargin", "idsref"}:
        gate = fit_low_margin_gate(p_cal, tau_linear, rows_cal, rho=rho).gate
        return {
            split: gate.apply(frame["linear_calibrated_probability"].to_numpy(), tau_linear)
            for split, frame in linear_frames.items()
        }
    if normalized == "ids-fn":
        gate = fit_ids_fn_threshold(p_cal, tau_linear, rows_cal, beta=cfg.ids_fn_beta, rho=rho).gate
        return {
            split: gate.apply(frame["linear_calibrated_probability"].to_numpy(), tau_linear)
            for split, frame in linear_frames.items()
        }
    if normalized == "random":
        cal_scores = _random_gate_scores(rows_cal, seed=cfg.gate_seed)
        threshold = _top_rho_threshold(cal_scores, rows_cal, rho)
        return {
            split: _random_gate_scores(payload["row_ids"], seed=cfg.gate_seed) >= threshold
            for split, payload in payloads.items()
        }
    if normalized == "kmeans":
        scores_by_split = _kmeans_gate_scores_by_split(payloads, cfg)
        threshold = _top_rho_threshold(scores_by_split[cal_split], rows_cal, rho)
        return {split: scores >= threshold for split, scores in scores_by_split.items()}
    msg = f"unknown Phase 7 QLSH gate: {gate_name!r}"
    raise ValueError(msg)


def _kmeans_gate_scores_by_split(
    payloads: dict[str, dict[str, Any]],
    cfg: Phase7QLSHMainConfig,
) -> dict[str, np.ndarray]:
    train = payloads["train_model"]
    n_clusters = min(int(cfg.kmeans_gate_clusters), train["embeddings"].shape[0])
    model = KMeans(n_clusters=n_clusters, n_init=10, random_state=int(cfg.gate_seed))
    model.fit(train["embeddings"])
    out: dict[str, np.ndarray] = {}
    for split, payload in payloads.items():
        distances = model.transform(payload["embeddings"])
        out[split] = np.min(distances, axis=1).astype(np.float64)
    return out


def _random_gate_scores(row_ids: np.ndarray, *, seed: int) -> np.ndarray:
    scores: list[float] = []
    for row in np.asarray(row_ids).reshape(-1).tolist():
        payload = f"{int(seed)}:{row}".encode("utf-8")
        digest = hashlib.sha256(payload).hexdigest()[:16]
        scores.append(int(digest, 16) / float(16**16 - 1))
    return np.asarray(scores, dtype=np.float64)


def _top_rho_threshold(scores: np.ndarray, row_ids: np.ndarray, rho: float) -> float:
    values = np.asarray(scores, dtype=np.float64).reshape(-1)
    rows = np.asarray(row_ids, dtype=object).reshape(-1)
    target = 0 if values.size == 0 else min(values.size, int(np.ceil(float(rho) * values.size)))
    if target == 0:
        return np.inf
    order = sorted(range(values.size), key=lambda idx: (-float(values[idx]), _row_sort_key(rows[idx]), idx))
    return float(values[order[target - 1]])


def _export_head_outputs(
    *,
    run_root: Path,
    canonical: str,
    alias: str,
    gate_name: str,
    reference: str,
    cfg: Phase7QLSHMainConfig,
    payloads: dict[str, dict[str, Any]],
    linear_frames: dict[str, pd.DataFrame],
    qlsh_log_odds_by_split: dict[str, np.ndarray],
    gate_masks: dict[str, np.ndarray],
    final_calibrator: Any,
    threshold: float,
    seed_bundle: Mapping[str, Any],
    config_hash_value: str,
    safety_fusion: SafetyFusionRuntime | None = None,
) -> tuple[dict[str, PredictionExport], dict[str, dict[str, Any]], dict[str, dict[str, object]], dict[str, dict[str, int | float]]]:
    exports: dict[str, PredictionExport] = {}
    metrics_by_split: dict[str, dict[str, Any]] = {}
    gate_diags: dict[str, dict[str, object]] = {}
    cost_by_split: dict[str, dict[str, int | float]] = {}
    for split, payload in payloads.items():
        linear = linear_frames[split]
        mixed = _mixed_log_odds(
            linear["linear_calibrated_log_odds"].to_numpy(),
            qlsh_log_odds_by_split[split],
            gate_masks[split],
        )
        probs = clip_probabilities(final_calibrator.transform(log_odds_to_probabilities(mixed)))
        frame = phase5_prediction_frame(
            model=canonical,
            split=split,
            row_ids=payload["row_ids"],
            labels=payload["labels"],
            score_log_odds=probabilities_to_log_odds(probs),
            calibrated_probability=probs,
            threshold=threshold,
            gate_invoked=gate_masks[split],
        )
        # Apply configured safety fusion (attack_preserving, anomaly_veto,
        # or anomaly-driven normal→attack upgrade).  Falls back to
        # attack_preserving when anomaly artifacts are unavailable.
        pred_lin = linear["linear_prediction"].to_numpy(dtype=np.int8)
        if safety_fusion is not None:
            fused = safety_fusion.apply(
                pred_lin,
                frame["prediction"].to_numpy(dtype=np.int8),
                split=split,
            )
            fusion_meta: dict[str, Any] = {
                "policy": safety_fusion.policy.value,
                "veto_count": int(fused.safety_veto_count),
                "veto_reason": dict(fused.safety_veto_reason),
            }
        else:
            fused = apply_safety_fusion(
                pred_lin,
                frame["prediction"].to_numpy(dtype=np.int8),
                policy="attack_preserving",
            )
            fusion_meta = {
                "policy": "attack_preserving",
                "veto_count": int(fused.safety_veto_count),
                "veto_reason": dict(fused.safety_veto_reason),
            }
        if fused.safety_veto_count > 0 or safety_fusion is not None:
            frame = frame.copy()
            frame["prediction"] = fused.final_pred
        exports[split] = export_phase5_predictions(
            run_root / "predictions" / "phase7_qlsh_main" / f"{canonical}_{split}.parquet",
            frame,
            dataset=str(payload["dataset"]),
            split=split,
            seed_bundle=seed_bundle,
            config_hash=config_hash_value,
            model_kind="gated_qlsh_final_calibrated",
            extra_metadata={
                "phase": "phase7_qlsh_main",
                "alias": alias,
                "gate": gate_name,
                "reference": reference,
                "kernel": cfg.kernel,
                "M": int(cfg.M),
                "rho": float(_rho_from_mask(gate_masks["validation_calibration_threshold"])),
                "safety_fusion": fusion_meta,
            },
        )
        metrics_by_split[split] = _metrics_payload(frame, linear, fusion_meta=fusion_meta)
        gate_diags[split] = gate_diagnostics(
            gate_masks[split],
            split=split,
            gate_name=gate_name,
            extra={"reference": reference, "target_rho": float(_rho_from_mask(gate_masks["validation_calibration_threshold"]))},
        )
        cost_by_split[split] = qlsh_gated_cost_metrics(
            n_rows=int(len(frame)),
            invoked=int(np.sum(gate_masks[split])),
            M=int(cfg.M),
            shots=int(cfg.shots),
        )
    return exports, metrics_by_split, gate_diags, cost_by_split


def _metrics_payload(
    frame: pd.DataFrame,
    linear: pd.DataFrame,
    *,
    fusion_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    y = frame["y_true"].to_numpy(dtype=np.int8)
    pred = frame["prediction"].to_numpy(dtype=np.int8)
    probs = frame["calibrated_probability"].to_numpy(dtype=np.float64)
    gate = frame["gate_invoked"].to_numpy(dtype=bool)
    pred_linear = linear["linear_prediction"].to_numpy(dtype=np.int8)
    metrics: dict[str, Any] = dict(binary_classification_metrics(y, pred))
    metrics["auprc"] = _safe_average_precision(y, probs)
    metrics["auroc"] = _safe_roc_auc(y, probs)
    metrics["correction_harm"] = correction_harm_metrics(y, pred_linear, pred, gate).as_dict()
    if fusion_meta is not None:
        metrics["safety_fusion"] = fusion_meta
    return metrics


def _mixed_log_odds(linear_log_odds: np.ndarray, qlsh_log_odds: np.ndarray, gate_mask: np.ndarray) -> np.ndarray:
    linear = np.asarray(linear_log_odds, dtype=np.float64).reshape(-1)
    qlsh = np.asarray(qlsh_log_odds, dtype=np.float64).reshape(-1)
    gate = np.asarray(gate_mask, dtype=bool).reshape(-1)
    if len({linear.shape[0], qlsh.shape[0], gate.shape[0]}) != 1:
        msg = "gated QLSH fusion inputs must align"
        raise ValueError(msg)
    return np.where(gate, qlsh, linear)


def _load_or_compute_linear_frames(
    payloads: dict[str, dict[str, Any]],
    *,
    linear_score_paths: dict[str, Path] | None,
    linear_frozen: FrozenLinearIDS | None,
) -> dict[str, pd.DataFrame]:
    if linear_score_paths is not None:
        frames = {split: pd.read_parquet(path) for split, path in linear_score_paths.items()}
    elif linear_frozen is not None:
        frames = {
            split: linear_score_frame(
                linear_frozen,
                payload["embeddings"],
                row_ids=payload["row_ids"],
                labels=payload["labels"],
                split=split,
            )
            for split, payload in payloads.items()
        }
    else:
        msg = "Phase 7 requires existing linear_score_paths or a frozen linear_frozen model"
        raise ValueError(msg)
    required = {
        "row_id",
        "split",
        "y_true",
        "linear_calibrated_probability",
        "linear_calibrated_log_odds",
        "linear_prediction",
        "linear_margin",
    }
    for split, payload in payloads.items():
        if split not in frames:
            msg = f"missing linear scores for split {split!r}"
            raise ValueError(msg)
        frame = frames[split]
        missing = required - set(frame.columns)
        if missing:
            msg = f"linear score frame for {split!r} missing columns: {sorted(missing)}"
            raise ValueError(msg)
        if frame["row_id"].tolist() != np.asarray(payload["row_ids"]).reshape(-1).tolist():
            msg = f"linear score row alignment failure for split {split!r}"
            raise ValueError(msg)
    return frames


def _load_split_payloads(
    embedding_paths: dict[str, Path],
    sidecar_paths: dict[str, Path] | None,
) -> dict[str, dict[str, Any]]:
    required = {"train_model", "validation_select", "validation_calibration_threshold"}
    missing = required - set(embedding_paths)
    if missing:
        msg = f"missing required embedding splits: {sorted(missing)}"
        raise ValueError(msg)
    payloads: dict[str, dict[str, Any]] = {}
    for split, emb_path in embedding_paths.items():
        metadata_path = sidecar_paths[split] if sidecar_paths is not None and split in sidecar_paths else sidecar_path(emb_path)
        sidecar = json.loads(metadata_path.read_text(encoding="utf-8"))
        if sidecar.get("split") != split:
            msg = f"embedding sidecar split mismatch for {split!r}"
            raise ValueError(msg)
        embeddings = np.load(emb_path).astype(np.float32, copy=False)
        row_ids = np.asarray(sidecar["row_ids"])
        labels = np.asarray(sidecar["labels"], dtype=np.int8)
        if embeddings.shape[0] != row_ids.shape[0] or embeddings.shape[0] != labels.shape[0]:
            msg = f"embedding sidecar alignment failure for split {split!r}"
            raise ValueError(msg)
        payloads[split] = {
            "embeddings": embeddings,
            "row_ids": row_ids,
            "labels": labels,
            "dataset": sidecar["dataset"],
            "attack_metadata": dict(sidecar.get("attack_metadata") or {}),
        }
    return payloads


def _assert_split_alignment(payloads: dict[str, dict[str, Any]], split_bundle: SplitBundle) -> None:
    for split, indices in {
        "train_model": split_bundle.train_model.indices,
        "validation_select": split_bundle.validation_select.indices,
        "validation_calibration_threshold": split_bundle.validation_calibration_threshold.indices,
    }.items():
        if np.asarray(payloads[split]["row_ids"], dtype=np.int64).tolist() != np.asarray(indices, dtype=np.int64).tolist():
            msg = f"{split} embedding rows must align with SplitBundle indices"
            raise ValueError(msg)


def _write_qlsh_classifier_artifact(
    run_root: Path,
    reference: str,
    selection: LandmarkSelection,
    classifier: FrozenQLSHClassifier,
    cfg_hash: str,
    seeds: Mapping[str, Any],
) -> Path:
    path = run_root / "models" / "qlsh_classifiers" / f"phase7_{reference}.joblib"
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(classifier, path)
    _write_json(
        path.with_suffix(".json"),
        {
            "dataset": selection.dataset,
            "split": "train_model",
            "seed_bundle": dict(seeds),
            "config_hash": cfg_hash,
            "code_version": {"algorithm_version": "qlsh-main-v1"},
            "model_kind": classifier.model_kind,
            "reference": reference,
            "reference_artifact_id": selection.artifact_id,
            "M": int(selection.m),
            "train_rows": list(classifier.train_rows),
            "calibration_fit_rows": list(classifier.calibration_fit_rows),
        },
    )
    return path


def _write_final_calibrator(
    run_root: Path,
    canonical: str,
    final_calibrator: Any,
    *,
    dataset: str,
    seed_bundle: Mapping[str, Any],
    config_hash_value: str,
    rows: np.ndarray,
) -> Path:
    path = run_root / "calibrators" / "phase7_qlsh_main" / f"{canonical}_final_platt.joblib"
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_calibrator, path)
    _write_json(
        path.with_suffix(".json"),
        {
            "dataset": dataset,
            "split": "validation_calibration_threshold",
            "seed_bundle": dict(seed_bundle),
            "config_hash": config_hash_value,
            "code_version": {"algorithm_version": "qlsh-main-v1"},
            "model_kind": "gated_qlsh_final_calibrated",
            "calibration_stage": "post_gated_mixing",
            "fit_rows": np.asarray(rows).reshape(-1).tolist(),
        },
    )
    return path


def _write_json(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def _category_column(attack_metadata: dict[str, Any]) -> list[Any] | None:
    for key in ("attack_family", "attack_cat", "category"):
        if key in attack_metadata:
            return list(attack_metadata[key])
    return None


def _load_train_margins(path: Path, row_ids: np.ndarray) -> np.ndarray:
    frame = pd.read_parquet(path)
    if "split" in frame.columns and set(frame["split"].unique()) != {"train_model"}:
        msg = "IDSRef landmarks require train_model-only margins"
        raise ValueError(msg)
    _SCORE_CANDIDATES = ("margin", "score", "margin_oof_probability", "linear_margin")
    score_col = next((c for c in _SCORE_CANDIDATES if c in frame.columns), None)
    if score_col is None:
        msg = (
            "margins parquet must contain a 'margin', 'score', "
            "'margin_oof_probability', or 'linear_margin' column; "
            f"found: {frame.columns.tolist()}"
        )
        raise ValueError(msg)
    by_row = frame.set_index("row_id")[score_col]
    try:
        return by_row.loc[np.asarray(row_ids).reshape(-1).tolist()].to_numpy(dtype=np.float64)
    except KeyError as exc:
        msg = "margins parquet does not cover every train_model row_id"
        raise ValueError(msg) from exc


def _reference_for_gate(gate_name: str) -> str:
    normalized = gate_name.lower().replace("_", "-")
    if normalized == "kmeans":
        return "kmeans_balanced"
    if normalized == "idsref":
        return "ids_aware"
    if normalized in {"random", "lowmargin", "ids-fn"}:
        return "random_stratified"
    msg = f"unknown Phase 7 QLSH gate: {gate_name!r}"
    raise ValueError(msg)


def _alias_for(gate_name: str, rho: float) -> str:
    base = {
        "random": "Random-Gated-QLSH",
        "kmeans": "KMeans-Gated-QLSH",
        "lowmargin": "LowMargin-Gated-QLSH",
        "ids-fn": "IDS-FN-Gated-QLSH",
        "idsref": "IDSRef-Gated-QLSH",
    }[gate_name.lower().replace("_", "-")]
    return f"{base}@rho={float(rho):.2f}"


def _tau_linear(linear_frames: dict[str, pd.DataFrame], linear_frozen: FrozenLinearIDS | None) -> float:
    if linear_frozen is not None:
        return float(linear_frozen.tau_linear)
    frame = linear_frames["validation_calibration_threshold"]
    probs = frame["linear_calibrated_probability"].to_numpy(dtype=np.float64)
    margins = frame["linear_margin"].to_numpy(dtype=np.float64)
    tau_values = probs - margins
    if float(np.max(tau_values) - np.min(tau_values)) > 1e-8:
        msg = "linear score paths must use a single frozen tau_linear"
        raise ValueError(msg)
    return float(np.mean(tau_values))


def _safe_average_precision(y_true: np.ndarray, probabilities: np.ndarray) -> float | None:
    if np.unique(y_true).size < 2:
        return None
    return float(average_precision_score(y_true, probabilities))


def _safe_roc_auc(y_true: np.ndarray, probabilities: np.ndarray) -> float | None:
    if np.unique(y_true).size < 2:
        return None
    return float(roc_auc_score(y_true, probabilities))


def _rho_from_mask(mask: np.ndarray) -> float:
    arr = np.asarray(mask, dtype=bool).reshape(-1)
    return float(np.mean(arr)) if arr.size else 0.0


def _row_sort_key(value: Any) -> tuple[int, int | str]:
    scalar = value.item() if hasattr(value, "item") else value
    try:
        return (0, int(scalar))
    except (TypeError, ValueError):
        return (1, str(scalar))

