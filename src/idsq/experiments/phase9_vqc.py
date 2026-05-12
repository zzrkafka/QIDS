"""Phase 9: VQC residual heads on q=4 embeddings.

Runs Standard VQC and Data-Reupload VQC with a single seed (default: 42).
Selects the best seed per model variant by validation_select AUPRC (no-op for single seed).
Applies VQC-specific alpha constraints (absolute FN/harm thresholds).
Runs shot evaluation diagnostics after freezing all parameters.

Protocol compliance:
- train_model only for fitting/training VQC weights.
- validation_select for alpha selection and early stopping.
- validation_calibration_threshold for calibration and threshold.
- test split is FINAL EVALUATION ONLY (not used here).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

import numpy as np
import pandas as pd

from idsq.artifacts.layout import ensure_run_layout
from idsq.calibration.log_odds import clip_probabilities, log_odds_to_probabilities
from idsq.classical.rbf_svm import as_binary_labels, as_q4_matrix
from idsq.classical.residual_linear import residual_values
from idsq.fusion.policy import apply_safety_fusion
from idsq.fusion.runtime import SafetyFusionRuntime
from idsq.residual.objective import (
    VQCBackendConfig,
    VQCTrainingConfig,
    _as_1d_float,
    select_diff_method,
)
from idsq.residual.shot_eval import (
    ShotEvalConfig,
    ShotEvalResult,
    run_shot_evaluations,
)
from idsq.residual.vqc_data_reupload import (
    DataReuploadVQCConfig,
    DataReuploadVQCModel,
    data_reupload_vqc_metadata,
    fit_data_reupload_vqc_head,
)
from idsq.residual.vqc_standard import (
    StandardVQCConfig,
    StandardVQCModel,
    pennylane_version,
    standard_vqc_metadata,
)
from idsq.utils.logging import get_logger

_log = get_logger(__name__)

# ---------------------------------------------------------------------------
# Phase 9 constants
# ---------------------------------------------------------------------------

PHASE9_VERSION: str = "0.1"
VQC_MODEL_NAMES: tuple[str, ...] = (
    "VQC-Standard",
    "VQC-DataReupload",
)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Phase9VQCConfig:
    """Resolved phase 9 configuration."""

    standard_vqc: StandardVQCConfig = field(default_factory=StandardVQCConfig)
    data_reupload_vqc: DataReuploadVQCConfig = field(default_factory=DataReuploadVQCConfig)
    shot_eval: ShotEvalConfig = field(default_factory=ShotEvalConfig)
    run_standard: bool = True
    run_data_reupload: bool = True
    phase: int = 9
    version: str = PHASE9_VERSION


# ---------------------------------------------------------------------------
# Per-model result
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VQCHeadResult:
    """Artifacts from one VQC variant training run."""

    model_name: str
    model_kind: str
    best_seed: int
    best_val_auprc: float
    selected_alpha: float
    threshold: float
    shot_eval_result: ShotEvalResult
    metadata: dict[str, Any]
    weights_path: Path | None = None
    weights_metadata_path: Path | None = None
    inference_metrics: dict[str, dict[str, Any]] = field(default_factory=dict)
    inference_paths: dict[str, Path] = field(default_factory=dict)


@dataclass(frozen=True)
class Phase9Result:
    """Results across all VQC variants for one dataset."""

    dataset: str
    vqc_results: dict[str, VQCHeadResult]
    config_version: str


# ---------------------------------------------------------------------------
# Helper: build synthetic OOF margin frame for tests
# ---------------------------------------------------------------------------


def make_oof_margin_frame(
    train_rows: np.ndarray,
    linear_train_probs: np.ndarray,
) -> pd.DataFrame:
    """Build OOF margin frame from training set probabilities.

    Uses |p - 0.5| + 0.01 as the margin proxy.
    In a real run, OOF margins come from the linear cross-fit stage.
    """
    margins = np.abs(linear_train_probs - 0.5) + 0.01
    return pd.DataFrame(
        {
            "row_id": train_rows.tolist(),
            "split": "train_model",
            "margin_oof_probability": margins.tolist(),
        }
    )


# ---------------------------------------------------------------------------
# Core: run one VQC variant
# ---------------------------------------------------------------------------


def run_vqc_variant(
    model_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    linear_log_odds_train: np.ndarray,
    oof_margin_frame: pd.DataFrame,
    X_val: np.ndarray,
    y_val: np.ndarray,
    linear_log_odds_val: np.ndarray,
    linear_probability_val: np.ndarray,
    tau_linear: float,
    X_cal: np.ndarray,
    y_cal: np.ndarray,
    linear_log_odds_cal: np.ndarray,
    X_shot_eval: np.ndarray,
    y_shot_eval: np.ndarray,
    linear_log_odds_shot_eval: np.ndarray,
    *,
    train_rows: np.ndarray,
    validation_select_rows: np.ndarray,
    validation_calibration_threshold_rows: np.ndarray,
    config: Phase9VQCConfig,
    _model_out: dict[str, Any] | None = None,
    _frozen_out: dict[str, Any] | None = None,
) -> VQCHeadResult:
    """Train, freeze, and shot-evaluate one VQC variant.

    If *_model_out* dict is provided, the inner PyTorch model (state_dict
    source) is stored under *model_name* key for external weight saving.
    """
    if model_name == "VQC-Standard":
        frozen = fit_standard_vqc_head_from_config(
            X_train=X_train,
            y_train=y_train,
            linear_log_odds_train=linear_log_odds_train,
            oof_margin_frame=oof_margin_frame,
            X_val=X_val,
            y_val=y_val,
            linear_log_odds_val=linear_log_odds_val,
            linear_probability_val=linear_probability_val,
            tau_linear=tau_linear,
            X_cal=X_cal,
            y_cal=y_cal,
            linear_log_odds_cal=linear_log_odds_cal,
            train_rows=train_rows,
            validation_select_rows=validation_select_rows,
            validation_calibration_threshold_rows=validation_calibration_threshold_rows,
            config=config.standard_vqc,
        )
        model_kind = "vqc_standard"
        meta = standard_vqc_metadata(config.standard_vqc)
        inner_model = frozen.model._model  # type: ignore[attr-defined]
    elif model_name == "VQC-DataReupload":
        frozen = fit_data_reupload_vqc_head(
            X_train,
            y_train,
            linear_log_odds_train,
            oof_margin_frame,
            X_val,
            y_val,
            linear_log_odds_val,
            linear_probability_val,
            tau_linear,
            X_cal,
            y_cal,
            linear_log_odds_cal,
            train_rows=train_rows,
            validation_select_rows=validation_select_rows,
            validation_calibration_threshold_rows=validation_calibration_threshold_rows,
            config=config.data_reupload_vqc,
        )
        model_kind = "vqc_data_reupload"
        meta = data_reupload_vqc_metadata(config.data_reupload_vqc)
        inner_model = frozen.model._model  # type: ignore[attr-defined]
    else:
        msg = f"Unknown VQC variant: {model_name}"
        raise ValueError(msg)

    if _model_out is not None:
        _model_out[model_name] = inner_model
    if _frozen_out is not None:
        _frozen_out[model_name] = frozen

    # Shot evaluation
    shot_result = run_shot_evaluations(
        model=inner_model,
        X_eval=X_shot_eval,
        y_eval=y_shot_eval,
        linear_log_odds_eval=linear_log_odds_shot_eval,
        alpha=frozen.selected_alpha,
        final_calibrator=frozen.final_calibrator,
        threshold=frozen.threshold,
        config=config.shot_eval,
    )

    best_val_auprc = frozen.alpha_selection.selected.validation_select_auprc

    return VQCHeadResult(
        model_name=model_name,
        model_kind=model_kind,
        best_seed=_extract_best_seed(meta),
        best_val_auprc=best_val_auprc,
        selected_alpha=frozen.selected_alpha,
        threshold=frozen.threshold,
        shot_eval_result=shot_result,
        metadata=meta,
    )


def fit_standard_vqc_head_from_config(
    *,
    X_train: np.ndarray,
    y_train: np.ndarray,
    linear_log_odds_train: np.ndarray,
    oof_margin_frame: pd.DataFrame,
    X_val: np.ndarray,
    y_val: np.ndarray,
    linear_log_odds_val: np.ndarray,
    linear_probability_val: np.ndarray,
    tau_linear: float,
    X_cal: np.ndarray,
    y_cal: np.ndarray,
    linear_log_odds_cal: np.ndarray,
    train_rows: np.ndarray,
    validation_select_rows: np.ndarray,
    validation_calibration_threshold_rows: np.ndarray,
    config: StandardVQCConfig,
) -> Any:
    """Thin wrapper for fit_standard_vqc_head with named args."""
    from idsq.residual.vqc_standard import fit_standard_vqc_head  # noqa: PLC0415

    return fit_standard_vqc_head(
        X_train,
        y_train,
        linear_log_odds_train,
        oof_margin_frame,
        X_val,
        y_val,
        linear_log_odds_val,
        linear_probability_val,
        tau_linear,
        X_cal,
        y_cal,
        linear_log_odds_cal,
        train_rows=train_rows,
        validation_select_rows=validation_select_rows,
        validation_calibration_threshold_rows=validation_calibration_threshold_rows,
        config=config,
    )


def _extract_best_seed(meta: dict[str, Any]) -> int:
    """Extract best seed from metadata (stored as first seed in list)."""
    seeds = meta.get("training", {}).get("seeds", [0])
    return int(seeds[0]) if seeds else 0


# ---------------------------------------------------------------------------
# Phase-level orchestration
# ---------------------------------------------------------------------------


def run_phase9_vqc(
    *,
    run_root: Path,
    dataset: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    linear_log_odds_train: np.ndarray,
    oof_margin_frame: pd.DataFrame,
    X_validation_select: np.ndarray,
    y_validation_select: np.ndarray,
    linear_log_odds_validation_select: np.ndarray,
    linear_probability_validation_select: np.ndarray,
    tau_linear: float,
    X_validation_calibration_threshold: np.ndarray,
    y_validation_calibration_threshold: np.ndarray,
    linear_log_odds_validation_calibration_threshold: np.ndarray,
    train_rows: np.ndarray,
    validation_select_rows: np.ndarray,
    validation_calibration_threshold_rows: np.ndarray,
    seed_bundle: dict[str, int],
    config_hash: str,
    config: Phase9VQCConfig | None = None,
    safety_fusion: SafetyFusionRuntime | None = None,
    inference_splits: dict[str, dict[str, np.ndarray]] | None = None,
) -> Phase9Result:
    """Run phase 9 VQC residual heads for one dataset.

    Parameters are split-indexed embeddings; test data is NOT passed
    and is never used in this phase.
    """
    cfg = config or Phase9VQCConfig()
    ensure_run_layout(run_root)

    diag_root = run_root / "diagnostics" / "vqc_exact_to_shot"
    diag_root.mkdir(parents=True, exist_ok=True)

    vqc_results: dict[str, VQCHeadResult] = {}

    # Use validation_select as the shot-eval split (no test leakage)
    X_shot = X_validation_select
    y_shot = y_validation_select
    s_shot = linear_log_odds_validation_select

    variants_to_run: list[str] = []
    if cfg.run_standard:
        variants_to_run.append("VQC-Standard")
    if cfg.run_data_reupload:
        variants_to_run.append("VQC-DataReupload")

    _log.info(
        "phase9 | VQC residual heads | dataset=%s  variants=%s",
        dataset,
        variants_to_run,
    )

    # Collect inner model references for weight saving
    frozen_model_ref: dict[str, Any] = {}
    frozen_head_ref: dict[str, Any] = {}

    for model_name in variants_to_run:
        _log.info("phase9 | training variant=%s…", model_name)
        result = run_vqc_variant(
            model_name=model_name,
            X_train=X_train,
            y_train=y_train,
            linear_log_odds_train=linear_log_odds_train,
            oof_margin_frame=oof_margin_frame,
            X_val=X_validation_select,
            y_val=y_validation_select,
            linear_log_odds_val=linear_log_odds_validation_select,
            linear_probability_val=linear_probability_validation_select,
            tau_linear=tau_linear,
            X_cal=X_validation_calibration_threshold,
            y_cal=y_validation_calibration_threshold,
            linear_log_odds_cal=linear_log_odds_validation_calibration_threshold,
            X_shot_eval=X_shot,
            y_shot_eval=y_shot,
            linear_log_odds_shot_eval=s_shot,
            train_rows=train_rows,
            validation_select_rows=validation_select_rows,
            validation_calibration_threshold_rows=validation_calibration_threshold_rows,
            config=cfg,
            _model_out=frozen_model_ref,
            _frozen_out=frozen_head_ref,
        )
        _log.info(
            "phase9 | variant=%s done | best_seed=%d  best_val_auprc=%.4f  "
            "alpha=%.4f  threshold=%.4f",
            model_name,
            result.best_seed,
            result.best_val_auprc,
            result.selected_alpha,
            result.threshold,
        )

        # Save VQC weights for reproducibility
        slug = model_name.lower().replace("-", "_")
        weights_dir = run_root / "models" / "vqc"
        weights_dir.mkdir(parents=True, exist_ok=True)
        weights_path = weights_dir / f"{slug}_{dataset}.pt"
        weights_metadata_path = weights_dir / f"{slug}_{dataset}.json"
        try:
            inner_model = frozen_model_ref.get(model_name)
            if inner_model is not None:
                torch.save(inner_model.state_dict(), weights_path)
                _write_weights_metadata(
                    weights_metadata_path,
                    dataset=dataset,
                    model_name=model_name,
                    model_kind=result.model_kind,
                    best_seed=result.best_seed,
                    selected_alpha=result.selected_alpha,
                    threshold=result.threshold,
                    config_hash=config_hash,
                    seed_bundle=seed_bundle,
                    metadata=result.metadata,
                )
                _log.info("phase9 | weights saved → %s", weights_path)
        except Exception as exc:  # noqa: BLE001
            _log.warning("phase9 | could not save VQC weights for %s: %s", model_name, exc)
            weights_path = None  # type: ignore[assignment]
            weights_metadata_path = None  # type: ignore[assignment]

        # Inference + safety fusion across all standard splits.
        inference_metrics, inference_paths = _run_inference_with_safety_fusion(
            run_root=run_root,
            dataset=dataset,
            model_name=model_name,
            model_kind=result.model_kind,
            inner_model=frozen_model_ref.get(model_name),
            frozen_head=frozen_head_ref.get(model_name),
            tau_linear=tau_linear,
            inference_splits=inference_splits or {},
            safety_fusion=safety_fusion,
            seed_bundle=seed_bundle,
            config_hash=config_hash,
        )

        result = VQCHeadResult(
            model_name=result.model_name,
            model_kind=result.model_kind,
            best_seed=result.best_seed,
            best_val_auprc=result.best_val_auprc,
            selected_alpha=result.selected_alpha,
            threshold=result.threshold,
            shot_eval_result=result.shot_eval_result,
            metadata=result.metadata,
            weights_path=weights_path,
            weights_metadata_path=weights_metadata_path,
            inference_metrics=inference_metrics,
            inference_paths=inference_paths,
        )
        vqc_results[model_name] = result

        # Write shot eval diagnostics
        diag_path = diag_root / f"{model_name.lower().replace('-', '_')}_{dataset}.json"
        diag_payload = {
            "dataset": dataset,
            "model": model_name,
            "model_kind": result.model_kind,
            "config_hash": config_hash,
            "seed_bundle": seed_bundle,
            "pennylane_version": pennylane_version(),
            "selected_alpha": result.selected_alpha,
            "threshold": result.threshold,
            "shot_eval": result.shot_eval_result.as_dict(),
            "metadata": result.metadata,
        }
        diag_path.write_text(json.dumps(diag_payload, indent=2), encoding="utf-8")

    _log.info("phase9 | complete | variants=%s", sorted(vqc_results))
    return Phase9Result(
        dataset=dataset,
        vqc_results=vqc_results,
        config_version=cfg.version,
    )


def _run_inference_with_safety_fusion(
    *,
    run_root: Path,
    dataset: str,
    model_name: str,
    model_kind: str,
    inner_model: Any,
    frozen_head: Any,
    tau_linear: float,
    inference_splits: dict[str, dict[str, np.ndarray]],
    safety_fusion: SafetyFusionRuntime | None,
    seed_bundle: dict[str, int],
    config_hash: str,
) -> tuple[dict[str, dict[str, Any]], dict[str, Path]]:
    """Compute calibrated VQC predictions per split and apply safety fusion.

    For each split in *inference_splits*, this:
    1. Runs ``inner_model.predict_numpy(X)`` to obtain residual log-odds.
    2. Mixes with linear log-odds at the frozen alpha
       (``mixed = linear_log_odds + alpha * residual``).
    3. Calibrates with the frozen Platt calibrator.
    4. Thresholds with the frozen F2 threshold.
    5. Applies attack-preserving (or anomaly-flag) safety fusion against
       the linear prediction (``linear_calibrated_probability >= tau_linear``).
    6. Persists per-row predictions and a metric summary under
       ``runs/{run}/predictions/phase9_vqc/`` and
       ``runs/{run}/metrics/phase9_vqc/``.

    Returns
    -------
    metrics_by_split, paths_by_split
        Per-split metric dicts and the parquet paths written.
    """
    metrics_by_split: dict[str, dict[str, Any]] = {}
    paths_by_split: dict[str, Path] = {}

    if inner_model is None or frozen_head is None or not inference_splits:
        return metrics_by_split, paths_by_split

    alpha = float(frozen_head.selected_alpha)
    threshold = float(frozen_head.threshold)
    final_calibrator = frozen_head.final_calibrator

    pred_dir = run_root / "predictions" / "phase9_vqc"
    metric_dir = run_root / "metrics" / "phase9_vqc"
    pred_dir.mkdir(parents=True, exist_ok=True)
    metric_dir.mkdir(parents=True, exist_ok=True)
    slug = model_name.lower().replace("-", "_")

    for split, payload in inference_splits.items():
        X = np.asarray(payload["X"], dtype=np.float64)
        linear_log_odds = np.asarray(payload["linear_log_odds"], dtype=np.float64)
        linear_prob = np.asarray(payload.get("linear_probability"), dtype=np.float64) \
            if payload.get("linear_probability") is not None else None
        y_true = np.asarray(payload.get("y_true", []), dtype=np.int8)
        row_ids = np.asarray(payload.get("row_ids", []))

        residual = inner_model.predict_numpy(X).astype(np.float64).reshape(-1)
        mixed = linear_log_odds + alpha * residual
        cal_probs = clip_probabilities(
            final_calibrator.transform(log_odds_to_probabilities(mixed))
        )
        pred_vqc = (cal_probs >= threshold).astype(np.int8)
        if linear_prob is not None:
            pred_lin = (linear_prob >= tau_linear).astype(np.int8)
        else:
            pred_lin = (log_odds_to_probabilities(linear_log_odds) >= tau_linear).astype(np.int8)

        if safety_fusion is not None:
            fused = safety_fusion.apply(pred_lin, pred_vqc, split=split)
            fusion_meta = {
                "policy": safety_fusion.policy.value,
                "veto_count": int(fused.safety_veto_count),
                "veto_reason": dict(fused.safety_veto_reason),
            }
        else:
            fused = apply_safety_fusion(
                pred_lin, pred_vqc, policy="attack_preserving"
            )
            fusion_meta = {
                "policy": "attack_preserving",
                "veto_count": int(fused.safety_veto_count),
                "veto_reason": dict(fused.safety_veto_reason),
            }
        final_pred = fused.final_pred

        frame = pd.DataFrame(
            {
                "row_id": row_ids.tolist() if row_ids.size else list(range(len(final_pred))),
                "split": split,
                "y_true": y_true.tolist() if y_true.size == len(final_pred) else [None] * len(final_pred),
                "linear_prediction": pred_lin.tolist(),
                "vqc_prediction_pre_fusion": pred_vqc.tolist(),
                "prediction": final_pred.tolist(),
                "calibrated_probability": cal_probs.tolist(),
                "alpha": [alpha] * len(final_pred),
            }
        )
        out_parquet = pred_dir / f"{slug}_{dataset}_{split}.parquet"
        frame.to_parquet(out_parquet, engine="pyarrow", index=False)
        sidecar = {
            "dataset": dataset,
            "split": split,
            "model_name": model_name,
            "model_kind": model_kind,
            "alpha": alpha,
            "threshold": threshold,
            "tau_linear": float(tau_linear),
            "config_hash": config_hash,
            "seed_bundle": seed_bundle,
            "safety_fusion": fusion_meta,
            "n_rows": int(len(final_pred)),
        }
        out_parquet.with_suffix(".json").write_text(
            json.dumps(sidecar, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        paths_by_split[split] = out_parquet

        attack_to_normal_pre = int(np.sum((pred_lin == 1) & (pred_vqc == 0)))
        attack_to_normal_post = int(np.sum((pred_lin == 1) & (final_pred == 0)))
        metrics_by_split[split] = {
            "n_rows": int(len(final_pred)),
            "vqc_attack_count": int(np.sum(pred_vqc == 1)),
            "linear_attack_count": int(np.sum(pred_lin == 1)),
            "final_attack_count": int(np.sum(final_pred == 1)),
            "attack_to_normal_pre_fusion": attack_to_normal_pre,
            "attack_to_normal_post_fusion": attack_to_normal_post,
            "safety_fusion": fusion_meta,
        }

    metric_summary_path = metric_dir / f"{slug}_{dataset}_inference.json"
    metric_summary_path.write_text(
        json.dumps(
            {
                "dataset": dataset,
                "model_name": model_name,
                "alpha": alpha,
                "threshold": threshold,
                "tau_linear": float(tau_linear),
                "splits": metrics_by_split,
                "safety_fusion_runtime": (
                    safety_fusion.metadata() if safety_fusion is not None else
                    {"policy": "attack_preserving", "fallback_used": False}
                ),
            },
            indent=2, sort_keys=True, ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    return metrics_by_split, paths_by_split


def _write_weights_metadata(
    path: Path,
    *,
    dataset: str,
    model_name: str,
    model_kind: str,
    best_seed: int,
    selected_alpha: float,
    threshold: float,
    config_hash: str,
    seed_bundle: dict[str, int],
    metadata: dict[str, Any],
) -> None:
    payload = {
        "dataset": dataset,
        "split": "train_model",
        "model_name": model_name,
        "model_kind": model_kind,
        "best_seed": best_seed,
        "selected_alpha": selected_alpha,
        "threshold": threshold,
        "config_hash": config_hash,
        "seed_bundle": seed_bundle,
        "code_version": {},
        "training_metadata": metadata,
    }
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
