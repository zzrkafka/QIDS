"""Phase 5: classical heads and gated fusion on q=4 embeddings."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from idsq.artifacts.layout import ensure_run_layout
from idsq.artifacts.predictions import (
    PredictionExport,
    export_phase5_predictions,
    phase5_prediction_frame,
)
from idsq.calibration.log_odds import (
    clip_probabilities,
    log_odds_to_probabilities,
    probabilities_to_log_odds,
)
from idsq.calibration.platt import fit_platt_calibrator
from idsq.calibration.threshold import ThresholdSelection, select_f2_threshold
from idsq.classical.residual_linear import (
    FrozenResidualHead,
    ResidualTrainingConfig,
    fit_residual_linear_head,
    residual_mixed_log_odds,
    residual_values,
)
from idsq.classical.residual_mlp import ResidualMlpConfig, fit_residual_mlp_head
from idsq.classical.rbf_svm import (
    FrozenRbfSvmHead,
    RbfSvmConfig,
    calibrated_log_odds as rbf_calibrated_log_odds,
    calibrated_probabilities as rbf_calibrated_probabilities,
    fit_rbf_svm_head,
    rbf_svm_config_payload,
)
from idsq.classical.xgboost_head import (
    FrozenXGBoostHead,
    XGBoostHeadConfig,
    calibrated_log_odds as xgb_calibrated_log_odds,
    calibrated_probabilities as xgb_calibrated_probabilities,
    fit_xgboost_head,
    xgboost_config_payload,
)
from idsq.config.hashing import config_hash
from idsq.data.splits import NoLeakageAssertion, SplitBundle
from idsq.encoder.export import sidecar_path
from idsq.gates.low_margin import LowMarginGate, fit_low_margin_gate
from idsq.linear.scores import linear_score_frame
from idsq.linear.train import FrozenLinearIDS
from idsq.utils.logging import get_logger

_log = get_logger(__name__)


@dataclass(frozen=True)
class Phase5ClassicalConfig:
    """Resolved Phase 5 classical configuration."""

    rbf_svm: RbfSvmConfig = RbfSvmConfig()
    xgboost: XGBoostHeadConfig = XGBoostHeadConfig()
    residual_linear: ResidualTrainingConfig = ResidualTrainingConfig()
    residual_mlp: ResidualMlpConfig = ResidualMlpConfig()
    gate_rho: float = 0.20


@dataclass(frozen=True)
class FinalCalibratedMixedHead:
    """Final-calibrated score produced after gated or residual mixing."""

    model_kind: str
    final_calibrator: Any
    threshold: float
    threshold_selection: ThresholdSelection
    gate: LowMarginGate | None
    calibration_fit_rows: tuple[int, ...]
    threshold_selection_rows: tuple[int, ...]


@dataclass(frozen=True)
class Phase5ClassicalResult:
    """Frozen Phase 5 heads and exported prediction locations."""

    run_root: Path
    rbf_svm: FrozenRbfSvmHead
    xgboost: FrozenXGBoostHead
    residual_linear: FrozenResidualHead
    residual_mlp: FrozenResidualHead
    gated_heads: dict[str, FinalCalibratedMixedHead]
    prediction_paths: dict[str, dict[str, Path]]
    prediction_sidecar_paths: dict[str, dict[str, Path]]
    config_hash: str


def run_phase5_classical(
    *,
    run_root: Path,
    split_bundle: SplitBundle,
    embedding_paths: dict[str, Path],
    linear_frozen: FrozenLinearIDS,
    oof_margin_frame: pd.DataFrame,
    sidecar_paths: dict[str, Path] | None = None,
    seed_bundle: dict[str, int] | None = None,
    config: Phase5ClassicalConfig | None = None,
) -> Phase5ClassicalResult:
    """
    Train full classical heads, residual heads, and final-calibrated gated fusion.

    All fitting uses q=4 embeddings.  Head selection uses ``validation_select``;
    Platt calibration, final gated calibration, gates, and thresholds are frozen
    on ``validation_calibration_threshold`` only.
    """
    ensure_run_layout(run_root)
    cfg = config or Phase5ClassicalConfig()
    cfg_hash = config_hash(phase5_config_payload(cfg))
    seeds = seed_bundle or {"main_split_seed": split_bundle.seed}
    no_leakage = NoLeakageAssertion.from_bundle(split_bundle)
    no_leakage.assert_calibrator_fit(split_bundle.validation_calibration_threshold.indices)
    no_leakage.assert_threshold_selection(split_bundle.validation_calibration_threshold.indices)
    no_leakage.assert_test_isolation([])

    payloads = _load_split_payloads(embedding_paths, sidecar_paths)
    train = payloads["train_model"]
    val = payloads["validation_select"]
    cal = payloads["validation_calibration_threshold"]
    _log.info(
        "phase5 | fitting classical heads | train=%d  val_select=%d  val_cal=%d",
        train["embeddings"].shape[0],
        val["embeddings"].shape[0],
        cal["embeddings"].shape[0],
    )
    linear_frames = {
        split: linear_score_frame(
            linear_frozen,
            payload["embeddings"],
            row_ids=payload["row_ids"],
            labels=payload["labels"],
            split=split,
        )
        for split, payload in payloads.items()
    }

    _log.info("phase5 | fitting RBF-SVM head…")
    rbf = fit_rbf_svm_head(
        train["embeddings"],
        train["labels"],
        val["embeddings"],
        val["labels"],
        cal["embeddings"],
        cal["labels"],
        validation_select_rows=split_bundle.validation_select.indices,
        validation_calibration_threshold_rows=split_bundle.validation_calibration_threshold.indices,
        config=cfg.rbf_svm,
    )
    _log.info("phase5 | RBF-SVM fitted | C=%.4g  threshold=%.4f", rbf.selected_c, rbf.threshold)
    _log.info("phase5 | fitting XGBoost head…")
    xgb = fit_xgboost_head(
        train["embeddings"],
        train["labels"],
        val["embeddings"],
        val["labels"],
        cal["embeddings"],
        cal["labels"],
        validation_select_rows=split_bundle.validation_select.indices,
        validation_calibration_threshold_rows=split_bundle.validation_calibration_threshold.indices,
        config=cfg.xgboost,
    )
    _log.info("phase5 | XGBoost fitted | threshold=%.4f", xgb.threshold)
    _log.info("phase5 | fitting Residual-Linear head…")
    residual_linear = fit_residual_linear_head(
        train["embeddings"],
        train["labels"],
        linear_frames["train_model"]["linear_calibrated_log_odds"].to_numpy(),
        oof_margin_frame,
        val["embeddings"],
        val["labels"],
        linear_frames["validation_select"]["linear_calibrated_log_odds"].to_numpy(),
        linear_frames["validation_select"]["linear_calibrated_probability"].to_numpy(),
        linear_frozen.tau_linear,
        cal["embeddings"],
        cal["labels"],
        linear_frames["validation_calibration_threshold"]["linear_calibrated_log_odds"].to_numpy(),
        train_rows=split_bundle.train_model.indices,
        validation_select_rows=split_bundle.validation_select.indices,
        validation_calibration_threshold_rows=split_bundle.validation_calibration_threshold.indices,
        config=cfg.residual_linear,
    )
    _log.info("phase5 | Residual-Linear fitted | alpha=%.4f  threshold=%.4f", residual_linear.selected_alpha, residual_linear.threshold)
    _log.info("phase5 | fitting Residual-MLP head…")
    residual_mlp = fit_residual_mlp_head(
        train["embeddings"],
        train["labels"],
        linear_frames["train_model"]["linear_calibrated_log_odds"].to_numpy(),
        oof_margin_frame,
        val["embeddings"],
        val["labels"],
        linear_frames["validation_select"]["linear_calibrated_log_odds"].to_numpy(),
        linear_frames["validation_select"]["linear_calibrated_probability"].to_numpy(),
        linear_frozen.tau_linear,
        cal["embeddings"],
        cal["labels"],
        linear_frames["validation_calibration_threshold"]["linear_calibrated_log_odds"].to_numpy(),
        train_rows=split_bundle.train_model.indices,
        validation_select_rows=split_bundle.validation_select.indices,
        validation_calibration_threshold_rows=split_bundle.validation_calibration_threshold.indices,
        config=cfg.residual_mlp,
    )

    _log.info("phase5 | Residual-MLP fitted | alpha=%.4f  threshold=%.4f", residual_mlp.selected_alpha, residual_mlp.threshold)
    _log.info("phase5 | fitting LowMargin gate (rho=%.2f)…", cfg.gate_rho)
    gate = fit_low_margin_gate(
        linear_frames["validation_calibration_threshold"]["linear_calibrated_probability"].to_numpy(),
        linear_frozen.tau_linear,
        cal["row_ids"],
        rho=cfg.gate_rho,
    ).gate
    _log.info("phase5 | fitting 4 gated-fusion heads…")
    gated_heads = {
        "Gated-RBF": _fit_gated_non_residual(
            "gated_rbf",
            gate,
            linear_frames["validation_calibration_threshold"]["linear_calibrated_log_odds"].to_numpy(),
            linear_frames["validation_calibration_threshold"]["linear_calibrated_probability"].to_numpy(),
            rbf_calibrated_log_odds(rbf, cal["embeddings"]),
            cal["labels"],
            tau_linear=linear_frozen.tau_linear,
            cal_rows=split_bundle.validation_calibration_threshold.indices,
        ),
        "Gated-XGBoost": _fit_gated_non_residual(
            "gated_xgboost",
            gate,
            linear_frames["validation_calibration_threshold"]["linear_calibrated_log_odds"].to_numpy(),
            linear_frames["validation_calibration_threshold"]["linear_calibrated_probability"].to_numpy(),
            xgb_calibrated_log_odds(xgb, cal["embeddings"]),
            cal["labels"],
            tau_linear=linear_frozen.tau_linear,
            cal_rows=split_bundle.validation_calibration_threshold.indices,
        ),
        "Gated-Classical-Residual-Linear": _fit_gated_residual(
            "gated_classical_residual_linear",
            gate,
            residual_linear,
            cal["embeddings"],
            linear_frames["validation_calibration_threshold"]["linear_calibrated_log_odds"].to_numpy(),
            linear_frames["validation_calibration_threshold"]["linear_calibrated_probability"].to_numpy(),
            cal["labels"],
            tau_linear=linear_frozen.tau_linear,
            cal_rows=split_bundle.validation_calibration_threshold.indices,
        ),
        "Gated-Classical-Residual-MLP": _fit_gated_residual(
            "gated_classical_residual_mlp",
            gate,
            residual_mlp,
            cal["embeddings"],
            linear_frames["validation_calibration_threshold"]["linear_calibrated_log_odds"].to_numpy(),
            linear_frames["validation_calibration_threshold"]["linear_calibrated_probability"].to_numpy(),
            cal["labels"],
            tau_linear=linear_frozen.tau_linear,
            cal_rows=split_bundle.validation_calibration_threshold.indices,
        ),
    }

    _log.info("phase5 | gated heads fitted: %s", sorted(gated_heads))
    _log.info("phase5 | saving model artifacts…")
    _write_model_artifacts(run_root, rbf, xgb, residual_linear, residual_mlp, gated_heads, cfg_hash, seeds, str(train["dataset"]))
    prediction_paths: dict[str, dict[str, Path]] = {}
    prediction_sidecar_paths: dict[str, dict[str, Path]] = {}
    for model_name, exports in _export_all_predictions(
        run_root=run_root,
        payloads=payloads,
        linear_frames=linear_frames,
        linear_frozen=linear_frozen,
        rbf=rbf,
        xgb=xgb,
        residual_linear=residual_linear,
        residual_mlp=residual_mlp,
        gated_heads=gated_heads,
        seed_bundle=seeds,
        config_hash_value=cfg_hash,
    ).items():
        prediction_paths[model_name] = {split: export.parquet_path for split, export in exports.items()}
        prediction_sidecar_paths[model_name] = {split: export.sidecar_path for split, export in exports.items()}

    _log.info("phase5 | complete | models=%d  predictions=%d splits×%d models",
              4, len(payloads), len(prediction_paths))
    return Phase5ClassicalResult(
        run_root=run_root,
        rbf_svm=rbf,
        xgboost=xgb,
        residual_linear=residual_linear,
        residual_mlp=residual_mlp,
        gated_heads=gated_heads,
        prediction_paths=prediction_paths,
        prediction_sidecar_paths=prediction_sidecar_paths,
        config_hash=cfg_hash,
    )


def phase5_config_payload(config: Phase5ClassicalConfig) -> dict[str, Any]:
    """JSON-serializable Phase 5 config."""
    from idsq.classical.residual_linear import residual_config_payload
    from idsq.classical.residual_mlp import residual_mlp_config_payload

    return {
        "rbf_svm": rbf_svm_config_payload(config.rbf_svm),
        "xgboost": xgboost_config_payload(config.xgboost),
        "residual_linear": residual_config_payload(config.residual_linear),
        "residual_mlp": residual_mlp_config_payload(config.residual_mlp),
        "gate_rho": config.gate_rho,
    }


def mixed_non_residual_log_odds(
    *,
    gate: LowMarginGate,
    linear_log_odds: np.ndarray,
    head_log_odds: np.ndarray,
    linear_probabilities: np.ndarray,
    tau_linear: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return gated full-head mixed scores before final calibration."""
    s_linear = np.asarray(linear_log_odds, dtype=np.float64).reshape(-1)
    s_head = np.asarray(head_log_odds, dtype=np.float64).reshape(-1)
    probs = clip_probabilities(linear_probabilities)
    gate_mask = gate.apply(probs, tau_linear)
    if s_linear.shape[0] != s_head.shape[0] or s_linear.shape[0] != gate_mask.shape[0]:
        msg = "gated fusion inputs must align"
        raise ValueError(msg)
    return np.where(gate_mask, s_head, s_linear), gate_mask


def mixed_residual_log_odds(
    *,
    gate: LowMarginGate | None,
    residual_head: FrozenResidualHead,
    embeddings: np.ndarray,
    linear_log_odds: np.ndarray,
    linear_probabilities: np.ndarray,
    tau_linear: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return residual mixed scores, optionally gated, before final calibration."""
    s_linear = np.asarray(linear_log_odds, dtype=np.float64).reshape(-1)
    r = residual_values(residual_head.model, embeddings, clip_value=residual_head.config.residual_clip)
    invoked = np.ones(s_linear.shape[0], dtype=bool)
    if gate is not None:
        invoked = gate.apply(clip_probabilities(linear_probabilities), tau_linear)
    residual_score = residual_mixed_log_odds(s_linear, r, alpha=residual_head.selected_alpha)
    return np.where(invoked, residual_score, s_linear), invoked


def _fit_gated_non_residual(
    model_kind: str,
    gate: LowMarginGate,
    linear_log_odds_cal: np.ndarray,
    linear_probabilities_cal: np.ndarray,
    head_log_odds_cal: np.ndarray,
    y_cal: np.ndarray,
    *,
    tau_linear: float,
    cal_rows: np.ndarray,
) -> FinalCalibratedMixedHead:
    # Final Platt scaling is fit after applying the frozen gate to the mixed score.
    gate_mask = gate.apply(linear_probabilities_cal, tau_linear=tau_linear)
    mixed = np.where(gate_mask, head_log_odds_cal, linear_log_odds_cal)
    final_calibrator = fit_platt_calibrator(log_odds_to_probabilities(mixed), y_cal)
    final_probs = clip_probabilities(final_calibrator.transform(log_odds_to_probabilities(mixed)))
    threshold = select_f2_threshold(final_probs, y_cal)
    rows = tuple(int(v) for v in np.asarray(cal_rows, dtype=np.int64).reshape(-1).tolist())
    return FinalCalibratedMixedHead(
        model_kind=model_kind,
        final_calibrator=final_calibrator,
        threshold=float(threshold.threshold),
        threshold_selection=threshold,
        gate=gate,
        calibration_fit_rows=rows,
        threshold_selection_rows=rows,
    )


def _fit_gated_residual(
    model_kind: str,
    gate: LowMarginGate,
    residual_head: FrozenResidualHead,
    X_cal: np.ndarray,
    linear_log_odds_cal: np.ndarray,
    linear_probabilities_cal: np.ndarray,
    y_cal: np.ndarray,
    *,
    tau_linear: float,
    cal_rows: np.ndarray,
) -> FinalCalibratedMixedHead:
    mixed, _ = mixed_residual_log_odds(
        gate=gate,
        residual_head=residual_head,
        embeddings=X_cal,
        linear_log_odds=linear_log_odds_cal,
        linear_probabilities=linear_probabilities_cal,
        tau_linear=tau_linear,
    )
    final_calibrator = fit_platt_calibrator(log_odds_to_probabilities(mixed), y_cal)
    final_probs = clip_probabilities(final_calibrator.transform(log_odds_to_probabilities(mixed)))
    threshold = select_f2_threshold(final_probs, y_cal)
    rows = tuple(int(v) for v in np.asarray(cal_rows, dtype=np.int64).reshape(-1).tolist())
    return FinalCalibratedMixedHead(
        model_kind=model_kind,
        final_calibrator=final_calibrator,
        threshold=float(threshold.threshold),
        threshold_selection=threshold,
        gate=gate,
        calibration_fit_rows=rows,
        threshold_selection_rows=rows,
    )


def _export_all_predictions(
    *,
    run_root: Path,
    payloads: dict[str, dict[str, Any]],
    linear_frames: dict[str, pd.DataFrame],
    linear_frozen: FrozenLinearIDS,
    rbf: FrozenRbfSvmHead,
    xgb: FrozenXGBoostHead,
    residual_linear: FrozenResidualHead,
    residual_mlp: FrozenResidualHead,
    gated_heads: dict[str, FinalCalibratedMixedHead],
    seed_bundle: Mapping[str, Any],
    config_hash_value: str,
) -> dict[str, dict[str, PredictionExport]]:
    exports: dict[str, dict[str, PredictionExport]] = {}
    for split, payload in payloads.items():
        linear_frame = linear_frames[split]
        s_linear = linear_frame["linear_calibrated_log_odds"].to_numpy()
        p_linear = linear_frame["linear_calibrated_probability"].to_numpy()
        dataset = str(payload["dataset"])
        rows = payload["row_ids"]
        labels = payload["labels"]
        X = payload["embeddings"]
        specs = {
            "Linear-only": (
                "linear_only",
                s_linear,
                p_linear,
                linear_frozen.tau_linear,
                np.zeros(len(labels), dtype=bool),
            ),
            "RBF-SVM full": (
                rbf.model_kind,
                rbf_calibrated_log_odds(rbf, X),
                rbf_calibrated_probabilities(rbf, X),
                rbf.threshold,
                np.zeros(len(labels), dtype=bool),
            ),
            "XGBoost full": (
                xgb.model_kind,
                xgb_calibrated_log_odds(xgb, X),
                xgb_calibrated_probabilities(xgb, X),
                xgb.threshold,
                np.zeros(len(labels), dtype=bool),
            ),
        }
        for public_name, residual_head in {
            "Classical-Residual-Linear": residual_linear,
            "Classical-Residual-MLP": residual_mlp,
        }.items():
            mixed, invoked = mixed_residual_log_odds(
                gate=None,
                residual_head=residual_head,
                embeddings=X,
                linear_log_odds=s_linear,
                linear_probabilities=p_linear,
                tau_linear=linear_frozen.tau_linear,
            )
            probs = clip_probabilities(
                residual_head.final_calibrator.transform(log_odds_to_probabilities(mixed))
            )
            specs[public_name] = (residual_head.model_kind, probabilities_to_log_odds(probs), probs, residual_head.threshold, invoked)

        for public_name, mixed_head in gated_heads.items():
            if public_name == "Gated-RBF":
                mixed, invoked = mixed_non_residual_log_odds(
                    gate=mixed_head.gate,
                    linear_log_odds=s_linear,
                    head_log_odds=rbf_calibrated_log_odds(rbf, X),
                    linear_probabilities=p_linear,
                    tau_linear=linear_frozen.tau_linear,
                )
            elif public_name == "Gated-XGBoost":
                mixed, invoked = mixed_non_residual_log_odds(
                    gate=mixed_head.gate,
                    linear_log_odds=s_linear,
                    head_log_odds=xgb_calibrated_log_odds(xgb, X),
                    linear_probabilities=p_linear,
                    tau_linear=linear_frozen.tau_linear,
                )
            else:
                residual_head = residual_linear if "Linear" in public_name else residual_mlp
                mixed, invoked = mixed_residual_log_odds(
                    gate=mixed_head.gate,
                    residual_head=residual_head,
                    embeddings=X,
                    linear_log_odds=s_linear,
                    linear_probabilities=p_linear,
                    tau_linear=linear_frozen.tau_linear,
                )
            probs = clip_probabilities(mixed_head.final_calibrator.transform(log_odds_to_probabilities(mixed)))
            specs[public_name] = (mixed_head.model_kind, probabilities_to_log_odds(probs), probs, mixed_head.threshold, invoked)

        for public_name, (kind, scores, probs, threshold, invoked) in specs.items():
            frame = phase5_prediction_frame(
                model=public_name,
                split=split,
                row_ids=rows,
                labels=labels,
                score_log_odds=scores,
                calibrated_probability=probs,
                threshold=threshold,
                gate_invoked=invoked,
            )
            export = export_phase5_predictions(
                run_root / "predictions" / f"{_slug(public_name)}_{split}.parquet",
                frame,
                dataset=dataset,
                split=split,
                seed_bundle=seed_bundle,
                config_hash=config_hash_value,
                model_kind=kind,
                extra_metadata={"phase": "phase5_classical"},
            )
            exports.setdefault(public_name, {})[split] = export
    return exports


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
        metadata_path = (
            sidecar_paths[split]
            if sidecar_paths is not None and split in sidecar_paths
            else sidecar_path(emb_path)
        )
        sidecar = json.loads(metadata_path.read_text(encoding="utf-8"))
        embeddings = np.load(emb_path).astype(np.float32, copy=False)
        row_ids = np.asarray(sidecar["row_ids"])
        labels = np.asarray(sidecar["labels"], dtype=np.int8)
        if embeddings.shape[0] != len(row_ids) or embeddings.shape[0] != len(labels):
            msg = f"embedding sidecar alignment failure for split {split!r}"
            raise ValueError(msg)
        payloads[split] = {
            "embeddings": embeddings,
            "row_ids": row_ids,
            "labels": labels,
            "dataset": sidecar["dataset"],
        }
    return payloads


def _write_model_artifacts(
    run_root: Path,
    rbf: FrozenRbfSvmHead,
    xgb: FrozenXGBoostHead,
    residual_linear: FrozenResidualHead,
    residual_mlp: FrozenResidualHead,
    gated_heads: dict[str, FinalCalibratedMixedHead],
    cfg_hash: str,
    seeds: Mapping[str, Any],
    dataset: str,
) -> None:
    artifacts: dict[str, Any] = {
        "rbf_svm": rbf.model,
        "xgboost": xgb.model,
        "residual_linear": residual_linear.model,
        "residual_mlp": residual_mlp.model,
    }
    for name, model in artifacts.items():
        path = run_root / "models" / "classical_heads" / f"{name}.joblib"
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, path)
        _write_json(
            path.with_suffix(".json"),
            {
                "dataset": dataset,
                "split": "train_model",
                "seed_bundle": dict(seeds),
                "config_hash": cfg_hash,
                "code_version": {},
                "model_kind": name,
            },
        )
    for name, head in gated_heads.items():
        path = run_root / "calibrators" / f"{_slug(name)}_final_platt.joblib"
        joblib.dump(head.final_calibrator, path)
        _write_json(
            path.with_suffix(".json"),
            {
                "dataset": dataset,
                "split": "validation_calibration_threshold",
                "seed_bundle": dict(seeds),
                "config_hash": cfg_hash,
                "code_version": {},
                "model_kind": head.model_kind,
                "calibration_stage": "post_gated_mixing",
                "fit_rows": list(head.calibration_fit_rows),
            },
        )


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _slug(name: str) -> str:
    return name.lower().replace(" ", "_").replace("-", "_")

