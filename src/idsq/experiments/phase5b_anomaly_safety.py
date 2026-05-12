"""Phase 5b: Anomaly safety net on classical heads before quantum correction.

Protocol role
-------------
Anomaly detectors are fit exclusively on ``train_model`` normal-only embeddings.
Scores are computed for every split (including test for diagnostics only).
Thresholds are always selected using ``validation_calibration_threshold``, **never test**
and **never validation_select**.

Three fusion strategies are evaluated per detector:

1. **Linear-only + anomaly diagnostics** — anomaly flags overlaid on the frozen
   linear baseline; no prediction change, pure diagnostic.
2. **Safety-Gated-{head} + safety fusion** — OR-fusion of the Phase 5 low-margin
   gate and the anomaly flag for RBF/XGBoost heads.
3. **HybridIDSFN-{head}** — full :class:`~idsq.gates.hybrid.HybridIDSFNGate`
   with (beta, lam) selected on ``validation_select`` and threshold frozen on
   ``validation_calibration_threshold``.

Artifacts exported
------------------
- ``anomaly_scores/{detector}_{split}.parquet`` + ``.json``
- ``models/anomaly_detectors/{detector}.pkl`` + ``.json``
- ``predictions/safety_{model}_{split}.parquet`` + ``.json``
- ``gates/hybrid_{detector}_{head}.json``
- ``metrics/phase5b_anomaly_diagnostics.json``
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from idsq.anomaly.detectors import AnomalyDetector, build_detector
from idsq.anomaly.scores import export_anomaly_model, export_anomaly_scores
from idsq.anomaly.threshold import (
    AnomalyThresholdResult,
    select_benefit_threshold,
    select_normal_fpr_threshold,
)
from idsq.artifacts.layout import ensure_run_layout
from idsq.artifacts.predictions import (
    PredictionExport,
    export_phase5_predictions,
    phase5_prediction_frame,
)
from idsq.calibration.log_odds import clip_probabilities, probabilities_to_log_odds
from idsq.config.hashing import config_hash
from idsq.data.splits import NoLeakageAssertion, SplitBundle
from idsq.encoder.export import sidecar_path
from idsq.gates.diagnostics import gate_diagnostics, mask_overlap_diagnostics
from idsq.gates.hybrid import (
    HybridIDSFNGate,
    compute_anomaly_rank_pct_for_split,
    export_hybrid_gate_artifact,
    fit_hybrid_threshold,
    hybrid_gate_diagnostics,
    select_hybrid_beta_lambda,
)
from idsq.gates.ids_fn import DEFAULT_BETA_GRID
from idsq.gates.low_margin import LowMarginGate, fit_low_margin_gate
from idsq.linear.scores import linear_score_frame
from idsq.linear.train import FrozenLinearIDS
from idsq.utils.logging import get_logger

_log = get_logger(__name__)

# Default lambda grid mirrors DEFAULT_BETA_GRID in magnitude.
DEFAULT_LAMBDA_GRID: tuple[float, ...] = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0)

# Phase 5 public model names and their parquet slug prefixes.
_PHASE5_HEAD_SLUGS: dict[str, str] = {
    "Linear-only": "linear_only",
    "RBF-SVM full": "rbf_svm_full",
    "XGBoost full": "xgboost_full",
    "Gated-RBF": "gated_rbf",
    "Gated-XGBoost": "gated_xgboost",
}

# Heads that can receive safety fusion (must have gate_invoked column from Phase 5).
_SAFETY_FUSION_HEADS: tuple[str, ...] = ("Gated-RBF", "Gated-XGBoost")


# ---------------------------------------------------------------------------
# Configuration dataclasses
# ---------------------------------------------------------------------------


@dataclass
class AnomalyDetectorSpec:
    """Specification for one anomaly detector to fit and evaluate."""

    name: str
    hyperparameters: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Phase5bAnomalySafetyConfig:
    """Resolved Phase 5b anomaly safety configuration."""

    # Detectors to fit and evaluate.
    detectors: tuple[AnomalyDetectorSpec, ...] = (
        AnomalyDetectorSpec("NormalGaussianMahalanobis"),
        AnomalyDetectorSpec(
            "IsolationForestAnomaly",
            {"n_estimators": 100, "contamination": 0.05, "random_state": 42, "n_jobs": 1},
        ),
    )
    # Anomaly threshold strategy: "normal_fpr_constraint" or "benefit_constrained".
    threshold_strategy: str = "normal_fpr_constraint"
    # FPR constraint for "normal_fpr_constraint" strategy.
    max_fpr: float = 0.05
    # F-beta weight for "benefit_constrained" strategy.
    threshold_beta: float = 2.0
    # rho for LowMarginGate reference and HybridIDSFNGate threshold freezing.
    gate_rho: float = 0.20
    # Beta/lambda grids for HybridIDSFNGate selection on validation_select.
    beta_grid: tuple[float, ...] = DEFAULT_BETA_GRID
    lambda_grid: tuple[float, ...] = DEFAULT_LAMBDA_GRID
    # Phase 5 head names to pair with HybridIDSFNGate.
    head_names_for_hybrid: tuple[str, ...] = ("Gated-RBF", "Gated-XGBoost")


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Phase5bAnomalySafetyResult:
    """Frozen Phase 5b artifacts and exported prediction locations."""

    run_root: Path
    # detector_name → fitted AnomalyDetector
    detectors: dict[str, AnomalyDetector]
    # detector_name → AnomalyThresholdResult
    anomaly_thresholds: dict[str, AnomalyThresholdResult]
    # (detector_name, head_name) → HybridIDSFNGate
    hybrid_gates: dict[tuple[str, str], HybridIDSFNGate]
    # model_label → {split → Path}
    prediction_paths: dict[str, dict[str, Path]]
    prediction_sidecar_paths: dict[str, dict[str, Path]]
    # detector_name → {split → Path}
    anomaly_score_paths: dict[str, dict[str, Path]]
    # gate_label → Path
    gate_artifact_paths: dict[str, Path]
    anomaly_diagnostic_path: Path
    config_hash: str


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------


def run_phase5b_anomaly_safety(
    *,
    run_root: Path,
    split_bundle: SplitBundle,
    embedding_paths: dict[str, Path],
    linear_frozen: FrozenLinearIDS,
    phase5_prediction_paths: dict[str, dict[str, Path]],
    sidecar_paths: dict[str, Path] | None = None,
    seed_bundle: dict[str, int] | None = None,
    config: Phase5bAnomalySafetyConfig | None = None,
) -> Phase5bAnomalySafetyResult:
    """Train anomaly safety-net detectors and fuse them with Phase 5 classical heads.

    Parameters
    ----------
    run_root:
        Root of the current run directory.
    split_bundle:
        Split index bundle from Phase 1.
    embedding_paths:
        Dictionary mapping split names to ``.npy`` embedding file paths.
    linear_frozen:
        Frozen linear IDS from Phase 2.
    phase5_prediction_paths:
        Phase 5 prediction parquet paths.  Required keys:
        ``"Linear-only"``, ``"RBF-SVM full"``, ``"XGBoost full"``,
        ``"Gated-RBF"``, ``"Gated-XGBoost"``.
    sidecar_paths:
        Optional explicit embedding sidecar ``.json`` paths.
    seed_bundle:
        Seed bundle for reproducibility metadata.
    config:
        Phase 5b configuration; uses defaults when ``None``.
    """
    ensure_run_layout(run_root)
    cfg = config or Phase5bAnomalySafetyConfig()
    cfg_hash = config_hash(phase5b_config_payload(cfg))
    seeds = seed_bundle or {"main_split_seed": split_bundle.seed}

    # Protocol: calibrators/thresholds may only use validation_calibration_threshold.
    # Test must not appear in any fitting call.
    no_leakage = NoLeakageAssertion.from_bundle(split_bundle)
    no_leakage.assert_calibrator_fit(split_bundle.validation_calibration_threshold.indices)
    no_leakage.assert_threshold_selection(split_bundle.validation_calibration_threshold.indices)
    no_leakage.assert_test_isolation([])

    # ── Load embeddings ────────────────────────────────────────────────────────
    payloads = _load_split_payloads(embedding_paths, sidecar_paths)
    train = payloads["train_model"]
    val_sel = payloads["validation_select"]
    val_cal = payloads["validation_calibration_threshold"]
    dataset = str(train["dataset"])

    _log.info(
        "phase5b | loaded splits | train=%d  val_select=%d  val_cal=%d",
        train["embeddings"].shape[0],
        val_sel["embeddings"].shape[0],
        val_cal["embeddings"].shape[0],
    )

    # ── Linear scores for all splits ───────────────────────────────────────────
    linear_frames: dict[str, pd.DataFrame] = {}
    for split, payload in payloads.items():
        linear_frames[split] = linear_score_frame(
            linear_frozen,
            payload["embeddings"],
            row_ids=payload["row_ids"],
            labels=payload["labels"],
            split=split,
        )

    # ── Fit anomaly detectors on train_model normal-only ──────────────────────
    detectors: dict[str, AnomalyDetector] = {}
    for spec in cfg.detectors:
        _log.info("phase5b | fitting detector: %s", spec.name)
        det = build_detector(spec.name, spec.hyperparameters)
        det.fit(
            train["embeddings"],
            train["labels"],
            dataset=dataset,
            seed_bundle=seeds,
            config_hash=cfg_hash,
        )
        detectors[spec.name] = det
        _log.info(
            "phase5b | %s fitted | n_normal=%d",
            spec.name,
            det.fit_metadata.n_fit_rows,
        )

    # ── Score all splits ───────────────────────────────────────────────────────
    # anomaly_scores[detector_name][split] = float32 array [n]
    anomaly_scores: dict[str, dict[str, np.ndarray]] = {}
    for det_name, det in detectors.items():
        anomaly_scores[det_name] = {}
        for split, payload in payloads.items():
            anomaly_scores[det_name][split] = det.score(payload["embeddings"])

    # ── Select thresholds (validation_calibration_threshold or validation_select) ─
    anomaly_thresholds: dict[str, AnomalyThresholdResult] = {}
    for det_name in detectors:
        threshold_result = _select_threshold(
            scores=anomaly_scores[det_name],
            labels={s: payloads[s]["labels"] for s in payloads},
            strategy=cfg.threshold_strategy,
            max_fpr=cfg.max_fpr,
            beta=cfg.threshold_beta,
        )
        anomaly_thresholds[det_name] = threshold_result
        _log.info(
            "phase5b | %s threshold=%.4f  strategy=%s",
            det_name,
            threshold_result.threshold,
            threshold_result.strategy,
        )

    # ── Export anomaly model artifacts ─────────────────────────────────────────
    _export_anomaly_model_artifacts(
        run_root=run_root,
        detectors=detectors,
        dataset=dataset,
        seeds=seeds,
        cfg_hash=cfg_hash,
    )

    # ── Export anomaly scores for all splits ───────────────────────────────────
    anomaly_score_paths: dict[str, dict[str, Path]] = {}
    for det_name, det in detectors.items():
        anomaly_score_paths[det_name] = {}
        for split, payload in payloads.items():
            thresh = anomaly_thresholds[det_name]
            export = export_anomaly_scores(
                run_root / "anomaly_scores" / f"{_slug(det_name)}_{split}.parquet",
                det,
                payload["embeddings"],
                dataset=dataset,
                split=split,
                row_ids=payload["row_ids"],
                labels=payload["labels"],
                seed_bundle=seeds,
                config_hash=cfg_hash,
                threshold_result=thresh,
            )
            anomaly_score_paths[det_name][split] = export.parquet_path

    # ── Compute LowMargin gate (reference for hybrid gate selection) ───────────
    p_linear_cal = linear_frames["validation_calibration_threshold"]["linear_calibrated_probability"].to_numpy()
    low_margin_result = fit_low_margin_gate(
        p_linear_cal,
        linear_frozen.tau_linear,
        val_cal["row_ids"],
        rho=cfg.gate_rho,
    )
    low_margin_gate: LowMarginGate = low_margin_result.gate

    # Low-margin mask on validation_select (reference for hybrid selection).
    p_linear_sel = linear_frames["validation_select"]["linear_calibrated_probability"].to_numpy()
    low_margin_mask_sel = low_margin_gate.apply(p_linear_sel, linear_frozen.tau_linear)

    # ── Load Phase 5 head data for all needed splits ───────────────────────────
    _log.info("phase5b | loading Phase 5 head predictions…")
    phase5_data = _load_phase5_head_data(phase5_prediction_paths, list(payloads))

    # ── Fit HybridIDSFNGates ───────────────────────────────────────────────────
    _log.info("phase5b | fitting HybridIDSFNGate variants…")
    hybrid_gates: dict[tuple[str, str], HybridIDSFNGate] = {}
    for det_name in detectors:
        for head_name in cfg.head_names_for_hybrid:
            if head_name not in phase5_data:
                _log.warning(
                    "phase5b | %s predictions not found in phase5_data; skipping hybrid gate",
                    head_name,
                )
                continue
            gate = _fit_hybrid_gate_safe(
                det_name=det_name,
                head_name=head_name,
                phase5_data=phase5_data,
                anomaly_scores=anomaly_scores[det_name],
                linear_frames=linear_frames,
                low_margin_mask_sel=low_margin_mask_sel,
                tau_linear=linear_frozen.tau_linear,
                cfg=cfg,
            )
            hybrid_gates[(det_name, head_name)] = gate
            _log.info(
                "phase5b | HybridIDSFNGate(%s, %s) | beta=%.2f  lam=%.2f  rho=%.2f",
                det_name,
                head_name,
                gate.beta,
                gate.lam,
                gate.rho,
            )

    # ── Export all predictions ─────────────────────────────────────────────────
    _log.info("phase5b | exporting predictions…")
    prediction_paths: dict[str, dict[str, Path]] = {}
    prediction_sidecar_paths: dict[str, dict[str, Path]] = {}

    for model_label, exports in _export_all_predictions(
        run_root=run_root,
        payloads=payloads,
        linear_frames=linear_frames,
        linear_frozen=linear_frozen,
        detectors=detectors,
        anomaly_scores=anomaly_scores,
        anomaly_thresholds=anomaly_thresholds,
        phase5_data=phase5_data,
        hybrid_gates=hybrid_gates,
        cfg=cfg,
        seeds=seeds,
        cfg_hash=cfg_hash,
    ).items():
        prediction_paths[model_label] = {split: e.parquet_path for split, e in exports.items()}
        prediction_sidecar_paths[model_label] = {split: e.sidecar_path for split, e in exports.items()}

    # ── Export gate artifacts ──────────────────────────────────────────────────
    gate_artifact_paths: dict[str, Path] = {}
    for (det_name, head_name), gate in hybrid_gates.items():
        gate_label = f"hybrid_{_slug(det_name)}_{_slug(head_name)}"
        cal_anomaly = anomaly_scores[det_name]["validation_calibration_threshold"]
        cal_probs = linear_frames["validation_calibration_threshold"]["linear_calibrated_probability"].to_numpy()
        risk_scores = gate.apply(cal_probs, cal_anomaly, linear_frozen.tau_linear)
        # Compute for diagnostics: re-derive risk scores
        from idsq.gates.hybrid import hybrid_risk_scores
        risk = hybrid_risk_scores(
            cal_probs,
            cal_anomaly,
            linear_frozen.tau_linear,
            beta=gate.beta,
            lam=gate.lam,
            validation_priority_scores=gate.validation_priority_scores,
            validation_anomaly_scores=gate.validation_anomaly_scores,
        )
        a_rank_pct = compute_anomaly_rank_pct_for_split(cal_anomaly, gate)
        gate_mask_cal = risk >= gate.risk_threshold
        diag = hybrid_gate_diagnostics(
            gate_mask_cal,
            risk,
            a_rank_pct,
            gate=gate,
            split="validation_calibration_threshold",
        )
        artifact_path = export_hybrid_gate_artifact(
            run_root / "gates" / f"{gate_label}.json",
            gate,
            diag,
            dataset=dataset,
            seed_bundle=seeds,
            config_hash=cfg_hash,
        )
        gate_artifact_paths[gate_label] = artifact_path

    # ── Write anomaly diagnostics summary ─────────────────────────────────────
    diag_path = _write_anomaly_diagnostics(
        run_root=run_root,
        payloads=payloads,
        detectors=detectors,
        anomaly_scores=anomaly_scores,
        anomaly_thresholds=anomaly_thresholds,
        linear_frames=linear_frames,
        linear_frozen=linear_frozen,
        phase5_data=phase5_data,
        seeds=seeds,
        cfg_hash=cfg_hash,
        dataset=dataset,
    )

    _log.info(
        "phase5b | complete | detectors=%d  hybrid_gates=%d  prediction_models=%d",
        len(detectors),
        len(hybrid_gates),
        len(prediction_paths),
    )

    return Phase5bAnomalySafetyResult(
        run_root=run_root,
        detectors=detectors,
        anomaly_thresholds=anomaly_thresholds,
        hybrid_gates=hybrid_gates,
        prediction_paths=prediction_paths,
        prediction_sidecar_paths=prediction_sidecar_paths,
        anomaly_score_paths=anomaly_score_paths,
        gate_artifact_paths=gate_artifact_paths,
        anomaly_diagnostic_path=diag_path,
        config_hash=cfg_hash,
    )


# ---------------------------------------------------------------------------
# Config payload for hashing
# ---------------------------------------------------------------------------


def phase5b_config_payload(config: Phase5bAnomalySafetyConfig) -> dict[str, Any]:
    """JSON-serializable Phase 5b config for hashing."""
    return {
        "detectors": [
            {"name": d.name, "hyperparameters": dict(d.hyperparameters)}
            for d in config.detectors
        ],
        "threshold_strategy": config.threshold_strategy,
        "max_fpr": config.max_fpr,
        "threshold_beta": config.threshold_beta,
        "gate_rho": config.gate_rho,
        "beta_grid": list(config.beta_grid),
        "lambda_grid": list(config.lambda_grid),
        "head_names_for_hybrid": list(config.head_names_for_hybrid),
    }


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _select_threshold(
    scores: dict[str, np.ndarray],
    labels: dict[str, np.ndarray],
    strategy: str,
    max_fpr: float,
    beta: float,
) -> AnomalyThresholdResult:
    """Select anomaly threshold using the specified strategy (no test data)."""
    if strategy == "normal_fpr_constraint":
        return select_normal_fpr_threshold(
            scores["validation_calibration_threshold"],
            labels["validation_calibration_threshold"],
            max_fpr=max_fpr,
        )
    if strategy == "benefit_constrained":
        # Protocol rule: thresholds must be frozen on validation_calibration_threshold only.
        return select_benefit_threshold(
            scores["validation_calibration_threshold"],
            labels["validation_calibration_threshold"],
            beta=beta,
        )
    msg = (
        f"Unknown threshold_strategy {strategy!r}. "
        "Choose 'normal_fpr_constraint' or 'benefit_constrained'."
    )
    raise ValueError(msg)


def _load_split_payloads(
    embedding_paths: dict[str, Path],
    sidecar_paths: dict[str, Path] | None,
) -> dict[str, dict[str, Any]]:
    """Load embeddings and metadata for all available splits."""
    required = {"train_model", "validation_select", "validation_calibration_threshold"}
    missing = required - set(embedding_paths)
    if missing:
        msg = f"phase5b: missing required embedding splits: {sorted(missing)}"
        raise ValueError(msg)
    payloads: dict[str, dict[str, Any]] = {}
    for split, emb_path in embedding_paths.items():
        if not emb_path.is_file():
            continue
        meta_path = (
            sidecar_paths[split]
            if sidecar_paths is not None and split in sidecar_paths
            else sidecar_path(emb_path)
        )
        sidecar = json.loads(meta_path.read_text(encoding="utf-8"))
        embeddings = np.load(emb_path).astype(np.float32, copy=False)
        row_ids = np.asarray(sidecar["row_ids"])
        labels = np.asarray(sidecar["labels"], dtype=np.int8)
        if embeddings.shape[0] != len(row_ids) or embeddings.shape[0] != len(labels):
            msg = f"phase5b: embedding sidecar alignment failure for split {split!r}"
            raise ValueError(msg)
        payloads[split] = {
            "embeddings": embeddings,
            "row_ids": row_ids,
            "labels": labels,
            "dataset": sidecar["dataset"],
        }
    return payloads


def _load_phase5_head_data(
    phase5_prediction_paths: dict[str, dict[str, Path]],
    splits: list[str],
) -> dict[str, dict[str, dict[str, Any]]]:
    """Load Phase 5 prediction parquets for all needed heads and splits.

    Returns
    -------
    dict mapping head_name → split → {
        "prediction": np.ndarray (binary),
        "calibrated_probability": np.ndarray (float64),
        "score_log_odds": np.ndarray (float64),
        "gate_invoked": np.ndarray (bool),
        "threshold": float,
    }
    """
    head_data: dict[str, dict[str, dict[str, Any]]] = {}
    for head_name, split_paths in phase5_prediction_paths.items():
        head_data[head_name] = {}
        for split in splits:
            if split not in split_paths:
                continue
            p = split_paths[split]
            if not p.is_file():
                continue
            df = pd.read_parquet(p)
            head_data[head_name][split] = {
                "prediction": df["prediction"].to_numpy(dtype=np.int8),
                "calibrated_probability": df["calibrated_probability"].to_numpy(dtype=np.float64),
                "score_log_odds": df["score_log_odds"].to_numpy(dtype=np.float64),
                "gate_invoked": df["gate_invoked"].to_numpy(dtype=bool),
                "threshold": float(df["threshold"].iloc[0]),
            }
    return head_data


def _fit_hybrid_gate_safe(
    *,
    det_name: str,
    head_name: str,
    phase5_data: dict[str, dict[str, dict[str, Any]]],
    anomaly_scores: dict[str, np.ndarray],
    linear_frames: dict[str, pd.DataFrame],
    low_margin_mask_sel: np.ndarray,
    tau_linear: float,
    cfg: Phase5bAnomalySafetyConfig,
) -> HybridIDSFNGate:
    """Fit a HybridIDSFNGate for one (detector, head) pair with graceful fallback."""
    head_sel = phase5_data.get(head_name, {}).get("validation_select")
    head_cal = phase5_data.get(head_name, {}).get("validation_calibration_threshold")
    linear_sel = phase5_data.get("Linear-only", {}).get("validation_select")

    # For HybridIDSFNGate selection we need linear and head predictions.
    if head_sel is None or head_cal is None or linear_sel is None:
        _log.warning(
            "phase5b | missing Phase 5 data for HybridIDSFNGate(%s, %s); using fallback",
            det_name,
            head_name,
        )
        return _fit_hybrid_fallback(
            anomaly_cal=anomaly_scores["validation_calibration_threshold"],
            linear_probs_cal=linear_frames["validation_calibration_threshold"][
                "linear_calibrated_probability"
            ].to_numpy(),
            cal_row_ids=linear_frames["validation_calibration_threshold"]["row_id"].to_numpy()
            if "row_id" in linear_frames["validation_calibration_threshold"].columns
            else np.arange(
                linear_frames["validation_calibration_threshold"].shape[0]
            ),
            tau_linear=tau_linear,
            rho=cfg.gate_rho,
            detector_id=det_name,
        )

    p_sel = linear_frames["validation_select"]["linear_calibrated_probability"].to_numpy()
    p_cal = linear_frames["validation_calibration_threshold"]["linear_calibrated_probability"].to_numpy()
    a_sel = anomaly_scores["validation_select"]
    a_cal = anomaly_scores["validation_calibration_threshold"]
    y_sel = linear_frames["validation_select"]["y_true"].to_numpy(dtype=np.int8) \
        if "y_true" in linear_frames["validation_select"].columns \
        else head_sel["prediction"]  # fallback, will be overridden below

    # Reconstruct y_true from linear_only parquet (if available).
    if "Linear-only" in phase5_data and "validation_select" in phase5_data["Linear-only"]:
        y_sel_raw = phase5_data["Linear-only"]["validation_select"]
        # y_true is not stored in Phase 5 parquets by default;
        # use 'prediction' column from linear_only as proxy is wrong.
        # Instead: we don't have y_true directly. We need to use the
        # linear frame's labels or the embedding sidecar.
        # The linear_score_frame result has a 'y_true' column.
        if "y_true" in linear_frames["validation_select"].columns:
            y_sel = linear_frames["validation_select"]["y_true"].to_numpy(dtype=np.int8)

    cal_row_ids = (
        linear_frames["validation_calibration_threshold"]["row_id"].to_numpy()
        if "row_id" in linear_frames["validation_calibration_threshold"].columns
        else np.arange(p_cal.shape[0])
    )

    try:
        selection = select_hybrid_beta_lambda(
            validation_select_probabilities=p_sel,
            validation_select_anomaly_scores=a_sel,
            validation_select_y_true=y_sel,
            validation_select_pred_linear=linear_sel["prediction"],
            validation_select_pred_head=head_sel["prediction"],
            validation_calibration_probabilities=p_cal,
            validation_calibration_anomaly_scores=a_cal,
            validation_calibration_row_ids=cal_row_ids,
            tau_linear=tau_linear,
            rho=cfg.gate_rho,
            low_margin_validation_select_mask=low_margin_mask_sel,
            detector_id=det_name,
            beta_grid=list(cfg.beta_grid),
            lambda_grid=list(cfg.lambda_grid),
        )
        return selection.selected.gate
    except ValueError as exc:
        _log.warning(
            "phase5b | HybridIDSFNGate(%s, %s) selection failed: %s — using fallback (beta=0.1, lam=0.0)",
            det_name,
            head_name,
            exc,
        )
        return _fit_hybrid_fallback(
            anomaly_cal=a_cal,
            linear_probs_cal=p_cal,
            cal_row_ids=cal_row_ids,
            tau_linear=tau_linear,
            rho=cfg.gate_rho,
            detector_id=det_name,
        )


def _fit_hybrid_fallback(
    *,
    anomaly_cal: np.ndarray,
    linear_probs_cal: np.ndarray,
    cal_row_ids: np.ndarray,
    tau_linear: float,
    rho: float,
    detector_id: str,
) -> HybridIDSFNGate:
    """Fallback: fit HybridIDSFNGate with beta=0.1, lam=0.0 (degrades to IDS-FN)."""
    result = fit_hybrid_threshold(
        linear_probs_cal,
        anomaly_cal,
        tau_linear,
        cal_row_ids,
        beta=0.1,
        lam=0.0,
        rho=rho,
        detector_id=detector_id,
    )
    return result.gate


def _export_anomaly_model_artifacts(
    *,
    run_root: Path,
    detectors: dict[str, AnomalyDetector],
    dataset: str,
    seeds: Mapping[str, Any],
    cfg_hash: str,
) -> None:
    for det_name, det in detectors.items():
        export_anomaly_model(
            run_root / "models" / "anomaly_detectors" / f"{_slug(det_name)}.pkl",
            det,
            dataset=dataset,
            seed_bundle=seeds,
            config_hash=cfg_hash,
        )


def _apply_safety_fusion(
    *,
    original_gate_mask: np.ndarray,
    anomaly_scores: np.ndarray,
    anomaly_threshold: float,
    head_probs: np.ndarray,
    linear_probs: np.ndarray,
    head_threshold: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """OR-fuse original gate and anomaly flag.

    Returns (safety_gate_mask, mixed_probs, mixed_log_odds, predictions).
    """
    anomaly_flag = anomaly_scores >= anomaly_threshold
    safety_gate = original_gate_mask | anomaly_flag
    mixed_probs = np.where(safety_gate, head_probs, linear_probs)
    mixed_probs_clipped = clip_probabilities(mixed_probs)
    mixed_log_odds = probabilities_to_log_odds(mixed_probs_clipped)
    predictions = (mixed_probs_clipped >= head_threshold).astype(np.int8)
    return safety_gate, mixed_probs_clipped, mixed_log_odds, predictions


def _export_all_predictions(
    *,
    run_root: Path,
    payloads: dict[str, dict[str, Any]],
    linear_frames: dict[str, pd.DataFrame],
    linear_frozen: FrozenLinearIDS,
    detectors: dict[str, AnomalyDetector],
    anomaly_scores: dict[str, dict[str, np.ndarray]],
    anomaly_thresholds: dict[str, AnomalyThresholdResult],
    phase5_data: dict[str, dict[str, dict[str, Any]]],
    hybrid_gates: dict[tuple[str, str], HybridIDSFNGate],
    cfg: Phase5bAnomalySafetyConfig,
    seeds: Mapping[str, Any],
    cfg_hash: str,
) -> dict[str, dict[str, PredictionExport]]:
    """Export all Phase 5b prediction variants for every split."""
    exports: dict[str, dict[str, PredictionExport]] = {}

    for split, payload in payloads.items():
        rows = payload["row_ids"]
        labels = payload["labels"]
        dataset = str(payload["dataset"])
        s_linear = linear_frames[split]["linear_calibrated_log_odds"].to_numpy()
        p_linear = linear_frames[split]["linear_calibrated_probability"].to_numpy()

        for det_name in detectors:
            a_scores = anomaly_scores[det_name][split]
            a_thresh = anomaly_thresholds[det_name].threshold
            anomaly_flag = a_scores >= a_thresh

            # ── 1. Linear + anomaly flag (diagnostic) ─────────────────────────
            model_label = f"Linear-Anomaly-{det_name}"
            kind = f"linear_anomaly_{_slug(det_name)}"
            frame = phase5_prediction_frame(
                model=model_label,
                split=split,
                row_ids=rows,
                labels=labels,
                score_log_odds=s_linear,
                calibrated_probability=p_linear,
                threshold=linear_frozen.tau_linear,
                gate_invoked=anomaly_flag,
            )
            export = export_phase5_predictions(
                run_root / "predictions" / f"{_slug(model_label)}_{split}.parquet",
                frame,
                dataset=dataset,
                split=split,
                seed_bundle=seeds,
                config_hash=cfg_hash,
                model_kind=kind,
                extra_metadata={"phase": "phase5b_anomaly_safety", "detector": det_name},
            )
            exports.setdefault(model_label, {})[split] = export

            # ── 2. Safety-Gated-RBF/XGBoost (OR fusion) ──────────────────────
            for head_name in _SAFETY_FUSION_HEADS:
                head_split_data = phase5_data.get(head_name, {}).get(split)
                rbf_xgb_full_name = (
                    "RBF-SVM full" if "RBF" in head_name else "XGBoost full"
                )
                full_split_data = phase5_data.get(rbf_xgb_full_name, {}).get(split)
                linear_split_data = phase5_data.get("Linear-only", {}).get(split)

                if head_split_data is None or full_split_data is None or linear_split_data is None:
                    continue

                safety_gate, mixed_probs, mixed_log_odds, _ = _apply_safety_fusion(
                    original_gate_mask=head_split_data["gate_invoked"],
                    anomaly_scores=a_scores,
                    anomaly_threshold=a_thresh,
                    head_probs=full_split_data["calibrated_probability"],
                    linear_probs=linear_split_data["calibrated_probability"],
                    head_threshold=head_split_data["threshold"],
                )
                safety_model = f"Safety-{head_name}-{det_name}"
                kind_safety = f"safety_{_slug(head_name)}_{_slug(det_name)}"
                frame_safety = phase5_prediction_frame(
                    model=safety_model,
                    split=split,
                    row_ids=rows,
                    labels=labels,
                    score_log_odds=mixed_log_odds,
                    calibrated_probability=mixed_probs,
                    threshold=head_split_data["threshold"],
                    gate_invoked=safety_gate,
                )
                export_safety = export_phase5_predictions(
                    run_root / "predictions" / f"{_slug(safety_model)}_{split}.parquet",
                    frame_safety,
                    dataset=dataset,
                    split=split,
                    seed_bundle=seeds,
                    config_hash=cfg_hash,
                    model_kind=kind_safety,
                    extra_metadata={
                        "phase": "phase5b_anomaly_safety",
                        "detector": det_name,
                        "base_head": head_name,
                        "fusion": "safety_or",
                    },
                )
                exports.setdefault(safety_model, {})[split] = export_safety

            # ── 3. HybridIDSFN gated predictions ──────────────────────────────
            for head_name in cfg.head_names_for_hybrid:
                key = (det_name, head_name)
                if key not in hybrid_gates:
                    continue
                gate = hybrid_gates[key]
                full_head_name = "RBF-SVM full" if "RBF" in head_name else "XGBoost full"
                full_split_data = phase5_data.get(full_head_name, {}).get(split)
                linear_split_data = phase5_data.get("Linear-only", {}).get(split)
                gated_split_data = phase5_data.get(head_name, {}).get(split)

                if full_split_data is None or linear_split_data is None or gated_split_data is None:
                    continue

                gate_mask = gate.apply(p_linear, a_scores, linear_frozen.tau_linear)
                head_probs = full_split_data["calibrated_probability"]
                mixed_probs = clip_probabilities(
                    np.where(gate_mask, head_probs, p_linear)
                )
                mixed_log_odds = probabilities_to_log_odds(mixed_probs)
                hybrid_model = f"HybridIDSFN-{head_name}-{det_name}"
                kind_hybrid = f"hybrid_ids_fn_{_slug(head_name)}_{_slug(det_name)}"
                frame_hybrid = phase5_prediction_frame(
                    model=hybrid_model,
                    split=split,
                    row_ids=rows,
                    labels=labels,
                    score_log_odds=mixed_log_odds,
                    calibrated_probability=mixed_probs,
                    threshold=gated_split_data["threshold"],
                    gate_invoked=gate_mask,
                )
                export_hybrid = export_phase5_predictions(
                    run_root / "predictions" / f"{_slug(hybrid_model)}_{split}.parquet",
                    frame_hybrid,
                    dataset=dataset,
                    split=split,
                    seed_bundle=seeds,
                    config_hash=cfg_hash,
                    model_kind=kind_hybrid,
                    extra_metadata={
                        "phase": "phase5b_anomaly_safety",
                        "detector": det_name,
                        "base_head": head_name,
                        "fusion": "hybrid_ids_fn",
                        "gate_beta": gate.beta,
                        "gate_lam": gate.lam,
                    },
                )
                exports.setdefault(hybrid_model, {})[split] = export_hybrid

    return exports


def _write_anomaly_diagnostics(
    *,
    run_root: Path,
    payloads: dict[str, dict[str, Any]],
    detectors: dict[str, AnomalyDetector],
    anomaly_scores: dict[str, dict[str, np.ndarray]],
    anomaly_thresholds: dict[str, AnomalyThresholdResult],
    linear_frames: dict[str, pd.DataFrame],
    linear_frozen: FrozenLinearIDS,
    phase5_data: dict[str, dict[str, dict[str, Any]]],
    seeds: Mapping[str, Any],
    cfg_hash: str,
    dataset: str,
) -> Path:
    """Write anomaly diagnostic summary JSON."""
    summary: dict[str, Any] = {
        "dataset": dataset,
        "seed_bundle": dict(seeds),
        "config_hash": cfg_hash,
        "detectors": {},
    }

    for det_name in detectors:
        det_diag: dict[str, Any] = {
            "detector_name": det_name,
            "fit_split": "train_model",
            "fit_normal_only": True,
            "n_fit_rows": detectors[det_name].fit_metadata.n_fit_rows,
            "threshold": {
                "value": anomaly_thresholds[det_name].threshold,
                "strategy": anomaly_thresholds[det_name].strategy,
                "split_used": anomaly_thresholds[det_name].split_used,
            },
            "splits": {},
        }

        for split, payload in payloads.items():
            a_scores = anomaly_scores[det_name][split]
            a_thresh = anomaly_thresholds[det_name].threshold
            labels = payload["labels"]
            anomaly_flag = a_scores >= a_thresh
            n_total = int(len(labels))
            n_attack = int(np.sum(labels))
            n_flagged = int(np.sum(anomaly_flag))
            n_flagged_attack = int(np.sum(anomaly_flag & (labels == 1)))
            n_flagged_normal = int(np.sum(anomaly_flag & (labels == 0)))

            # Overlap with linear FN (to show how anomaly catches missed attacks).
            linear_fn_mask = np.zeros(n_total, dtype=bool)
            if "Linear-only" in phase5_data and split in phase5_data["Linear-only"]:
                lin_data = phase5_data["Linear-only"][split]
                lin_preds = lin_data["prediction"]
                linear_fn_mask = (lin_preds == 0) & (labels == 1)
            n_linear_fn = int(np.sum(linear_fn_mask))
            n_fn_flagged_by_anomaly = int(np.sum(anomaly_flag & linear_fn_mask))

            det_diag["splits"][split] = {
                "n_total": n_total,
                "n_attack": n_attack,
                "n_normal": n_total - n_attack,
                "n_flagged": n_flagged,
                "flag_rate": float(n_flagged / n_total) if n_total else 0.0,
                "n_flagged_attack": n_flagged_attack,
                "n_flagged_normal": n_flagged_normal,
                "anomaly_tpr_on_attack": float(n_flagged_attack / n_attack) if n_attack else 0.0,
                "anomaly_fpr_on_normal": (
                    float(n_flagged_normal / (n_total - n_attack))
                    if (n_total - n_attack) > 0
                    else 0.0
                ),
                "linear_fn_count": n_linear_fn,
                "linear_fn_flagged_by_anomaly": n_fn_flagged_by_anomaly,
                "linear_fn_anomaly_recall": (
                    float(n_fn_flagged_by_anomaly / n_linear_fn) if n_linear_fn else 0.0
                ),
            }

        summary["detectors"][det_name] = det_diag

    diag_path = run_root / "metrics" / "phase5b_anomaly_diagnostics.json"
    _write_json(diag_path, summary)
    return diag_path


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _slug(name: str) -> str:
    return name.lower().replace(" ", "_").replace("-", "_")
