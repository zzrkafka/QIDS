"""Phase 10: Final frozen test evaluation (Protocol v3.1).

All hyperparameters, thresholds, gates, references, calibrators, seeds,
model choices, and angle-mapping fallback decisions must be frozen before
this module touches any test data.  The function :func:`run_phase10_final_test`
enforces this via a mandatory :class:`FreezeManifest` and raises
:class:`UnfrozenArtifactError` on any violation.

This module **never** calls ``fit``, ``select``, ``calibrate``, or
``threshold`` functions.  All predictions are pre-computed by the caller
from frozen artifacts and passed in as :class:`ModelPredictionSpec` objects.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from idsq.artifacts.layout import ensure_run_layout
from idsq.artifacts.predictions import (
    PHASE5_PREDICTION_COLUMNS,
    PredictionExport,
    export_phase5_predictions,
    phase5_prediction_frame,
)
from idsq.metrics.classification import binary_classification_metrics
from idsq.metrics.correction_harm import correction_harm_metrics
from idsq.metrics.hard_slice import hard_slice_rate


# ---------------------------------------------------------------------------
# Public protocol constants
# ---------------------------------------------------------------------------

_FREEZE_REQUIRED_SPLIT = "validation_calibration_threshold"
_REFERENCE_REQUIRED_SPLIT = "train_model"
_TEST_SPLIT = "test"


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class UnfrozenArtifactError(RuntimeError):
    """Raised when a required artifact is missing freeze metadata.

    Inherits from :class:`RuntimeError` so callers can distinguish it from
    assertion / value errors raised by internal inconsistencies.
    """


# ---------------------------------------------------------------------------
# Run provenance configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FinalTestRunConfig:
    """Provenance metadata embedded in every Phase 10 artifact.

    Attributes
    ----------
    run_id:
        Unique identifier for the run (e.g. ``"run_20260504_001"``).
    dataset_hash:
        SHA-256 of the raw test dataset file.
    preprocessing_hash:
        Hash of the frozen preprocessor artifact.
    encoder_checkpoint_hash:
        Hash of the frozen encoder checkpoint (q=4 weights).
    model_config_hash:
        ``config_hash`` of the resolved experiment config.
    seed_tuple:
        Ordered tuple of all seeds that affect numerical outputs.
    """

    run_id: str
    dataset_hash: str
    preprocessing_hash: str
    encoder_checkpoint_hash: str
    model_config_hash: str
    seed_tuple: tuple[int, ...]


# ---------------------------------------------------------------------------
# Freeze manifest
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FreezeManifest:
    """Explicit proof that all protocol choices are frozen before test evaluation.

    Every field must be non-empty.

    Split-location rules (enforced by :func:`verify_freeze_manifest`):
    - ``thresholds_frozen_at_split`` must be ``"validation_calibration_threshold"``.
    - ``gates_frozen_at_split`` must be ``"validation_calibration_threshold"``.
    - ``calibrators_frozen_at_split`` must be ``"validation_calibration_threshold"``.
    - ``references_frozen_at_split`` must be ``"train_model"``.
    - ``angle_mapping_fallback`` must be a non-empty string documenting the
      chosen fallback (e.g. ``"linear_interpolation"`` or ``"clamp_to_pi"``).

    ``model_choices`` maps model-kind strings to their selection evidence
    (e.g. ``{"linear_only": "best_auprc_on_validation_select"}``) and must
    contain at least one entry.
    """

    hyperparameters_config_hash: str
    thresholds_frozen_at_split: str
    gates_frozen_at_split: str
    calibrators_frozen_at_split: str
    references_frozen_at_split: str
    seeds_frozen: tuple[int, ...]
    model_choices: dict[str, str]
    angle_mapping_fallback: str


# ---------------------------------------------------------------------------
# Per-model prediction specification
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelPredictionSpec:
    """Inference output for one frozen model on the test split.

    All arrays must be aligned with the test-split row ordering.
    ``gate_invoked[i]`` is ``True`` when the correction head was activated
    for row *i* (pass an all-False array for non-gated models).

    Phase 10 validates array lengths and finite values but **never** re-fits
    or re-thresholds any component.
    """

    model_kind: str
    score_log_odds: np.ndarray
    calibrated_probability: np.ndarray
    threshold: float
    gate_invoked: np.ndarray
    final_prediction: np.ndarray | None = None


# ---------------------------------------------------------------------------
# Result dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelTestExport:
    """Paths and computed metrics for one model's test evaluation."""

    model_kind: str
    prediction_export: PredictionExport
    metrics_path: Path
    metrics: dict[str, Any]


@dataclass(frozen=True)
class FinalTestResult:
    """Complete Phase 10 result for one dataset / run.

    Attributes
    ----------
    run_root:
        Root directory for this run.
    run_config:
        Provenance metadata.
    dataset:
        Dataset name (e.g. ``"nsl_kdd"``).
    model_exports:
        Mapping from ``model_kind`` to :class:`ModelTestExport`.
    freeze_manifest:
        The manifest that was verified before evaluation.
    """

    run_root: Path
    run_config: FinalTestRunConfig
    dataset: str
    model_exports: dict[str, ModelTestExport]
    freeze_manifest: FreezeManifest


# ---------------------------------------------------------------------------
# Freeze verification
# ---------------------------------------------------------------------------


def verify_freeze_manifest(
    manifest: FreezeManifest | None,
    *,
    release_mode: bool = True,
) -> None:
    """Raise :class:`UnfrozenArtifactError` if *manifest* is missing or incomplete.

    This is the first action called by :func:`run_phase10_final_test` — no
    test data is accessed before this check passes.

    Parameters
    ----------
    manifest:
        The freeze manifest to verify.  Pass ``None`` to immediately refuse.
    release_mode:
        When ``True`` (default) all violations raise immediately.  When
        ``False`` the function still raises on the same violations — Phase 10
        has no "development lenient" mode; the only safe path is full freeze.
    """
    if manifest is None:
        raise UnfrozenArtifactError(
            "FreezeManifest is required before final test evaluation. "
            "Construct and pass an explicit FreezeManifest proving all "
            "artifacts are frozen on the correct protocol splits."
        )

    violations: list[str] = []

    if not manifest.hyperparameters_config_hash:
        violations.append("hyperparameters_config_hash is empty")

    if manifest.thresholds_frozen_at_split != _FREEZE_REQUIRED_SPLIT:
        violations.append(
            f"thresholds must be frozen at {_FREEZE_REQUIRED_SPLIT!r}, "
            f"got {manifest.thresholds_frozen_at_split!r}"
        )
    if manifest.gates_frozen_at_split != _FREEZE_REQUIRED_SPLIT:
        violations.append(
            f"gates must be frozen at {_FREEZE_REQUIRED_SPLIT!r}, "
            f"got {manifest.gates_frozen_at_split!r}"
        )
    if manifest.calibrators_frozen_at_split != _FREEZE_REQUIRED_SPLIT:
        violations.append(
            f"calibrators must be frozen at {_FREEZE_REQUIRED_SPLIT!r}, "
            f"got {manifest.calibrators_frozen_at_split!r}"
        )
    if manifest.references_frozen_at_split != _REFERENCE_REQUIRED_SPLIT:
        violations.append(
            f"references must be frozen at {_REFERENCE_REQUIRED_SPLIT!r}, "
            f"got {manifest.references_frozen_at_split!r}"
        )
    if not manifest.seeds_frozen:
        violations.append("seeds_frozen is empty — at least one seed must be recorded")
    if not manifest.model_choices:
        violations.append("model_choices is empty — model selection evidence must be recorded")
    if not manifest.angle_mapping_fallback:
        violations.append(
            "angle_mapping_fallback is empty — must record the explicit fallback "
            "decision for angle-to-qubit encoding (e.g. 'clamp_to_pi')"
        )

    if violations:
        lines = "\n".join(f"  - {v}" for v in violations)
        raise UnfrozenArtifactError(f"Freeze verification failed:\n{lines}")


# ---------------------------------------------------------------------------
# Metrics computation helpers (test-only, no fitting)
# ---------------------------------------------------------------------------


def _auc_metrics(
    y_true: np.ndarray,
    calibrated_probability: np.ndarray,
) -> dict[str, float]:
    """AUC-ROC and AUC-PR; guard against degenerate (single-class) labels."""
    if np.unique(y_true).shape[0] < 2:
        return {"roc_auc": float("nan"), "auprc": float("nan")}
    return {
        "roc_auc": float(roc_auc_score(y_true, calibrated_probability)),
        "auprc": float(average_precision_score(y_true, calibrated_probability)),
    }


def _hard_slice_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    gate_mask: np.ndarray,
) -> dict[str, Any]:
    """Metrics restricted to the gate-invoked (hard) slice."""
    rate = hard_slice_rate(gate_mask)
    n_slice = int(gate_mask.sum())
    if n_slice == 0:
        return {"hard_slice_rate": rate, "hard_slice_n": 0, "hard_slice_metrics": {}}
    return {
        "hard_slice_rate": rate,
        "hard_slice_n": n_slice,
        "hard_slice_metrics": binary_classification_metrics(y_true[gate_mask], y_pred[gate_mask]),
    }


def _rare_category_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    rare_attack_mask: np.ndarray | None,
    attack_category_labels: np.ndarray | None,
) -> dict[str, Any]:
    """Metrics on the rare-attack subset and per-category recall."""
    out: dict[str, Any] = {}

    if rare_attack_mask is not None:
        n_rare = int(np.asarray(rare_attack_mask, dtype=bool).sum())
        mask = np.asarray(rare_attack_mask, dtype=bool)
        if n_rare > 0:
            out["rare_attack_n"] = n_rare
            out["rare_attack_metrics"] = binary_classification_metrics(y_true[mask], y_pred[mask])
        else:
            out["rare_attack_n"] = 0
            out["rare_attack_metrics"] = {}
    else:
        out["rare_attack_n"] = None
        out["rare_attack_metrics"] = {}

    if attack_category_labels is not None:
        categories = np.unique(attack_category_labels)
        per_cat: dict[str, Any] = {}
        for cat in categories:
            cat_mask = attack_category_labels == cat
            if cat_mask.sum() == 0:
                continue
            per_cat[str(cat)] = binary_classification_metrics(y_true[cat_mask], y_pred[cat_mask])
        out["per_category_metrics"] = per_cat
    else:
        out["per_category_metrics"] = {}

    return out


def _drift_subset_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    drift_subset_mask: np.ndarray | None,
) -> dict[str, Any]:
    """Metrics on the caller-supplied drift subset."""
    if drift_subset_mask is None:
        return {"drift_subset_n": None, "drift_subset_metrics": {}}
    mask = np.asarray(drift_subset_mask, dtype=bool)
    n_drift = int(mask.sum())
    if n_drift == 0:
        return {"drift_subset_n": 0, "drift_subset_metrics": {}}
    return {
        "drift_subset_n": n_drift,
        "drift_subset_metrics": binary_classification_metrics(y_true[mask], y_pred[mask]),
    }


def _cost_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    fn_cost: float = 10.0,
    fp_cost: float = 1.0,
) -> dict[str, Any]:
    """Cost-sensitive metrics with asymmetric protocol-default weights.

    IDS context: missing an attack (FN) is penalised 10× more than a false
    alarm (FP).  Callers may override by passing explicit cost weights through
    the ``_cost_metrics`` helper after calling :func:`run_phase10_final_test`.
    """
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    total = fn * fn_cost + fp * fp_cost
    n = max(int(len(y_true)), 1)
    return {
        "fn_cost_weight": fn_cost,
        "fp_cost_weight": fp_cost,
        "fn_count": fn,
        "fp_count": fp,
        "total_weighted_cost": float(total),
        "cost_per_sample": float(total) / n,
    }


def _correction_harm_relative_to_linear(
    y_true: np.ndarray,
    linear_spec: ModelPredictionSpec,
    mixed_spec: ModelPredictionSpec,
    rare_attack_mask: np.ndarray | None,
) -> dict[str, Any]:
    """Correction/harm counts for *mixed_spec* relative to Linear-only baseline."""
    y_pred_linear = _predictions_for_spec(linear_spec)
    y_pred_mixed = _predictions_for_spec(mixed_spec)
    gate_mask = np.asarray(mixed_spec.gate_invoked, dtype=bool)
    ch = correction_harm_metrics(
        y_true,
        y_pred_linear,
        y_pred_mixed,
        gate_mask,
        rare_attack_mask=rare_attack_mask,
    )
    return ch.as_dict()


def compute_model_metrics(
    y_true: np.ndarray,
    spec: ModelPredictionSpec,
    linear_spec: ModelPredictionSpec | None,
    *,
    rare_attack_mask: np.ndarray | None = None,
    drift_subset_mask: np.ndarray | None = None,
    attack_category_labels: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute the full metric bundle for one model on the test split.

    Parameters
    ----------
    y_true:
        Ground-truth binary labels (shape ``(N,)``).
    spec:
        Pre-computed frozen-model predictions for this model.
    linear_spec:
        Linear-only baseline predictions (required for correction/harm).
        If ``None`` or ``spec.model_kind == linear_spec.model_kind`` the
        correction/harm block is returned as an empty dict.
    rare_attack_mask, drift_subset_mask, attack_category_labels:
        Optional arrays for sliced metrics.  All must align with *y_true*.
    """
    y_pred = _predictions_for_spec(spec)
    gate_mask = np.asarray(spec.gate_invoked, dtype=bool)

    out: dict[str, Any] = {
        "model_kind": spec.model_kind,
        "threshold": float(spec.threshold),
        "n_test": int(len(y_true)),
    }
    out.update(binary_classification_metrics(y_true, y_pred))
    out.update(_auc_metrics(y_true, spec.calibrated_probability))
    out["hard_slice"] = _hard_slice_metrics(y_true, y_pred, gate_mask)
    out["drift_subset"] = _drift_subset_metrics(y_true, y_pred, drift_subset_mask)
    out["rare_category"] = _rare_category_metrics(
        y_true, y_pred, rare_attack_mask, attack_category_labels
    )
    out["cost"] = _cost_metrics(y_true, y_pred)

    if linear_spec is not None and spec.model_kind != linear_spec.model_kind:
        out["correction_harm"] = _correction_harm_relative_to_linear(
            y_true, linear_spec, spec, rare_attack_mask
        )
    else:
        out["correction_harm"] = {}

    return out


def _predictions_for_spec(spec: ModelPredictionSpec) -> np.ndarray:
    """Return frozen hard predictions, preserving post-fusion outputs."""
    if spec.final_prediction is not None:
        return np.asarray(spec.final_prediction, dtype=np.int8).reshape(-1)
    return (spec.calibrated_probability >= spec.threshold).astype(np.int8)


# ---------------------------------------------------------------------------
# Artifact writers
# ---------------------------------------------------------------------------


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )


def export_final_test_metrics(
    path: Path,
    metrics: dict[str, Any],
    *,
    run_config: FinalTestRunConfig,
    dataset: str,
    model_kind: str,
    seed_bundle: dict[str, Any],
) -> Path:
    """Write a metrics JSON with full provenance metadata.

    The JSON schema includes: ``phase``, ``run_id``, ``dataset``,
    ``dataset_hash``, ``preprocessing_hash``, ``encoder_checkpoint_hash``,
    ``model_config_hash``, ``seed_tuple``, ``seed_bundle``, ``split``,
    ``model_kind``, and ``metrics``.
    """
    payload: dict[str, Any] = {
        "phase": "phase10_final_test",
        "run_id": run_config.run_id,
        "dataset": dataset,
        "dataset_hash": run_config.dataset_hash,
        "preprocessing_hash": run_config.preprocessing_hash,
        "encoder_checkpoint_hash": run_config.encoder_checkpoint_hash,
        "model_config_hash": run_config.model_config_hash,
        "seed_tuple": list(run_config.seed_tuple),
        "seed_bundle": seed_bundle,
        "split": _TEST_SPLIT,
        "model_kind": model_kind,
        "metrics": metrics,
    }
    _write_json(path, payload)
    return path


# ---------------------------------------------------------------------------
# Input validation helpers
# ---------------------------------------------------------------------------


def _validate_prediction_spec(spec: ModelPredictionSpec, n_expected: int) -> None:
    """Raise :class:`ValueError` on shape / finite-value violations."""
    n = len(spec.score_log_odds)
    if n != n_expected:
        msg = (
            f"model {spec.model_kind!r}: score_log_odds length {n} "
            f"!= expected {n_expected}"
        )
        raise ValueError(msg)
    if len(spec.calibrated_probability) != n_expected:
        msg = (
            f"model {spec.model_kind!r}: calibrated_probability length "
            f"{len(spec.calibrated_probability)} != expected {n_expected}"
        )
        raise ValueError(msg)
    if len(spec.gate_invoked) != n_expected:
        msg = (
            f"model {spec.model_kind!r}: gate_invoked length "
            f"{len(spec.gate_invoked)} != expected {n_expected}"
        )
        raise ValueError(msg)
    if spec.final_prediction is not None and len(spec.final_prediction) != n_expected:
        msg = (
            f"model {spec.model_kind!r}: final_prediction length "
            f"{len(spec.final_prediction)} != expected {n_expected}"
        )
        raise ValueError(msg)

    if not np.all(np.isfinite(spec.score_log_odds)):
        raise ValueError(f"model {spec.model_kind!r}: score_log_odds contains NaN or inf")
    if not np.all(np.isfinite(spec.calibrated_probability)):
        raise ValueError(f"model {spec.model_kind!r}: calibrated_probability contains NaN or inf")
    tau = float(spec.threshold)
    if not np.isfinite(tau) or tau < 0.0 or tau > 1.0:
        raise ValueError(
            f"model {spec.model_kind!r}: threshold {tau!r} must be finite and in [0, 1]"
        )
    if spec.final_prediction is not None:
        pred = np.asarray(spec.final_prediction, dtype=np.int8).reshape(-1)
        if not np.isin(pred, [0, 1]).all():
            raise ValueError(
                f"model {spec.model_kind!r}: final_prediction must contain only 0/1"
            )


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def run_phase10_final_test(
    *,
    run_root: Path,
    run_config: FinalTestRunConfig,
    test_row_ids: np.ndarray,
    test_labels: np.ndarray,
    model_predictions: list[ModelPredictionSpec],
    freeze_manifest: FreezeManifest | None = None,
    dataset: str = "unknown",
    seed_bundle: dict[str, Any] | None = None,
    rare_attack_mask: np.ndarray | None = None,
    drift_subset_mask: np.ndarray | None = None,
    attack_category_labels: np.ndarray | None = None,
    linear_model_kind: str = "linear_only",
    release_mode: bool = True,
) -> FinalTestResult:
    """Final frozen test evaluation — Protocol v3.1, Phase 10.

    This is a **one-shot** evaluation: once it runs, test metrics exist.
    The function enforces the freeze gate *before* accessing any test data.

    Parameters
    ----------
    run_root:
        Output directory for all Phase 10 artifacts.
    run_config:
        Provenance metadata (run ID, hashes, seeds).
    test_row_ids:
        Row identifiers for the held-out test split, shape ``(N,)``.
    test_labels:
        Ground-truth binary labels for the test split, shape ``(N,)``.
    model_predictions:
        Pre-computed predictions from frozen models.  Must include at least
        one :class:`ModelPredictionSpec` whose ``model_kind`` equals
        *linear_model_kind* for correction/harm computation.
    freeze_manifest:
        Explicit proof that all artifacts are frozen.  Passing ``None``
        raises :class:`UnfrozenArtifactError` immediately.
    dataset:
        Dataset name embedded in every artifact sidecar.
    seed_bundle:
        Optional seed dict for artifact sidecars (defaults to
        ``{"seed_tuple": [...]}``)
    rare_attack_mask:
        Boolean array marking rare-attack rows in the test split.
    drift_subset_mask:
        Boolean array marking distribution-drift rows.
    attack_category_labels:
        String/int array with per-row attack family labels for per-category
        metrics.
    linear_model_kind:
        ``model_kind`` string identifying the Linear-only baseline in
        *model_predictions* (default ``"linear_only"``).
    release_mode:
        Reserved for future diagnostic modes; currently always ``True``
        (there is no lenient mode for final test evaluation).

    Returns
    -------
    FinalTestResult
        Contains per-model :class:`ModelTestExport` objects with prediction
        Parquet paths and metrics JSON paths.

    Raises
    ------
    UnfrozenArtifactError
        If *freeze_manifest* is ``None`` or fails verification.
    ValueError
        If inputs are mis-aligned or predictions are non-finite.
    """
    # -----------------------------------------------------------------------
    # Step 1 — Freeze gate (must precede ALL test data access)
    # -----------------------------------------------------------------------
    verify_freeze_manifest(freeze_manifest, release_mode=release_mode)
    assert freeze_manifest is not None  # static narrowing

    # -----------------------------------------------------------------------
    # Step 2 — Prepare output layout
    # -----------------------------------------------------------------------
    ensure_run_layout(run_root)
    seeds: dict[str, Any] = seed_bundle if seed_bundle is not None else {
        "seed_tuple": list(run_config.seed_tuple)
    }

    # -----------------------------------------------------------------------
    # Step 3 — Validate inputs
    # -----------------------------------------------------------------------
    y_true = np.asarray(test_labels, dtype=np.int8).reshape(-1)
    row_ids = np.asarray(test_row_ids).reshape(-1)
    n_test = len(y_true)

    if len(row_ids) != n_test:
        raise ValueError(
            f"test_row_ids length {len(row_ids)} != test_labels length {n_test}"
        )
    if not model_predictions:
        raise ValueError("model_predictions must be non-empty")

    for spec in model_predictions:
        _validate_prediction_spec(spec, n_test)

    if rare_attack_mask is not None and len(rare_attack_mask) != n_test:
        raise ValueError(
            f"rare_attack_mask length {len(rare_attack_mask)} != n_test {n_test}"
        )
    if drift_subset_mask is not None and len(drift_subset_mask) != n_test:
        raise ValueError(
            f"drift_subset_mask length {len(drift_subset_mask)} != n_test {n_test}"
        )
    if attack_category_labels is not None and len(attack_category_labels) != n_test:
        raise ValueError(
            f"attack_category_labels length {len(attack_category_labels)} != n_test {n_test}"
        )

    # -----------------------------------------------------------------------
    # Step 4 — Locate linear-only baseline for correction/harm metrics
    # -----------------------------------------------------------------------
    linear_spec: ModelPredictionSpec | None = next(
        (s for s in model_predictions if s.model_kind == linear_model_kind), None
    )

    # -----------------------------------------------------------------------
    # Step 5 — Evaluate each model (inference only, no fitting)
    # -----------------------------------------------------------------------
    model_exports: dict[str, ModelTestExport] = {}

    for spec in model_predictions:
        frame = phase5_prediction_frame(
            model=spec.model_kind,
            split=_TEST_SPLIT,
            row_ids=row_ids,
            labels=y_true,
            score_log_odds=spec.score_log_odds,
            calibrated_probability=spec.calibrated_probability,
            threshold=spec.threshold,
            gate_invoked=spec.gate_invoked,
        )
        if spec.final_prediction is not None:
            frame = frame.copy()
            frame["prediction"] = _predictions_for_spec(spec)

        slug = _slug(spec.model_kind)
        parquet_path = run_root / "predictions" / f"phase10_{slug}_test.parquet"
        pred_export = export_phase5_predictions(
            parquet_path,
            frame,
            dataset=dataset,
            split=_TEST_SPLIT,
            seed_bundle=seeds,
            config_hash=run_config.model_config_hash,
            model_kind=spec.model_kind,
            extra_metadata={
                "phase": "phase10_final_test",
                "run_id": run_config.run_id,
                "dataset_hash": run_config.dataset_hash,
                "preprocessing_hash": run_config.preprocessing_hash,
                "encoder_checkpoint_hash": run_config.encoder_checkpoint_hash,
                "seed_tuple": list(run_config.seed_tuple),
            },
        )

        metrics = compute_model_metrics(
            y_true,
            spec,
            linear_spec,
            rare_attack_mask=rare_attack_mask,
            drift_subset_mask=drift_subset_mask,
            attack_category_labels=attack_category_labels,
        )

        metrics_path = run_root / "metrics" / f"phase10_{slug}_test.json"
        export_final_test_metrics(
            metrics_path,
            metrics,
            run_config=run_config,
            dataset=dataset,
            model_kind=spec.model_kind,
            seed_bundle=seeds,
        )

        model_exports[spec.model_kind] = ModelTestExport(
            model_kind=spec.model_kind,
            prediction_export=pred_export,
            metrics_path=metrics_path,
            metrics=metrics,
        )

    return FinalTestResult(
        run_root=run_root,
        run_config=run_config,
        dataset=dataset,
        model_exports=model_exports,
        freeze_manifest=freeze_manifest,
    )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _slug(name: str) -> str:
    """Return a filesystem-safe slug for *name*."""
    return name.lower().replace(" ", "_").replace("-", "_")
