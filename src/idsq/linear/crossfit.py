"""Cross-fitted TRAIN-ONLY linear margins."""

from __future__ import annotations

import json
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from idsq.calibration.log_odds import (
    CalibrationError,
    clip_probabilities,
    log_odds_to_probabilities,
    probabilities_to_log_odds,
)
from idsq.calibration.platt import fit_platt_calibrator
from idsq.linear.train import LinearTrainingConfig, raw_decision_scores


@dataclass(frozen=True)
class CrossFitConfig:
    """Resolved cross-fit settings for train_model margin estimation."""

    n_splits: int = 5
    random_state: int = 0


@dataclass(frozen=True)
class CrossFitFoldAudit:
    """Rows used by one cross-fit fold."""

    fold: int
    train_rows: tuple[Any, ...]
    heldout_rows: tuple[Any, ...]
    calibration_fit_rows: tuple[Any, ...]
    used_platt_calibration: bool
    fallback_reason: str | None


@dataclass(frozen=True)
class CrossFitMarginResult:
    """OOF score table plus fold isolation metadata."""

    frame: pd.DataFrame
    folds: tuple[CrossFitFoldAudit, ...]
    tau_linear: float


@dataclass(frozen=True)
class CrossFitExport:
    """Locations and in-memory table for the cross-fit TRAIN-ONLY export."""

    parquet_path: Path
    sidecar_path: Path
    frame: pd.DataFrame
    folds: tuple[CrossFitFoldAudit, ...]


def crossfit_margin_frame(
    embeddings: np.ndarray,
    labels: Sequence[int] | np.ndarray,
    *,
    row_ids: Sequence[Any] | np.ndarray,
    tau_linear: float,
    selected_c: float,
    linear_config: LinearTrainingConfig | None = None,
    crossfit_config: CrossFitConfig | None = None,
) -> CrossFitMarginResult:
    """
    Estimate out-of-fold train_model margins with stratified 5-fold isolation.

    Fold-local Platt calibrators are fit only on the fold training rows. If a
    fold calibrator is unstable, the held-out raw decision scores are converted
    directly with the logistic link.
    """
    cfg = linear_config or LinearTrainingConfig()
    x = _as_q4_matrix(embeddings)
    y = _as_binary_labels(labels)
    rows = np.asarray(row_ids).reshape(-1)
    _check_aligned(x, y, rows)
    tau = _validate_tau(tau_linear)
    cf_cfg = crossfit_config or CrossFitConfig()
    _validate_crossfit_feasible(y, cf_cfg.n_splits)

    probabilities = np.full(x.shape[0], np.nan, dtype=np.float64)
    logits = np.full(x.shape[0], np.nan, dtype=np.float64)
    raw_logits = np.full(x.shape[0], np.nan, dtype=np.float64)
    fold_ids = np.full(x.shape[0], -1, dtype=np.int16)
    fallback_flags = np.zeros(x.shape[0], dtype=bool)
    fallback_reasons: list[str | None] = [None] * x.shape[0]
    audits: list[CrossFitFoldAudit] = []

    splitter = StratifiedKFold(
        n_splits=cf_cfg.n_splits,
        shuffle=True,
        random_state=cf_cfg.random_state,
    )
    for fold, (train_idx, heldout_idx) in enumerate(splitter.split(x, y)):
        model = _fit_fold_model(x[train_idx], y[train_idx], selected_c=selected_c, config=cfg)
        raw_train = raw_decision_scores(model, x[train_idx])
        raw_heldout = raw_decision_scores(model, x[heldout_idx])

        try:
            calibrator = fit_platt_calibrator(log_odds_to_probabilities(raw_train), y[train_idx])
            heldout_probability = clip_probabilities(
                calibrator.transform(log_odds_to_probabilities(raw_heldout))
            )
            used_platt = True
            fallback_reason = None
        except CalibrationError as exc:
            heldout_probability = log_odds_to_probabilities(raw_heldout)
            used_platt = False
            fallback_reason = str(exc)

        probabilities[heldout_idx] = heldout_probability
        logits[heldout_idx] = probabilities_to_log_odds(heldout_probability)
        raw_logits[heldout_idx] = raw_heldout
        fold_ids[heldout_idx] = fold
        fallback_flags[heldout_idx] = not used_platt
        for idx in heldout_idx:
            fallback_reasons[int(idx)] = fallback_reason

        audits.append(
            CrossFitFoldAudit(
                fold=fold,
                train_rows=tuple(rows[train_idx].tolist()),
                heldout_rows=tuple(rows[heldout_idx].tolist()),
                calibration_fit_rows=tuple(rows[train_idx].tolist()),
                used_platt_calibration=used_platt,
                fallback_reason=fallback_reason,
            )
        )

    _assert_complete_oof(probabilities, fold_ids)
    frame = pd.DataFrame(
        {
            "row_id": rows.tolist(),
            "split": "train_model",
            "y_true": y,
            "crossfit_fold": fold_ids,
            "linear_oof_raw_logit": raw_logits,
            "linear_oof_logit": logits,
            "linear_oof_probability": probabilities,
            "crossfit_calibration_fallback": fallback_flags,
            "crossfit_fallback_reason": fallback_reasons,
            "tau_linear": tau,
            "margin_oof_probability": np.abs(probabilities - tau),
        }
    )
    return CrossFitMarginResult(frame=frame, folds=tuple(audits), tau_linear=tau)


def export_crossfit_margins(
    path: Path,
    result: CrossFitMarginResult,
    *,
    dataset: str,
    seed_bundle: Mapping[str, Any],
    config_hash: str,
    code_version: Mapping[str, Any] | None = None,
) -> CrossFitExport:
    """Write TRAIN-ONLY OOF margins as pyarrow-backed Parquet plus JSON metadata."""
    frame = result.frame
    _validate_export_frame(frame)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, engine="pyarrow", index=False)
    sidecar_path = path.with_suffix(".json")
    sidecar_path.write_text(
        json.dumps(
            crossfit_sidecar_payload(
                result,
                dataset=dataset,
                seed_bundle=seed_bundle,
                config_hash=config_hash,
                code_version=code_version,
            ),
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    return CrossFitExport(
        parquet_path=path,
        sidecar_path=sidecar_path,
        frame=frame,
        folds=result.folds,
    )


def crossfit_sidecar_payload(
    result: CrossFitMarginResult,
    *,
    dataset: str,
    seed_bundle: Mapping[str, Any],
    config_hash: str,
    code_version: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Metadata sidecar for TRAIN-ONLY cross-fit margin artifacts."""
    frame = result.frame
    _validate_export_frame(frame)
    return {
        "dataset": dataset,
        "split": "train_model",
        "train_only": True,
        "hard_slice_definition_allowed": False,
        "seed_bundle": dict(seed_bundle),
        "config_hash": config_hash,
        "code_version": dict(code_version or {}),
        "n_rows": int(len(frame)),
        "row_ids": frame["row_id"].tolist(),
        "tau_linear": float(result.tau_linear),
        "prediction_columns": [
            "row_id",
            "split",
            "y_true",
            "crossfit_fold",
            "linear_oof_raw_logit",
            "linear_oof_logit",
            "linear_oof_probability",
            "crossfit_calibration_fallback",
            "crossfit_fallback_reason",
            "tau_linear",
            "margin_oof_probability",
        ],
        "folds": [
            {
                "fold": audit.fold,
                "train_rows": list(audit.train_rows),
                "heldout_rows": list(audit.heldout_rows),
                "calibration_fit_rows": list(audit.calibration_fit_rows),
                "used_platt_calibration": audit.used_platt_calibration,
                "fallback_reason": audit.fallback_reason,
            }
            for audit in result.folds
        ],
    }


def _fit_fold_model(
    x_train: np.ndarray,
    y_train: np.ndarray,
    *,
    selected_c: float,
    config: LinearTrainingConfig,
) -> LogisticRegression:
    model = LogisticRegression(
        C=float(selected_c),
        penalty=config.penalty,
        solver=config.solver,
        max_iter=config.max_iter,
        class_weight=config.class_weight,
        n_jobs=config.sklearn_n_jobs,
        random_state=0,
    )
    with warnings.catch_warnings():
        warnings.filterwarnings("error", category=ConvergenceWarning)
        model.fit(x_train, y_train)
    return model


def _as_q4_matrix(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] < 1:
        msg = "embeddings must be a 2D embedding matrix with at least 1 dimension"
        raise ValueError(msg)
    if not np.all(np.isfinite(arr)):
        msg = "embeddings contain NaN or inf values"
        raise ValueError(msg)
    return arr


def _as_binary_labels(values: Sequence[int] | np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.int8).reshape(-1)
    unique = set(int(v) for v in np.unique(arr))
    if not unique.issubset({0, 1}) or len(unique) < 2:
        msg = "labels must contain both binary classes 0/1"
        raise ValueError(msg)
    return arr


def _check_aligned(x: np.ndarray, y: np.ndarray, rows: np.ndarray) -> None:
    if x.shape[0] != y.shape[0] or x.shape[0] != rows.shape[0]:
        msg = "embeddings, labels, and row_ids must have the same length"
        raise ValueError(msg)
    if pd.Series(rows).duplicated().any():
        msg = "row_ids must be unique for OOF margin export"
        raise ValueError(msg)


def _validate_tau(tau_linear: float) -> float:
    tau = float(tau_linear)
    if not np.isfinite(tau) or tau < 0.0 or tau > 1.0:
        msg = "tau_linear must be a finite probability threshold in [0, 1]"
        raise ValueError(msg)
    return tau


def _validate_crossfit_feasible(y: np.ndarray, n_splits: int) -> None:
    if n_splits != 5:
        msg = "Protocol v3.1 requires stratified 5-fold cross-fitting"
        raise ValueError(msg)
    _, counts = np.unique(y, return_counts=True)
    if int(np.min(counts)) < n_splits:
        msg = "train_model labels need at least 5 rows per class for stratified 5-fold cross-fit"
        raise ValueError(msg)


def _assert_complete_oof(probabilities: np.ndarray, fold_ids: np.ndarray) -> None:
    if np.any(fold_ids < 0) or not np.all(np.isfinite(probabilities)):
        msg = "Every train_model row must receive exactly one OOF score"
        raise RuntimeError(msg)


def _validate_export_frame(frame: pd.DataFrame) -> None:
    required = {
        "row_id",
        "split",
        "y_true",
        "crossfit_fold",
        "linear_oof_raw_logit",
        "linear_oof_logit",
        "linear_oof_probability",
        "crossfit_calibration_fallback",
        "crossfit_fallback_reason",
        "tau_linear",
        "margin_oof_probability",
    }
    missing = required - set(frame.columns)
    if missing:
        msg = f"crossfit frame missing columns: {sorted(missing)}"
        raise ValueError(msg)
    if set(frame["split"].unique()) != {"train_model"}:
        msg = "crossfit margins are TRAIN-ONLY and must be exported for train_model only"
        raise ValueError(msg)

