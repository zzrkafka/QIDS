"""RBF-SVM classical head on q=4 embeddings."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import average_precision_score
from sklearn.svm import SVC

from idsq.calibration.log_odds import (
    clip_probabilities,
    log_odds_to_probabilities,
    probabilities_to_log_odds,
)
from idsq.calibration.platt import fit_platt_calibrator
from idsq.calibration.threshold import ThresholdSelection, select_f2_threshold

DEFAULT_C_GRID: tuple[float, ...] = (0.1, 1.0, 10.0, 100.0)
DEFAULT_GAMMA_GRID: tuple[str | float, ...] = ("scale", 0.1, 1.0, 10.0)


@dataclass(frozen=True)
class RbfSvmConfig:
    """Resolved RBF-SVM configuration."""

    c_grid: tuple[float, ...] = DEFAULT_C_GRID
    gamma_grid: tuple[str | float, ...] = DEFAULT_GAMMA_GRID
    class_weight: str = "balanced"
    kernel: str = "rbf"
    max_iter: int = -1
    calibration_method: str = "platt_on_decision_score"
    threshold_metric: str = "f2"


@dataclass(frozen=True)
class RbfSvmCandidate:
    """Validation-select score for one SVM candidate."""

    c: float
    gamma: str | float
    validation_select_auprc: float


@dataclass(frozen=True)
class FrozenRbfSvmHead:
    """Frozen RBF-SVM model, Platt calibrator, and threshold."""

    model: SVC
    selected_c: float
    selected_gamma: str | float
    candidates: tuple[RbfSvmCandidate, ...]
    calibrator: Any
    threshold: float
    threshold_selection: ThresholdSelection
    calibration_fit_rows: tuple[int, ...]
    threshold_selection_rows: tuple[int, ...]
    selection_rows: tuple[int, ...]
    config: RbfSvmConfig
    model_kind: str = "rbf_svm_full"


def fit_rbf_svm_head(
    X_train_model: np.ndarray,
    y_train_model: np.ndarray,
    X_validation_select: np.ndarray,
    y_validation_select: np.ndarray,
    X_validation_calibration_threshold: np.ndarray,
    y_validation_calibration_threshold: np.ndarray,
    *,
    validation_select_rows: np.ndarray | list[int] | None = None,
    validation_calibration_threshold_rows: np.ndarray | list[int] | None = None,
    config: RbfSvmConfig | None = None,
) -> FrozenRbfSvmHead:
    """Fit, select by validation_select AUPRC, Platt calibrate, and threshold."""
    cfg = config or RbfSvmConfig()
    X_train = as_q4_matrix(X_train_model, "X_train_model")
    y_train = as_binary_labels(y_train_model, "y_train_model")
    X_val = as_q4_matrix(X_validation_select, "X_validation_select")
    y_val = as_binary_labels(y_validation_select, "y_validation_select")
    X_cal = as_q4_matrix(X_validation_calibration_threshold, "X_validation_calibration_threshold")
    y_cal = as_binary_labels(y_validation_calibration_threshold, "y_validation_calibration_threshold")
    _check_aligned(X_train, y_train, "train_model")
    _check_aligned(X_val, y_val, "validation_select")
    _check_aligned(X_cal, y_cal, "validation_calibration_threshold")

    model, selected, candidates = _select_model(X_train, y_train, X_val, y_val, cfg)
    raw_cal = raw_decision_scores(model, X_cal)
    calibrator = fit_platt_calibrator(log_odds_to_probabilities(raw_cal), y_cal)
    cal_probs = clip_probabilities(calibrator.transform(log_odds_to_probabilities(raw_cal)))
    threshold = select_f2_threshold(cal_probs, y_cal)
    cal_rows = rows_tuple(validation_calibration_threshold_rows, X_cal.shape[0])
    return FrozenRbfSvmHead(
        model=model,
        selected_c=selected.c,
        selected_gamma=selected.gamma,
        candidates=candidates,
        calibrator=calibrator,
        threshold=float(threshold.threshold),
        threshold_selection=threshold,
        calibration_fit_rows=cal_rows,
        threshold_selection_rows=cal_rows,
        selection_rows=rows_tuple(validation_select_rows, X_val.shape[0]),
        config=cfg,
    )


def raw_decision_scores(model: SVC, X: np.ndarray) -> np.ndarray:
    """Return continuous RBF-SVM decision scores for q=4 embeddings."""
    arr = as_q4_matrix(X, "X")
    scores = np.asarray(model.decision_function(arr), dtype=np.float64).reshape(-1)
    if not np.all(np.isfinite(scores)):
        msg = "RBF-SVM decision scores contain NaN or inf values"
        raise ValueError(msg)
    return scores


def calibrated_probabilities(frozen: FrozenRbfSvmHead, X: np.ndarray) -> np.ndarray:
    """Apply the frozen Platt calibrator to RBF-SVM decision scores."""
    raw = raw_decision_scores(frozen.model, X)
    return clip_probabilities(frozen.calibrator.transform(log_odds_to_probabilities(raw)))


def calibrated_log_odds(frozen: FrozenRbfSvmHead, X: np.ndarray) -> np.ndarray:
    """Return final calibrated log-odds for the RBF-SVM full head."""
    return probabilities_to_log_odds(calibrated_probabilities(frozen, X))


def rbf_svm_config_payload(config: RbfSvmConfig) -> dict[str, Any]:
    """JSON-serializable representation for hashing and metadata."""
    return {
        "c_grid": list(config.c_grid),
        "gamma_grid": list(config.gamma_grid),
        "class_weight": config.class_weight,
        "kernel": config.kernel,
        "max_iter": config.max_iter,
        "calibration_method": config.calibration_method,
        "threshold_metric": config.threshold_metric,
    }


def as_q4_matrix(values: np.ndarray, name: str) -> np.ndarray:
    """Validate that a head consumes only q=6 embeddings."""
    arr = np.asarray(values, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != 6:
        msg = f"{name} must have shape [n, 6]"
        raise ValueError(msg)
    if not np.all(np.isfinite(arr)):
        msg = f"{name} contains NaN or inf values"
        raise ValueError(msg)
    return arr


def as_binary_labels(values: np.ndarray, name: str) -> np.ndarray:
    """Validate binary 0/1 labels with both classes present."""
    arr = np.asarray(values, dtype=np.int8).reshape(-1)
    unique = set(int(v) for v in np.unique(arr))
    if not unique.issubset({0, 1}) or len(unique) < 2:
        msg = f"{name} must contain both binary classes 0/1"
        raise ValueError(msg)
    return arr


def rows_tuple(rows: np.ndarray | list[int] | None, expected_n: int) -> tuple[int, ...]:
    """Return row metadata as an aligned tuple."""
    if rows is None:
        return tuple(range(expected_n))
    arr = np.asarray(rows, dtype=np.int64).reshape(-1)
    if arr.shape[0] != expected_n:
        msg = "row index metadata must align with split rows"
        raise ValueError(msg)
    return tuple(int(v) for v in arr.tolist())


def _select_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    config: RbfSvmConfig,
) -> tuple[SVC, RbfSvmCandidate, tuple[RbfSvmCandidate, ...]]:
    if not config.c_grid or not config.gamma_grid:
        msg = "RBF-SVM C and gamma grids must not be empty"
        raise ValueError(msg)
    fitted: list[tuple[SVC, RbfSvmCandidate]] = []
    for c in config.c_grid:
        for gamma in config.gamma_grid:
            model = SVC(
                C=float(c),
                gamma=gamma,
                kernel=config.kernel,
                class_weight=config.class_weight,
                probability=False,
                max_iter=config.max_iter,
                random_state=0,
            )
            with warnings.catch_warnings():
                warnings.filterwarnings("error", category=ConvergenceWarning)
                model.fit(X_train, y_train)
            score = raw_decision_scores(model, X_val)
            candidate = RbfSvmCandidate(
                c=float(c),
                gamma=gamma,
                validation_select_auprc=float(average_precision_score(y_val, score)),
            )
            fitted.append((model, candidate))
    best_model, best_candidate = max(fitted, key=lambda item: _candidate_sort_key(item[1]))
    return best_model, best_candidate, tuple(candidate for _, candidate in fitted)


def _candidate_sort_key(candidate: RbfSvmCandidate) -> tuple[float, float, str]:
    return (
        candidate.validation_select_auprc,
        -candidate.c,
        str(candidate.gamma),
    )


def _check_aligned(X: np.ndarray, y: np.ndarray, split: str) -> None:
    if X.shape[0] != y.shape[0]:
        msg = f"{split} embeddings and labels are not aligned"
        raise ValueError(msg)

