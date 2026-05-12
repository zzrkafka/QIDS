"""Train and freeze the Phase 2 linear IDS baseline on q=4 embeddings."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.svm import LinearSVC

from idsq.calibration.log_odds import (
    CalibrationError,
    clip_probabilities,
    log_odds_to_probabilities,
    probabilities_to_log_odds,
)
from idsq.calibration.platt import fit_platt_calibrator
from idsq.calibration.threshold import (
    ThresholdSelection,
    select_f2_threshold,
    select_threshold_by_metric,
)


DEFAULT_C_GRID: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0, 100.0)


@dataclass(frozen=True)
class LinearTrainingConfig:
    """Resolved Phase 2 linear model configuration.

    Notes
    -----
    ``class_weight`` & ``threshold_metric`` jointly control how the linear
    IDS trades precision for recall:

    * ``class_weight='balanced'`` + ``threshold_metric='f2'`` (legacy v3.1)
      → recall-favouring; small attack-only minorities recovered at the
      cost of more false attack alarms.
    * ``class_weight=None`` (or a custom dict) + ``threshold_metric='f1'``
      → precision-favouring; the linear head's positive predictions are
      tighter and the quantum head sees a larger fraction of attack-
      candidate boundary cases through the gate.
    * ``threshold_metric='f0.5'`` → strongly precision-favouring.
    """

    c_grid: tuple[float, ...] = DEFAULT_C_GRID
    penalty: str = "l2"
    solver: str = "lbfgs"
    max_iter: int = 5000
    class_weight: Any = "balanced"
    sklearn_n_jobs: int = 1
    calibration_method: str = "platt_on_decision_score"
    threshold_metric: str = "f2"
    fallback_model: str = "linear_svc"


@dataclass(frozen=True)
class LinearCandidate:
    """Validation-select score for one logistic C candidate."""

    c: float
    validation_select_auprc: float


@dataclass(frozen=True)
class FrozenLinearIDS:
    """Frozen linear model, calibrator, and decision threshold."""

    model: LogisticRegression | LinearSVC
    model_kind: str
    selected_c: float
    candidates: tuple[LinearCandidate, ...]
    calibrator: Any
    tau_linear: float
    threshold_selection: ThresholdSelection
    config: LinearTrainingConfig
    calibration_fit_rows: tuple[int, ...]
    threshold_selection_rows: tuple[int, ...]
    selection_rows: tuple[int, ...]


def fit_linear_ids(
    X_train_model: np.ndarray,
    y_train_model: np.ndarray,
    X_validation_select: np.ndarray,
    y_validation_select: np.ndarray,
    X_validation_calibration_threshold: np.ndarray,
    y_validation_calibration_threshold: np.ndarray,
    *,
    validation_select_rows: np.ndarray | list[int] | None = None,
    validation_calibration_threshold_rows: np.ndarray | list[int] | None = None,
    config: LinearTrainingConfig | None = None,
) -> FrozenLinearIDS:
    """
    Fit logistic regression on ``train_model`` and freeze calibration/threshold.

    Model choice uses only ``validation_select`` AUPRC.  Calibration and
    threshold selection use only ``validation_calibration_threshold`` rows.
    """
    cfg = config or LinearTrainingConfig()
    X_train = _as_q4_matrix(X_train_model, "X_train_model")
    y_train = _as_binary_labels(y_train_model, "y_train_model")
    X_val = _as_q4_matrix(X_validation_select, "X_validation_select")
    y_val = _as_binary_labels(y_validation_select, "y_validation_select")
    X_cal = _as_q4_matrix(
        X_validation_calibration_threshold,
        "X_validation_calibration_threshold",
    )
    y_cal = _as_binary_labels(
        y_validation_calibration_threshold,
        "y_validation_calibration_threshold",
    )
    _check_aligned(X_train, y_train, "train_model")
    _check_aligned(X_val, y_val, "validation_select")
    _check_aligned(X_cal, y_cal, "validation_calibration_threshold")

    model, selected_c, candidates = _select_logistic_model(X_train, y_train, X_val, y_val, cfg)
    selection_rows = _rows_tuple(validation_select_rows, X_val.shape[0])
    cal_rows = _rows_tuple(validation_calibration_threshold_rows, X_cal.shape[0])

    try:
        return _freeze_with_calibration(
            model,
            "logistic_regression",
            selected_c,
            candidates,
            X_cal,
            y_cal,
            config=cfg,
            selection_rows=selection_rows,
            calibration_rows=cal_rows,
        )
    except CalibrationError:
        fallback = fit_linear_svc(X_train, y_train, c=selected_c, config=cfg)
        return _freeze_with_calibration(
            fallback,
            "linear_svc_fallback",
            selected_c,
            candidates,
            X_cal,
            y_cal,
            config=cfg,
            selection_rows=selection_rows,
            calibration_rows=cal_rows,
        )


def raw_decision_scores(model: LogisticRegression | LinearSVC, X: np.ndarray) -> np.ndarray:
    """Return continuous linear decision scores for q=4 embeddings."""
    arr = _as_q4_matrix(X, "X")
    scores = np.asarray(model.decision_function(arr), dtype=np.float64)
    if scores.ndim != 1:
        msg = f"Expected 1D decision scores, got shape {scores.shape}"
        raise ValueError(msg)
    if not np.all(np.isfinite(scores)):
        msg = "Linear decision scores contain NaN or inf values"
        raise CalibrationError(msg)
    return scores


def calibrated_probabilities(frozen: FrozenLinearIDS, X: np.ndarray) -> np.ndarray:
    """Apply the frozen calibrator to raw decision scores."""
    raw = raw_decision_scores(frozen.model, X)
    return frozen.calibrator.transform(log_odds_to_probabilities(raw))


def calibrated_log_odds(frozen: FrozenLinearIDS, X: np.ndarray) -> np.ndarray:
    """Return calibrated log-odds for the positive class."""
    return probabilities_to_log_odds(calibrated_probabilities(frozen, X))


def linear_config_payload(config: LinearTrainingConfig) -> dict[str, Any]:
    """JSON-serializable representation for config hashing/metadata."""
    return {
        "c_grid": list(config.c_grid),
        "penalty": config.penalty,
        "solver": config.solver,
        "max_iter": config.max_iter,
        "class_weight": config.class_weight,
        "sklearn_n_jobs": config.sklearn_n_jobs,
        "calibration_method": config.calibration_method,
        "threshold_metric": config.threshold_metric,
        "fallback_model": config.fallback_model,
    }


def fit_linear_svc(
    X_train_model: np.ndarray,
    y_train_model: np.ndarray,
    *,
    c: float,
    config: LinearTrainingConfig | None = None,
) -> LinearSVC:
    """Scaffold fallback used only if logistic score calibration fails."""
    cfg = config or LinearTrainingConfig()
    model = LinearSVC(
        C=float(c),
        penalty="l2",
        loss="squared_hinge",
        max_iter=cfg.max_iter,
        class_weight=cfg.class_weight,
        dual="auto",
        random_state=0,
    )
    with warnings.catch_warnings():
        warnings.filterwarnings("error", category=ConvergenceWarning)
        model.fit(_as_q4_matrix(X_train_model, "X_train_model"), _as_binary_labels(y_train_model, "y_train_model"))
    return model


def _select_logistic_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    config: LinearTrainingConfig,
) -> tuple[LogisticRegression, float, tuple[LinearCandidate, ...]]:
    if not config.c_grid:
        msg = "LinearTrainingConfig.c_grid must not be empty"
        raise ValueError(msg)

    fitted: list[tuple[LogisticRegression, LinearCandidate]] = []
    for c in config.c_grid:
        model = LogisticRegression(
            C=float(c),
            penalty=config.penalty,
            solver=config.solver,
            max_iter=config.max_iter,
            class_weight=config.class_weight,
            n_jobs=config.sklearn_n_jobs,
            random_state=0,
        )
        with warnings.catch_warnings():
            warnings.filterwarnings("error", category=ConvergenceWarning)
            model.fit(X_train, y_train)
        score = raw_decision_scores(model, X_val)
        auprc = float(average_precision_score(y_val, score))
        fitted.append((model, LinearCandidate(c=float(c), validation_select_auprc=auprc)))

    best_model, best_candidate = max(
        fitted,
        key=lambda item: (item[1].validation_select_auprc, -item[1].c),
    )
    return best_model, best_candidate.c, tuple(candidate for _, candidate in fitted)


def _freeze_with_calibration(
    model: LogisticRegression | LinearSVC,
    model_kind: str,
    selected_c: float,
    candidates: tuple[LinearCandidate, ...],
    X_cal: np.ndarray,
    y_cal: np.ndarray,
    *,
    config: LinearTrainingConfig,
    selection_rows: tuple[int, ...],
    calibration_rows: tuple[int, ...],
) -> FrozenLinearIDS:
    raw_cal = raw_decision_scores(model, X_cal)
    calibrator = fit_platt_calibrator(log_odds_to_probabilities(raw_cal), y_cal)
    calibrated_cal = clip_probabilities(calibrator.transform(log_odds_to_probabilities(raw_cal)))
    threshold = select_threshold_by_metric(
        calibrated_cal, y_cal, metric=config.threshold_metric
    )
    return FrozenLinearIDS(
        model=model,
        model_kind=model_kind,
        selected_c=float(selected_c),
        candidates=candidates,
        calibrator=calibrator,
        tau_linear=float(threshold.threshold),
        threshold_selection=threshold,
        config=config,
        calibration_fit_rows=calibration_rows,
        threshold_selection_rows=calibration_rows,
        selection_rows=selection_rows,
    )


def _as_q4_matrix(values: np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] < 1:
        msg = f"{name} must be a 2D embedding matrix with at least 1 dimension"
        raise ValueError(msg)
    if not np.all(np.isfinite(arr)):
        msg = f"{name} contains NaN or inf values"
        raise ValueError(msg)
    return arr


def _as_binary_labels(values: np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.int8)
    if arr.ndim != 1:
        msg = f"{name} must be a 1D label array"
        raise ValueError(msg)
    unique = set(int(v) for v in np.unique(arr))
    if not unique.issubset({0, 1}):
        msg = f"{name} must contain binary labels 0/1"
        raise ValueError(msg)
    if len(unique) < 2:
        msg = f"{name} must contain both classes"
        raise ValueError(msg)
    return arr


def _check_aligned(X: np.ndarray, y: np.ndarray, split: str) -> None:
    if X.shape[0] != y.shape[0]:
        msg = f"{split} embeddings and labels are not aligned"
        raise ValueError(msg)


def _rows_tuple(rows: np.ndarray | list[int] | None, expected_n: int) -> tuple[int, ...]:
    if rows is None:
        return tuple(range(expected_n))
    arr = np.asarray(rows, dtype=np.int64).reshape(-1)
    if arr.shape[0] != expected_n:
        msg = "row index metadata must align with split rows"
        raise ValueError(msg)
    return tuple(int(v) for v in arr.tolist())

