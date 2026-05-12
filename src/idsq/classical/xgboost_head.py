"""XGBoost classical head on q=4 embeddings."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score
from xgboost import XGBClassifier

from idsq.calibration.log_odds import clip_probabilities, probabilities_to_log_odds
from idsq.calibration.platt import fit_platt_calibrator
from idsq.calibration.threshold import ThresholdSelection, select_f2_threshold
from idsq.classical.rbf_svm import as_binary_labels, as_q4_matrix, rows_tuple

DEFAULT_N_ESTIMATORS_GRID: tuple[int, ...] = (100, 300, 500)
DEFAULT_MAX_DEPTH_GRID: tuple[int, ...] = (3, 6)
DEFAULT_LEARNING_RATE_GRID: tuple[float, ...] = (0.05, 0.1)


@dataclass(frozen=True)
class XGBoostHeadConfig:
    """Resolved XGBoost head configuration."""

    n_estimators_grid: tuple[int, ...] = DEFAULT_N_ESTIMATORS_GRID
    max_depth_grid: tuple[int, ...] = DEFAULT_MAX_DEPTH_GRID
    learning_rate_grid: tuple[float, ...] = DEFAULT_LEARNING_RATE_GRID
    objective: str = "binary:logistic"
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    early_stopping_rounds: int = 20
    xgboost_n_jobs: int = 1
    eval_metric: str = "logloss"
    tree_method: str = "hist"
    calibration_method: str = "platt_on_probability"
    threshold_metric: str = "f2"


@dataclass(frozen=True)
class XGBoostCandidate:
    """Validation-select score for one XGBoost candidate."""

    n_estimators: int
    max_depth: int
    learning_rate: float
    validation_select_auprc: float


@dataclass(frozen=True)
class FrozenXGBoostHead:
    """Frozen XGBoost model, Platt calibrator, and threshold."""

    model: XGBClassifier
    selected_n_estimators: int
    selected_max_depth: int
    selected_learning_rate: float
    scale_pos_weight: float
    candidates: tuple[XGBoostCandidate, ...]
    calibrator: Any
    threshold: float
    threshold_selection: ThresholdSelection
    calibration_fit_rows: tuple[int, ...]
    threshold_selection_rows: tuple[int, ...]
    selection_rows: tuple[int, ...]
    config: XGBoostHeadConfig
    model_kind: str = "xgboost_full"


def fit_xgboost_head(
    X_train_model: np.ndarray,
    y_train_model: np.ndarray,
    X_validation_select: np.ndarray,
    y_validation_select: np.ndarray,
    X_validation_calibration_threshold: np.ndarray,
    y_validation_calibration_threshold: np.ndarray,
    *,
    validation_select_rows: np.ndarray | list[int] | None = None,
    validation_calibration_threshold_rows: np.ndarray | list[int] | None = None,
    config: XGBoostHeadConfig | None = None,
) -> FrozenXGBoostHead:
    """Fit, select by validation_select AUPRC, Platt calibrate, and threshold."""
    cfg = config or XGBoostHeadConfig()
    X_train = as_q4_matrix(X_train_model, "X_train_model")
    y_train = as_binary_labels(y_train_model, "y_train_model")
    X_val = as_q4_matrix(X_validation_select, "X_validation_select")
    y_val = as_binary_labels(y_validation_select, "y_validation_select")
    X_cal = as_q4_matrix(X_validation_calibration_threshold, "X_validation_calibration_threshold")
    y_cal = as_binary_labels(y_validation_calibration_threshold, "y_validation_calibration_threshold")
    _check_aligned(X_train, y_train, "train_model")
    _check_aligned(X_val, y_val, "validation_select")
    _check_aligned(X_cal, y_cal, "validation_calibration_threshold")

    scale_pos_weight = _scale_pos_weight(y_train)
    model, selected, candidates = _select_model(
        X_train,
        y_train,
        X_val,
        y_val,
        cfg,
        scale_pos_weight=scale_pos_weight,
    )
    raw_cal = raw_probabilities(model, X_cal)
    calibrator = fit_platt_calibrator(raw_cal, y_cal)
    cal_probs = clip_probabilities(calibrator.transform(raw_cal))
    threshold = select_f2_threshold(cal_probs, y_cal)
    cal_rows = rows_tuple(validation_calibration_threshold_rows, X_cal.shape[0])
    return FrozenXGBoostHead(
        model=model,
        selected_n_estimators=selected.n_estimators,
        selected_max_depth=selected.max_depth,
        selected_learning_rate=selected.learning_rate,
        scale_pos_weight=scale_pos_weight,
        candidates=candidates,
        calibrator=calibrator,
        threshold=float(threshold.threshold),
        threshold_selection=threshold,
        calibration_fit_rows=cal_rows,
        threshold_selection_rows=cal_rows,
        selection_rows=rows_tuple(validation_select_rows, X_val.shape[0]),
        config=cfg,
    )


def raw_probabilities(model: XGBClassifier, X: np.ndarray) -> np.ndarray:
    """Return raw XGBoost positive-class probabilities for q=4 embeddings."""
    arr = as_q4_matrix(X, "X")
    probs = np.asarray(model.predict_proba(arr)[:, 1], dtype=np.float64).reshape(-1)
    return clip_probabilities(probs)


def calibrated_probabilities(frozen: FrozenXGBoostHead, X: np.ndarray) -> np.ndarray:
    """Apply the frozen Platt calibrator to XGBoost probabilities."""
    return clip_probabilities(frozen.calibrator.transform(raw_probabilities(frozen.model, X)))


def calibrated_log_odds(frozen: FrozenXGBoostHead, X: np.ndarray) -> np.ndarray:
    """Return final calibrated log-odds for the XGBoost full head."""
    return probabilities_to_log_odds(calibrated_probabilities(frozen, X))


def xgboost_config_payload(config: XGBoostHeadConfig) -> dict[str, Any]:
    """JSON-serializable representation for hashing and metadata."""
    return {
        "n_estimators_grid": list(config.n_estimators_grid),
        "max_depth_grid": list(config.max_depth_grid),
        "learning_rate_grid": list(config.learning_rate_grid),
        "objective": config.objective,
        "subsample": config.subsample,
        "colsample_bytree": config.colsample_bytree,
        "early_stopping_rounds": config.early_stopping_rounds,
        "xgboost_n_jobs": config.xgboost_n_jobs,
        "eval_metric": config.eval_metric,
        "tree_method": config.tree_method,
        "calibration_method": config.calibration_method,
        "threshold_metric": config.threshold_metric,
    }


def _select_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    config: XGBoostHeadConfig,
    *,
    scale_pos_weight: float,
) -> tuple[XGBClassifier, XGBoostCandidate, tuple[XGBoostCandidate, ...]]:
    if not config.n_estimators_grid or not config.max_depth_grid or not config.learning_rate_grid:
        msg = "XGBoost grids must not be empty"
        raise ValueError(msg)
    fitted: list[tuple[XGBClassifier, XGBoostCandidate]] = []
    for n_estimators in config.n_estimators_grid:
        for max_depth in config.max_depth_grid:
            for learning_rate in config.learning_rate_grid:
                model = XGBClassifier(
                    objective=config.objective,
                    n_estimators=int(n_estimators),
                    max_depth=int(max_depth),
                    learning_rate=float(learning_rate),
                    subsample=float(config.subsample),
                    colsample_bytree=float(config.colsample_bytree),
                    scale_pos_weight=scale_pos_weight,
                    early_stopping_rounds=int(config.early_stopping_rounds),
                    n_jobs=int(config.xgboost_n_jobs),
                    random_state=0,
                    eval_metric=config.eval_metric,
                    tree_method=config.tree_method,
                )
                model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
                score = raw_probabilities(model, X_val)
                candidate = XGBoostCandidate(
                    n_estimators=int(n_estimators),
                    max_depth=int(max_depth),
                    learning_rate=float(learning_rate),
                    validation_select_auprc=float(average_precision_score(y_val, score)),
                )
                fitted.append((model, candidate))
    best_model, best_candidate = max(
        fitted,
        key=lambda item: (
            item[1].validation_select_auprc,
            -item[1].n_estimators,
            -item[1].max_depth,
            -item[1].learning_rate,
        ),
    )
    return best_model, best_candidate, tuple(candidate for _, candidate in fitted)


def _scale_pos_weight(y_train: np.ndarray) -> float:
    pos = int(np.sum(y_train == 1))
    neg = int(np.sum(y_train == 0))
    if pos == 0 or neg == 0:
        msg = "train_model labels must contain both classes"
        raise ValueError(msg)
    return float(neg) / float(pos)


def _check_aligned(X: np.ndarray, y: np.ndarray, split: str) -> None:
    if X.shape[0] != y.shape[0]:
        msg = f"{split} embeddings and labels are not aligned"
        raise ValueError(msg)

