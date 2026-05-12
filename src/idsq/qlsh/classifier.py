"""Logistic-regression classifier head for rectangular QLSH features."""

from __future__ import annotations

import warnings
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler

from idsq.calibration.log_odds import (
    clip_probabilities,
    log_odds_to_probabilities,
    probabilities_to_log_odds,
)
from idsq.calibration.platt import fit_platt_calibrator
from idsq.calibration.threshold import ThresholdSelection, select_f2_threshold


DEFAULT_C_GRID: tuple[float, ...] = (0.1, 1.0, 10.0)


@dataclass(frozen=True)
class QLSHSubsampleConfig:
    """TRAIN-ONLY classifier subsample configuration."""

    main_size: int = 8000
    sensitivity_sizes: tuple[int, ...] = (4000, 8000, 16000)
    seed: int = 1337


@dataclass(frozen=True)
class QLSHClassifierConfig:
    """Resolved QLSH logistic-regression configuration."""

    c_grid: tuple[float, ...] = DEFAULT_C_GRID
    class_weight: str = "balanced"
    solver: str = "lbfgs"
    penalty: str = "l2"
    max_iter: int = 5000
    standardize: bool = True
    calibration_method: str = "platt_on_decision_score"
    threshold_metric: str = "f2"


@dataclass(frozen=True)
class QLSHSubsample:
    """Selected train_model rows for fitting the QLSH classifier."""

    positions: np.ndarray
    row_ids: np.ndarray
    labels: np.ndarray
    categories: np.ndarray
    split: str
    requested_size: int
    seed: int


@dataclass(frozen=True)
class QLSHClassifierCandidate:
    """Validation-select score for one C candidate."""

    c: float
    validation_select_auprc: float
    converged: bool
    n_iter: int


@dataclass(frozen=True)
class FrozenQLSHClassifier:
    """Frozen QLSH classifier, optional scaler, Platt calibrator, and threshold."""

    model: LogisticRegression
    scaler: StandardScaler | None
    selected_c: float
    candidates: tuple[QLSHClassifierCandidate, ...]
    calibrator: Any
    threshold: float
    threshold_selection: ThresholdSelection
    train_rows: tuple[int, ...]
    standardizer_fit_rows: tuple[int, ...]
    selection_rows: tuple[int, ...]
    calibration_fit_rows: tuple[int, ...]
    threshold_selection_rows: tuple[int, ...]
    subsample: QLSHSubsample
    config: QLSHClassifierConfig
    model_kind: str = "qlsh_logistic_regression"


def select_classifier_subsample(
    y_train_model: Sequence[int] | np.ndarray,
    row_ids: Sequence[Any] | np.ndarray,
    *,
    categories: Sequence[Any] | np.ndarray | None = None,
    split: str = "train_model",
    config: QLSHSubsampleConfig | None = None,
) -> QLSHSubsample:
    """Select a class-balanced TRAIN-ONLY classifier subsample."""

    cfg = config or QLSHSubsampleConfig()
    if split != "train_model":
        msg = "QLSH classifier subsample may only use train_model"
        raise ValueError(msg)
    y = _as_binary_labels(y_train_model, "y_train_model")
    rows = np.asarray(row_ids).reshape(-1)
    if rows.shape[0] != y.shape[0]:
        msg = "row_ids must align with train_model labels"
        raise ValueError(msg)
    cats = (
        np.asarray(categories, dtype=object).reshape(-1)
        if categories is not None
        else np.full(y.shape[0], "", dtype=object)
    )
    if cats.shape[0] != y.shape[0]:
        msg = "categories must align with train_model labels"
        raise ValueError(msg)
    if cfg.main_size <= 0:
        msg = "main_size must be positive"
        raise ValueError(msg)

    rng = np.random.default_rng(cfg.seed)
    normal = np.flatnonzero(y == 0)
    attack = np.flatnonzero(y == 1)
    target_each = min(cfg.main_size // 2, normal.shape[0], attack.shape[0])
    if target_each == 0:
        msg = "classifier subsample requires both classes in train_model"
        raise ValueError(msg)
    normal_sel = _sample_positions(normal, target_each, rng, rows)
    attack_sel = _sample_attacks_by_category(attack, cats[attack], target_each, rng, rows)
    positions = np.concatenate([normal_sel, attack_sel])
    positions = positions[_stable_row_order(rows[positions])]
    return QLSHSubsample(
        positions=positions.astype(np.int64, copy=False),
        row_ids=rows[positions],
        labels=y[positions],
        categories=cats[positions],
        split=split,
        requested_size=int(cfg.main_size),
        seed=int(cfg.seed),
    )


def fit_qlsh_classifier(
    Z_train_model: np.ndarray,
    y_train_model: np.ndarray,
    Z_validation_select: np.ndarray,
    y_validation_select: np.ndarray,
    Z_validation_calibration_threshold: np.ndarray,
    y_validation_calibration_threshold: np.ndarray,
    *,
    train_rows: Sequence[int] | np.ndarray | None = None,
    validation_select_rows: Sequence[int] | np.ndarray | None = None,
    validation_calibration_threshold_rows: Sequence[int] | np.ndarray | None = None,
    categories_train_model: Sequence[Any] | np.ndarray | None = None,
    classifier_config: QLSHClassifierConfig | None = None,
    subsample_config: QLSHSubsampleConfig | None = None,
) -> FrozenQLSHClassifier:
    """Fit, select by validation_select AUPRC, Platt calibrate, and threshold."""

    cfg = classifier_config or QLSHClassifierConfig()
    Z_train = _as_feature_matrix(Z_train_model, "Z_train_model")
    y_train = _as_binary_labels(y_train_model, "y_train_model")
    Z_val = _as_feature_matrix(Z_validation_select, "Z_validation_select")
    y_val = _as_binary_labels(y_validation_select, "y_validation_select")
    Z_cal = _as_feature_matrix(Z_validation_calibration_threshold, "Z_validation_calibration_threshold")
    y_cal = _as_binary_labels(y_validation_calibration_threshold, "y_validation_calibration_threshold")
    _check_feature_alignment(Z_train, y_train, "train_model")
    _check_feature_alignment(Z_val, y_val, "validation_select")
    _check_feature_alignment(Z_cal, y_cal, "validation_calibration_threshold")
    if Z_train.shape[1] != Z_val.shape[1] or Z_train.shape[1] != Z_cal.shape[1]:
        msg = "QLSH feature matrices must share the same reference dimension M"
        raise ValueError(msg)

    rows_train = _rows_tuple(train_rows, Z_train.shape[0])
    subsample = select_classifier_subsample(
        y_train,
        np.asarray(rows_train, dtype=np.int64),
        categories=categories_train_model,
        config=subsample_config,
    )
    scaler = StandardScaler() if cfg.standardize else None
    Z_fit = Z_train[subsample.positions]
    if scaler is not None:
        scaler.fit(Z_fit)
        Z_fit = scaler.transform(Z_fit)
        Z_val_eval = scaler.transform(Z_val)
        Z_cal_eval = scaler.transform(Z_cal)
    else:
        Z_val_eval = Z_val
        Z_cal_eval = Z_cal

    model, selected, candidates = _select_model(Z_fit, y_train[subsample.positions], Z_val_eval, y_val, cfg)
    raw_cal = raw_decision_scores(model, Z_cal_eval)
    calibrator = fit_platt_calibrator(log_odds_to_probabilities(raw_cal), y_cal)
    cal_probs = clip_probabilities(calibrator.transform(log_odds_to_probabilities(raw_cal)))
    threshold = select_f2_threshold(cal_probs, y_cal)
    cal_rows = _rows_tuple(validation_calibration_threshold_rows, Z_cal.shape[0])
    return FrozenQLSHClassifier(
        model=model,
        scaler=scaler,
        selected_c=selected.c,
        candidates=candidates,
        calibrator=calibrator,
        threshold=float(threshold.threshold),
        threshold_selection=threshold,
        train_rows=tuple(int(rows_train[int(pos)]) for pos in subsample.positions.tolist()),
        standardizer_fit_rows=tuple(int(rows_train[int(pos)]) for pos in subsample.positions.tolist()),
        selection_rows=_rows_tuple(validation_select_rows, Z_val.shape[0]),
        calibration_fit_rows=cal_rows,
        threshold_selection_rows=cal_rows,
        subsample=subsample,
        config=cfg,
    )


def raw_decision_scores(frozen_or_model: FrozenQLSHClassifier | LogisticRegression, Z: np.ndarray) -> np.ndarray:
    """Return continuous QLSH LR decision scores."""

    if isinstance(frozen_or_model, FrozenQLSHClassifier):
        arr = transform_qlsh_features(frozen_or_model, Z)
        model = frozen_or_model.model
    else:
        arr = _as_feature_matrix(Z, "Z")
        model = frozen_or_model
    scores = np.asarray(model.decision_function(arr), dtype=np.float64).reshape(-1)
    if not np.all(np.isfinite(scores)):
        msg = "QLSH decision scores contain NaN or inf values"
        raise ValueError(msg)
    return scores


def transform_qlsh_features(frozen: FrozenQLSHClassifier, Z: np.ndarray) -> np.ndarray:
    """Apply the frozen standardizer if present."""

    arr = _as_feature_matrix(Z, "Z")
    if frozen.scaler is None:
        return arr
    return frozen.scaler.transform(arr)


def calibrated_probabilities(frozen: FrozenQLSHClassifier, Z: np.ndarray) -> np.ndarray:
    """Apply frozen Platt calibration to QLSH decision scores."""

    raw = raw_decision_scores(frozen, Z)
    return clip_probabilities(frozen.calibrator.transform(log_odds_to_probabilities(raw)))


def calibrated_log_odds(frozen: FrozenQLSHClassifier, Z: np.ndarray) -> np.ndarray:
    """Return calibrated log-odds for the QLSH full head."""

    return probabilities_to_log_odds(calibrated_probabilities(frozen, Z))


def classifier_convergence_diagnostics(frozen: FrozenQLSHClassifier) -> dict[str, Any]:
    """Return convergence diagnostics for all selected C candidates."""

    return {
        "selected_c": float(frozen.selected_c),
        "selected_converged": bool(max(frozen.candidates, key=lambda c: (c.validation_select_auprc, -c.c)).converged),
        "candidates": [
            {
                "C": float(candidate.c),
                "validation_select_auprc": float(candidate.validation_select_auprc),
                "converged": bool(candidate.converged),
                "n_iter": int(candidate.n_iter),
            }
            for candidate in frozen.candidates
        ],
    }


def qlsh_classifier_config_payload(config: QLSHClassifierConfig) -> dict[str, Any]:
    """JSON-serializable classifier config."""

    return {
        "c_grid": list(config.c_grid),
        "class_weight": config.class_weight,
        "solver": config.solver,
        "penalty": config.penalty,
        "max_iter": int(config.max_iter),
        "standardize": bool(config.standardize),
        "calibration_method": config.calibration_method,
        "threshold_metric": config.threshold_metric,
    }


def qlsh_subsample_config_payload(config: QLSHSubsampleConfig) -> dict[str, Any]:
    """JSON-serializable subsample config."""

    return {
        "main_size": int(config.main_size),
        "sensitivity_sizes": [int(v) for v in config.sensitivity_sizes],
        "seed": int(config.seed),
    }


def _select_model(
    Z_fit: np.ndarray,
    y_fit: np.ndarray,
    Z_val: np.ndarray,
    y_val: np.ndarray,
    config: QLSHClassifierConfig,
) -> tuple[LogisticRegression, QLSHClassifierCandidate, tuple[QLSHClassifierCandidate, ...]]:
    if not config.c_grid:
        msg = "QLSH classifier C grid must not be empty"
        raise ValueError(msg)
    fitted: list[tuple[LogisticRegression, QLSHClassifierCandidate]] = []
    for c in config.c_grid:
        model = LogisticRegression(
            C=float(c),
            class_weight=config.class_weight,
            solver=config.solver,
            penalty=config.penalty,
            max_iter=int(config.max_iter),
        )
        converged = True
        with warnings.catch_warnings(record=True) as caught:
            warnings.filterwarnings("always", category=ConvergenceWarning)
            model.fit(Z_fit, y_fit)
            converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
        n_iter = int(np.max(model.n_iter_)) if hasattr(model, "n_iter_") else 0
        if n_iter >= int(config.max_iter):
            converged = False
        scores = raw_decision_scores(model, Z_val)
        candidate = QLSHClassifierCandidate(
            c=float(c),
            validation_select_auprc=float(average_precision_score(y_val, scores)),
            converged=converged,
            n_iter=n_iter,
        )
        fitted.append((model, candidate))
    best_model, best_candidate = max(fitted, key=lambda item: _candidate_sort_key(item[1]))
    return best_model, best_candidate, tuple(candidate for _, candidate in fitted)


def _candidate_sort_key(candidate: QLSHClassifierCandidate) -> tuple[float, float]:
    return (candidate.validation_select_auprc, -candidate.c)


def _sample_attacks_by_category(
    attack_positions: np.ndarray,
    categories: np.ndarray,
    target: int,
    rng: np.random.Generator,
    row_ids: np.ndarray,
) -> np.ndarray:
    counts = Counter(str(c) for c in categories.tolist())
    quotas = _category_quotas(counts, target)
    selected: list[int] = []
    selected_set: set[int] = set()
    for category in sorted(quotas):
        positions = attack_positions[np.asarray([str(c) == category for c in categories])]
        picked = _sample_positions(positions, quotas[category], rng, row_ids)
        selected.extend(int(p) for p in picked)
        selected_set.update(int(p) for p in picked)
    if len(selected) < target:
        remaining = np.asarray([int(p) for p in attack_positions if int(p) not in selected_set], dtype=np.int64)
        selected.extend(int(p) for p in _sample_positions(remaining, target - len(selected), rng, row_ids))
    return np.asarray(selected, dtype=np.int64)


def _category_quotas(counts: Counter[str], target: int) -> dict[str, int]:
    total = sum(counts.values())
    raw = {cat: target * count / total for cat, count in counts.items()}
    quotas = {cat: min(counts[cat], int(np.floor(value))) for cat, value in raw.items()}
    remaining = target - sum(quotas.values())
    order = sorted(counts, key=lambda cat: (-(raw[cat] - np.floor(raw[cat])), str(cat)))
    while remaining > 0:
        progressed = False
        for cat in order:
            if quotas[cat] < counts[cat]:
                quotas[cat] += 1
                remaining -= 1
                progressed = True
                if remaining == 0:
                    break
        if not progressed:
            break
    return quotas


def _sample_positions(
    positions: np.ndarray,
    count: int,
    rng: np.random.Generator,
    row_ids: np.ndarray,
) -> np.ndarray:
    if count == 0:
        return np.empty(0, dtype=np.int64)
    if positions.shape[0] < count:
        msg = "not enough positions to sample without replacement"
        raise ValueError(msg)
    picked = rng.choice(positions, size=count, replace=False)
    return picked[_stable_row_order(row_ids[picked])]


def _stable_row_order(row_ids: Sequence[Any] | np.ndarray) -> np.ndarray:
    rows = np.asarray(row_ids).reshape(-1)
    try:
        return np.argsort(rows.astype(np.int64), kind="stable")
    except (TypeError, ValueError):
        return np.asarray(sorted(range(rows.shape[0]), key=lambda i: str(rows[i])), dtype=np.int64)


def _as_feature_matrix(values: np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    if arr.ndim != 2:
        msg = f"{name} must be a 2D QLSH feature matrix"
        raise ValueError(msg)
    if not np.all(np.isfinite(arr)):
        msg = f"{name} contains NaN or inf values"
        raise ValueError(msg)
    return arr


def _as_binary_labels(values: Sequence[int] | np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.int8).reshape(-1)
    unique = set(int(v) for v in np.unique(arr))
    if not unique.issubset({0, 1}) or len(unique) < 2:
        msg = f"{name} must contain both binary classes 0/1"
        raise ValueError(msg)
    return arr


def _check_feature_alignment(Z: np.ndarray, y: np.ndarray, split: str) -> None:
    if Z.shape[0] != y.shape[0]:
        msg = f"{split} QLSH features and labels are not aligned"
        raise ValueError(msg)


def _rows_tuple(rows: Sequence[int] | np.ndarray | None, expected_n: int) -> tuple[int, ...]:
    if rows is None:
        return tuple(range(expected_n))
    arr = np.asarray(rows, dtype=np.int64).reshape(-1)
    if arr.shape[0] != expected_n:
        msg = "row index metadata must align with split rows"
        raise ValueError(msg)
    return tuple(int(v) for v in arr.tolist())

