"""Train-only preprocessing pipeline for IDS feature matrices."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Mapping

import numpy as np
import pandas as pd
import yaml
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from idsq.data.schemas import load_data_schema
from idsq.preprocessing.rare_categories import (
    RareCategoryFit,
    apply_rare_categories,
    fit_rare_categories,
)
from idsq.utils.paths import repo_root

DatasetName = Literal["nsl_kdd", "unsw_nb15", "cicids_2017"]


@dataclass(frozen=True)
class PreprocessingConfig:
    """Resolved preprocessing config."""

    rare_thresholds: dict[DatasetName, int]
    output_dtype: str = "float32"

    def rare_threshold_for(self, dataset: DatasetName) -> int:
        return int(self.rare_thresholds[dataset])


@dataclass(frozen=True)
class FeatureSchema:
    """Feature and categorical column order for a dataset."""

    dataset: DatasetName
    feature_columns: tuple[str, ...]
    categorical_columns: tuple[str, ...]

    @property
    def numeric_columns(self) -> tuple[str, ...]:
        categorical = set(self.categorical_columns)
        return tuple(col for col in self.feature_columns if col not in categorical)


@dataclass
class FittedPreprocessor:
    """Fitted preprocessing state. All learned fields come from train_model."""

    schema: FeatureSchema
    config: PreprocessingConfig
    numeric_medians: dict[str, float]
    scaler: StandardScaler
    rare_fit: RareCategoryFit
    encoder: OneHotEncoder
    numeric_feature_names: tuple[str, ...]
    categorical_feature_names: tuple[str, ...]
    feature_names: tuple[str, ...]
    preprocessing_hash: str
    dtype: str = "float32"

    @property
    def output_dimension(self) -> int:
        return len(self.feature_names)

    @property
    def vocabularies(self) -> dict[str, tuple[str, ...]]:
        return {
            col: tuple(str(v) for v in categories)
            for col, categories in zip(self.schema.categorical_columns, self.encoder.categories_, strict=True)
        }

    @property
    def rare_sets(self) -> dict[str, tuple[str, ...]]:
        return self.rare_fit.rare_sets

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        """Transform a split without modifying fitted vocabulary or scaler state."""
        self._validate_columns(frame)
        numeric = _transform_numeric(
            frame,
            self.schema.numeric_columns,
            self.numeric_medians,
            self.scaler,
        )
        categorical = apply_rare_categories(
            frame,
            self.schema.categorical_columns,
            self.rare_fit.rare_sets,
        )
        encoded = self.encoder.transform(categorical)
        if hasattr(encoded, "toarray"):
            encoded = encoded.toarray()
        parts = [numeric.astype(np.float32, copy=False)]
        if len(self.schema.categorical_columns) > 0:
            parts.append(np.asarray(encoded, dtype=np.float32))
        if len(parts) == 1:
            return parts[0]
        return np.hstack(parts).astype(np.float32, copy=False)

    def _validate_columns(self, frame: pd.DataFrame) -> None:
        missing = [col for col in self.schema.feature_columns if col not in frame.columns]
        if missing:
            msg = f"Missing feature columns: {missing}"
            raise KeyError(msg)


def load_preprocessing_config(path: Path | None = None) -> PreprocessingConfig:
    """Load ``configs/preprocessing.yaml``."""
    p = path if path is not None else repo_root() / "configs" / "preprocessing.yaml"
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        msg = f"preprocessing.yaml must be a YAML mapping: {p}"
        raise ValueError(msg)
    rare = raw.get("rare_category_thresholds")
    if not isinstance(rare, dict):
        msg = "preprocessing.yaml must define rare_category_thresholds"
        raise ValueError(msg)
    thresholds = {
        "nsl_kdd": int(rare["nsl_kdd"]),
        "unsw_nb15": int(rare["unsw_nb15"]),
        "cicids_2017": int(rare["cicids_2017"]),
    }
    dtype = str(raw.get("output_dtype", "float32"))
    if dtype != "float32":
        msg = "Only float32 preprocessing output is supported"
        raise ValueError(msg)
    return PreprocessingConfig(rare_thresholds=thresholds, output_dtype=dtype)


def schema_for_dataset(dataset: DatasetName) -> FeatureSchema:
    """Resolve feature order from ``configs/data_schema.yaml``."""
    bundle = load_data_schema()
    if dataset == "nsl_kdd":
        schema = bundle.nsl_kdd
    elif dataset == "unsw_nb15":
        schema = bundle.unsw_nb15
    elif dataset == "cicids_2017":
        schema = bundle.cicids_2017
    else:
        msg = f"Unsupported dataset: {dataset!r}"
        raise ValueError(msg)
    return FeatureSchema(
        dataset=dataset,
        feature_columns=tuple(schema.feature_columns),
        categorical_columns=tuple(schema.categorical_columns),
    )


def fit_preprocessor(
    train_model: pd.DataFrame,
    *,
    schema: FeatureSchema,
    config: PreprocessingConfig | None = None,
) -> FittedPreprocessor:
    """Fit preprocessing using only the protocol ``train_model`` split."""
    cfg = config if config is not None else load_preprocessing_config()
    _validate_schema_columns(train_model, schema)

    numeric_medians = _fit_numeric_medians(train_model, schema.numeric_columns)
    numeric_imputed = _impute_numeric(train_model, schema.numeric_columns, numeric_medians)
    scaler = StandardScaler()
    scaler.fit(numeric_imputed)

    rare_fit = fit_rare_categories(
        train_model,
        schema.categorical_columns,
        threshold=cfg.rare_threshold_for(schema.dataset),
    )
    categorical_train = apply_rare_categories(
        train_model,
        schema.categorical_columns,
        rare_fit.rare_sets,
    )
    encoder = _new_one_hot_encoder()
    encoder.fit(categorical_train)

    numeric_names = schema.numeric_columns
    categorical_names = tuple(
        str(name)
        for name in encoder.get_feature_names_out(schema.categorical_columns)
    )
    feature_names = (*numeric_names, *categorical_names)

    fitted = FittedPreprocessor(
        schema=schema,
        config=cfg,
        numeric_medians=numeric_medians,
        scaler=scaler,
        rare_fit=rare_fit,
        encoder=encoder,
        numeric_feature_names=numeric_names,
        categorical_feature_names=categorical_names,
        feature_names=feature_names,
        preprocessing_hash="",
        dtype=cfg.output_dtype,
    )
    fitted.preprocessing_hash = preprocessing_hash(fitted)
    return fitted


def fit_dataset_preprocessor(
    train_model: pd.DataFrame,
    *,
    dataset: DatasetName,
    config: PreprocessingConfig | None = None,
) -> FittedPreprocessor:
    """Convenience wrapper using the canonical dataset schema."""
    return fit_preprocessor(
        train_model,
        schema=schema_for_dataset(dataset),
        config=config,
    )


def preprocessing_hash(fitted: FittedPreprocessor) -> str:
    """Stable SHA256 over learned preprocessing parameters."""
    payload = {
        "dataset": fitted.schema.dataset,
        "feature_columns": fitted.schema.feature_columns,
        "categorical_columns": fitted.schema.categorical_columns,
        "numeric_medians": fitted.numeric_medians,
        "scaler_mean": fitted.scaler.mean_.astype(float).tolist(),
        "scaler_scale": fitted.scaler.scale_.astype(float).tolist(),
        "rare_threshold": fitted.rare_fit.threshold,
        "rare_sets": fitted.rare_fit.rare_sets,
        "vocabularies": fitted.vocabularies,
        "feature_names": fitted.feature_names,
        "dtype": fitted.dtype,
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _new_one_hot_encoder() -> OneHotEncoder:
    try:
        return OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False,
            dtype=np.float32,
        )
    except TypeError:
        return OneHotEncoder(
            handle_unknown="ignore",
            sparse=False,
            dtype=np.float32,
        )


def _validate_schema_columns(frame: pd.DataFrame, schema: FeatureSchema) -> None:
    missing = [col for col in schema.feature_columns if col not in frame.columns]
    if missing:
        msg = f"Missing feature columns: {missing}"
        raise KeyError(msg)


def _numeric_as_float(frame: pd.DataFrame, numeric_columns: tuple[str, ...]) -> pd.DataFrame:
    out = pd.DataFrame(index=frame.index)
    for col in numeric_columns:
        values = pd.to_numeric(frame[col], errors="coerce")
        out[col] = values.replace([np.inf, -np.inf], np.nan)
    return out


def _fit_numeric_medians(
    train_model: pd.DataFrame,
    numeric_columns: tuple[str, ...],
) -> dict[str, float]:
    numeric = _numeric_as_float(train_model, numeric_columns)
    medians: dict[str, float] = {}
    for col in numeric_columns:
        median = float(numeric[col].median(skipna=True))
        if np.isnan(median):
            msg = f"Numeric column has no finite train_model values: {col}"
            raise ValueError(msg)
        medians[col] = median
    return medians


def _impute_numeric(
    frame: pd.DataFrame,
    numeric_columns: tuple[str, ...],
    medians: Mapping[str, float],
) -> np.ndarray:
    numeric = _numeric_as_float(frame, numeric_columns)
    for col in numeric_columns:
        numeric[col] = numeric[col].fillna(float(medians[col]))
    return numeric.to_numpy(dtype=np.float64, copy=True)


def _transform_numeric(
    frame: pd.DataFrame,
    numeric_columns: tuple[str, ...],
    medians: Mapping[str, float],
    scaler: StandardScaler,
) -> np.ndarray:
    imputed = _impute_numeric(frame, numeric_columns, medians)
    return scaler.transform(imputed).astype(np.float32, copy=False)

