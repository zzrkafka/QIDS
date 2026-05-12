"""Preprocessing API."""

from idsq.preprocessing.artifacts import (
    preprocessing_artifact_payload,
    write_preprocessing_artifact,
)
from idsq.preprocessing.pipeline import (
    FeatureSchema,
    FittedPreprocessor,
    PreprocessingConfig,
    fit_dataset_preprocessor,
    fit_preprocessor,
    load_preprocessing_config,
    schema_for_dataset,
)
from idsq.preprocessing.rare_categories import (
    MISSING_CATEGORY,
    RARE_CATEGORY,
    RareCategoryFit,
    apply_rare_categories,
    fit_rare_categories,
)

__all__ = [
    "FeatureSchema",
    "FittedPreprocessor",
    "MISSING_CATEGORY",
    "PreprocessingConfig",
    "RARE_CATEGORY",
    "RareCategoryFit",
    "apply_rare_categories",
    "fit_dataset_preprocessor",
    "fit_preprocessor",
    "fit_rare_categories",
    "load_preprocessing_config",
    "preprocessing_artifact_payload",
    "schema_for_dataset",
    "write_preprocessing_artifact",
]
