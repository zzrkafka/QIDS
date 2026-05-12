"""Preprocessing artifact writers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from idsq.preprocessing.pipeline import FittedPreprocessor


def preprocessing_artifact_payload(
    fitted: FittedPreprocessor,
    *,
    split: str = "train_model",
    seed_bundle: dict[str, Any] | None = None,
    config_hash: str | None = None,
    dataset_hashes: dict[str, str] | None = None,
    code_version: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a JSON-serializable preprocessing artifact payload."""
    return {
        "dataset": fitted.schema.dataset,
        "split": split,
        "seed_bundle": seed_bundle or {},
        "config_hash": config_hash,
        "dataset_hashes": dataset_hashes or {},
        "code_version": code_version or {},
        "feature_names": list(fitted.feature_names),
        "numeric_feature_names": list(fitted.numeric_feature_names),
        "categorical_feature_names": list(fitted.categorical_feature_names),
        "vocabularies": {
            col: list(values)
            for col, values in fitted.vocabularies.items()
        },
        "rare_sets": {
            col: list(values)
            for col, values in fitted.rare_sets.items()
        },
        "rare_category_threshold": fitted.rare_fit.threshold,
        "numeric_medians": fitted.numeric_medians,
        "scaler_mean": fitted.scaler.mean_.astype(float).tolist(),
        "scaler_scale": fitted.scaler.scale_.astype(float).tolist(),
        "output_dimension": fitted.output_dimension,
        "dtype": fitted.dtype,
        "preprocessing_hash": fitted.preprocessing_hash,
    }


def write_preprocessing_artifact(
    path: Path,
    fitted: FittedPreprocessor,
    *,
    split: str = "train_model",
    seed_bundle: dict[str, Any] | None = None,
    config_hash: str | None = None,
    dataset_hashes: dict[str, str] | None = None,
    code_version: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write preprocessing metadata as stable UTF-8 JSON and return it."""
    payload = preprocessing_artifact_payload(
        fitted,
        split=split,
        seed_bundle=seed_bundle,
        config_hash=config_hash,
        dataset_hashes=dataset_hashes,
        code_version=code_version,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return payload

