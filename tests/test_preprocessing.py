"""Unit tests for train-only preprocessing."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from idsq.preprocessing import (
    FeatureSchema,
    PreprocessingConfig,
    fit_preprocessor,
    load_preprocessing_config,
    write_preprocessing_artifact,
)


def _schema() -> FeatureSchema:
    return FeatureSchema(
        dataset="nsl_kdd",
        feature_columns=("n_a", "cat_a", "n_b", "cat_b"),
        categorical_columns=("cat_a", "cat_b"),
    )


def _config(threshold: int = 2) -> PreprocessingConfig:
    return PreprocessingConfig(
        rare_thresholds={"nsl_kdd": threshold, "unsw_nb15": 20, "cicids_2017": 20},
        output_dtype="float32",
    )


def _train_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "n_a": [0.0, 2.0, np.nan, np.inf],
            "cat_a": ["tcp", "tcp", "udp_rare", "tcp"],
            "n_b": [10.0, 14.0, 12.0, -np.inf],
            "cat_b": ["SF", "S0", "SF", None],
        }
    )


def _category_offsets(fitted) -> dict[str, slice]:
    start = len(fitted.numeric_feature_names)
    offsets: dict[str, slice] = {}
    for col, categories in zip(fitted.schema.categorical_columns, fitted.encoder.categories_, strict=True):
        stop = start + len(categories)
        offsets[col] = slice(start, stop)
        start = stop
    return offsets


def test_config_uses_protocol_rare_thresholds() -> None:
    cfg = load_preprocessing_config()
    assert cfg.rare_threshold_for("nsl_kdd") == 10
    assert cfg.rare_threshold_for("unsw_nb15") == 20
    assert cfg.rare_threshold_for("cicids_2017") == 20
    assert cfg.output_dtype == "float32"


def test_numeric_scaler_fit_uses_train_model_only() -> None:
    fitted = fit_preprocessor(_train_frame(), schema=_schema(), config=_config())

    # inf is converted to NaN, and medians are learned from train_model only.
    assert fitted.numeric_medians == {"n_a": 1.0, "n_b": 12.0}
    np.testing.assert_allclose(fitted.scaler.mean_, np.array([1.0, 12.0]))

    transformed = fitted.transform(
        pd.DataFrame(
            {
                "n_a": [1000.0],
                "cat_a": ["tcp"],
                "n_b": [2000.0],
                "cat_b": ["SF"],
            }
        )
    )
    assert transformed.dtype == np.float32
    np.testing.assert_allclose(fitted.scaler.mean_, np.array([1.0, 12.0]))


def test_rare_bucket_fit_uses_train_model_only() -> None:
    fitted = fit_preprocessor(_train_frame(), schema=_schema(), config=_config())

    assert fitted.rare_sets["cat_a"] == ("udp_rare",)
    assert "validation_only" not in fitted.rare_sets["cat_a"]
    assert "__MISSING__" not in fitted.rare_sets["cat_b"]
    assert "__RARE__" in fitted.vocabularies["cat_a"]


def test_validation_and_test_do_not_change_vocabulary() -> None:
    fitted = fit_preprocessor(_train_frame(), schema=_schema(), config=_config())
    before = fitted.vocabularies

    validation = pd.DataFrame(
        {
            "n_a": [1.0],
            "cat_a": ["validation_only"],
            "n_b": [12.0],
            "cat_b": ["validation_flag"],
        }
    )
    test = pd.DataFrame(
        {
            "n_a": [1.0],
            "cat_a": ["test_only"],
            "n_b": [12.0],
            "cat_b": ["test_flag"],
        }
    )
    fitted.transform(validation)
    fitted.transform(test)

    assert fitted.vocabularies == before
    assert "validation_only" not in fitted.vocabularies["cat_a"]
    assert "test_only" not in fitted.vocabularies["cat_b"]


def test_feature_order_is_numeric_schema_then_categorical_schema() -> None:
    fitted = fit_preprocessor(_train_frame(), schema=_schema(), config=_config())

    assert fitted.feature_names[:2] == ("n_a", "n_b")
    cat_names = fitted.feature_names[2:]
    first_cat_b = next(i for i, name in enumerate(cat_names) if name.startswith("cat_b_"))
    assert all(name.startswith("cat_a_") for name in cat_names[:first_cat_b])
    assert all(name.startswith("cat_b_") for name in cat_names[first_cat_b:])


def test_unknown_categorical_values_encode_all_zero_for_their_feature() -> None:
    fitted = fit_preprocessor(_train_frame(), schema=_schema(), config=_config())
    offsets = _category_offsets(fitted)

    transformed = fitted.transform(
        pd.DataFrame(
            {
                "n_a": [1.0],
                "cat_a": ["never_seen_protocol"],
                "n_b": [12.0],
                "cat_b": ["SF"],
            }
        )
    )

    assert np.all(transformed[0, offsets["cat_a"]] == 0.0)
    assert transformed[0, offsets["cat_b"]].sum() == 1.0


def test_preprocessing_artifact_contains_required_metadata(tmp_path: Path) -> None:
    fitted = fit_preprocessor(_train_frame(), schema=_schema(), config=_config())
    path = tmp_path / "preprocessing" / "artifact.json"

    payload = write_preprocessing_artifact(
        path,
        fitted,
        seed_bundle={"main_split_seed": 1337},
        config_hash="a" * 64,
        dataset_hashes={"train": "b" * 64},
        code_version={"package": "test"},
    )

    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved == payload
    assert saved["dataset"] == "nsl_kdd"
    assert saved["split"] == "train_model"
    assert saved["output_dimension"] == len(saved["feature_names"])
    assert saved["dtype"] == "float32"
    assert len(saved["preprocessing_hash"]) == 64
    assert saved["seed_bundle"]["main_split_seed"] == 1337
    assert saved["config_hash"] == "a" * 64
