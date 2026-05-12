"""End-to-end orchestration for QLSH features and classifier heads."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from idsq.qlsh.classifier import (
    FrozenQLSHClassifier,
    QLSHClassifierConfig,
    QLSHSubsampleConfig,
    classifier_convergence_diagnostics,
    fit_qlsh_classifier,
)
from idsq.qlsh.features import (
    QLSHFeatureConfig,
    build_qlsh_features,
    compute_reference_kernel_diagnostics,
)


@dataclass(frozen=True)
class QLSHPipelineConfig:
    """Resolved QLSH pipeline config for one reference set/backend."""

    features: QLSHFeatureConfig = QLSHFeatureConfig()
    classifier: QLSHClassifierConfig = QLSHClassifierConfig()
    subsample: QLSHSubsampleConfig = QLSHSubsampleConfig()


@dataclass(frozen=True)
class QLSHPipelineResult:
    """Frozen classifier, features by split, and diagnostics."""

    classifier: FrozenQLSHClassifier
    features_by_split: dict[str, np.ndarray]
    diagnostics: dict[str, Any]


def run_qlsh_pipeline(
    *,
    embeddings_by_split: Mapping[str, np.ndarray],
    labels_by_split: Mapping[str, np.ndarray],
    row_ids_by_split: Mapping[str, np.ndarray],
    references: np.ndarray,
    reference_labels: np.ndarray | None = None,
    train_categories: np.ndarray | None = None,
    config: QLSHPipelineConfig | None = None,
) -> QLSHPipelineResult:
    """Generate rectangular QLSH features and fit the frozen LR head."""

    cfg = config or QLSHPipelineConfig()
    required = {"train_model", "validation_select", "validation_calibration_threshold"}
    missing = required - set(embeddings_by_split)
    if missing:
        msg = f"missing required QLSH splits: {sorted(missing)}"
        raise ValueError(msg)

    features_by_split: dict[str, np.ndarray] = {}
    feature_diagnostics: dict[str, Any] = {}
    for split, embeddings in embeddings_by_split.items():
        result = build_qlsh_features(embeddings, references, config=cfg.features)
        features_by_split[split] = result.Z
        feature_diagnostics[split] = result.diagnostics

    classifier = fit_qlsh_classifier(
        features_by_split["train_model"],
        labels_by_split["train_model"],
        features_by_split["validation_select"],
        labels_by_split["validation_select"],
        features_by_split["validation_calibration_threshold"],
        labels_by_split["validation_calibration_threshold"],
        train_rows=row_ids_by_split["train_model"],
        validation_select_rows=row_ids_by_split["validation_select"],
        validation_calibration_threshold_rows=row_ids_by_split["validation_calibration_threshold"],
        categories_train_model=train_categories,
        classifier_config=cfg.classifier,
        subsample_config=cfg.subsample,
    )
    diagnostics = {
        "rectangular_features": feature_diagnostics,
        "classifier_convergence": classifier_convergence_diagnostics(classifier),
        "K_RR": compute_reference_kernel_diagnostics(
            references,
            labels=reference_labels,
            config=cfg.features,
        ),
        "standardizer": {
            "enabled": classifier.scaler is not None,
            "fit_rows": list(classifier.standardizer_fit_rows),
        },
    }
    return QLSHPipelineResult(
        classifier=classifier,
        features_by_split=features_by_split,
        diagnostics=diagnostics,
    )

