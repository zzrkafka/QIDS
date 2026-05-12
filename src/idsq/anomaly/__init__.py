"""Anomaly safety-net detectors for IDS Quantum v3.1.

All detectors operate on frozen q=6 embeddings and are fit exclusively on
``train_model`` rows with ``y == 0`` (normal).  Higher anomaly scores
indicate more anomalous samples.

Public API
----------
Detectors
    :class:`NormalGaussianMahalanobis`
    :class:`OneClassSVMAnomaly`
    :class:`IsolationForestAnomaly`
    :class:`AnomalyDetector` (abstract base)
    :class:`AnomalyFitMetadata`
    :func:`build_detector`

Threshold selection
    :func:`select_normal_fpr_threshold`
    :func:`select_benefit_threshold`
    :class:`AnomalyThresholdResult`
    :class:`AnomalyThresholdCandidate`

Score / model export
    :func:`anomaly_score_frame`
    :func:`export_anomaly_scores`
    :func:`export_anomaly_model`
    :class:`AnomalyScoreExport`
"""

from idsq.anomaly.artifact_loader import (
    AnomalyRunArtifacts,
    load_run_anomaly_artifacts,
)
from idsq.anomaly.detectors import (
    AnomalyDetector,
    AnomalyFitMetadata,
    IsolationForestAnomaly,
    NormalGaussianMahalanobis,
    OneClassSVMAnomaly,
    build_detector,
)
from idsq.anomaly.scores import (
    AnomalyScoreExport,
    anomaly_score_frame,
    export_anomaly_model,
    export_anomaly_scores,
)
from idsq.anomaly.threshold import (
    AnomalyThresholdCandidate,
    AnomalyThresholdResult,
    select_benefit_threshold,
    select_normal_fpr_threshold,
)

__all__ = [
    "AnomalyDetector",
    "AnomalyFitMetadata",
    "AnomalyRunArtifacts",
    "AnomalyScoreExport",
    "AnomalyThresholdCandidate",
    "AnomalyThresholdResult",
    "IsolationForestAnomaly",
    "NormalGaussianMahalanobis",
    "OneClassSVMAnomaly",
    "anomaly_score_frame",
    "build_detector",
    "export_anomaly_model",
    "export_anomaly_scores",
    "load_run_anomaly_artifacts",
    "select_benefit_threshold",
    "select_normal_fpr_threshold",
]
