"""Linear detector API."""

from idsq.linear.crossfit import (
    CrossFitConfig,
    CrossFitExport,
    CrossFitFoldAudit,
    CrossFitMarginResult,
    crossfit_margin_frame,
    export_crossfit_margins,
)
from idsq.linear.scores import LinearScoreExport, export_linear_scores, linear_score_frame
from idsq.linear.train import (
    DEFAULT_C_GRID,
    FrozenLinearIDS,
    LinearCandidate,
    LinearTrainingConfig,
    calibrated_log_odds,
    calibrated_probabilities,
    fit_linear_ids,
    fit_linear_svc,
    raw_decision_scores,
)

__all__ = [
    "CrossFitConfig",
    "CrossFitExport",
    "CrossFitFoldAudit",
    "CrossFitMarginResult",
    "DEFAULT_C_GRID",
    "FrozenLinearIDS",
    "LinearCandidate",
    "LinearScoreExport",
    "LinearTrainingConfig",
    "calibrated_log_odds",
    "calibrated_probabilities",
    "crossfit_margin_frame",
    "export_crossfit_margins",
    "export_linear_scores",
    "fit_linear_ids",
    "fit_linear_svc",
    "linear_score_frame",
    "raw_decision_scores",
]
