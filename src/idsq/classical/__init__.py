"""Classical Phase 5 heads."""

from idsq.classical.rbf_svm import FrozenRbfSvmHead, RbfSvmConfig, fit_rbf_svm_head
from idsq.classical.residual_linear import (
    FrozenResidualHead,
    ResidualTrainingConfig,
    fit_residual_linear_head,
)
from idsq.classical.residual_mlp import ResidualMlpConfig, fit_residual_mlp_head
from idsq.classical.xgboost_head import FrozenXGBoostHead, XGBoostHeadConfig, fit_xgboost_head

__all__ = [
    "FrozenRbfSvmHead",
    "FrozenResidualHead",
    "FrozenXGBoostHead",
    "ResidualMlpConfig",
    "ResidualTrainingConfig",
    "RbfSvmConfig",
    "XGBoostHeadConfig",
    "fit_residual_linear_head",
    "fit_residual_mlp_head",
    "fit_rbf_svm_head",
    "fit_xgboost_head",
]
