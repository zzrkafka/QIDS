"""Statistical inference helpers for credibility reporting (Protocol v3.1)."""

from idsq.stats.bootstrap import (
    DEFAULT_EXTRA_CLASSICAL_SEEDS,
    DEFAULT_PRIMARY_SEEDS,
    SUPPORTED_METRICS,
    BootstrapInterval,
    BootstrapModelInputs,
    PairedBootstrapResult,
    concatenate_primary_seed_predictions,
    make_bootstrap_indices,
    paired_bootstrap_ci,
)
from idsq.stats.holm import (
    DEFAULT_HOLM_METRICS,
    HolmCorrection,
    holm_bonferroni,
    holm_per_dataset,
)
from idsq.stats.intervals import (
    WARNING_LEVELS,
    IntervalResult,
    clopper_pearson,
    rare_proportion_intervals,
    stratified_bootstrap,
    warning_level,
    wilson,
)
from idsq.stats.mcnemar import (
    McNemarContingency,
    McNemarResult,
    correctness_from_predictions,
    mcnemar_contingency,
    mcnemar_from_predictions,
    mcnemar_test,
    pooled_contingency,
)

__all__ = [
    "BootstrapInterval",
    "BootstrapModelInputs",
    "DEFAULT_EXTRA_CLASSICAL_SEEDS",
    "DEFAULT_HOLM_METRICS",
    "DEFAULT_PRIMARY_SEEDS",
    "HolmCorrection",
    "IntervalResult",
    "McNemarContingency",
    "McNemarResult",
    "PairedBootstrapResult",
    "SUPPORTED_METRICS",
    "WARNING_LEVELS",
    "clopper_pearson",
    "concatenate_primary_seed_predictions",
    "correctness_from_predictions",
    "holm_bonferroni",
    "holm_per_dataset",
    "make_bootstrap_indices",
    "mcnemar_contingency",
    "mcnemar_from_predictions",
    "mcnemar_test",
    "paired_bootstrap_ci",
    "pooled_contingency",
    "rare_proportion_intervals",
    "stratified_bootstrap",
    "warning_level",
    "wilson",
]
