"""Dataset IO, schemas, manifests, splits, and diagnostics."""

from idsq.data.diagnostics import (
    VALIDATION_RARE_WARN_THRESHOLD,
    TEST_RARE_NOTE_THRESHOLD,
    DiagnosticsReport,
    SplitCounts,
    compute_test_diagnostics,
    compute_train_split_diagnostics,
)
from idsq.data.frame import DatasetFrame
from idsq.data.manifest import (
    ManifestDocument,
    ManifestEntry,
    ManifestHashError,
    ManifestVerifyResult,
    compute_file_sha256,
    load_and_verify_manifest,
    load_manifest,
    verify_manifest,
)
from idsq.data.nsl_kdd import (
    NSLKDDSubtypeError,
    RARE_FAMILIES,
    load_attack_family_map,
    load_nsl_kdd,
    normalize_subtype,
)
from idsq.data.cicids_2017 import (
    RARE_ATTACK_LABELS,
    load_cicids_2017,
    normalize_cicids_label,
)
from idsq.data.schemas import (
    CICIDS2017Schema,
    DataSchemaBundle,
    DataSchemaError,
    NSLKDDSchema,
    UNSWNB15Schema,
    dataset_kind_for_path,
    load_data_schema,
    validate_cicids_2017_header,
    validate_dataset_file_schema,
    validate_nsl_kdd_first_row_width,
    validate_unsw_nb15_header,
)
from idsq.data.splits import (
    LeakageError,
    NoLeakageAssertion,
    SeedBundle,
    SplitBundle,
    SplitConfig,
    SplitIndices,
    generate_splits,
    load_split_config,
)
from idsq.data.unsw_nb15 import (
    RARE_CATEGORIES,
    load_unsw_nb15,
    normalize_attack_cat,
)

__all__ = [
    # diagnostics
    "VALIDATION_RARE_WARN_THRESHOLD",
    "TEST_RARE_NOTE_THRESHOLD",
    "DiagnosticsReport",
    "SplitCounts",
    "compute_test_diagnostics",
    "compute_train_split_diagnostics",
    # frame
    "DatasetFrame",
    # manifest
    "ManifestDocument",
    "ManifestEntry",
    "ManifestHashError",
    "ManifestVerifyResult",
    "compute_file_sha256",
    "load_and_verify_manifest",
    "load_manifest",
    "verify_manifest",
    # nsl_kdd
    "NSLKDDSubtypeError",
    "RARE_FAMILIES",
    "load_attack_family_map",
    "load_nsl_kdd",
    "normalize_subtype",
    # cicids_2017
    "RARE_ATTACK_LABELS",
    "load_cicids_2017",
    "normalize_cicids_label",
    # schemas
    "CICIDS2017Schema",
    "DataSchemaBundle",
    "DataSchemaError",
    "NSLKDDSchema",
    "UNSWNB15Schema",
    "dataset_kind_for_path",
    "load_data_schema",
    "validate_cicids_2017_header",
    "validate_dataset_file_schema",
    "validate_nsl_kdd_first_row_width",
    "validate_unsw_nb15_header",
    # splits
    "LeakageError",
    "NoLeakageAssertion",
    "SeedBundle",
    "SplitBundle",
    "SplitConfig",
    "SplitIndices",
    "generate_splits",
    "load_split_config",
    # unsw_nb15
    "RARE_CATEGORIES",
    "load_unsw_nb15",
    "normalize_attack_cat",
]
