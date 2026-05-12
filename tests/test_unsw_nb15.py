"""Unit tests for idsq.data.unsw_nb15.

All fixtures use synthetic data; no real UNSW-NB15 files are required.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from idsq.data.schemas import load_data_schema
from idsq.data.unsw_nb15 import (
    RARE_CATEGORIES,
    load_unsw_nb15,
    normalize_attack_cat,
)

# ---------------------------------------------------------------------------
# Shared schema fixture
# ---------------------------------------------------------------------------

_SCHEMA = load_data_schema().unsw_nb15


def _write_unsw_file(tmp_path: Path, rows: list[dict]) -> Path:
    """Write a UNSW-NB15 CSV fixture with the canonical header.

    Parameters
    ----------
    rows:
        List of dicts with column overrides.  Missing columns default to ``"0"``;
        ``attack_cat`` defaults to ``"Normal"``.
    """
    p = tmp_path / "unsw_fixture.csv"
    header = list(_SCHEMA.columns)
    lines = [",".join(header)]
    for row_dict in rows:
        values = []
        for col in header:
            if col in row_dict:
                values.append(str(row_dict[col]))
            elif col == "attack_cat":
                values.append("Normal")
            elif col == "label":
                values.append("0")
            else:
                values.append("0")
        lines.append(",".join(values))
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


# ---------------------------------------------------------------------------
# normalize_attack_cat
# ---------------------------------------------------------------------------


class TestNormalizeAttackCat:
    def test_normal_string_unchanged(self) -> None:
        assert normalize_attack_cat("Normal") == "Normal"

    def test_leading_trailing_whitespace_stripped(self) -> None:
        assert normalize_attack_cat("  DoS  ") == "DoS"

    def test_whitespace_only_becomes_normal(self) -> None:
        assert normalize_attack_cat("   ") == "Normal"

    def test_empty_string_becomes_normal(self) -> None:
        assert normalize_attack_cat("") == "Normal"

    def test_none_becomes_normal(self) -> None:
        assert normalize_attack_cat(None) == "Normal"

    def test_nan_float_becomes_normal(self) -> None:
        assert normalize_attack_cat(float("nan")) == "Normal"

    def test_category_preserved(self) -> None:
        assert normalize_attack_cat("Shellcode") == "Shellcode"

    def test_mixed_case_preserved(self) -> None:
        # attack_cat case is meaningful; we do NOT lowercase.
        assert normalize_attack_cat("Generic") == "Generic"

    def test_tabs_stripped(self) -> None:
        assert normalize_attack_cat("\tWorms\t") == "Worms"


# ---------------------------------------------------------------------------
# load_unsw_nb15 — binary labels
# ---------------------------------------------------------------------------


class TestLoadUNSWBinaryLabels:
    def test_normal_label_zero(self, tmp_path: Path) -> None:
        p = _write_unsw_file(tmp_path, [{"label": "0", "attack_cat": "Normal"}])
        frame = load_unsw_nb15(p, schema=_SCHEMA)
        assert frame.y[0] == 0

    def test_attack_label_one(self, tmp_path: Path) -> None:
        p = _write_unsw_file(tmp_path, [{"label": "1", "attack_cat": "DoS"}])
        frame = load_unsw_nb15(p, schema=_SCHEMA)
        assert frame.y[0] == 1

    def test_y_dtype_is_int8(self, tmp_path: Path) -> None:
        rows = [{"label": "0"}, {"label": "1"}]
        p = _write_unsw_file(tmp_path, rows)
        frame = load_unsw_nb15(p, schema=_SCHEMA)
        assert frame.y.dtype == np.int8

    def test_mixed_labels(self, tmp_path: Path) -> None:
        rows = [
            {"label": "0", "attack_cat": "Normal"},
            {"label": "1", "attack_cat": "DoS"},
            {"label": "0", "attack_cat": "Normal"},
            {"label": "1", "attack_cat": "Exploits"},
        ]
        p = _write_unsw_file(tmp_path, rows)
        frame = load_unsw_nb15(p, schema=_SCHEMA)
        np.testing.assert_array_equal(frame.y, [0, 1, 0, 1])


# ---------------------------------------------------------------------------
# load_unsw_nb15 — attack_cat normalization
# ---------------------------------------------------------------------------


class TestLoadUNSWAttackCatNormalization:
    def test_whitespace_trimmed_in_cat(self, tmp_path: Path) -> None:
        p = _write_unsw_file(tmp_path, [{"attack_cat": "  DoS  "}])
        frame = load_unsw_nb15(p, schema=_SCHEMA)
        assert frame.metadata["attack_cat"].iloc[0] == "DoS"

    def test_empty_attack_cat_becomes_normal(self, tmp_path: Path) -> None:
        p = _write_unsw_file(tmp_path, [{"attack_cat": ""}])
        frame = load_unsw_nb15(p, schema=_SCHEMA)
        assert frame.metadata["attack_cat"].iloc[0] == "Normal"

    def test_whitespace_only_cat_becomes_normal(self, tmp_path: Path) -> None:
        p = _write_unsw_file(tmp_path, [{"attack_cat": "   "}])
        frame = load_unsw_nb15(p, schema=_SCHEMA)
        assert frame.metadata["attack_cat"].iloc[0] == "Normal"

    def test_nan_in_csv_becomes_normal(self, tmp_path: Path) -> None:
        """Simulate NaN: write an empty field so pandas reads it as NaN."""
        p = tmp_path / "unsw_nan.csv"
        header = ",".join(_SCHEMA.columns)
        # Build a row where attack_cat cell is completely absent (produces NaN).
        row_values = ["0"] * len(_SCHEMA.columns)
        cat_idx = list(_SCHEMA.columns).index("attack_cat")
        row_values[cat_idx] = ""  # empty → NaN after read_csv
        p.write_text(header + "\n" + ",".join(row_values) + "\n", encoding="utf-8")
        frame = load_unsw_nb15(p, schema=_SCHEMA)
        assert frame.metadata["attack_cat"].iloc[0] == "Normal"


# ---------------------------------------------------------------------------
# load_unsw_nb15 — rare / high-cost categories
# ---------------------------------------------------------------------------


class TestLoadUNSWRareCategories:
    @pytest.mark.parametrize(
        "cat",
        ["Worms", "Shellcode", "Backdoors", "Backdoor", "Analysis"],
    )
    def test_known_rare_categories_flagged(self, tmp_path: Path, cat: str) -> None:
        p = _write_unsw_file(tmp_path, [{"label": "1", "attack_cat": cat}])
        frame = load_unsw_nb15(p, schema=_SCHEMA)
        assert frame.metadata["is_rare"].iloc[0]

    @pytest.mark.parametrize(
        "cat",
        ["DoS", "Generic", "Fuzzers", "Exploits", "Reconnaissance", "Normal"],
    )
    def test_common_categories_not_rare(self, tmp_path: Path, cat: str) -> None:
        label = "0" if cat == "Normal" else "1"
        p = _write_unsw_file(tmp_path, [{"label": label, "attack_cat": cat}])
        frame = load_unsw_nb15(p, schema=_SCHEMA)
        assert not frame.metadata["is_rare"].iloc[0]

    def test_rare_categories_constant(self) -> None:
        for cat in ("Worms", "Shellcode", "Analysis"):
            assert cat in RARE_CATEGORIES


# ---------------------------------------------------------------------------
# load_unsw_nb15 — DatasetFrame structure
# ---------------------------------------------------------------------------


class TestLoadUNSWFrameStructure:
    def test_n_features(self, tmp_path: Path) -> None:
        p = _write_unsw_file(tmp_path, [{"label": "0"}])
        frame = load_unsw_nb15(p, schema=_SCHEMA)
        # 45 columns total - 1 (label) - 1 (attack_cat) - 1 (id) = 42 features
        assert frame.n_features == 42

    def test_row_ids_aligned(self, tmp_path: Path) -> None:
        rows = [{"label": "0"}, {"label": "1"}]
        p = _write_unsw_file(tmp_path, rows)
        frame = load_unsw_nb15(p, schema=_SCHEMA)
        assert list(frame.row_ids) == [0, 1]

    def test_dataset_name(self, tmp_path: Path) -> None:
        p = _write_unsw_file(tmp_path, [{"label": "0"}])
        frame = load_unsw_nb15(p, schema=_SCHEMA)
        assert frame.dataset == "unsw_nb15"

    def test_split_name_default_is_stem(self, tmp_path: Path) -> None:
        p = _write_unsw_file(tmp_path, [{"label": "0"}])
        frame = load_unsw_nb15(p, schema=_SCHEMA)
        assert frame.split_name == p.stem

    def test_split_name_override(self, tmp_path: Path) -> None:
        p = _write_unsw_file(tmp_path, [{"label": "0"}])
        frame = load_unsw_nb15(p, schema=_SCHEMA, split_name="UNSW_NB15_training-set")
        assert frame.split_name == "UNSW_NB15_training-set"

    def test_metadata_columns_present(self, tmp_path: Path) -> None:
        p = _write_unsw_file(tmp_path, [{"label": "0"}])
        frame = load_unsw_nb15(p, schema=_SCHEMA)
        assert "attack_cat" in frame.metadata.columns
        assert "is_rare" in frame.metadata.columns

    def test_x_raw_excludes_label_and_attack_cat(self, tmp_path: Path) -> None:
        p = _write_unsw_file(tmp_path, [{"label": "0"}])
        frame = load_unsw_nb15(p, schema=_SCHEMA)
        assert "label" not in frame.X_raw.columns
        assert "attack_cat" not in frame.X_raw.columns
        assert "id" not in frame.X_raw.columns

    def test_missing_column_raises(self, tmp_path: Path) -> None:
        p = tmp_path / "bad.csv"
        p.write_text("col_a,col_b\n1,2\n", encoding="utf-8")
        with pytest.raises(ValueError, match="missing required columns"):
            load_unsw_nb15(p, schema=_SCHEMA)
