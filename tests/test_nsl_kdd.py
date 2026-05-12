"""Unit tests for idsq.data.nsl_kdd.

All fixtures use synthetic data; no real NSL-KDD files are required.
"""

from __future__ import annotations

import textwrap
import warnings
from pathlib import Path

import numpy as np
import pytest

from idsq.data.nsl_kdd import (
    NSLKDDSubtypeError,
    RARE_FAMILIES,
    load_attack_family_map,
    load_nsl_kdd,
    normalize_subtype,
)
from idsq.data.schemas import load_data_schema

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_SCHEMA = load_data_schema().nsl_kdd

# Minimal family map used by many tests (doesn't need to be exhaustive).
_SMALL_FAMILY_MAP: dict[str, str] = {
    "normal": "Normal",
    "neptune": "DoS",
    "back": "DoS",
    "nmap": "Probe",
    "guess_passwd": "R2L",
    "buffer_overflow": "U2R",
}


def _make_nsl_row(subtype: str = "normal", difficulty: str = "21") -> str:
    """Build a single CSV row with 41 placeholder feature values."""
    features = ["0"] * 41
    return ",".join([*features, subtype, difficulty])


def _write_nsl_file(tmp_path: Path, rows: list[str]) -> Path:
    """Write rows to a temp .txt file with no header."""
    p = tmp_path / "kdd_fixture.txt"
    p.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return p


# ---------------------------------------------------------------------------
# normalize_subtype
# ---------------------------------------------------------------------------


class TestNormalizeSubtype:
    def test_already_clean(self) -> None:
        assert normalize_subtype("neptune") == "neptune"

    def test_uppercase(self) -> None:
        assert normalize_subtype("Neptune") == "neptune"

    def test_leading_trailing_spaces(self) -> None:
        assert normalize_subtype("  back  ") == "back"

    def test_trailing_period(self) -> None:
        assert normalize_subtype("neptune.") == "neptune"

    def test_combined_upper_space_period(self) -> None:
        assert normalize_subtype("  NMAP. ") == "nmap"

    def test_normal_lowercase(self) -> None:
        assert normalize_subtype("normal") == "normal"

    def test_no_double_strip_interior_period(self) -> None:
        # Only the trailing period is stripped; interior dots untouched.
        assert normalize_subtype("ftp_write") == "ftp_write"


# ---------------------------------------------------------------------------
# load_attack_family_map
# ---------------------------------------------------------------------------


class TestLoadAttackFamilyMap:
    def test_loads_from_default_config(self) -> None:
        fmap = load_attack_family_map()
        assert isinstance(fmap, dict)
        assert fmap["normal"] == "Normal"
        assert fmap["neptune"] == "DoS"
        assert fmap["nmap"] == "Probe"
        assert fmap["guess_passwd"] == "R2L"
        assert fmap["buffer_overflow"] == "U2R"

    def test_all_attack_types_txt_entries_present(self) -> None:
        """Every subtype from attack_types.txt must map to exactly one family."""
        # Entries from data/raw/nsl_kdd/attack_types.txt (normalized).
        expected_subtypes = [
            # DoS
            "apache2", "back", "mailbomb", "processtable", "snmpgetattack",
            "teardrop", "smurf", "land", "neptune", "pod", "udpstorm",
            # U2R
            "ps", "buffer_overflow", "perl", "rootkit", "loadmodule",
            "xterm", "sqlattack", "httptunnel",
            # R2L
            "ftp_write", "guess_passwd", "snmpguess", "imap", "spy",
            "warezclient", "warezmaster", "multihop", "phf", "named",
            "sendmail", "xlock", "xsnoop", "worm",
            # Probe
            "nmap", "ipsweep", "portsweep", "satan", "mscan", "saint",
            # Normal
            "normal",
        ]
        fmap = load_attack_family_map()
        missing = [s for s in expected_subtypes if s not in fmap]
        assert not missing, f"Subtypes missing from family map: {missing}"

    def test_every_fixture_subtype_maps_exactly_one_family(self, tmp_path: Path) -> None:
        """Every subtype in a small fixture maps to exactly one family."""
        fmap_yaml = tmp_path / "test_map.yaml"
        fmap_yaml.write_text(
            textwrap.dedent(
                """\
                version: "1.0"
                families:
                  normal: Normal
                  neptune: DoS
                  nmap: Probe
                  guess_passwd: R2L
                  buffer_overflow: U2R
                rare_families:
                  - R2L
                  - U2R
                """
            ),
            encoding="utf-8",
        )
        fmap = load_attack_family_map(fmap_yaml)
        for subtype, family in fmap.items():
            # Each key must map to exactly one string value.
            assert isinstance(family, str)
            assert family  # non-empty

    def test_raises_on_missing_families_key(self, tmp_path: Path) -> None:
        bad = tmp_path / "bad.yaml"
        bad.write_text("version: '1.0'\n", encoding="utf-8")
        with pytest.raises(ValueError, match="'families'"):
            load_attack_family_map(bad)


# ---------------------------------------------------------------------------
# load_nsl_kdd — binary labels
# ---------------------------------------------------------------------------


class TestLoadNSLKDDBinaryLabels:
    def test_normal_gets_zero(self, tmp_path: Path) -> None:
        p = _write_nsl_file(tmp_path, [_make_nsl_row("normal")])
        frame = load_nsl_kdd(p, schema=_SCHEMA, family_map=_SMALL_FAMILY_MAP)
        assert frame.y[0] == 0

    def test_attack_gets_one(self, tmp_path: Path) -> None:
        p = _write_nsl_file(tmp_path, [_make_nsl_row("neptune")])
        frame = load_nsl_kdd(p, schema=_SCHEMA, family_map=_SMALL_FAMILY_MAP)
        assert frame.y[0] == 1

    def test_y_dtype_is_int8(self, tmp_path: Path) -> None:
        rows = [_make_nsl_row("normal"), _make_nsl_row("neptune")]
        p = _write_nsl_file(tmp_path, rows)
        frame = load_nsl_kdd(p, schema=_SCHEMA, family_map=_SMALL_FAMILY_MAP)
        assert frame.y.dtype == np.int8

    def test_mixed_labels(self, tmp_path: Path) -> None:
        rows = [
            _make_nsl_row("normal"),
            _make_nsl_row("neptune"),
            _make_nsl_row("normal"),
            _make_nsl_row("nmap"),
        ]
        p = _write_nsl_file(tmp_path, rows)
        frame = load_nsl_kdd(p, schema=_SCHEMA, family_map=_SMALL_FAMILY_MAP)
        np.testing.assert_array_equal(frame.y, [0, 1, 0, 1])


# ---------------------------------------------------------------------------
# load_nsl_kdd — subtype normalization
# ---------------------------------------------------------------------------


class TestLoadNSLKDDSubtypeNormalization:
    def test_uppercase_subtype_normalized(self, tmp_path: Path) -> None:
        p = _write_nsl_file(tmp_path, [_make_nsl_row("Neptune")])
        frame = load_nsl_kdd(p, schema=_SCHEMA, family_map=_SMALL_FAMILY_MAP)
        assert frame.metadata["attack_subtype"].iloc[0] == "neptune"

    def test_trailing_period_stripped(self, tmp_path: Path) -> None:
        p = _write_nsl_file(tmp_path, [_make_nsl_row("neptune.")])
        frame = load_nsl_kdd(p, schema=_SCHEMA, family_map=_SMALL_FAMILY_MAP)
        assert frame.metadata["attack_subtype"].iloc[0] == "neptune"

    def test_spaces_stripped(self, tmp_path: Path) -> None:
        p = _write_nsl_file(tmp_path, [_make_nsl_row("  back  ")])
        frame = load_nsl_kdd(p, schema=_SCHEMA, family_map=_SMALL_FAMILY_MAP)
        assert frame.metadata["attack_subtype"].iloc[0] == "back"


# ---------------------------------------------------------------------------
# load_nsl_kdd — attack family mapping
# ---------------------------------------------------------------------------


class TestLoadNSLKDDFamilyMapping:
    def test_dos_family(self, tmp_path: Path) -> None:
        p = _write_nsl_file(tmp_path, [_make_nsl_row("neptune")])
        frame = load_nsl_kdd(p, schema=_SCHEMA, family_map=_SMALL_FAMILY_MAP)
        assert frame.metadata["attack_family"].iloc[0] == "DoS"

    def test_normal_family(self, tmp_path: Path) -> None:
        p = _write_nsl_file(tmp_path, [_make_nsl_row("normal")])
        frame = load_nsl_kdd(p, schema=_SCHEMA, family_map=_SMALL_FAMILY_MAP)
        assert frame.metadata["attack_family"].iloc[0] == "Normal"

    def test_r2l_is_rare(self, tmp_path: Path) -> None:
        p = _write_nsl_file(tmp_path, [_make_nsl_row("guess_passwd")])
        frame = load_nsl_kdd(p, schema=_SCHEMA, family_map=_SMALL_FAMILY_MAP)
        assert frame.metadata["is_rare"].iloc[0]

    def test_u2r_is_rare(self, tmp_path: Path) -> None:
        p = _write_nsl_file(tmp_path, [_make_nsl_row("buffer_overflow")])
        frame = load_nsl_kdd(p, schema=_SCHEMA, family_map=_SMALL_FAMILY_MAP)
        assert frame.metadata["is_rare"].iloc[0]

    def test_dos_is_not_rare(self, tmp_path: Path) -> None:
        p = _write_nsl_file(tmp_path, [_make_nsl_row("neptune")])
        frame = load_nsl_kdd(p, schema=_SCHEMA, family_map=_SMALL_FAMILY_MAP)
        assert not frame.metadata["is_rare"].iloc[0]

    def test_normal_is_not_rare(self, tmp_path: Path) -> None:
        p = _write_nsl_file(tmp_path, [_make_nsl_row("normal")])
        frame = load_nsl_kdd(p, schema=_SCHEMA, family_map=_SMALL_FAMILY_MAP)
        assert not frame.metadata["is_rare"].iloc[0]

    def test_rare_families_constant(self) -> None:
        assert "R2L" in RARE_FAMILIES
        assert "U2R" in RARE_FAMILIES
        assert "DoS" not in RARE_FAMILIES
        assert "Probe" not in RARE_FAMILIES


# ---------------------------------------------------------------------------
# load_nsl_kdd — unknown subtype handling
# ---------------------------------------------------------------------------


class TestLoadNSLKDDUnknownSubtype:
    def test_release_mode_raises(self, tmp_path: Path) -> None:
        p = _write_nsl_file(tmp_path, [_make_nsl_row("totally_unknown_xyz")])
        with pytest.raises(NSLKDDSubtypeError):
            load_nsl_kdd(p, schema=_SCHEMA, family_map=_SMALL_FAMILY_MAP, release=True)

    def test_dev_mode_warns(self, tmp_path: Path) -> None:
        p = _write_nsl_file(tmp_path, [_make_nsl_row("totally_unknown_xyz")])
        with pytest.warns(UserWarning, match="Unknown NSL-KDD attack subtypes"):
            frame = load_nsl_kdd(
                p, schema=_SCHEMA, family_map=_SMALL_FAMILY_MAP, release=False
            )
        assert frame.metadata["attack_family"].iloc[0] == "Unknown"

    def test_dev_mode_unknown_still_attack(self, tmp_path: Path) -> None:
        p = _write_nsl_file(tmp_path, [_make_nsl_row("totally_unknown_xyz")])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            frame = load_nsl_kdd(
                p, schema=_SCHEMA, family_map=_SMALL_FAMILY_MAP, release=False
            )
        assert frame.y[0] == 1  # non-normal → attack


# ---------------------------------------------------------------------------
# load_nsl_kdd — DatasetFrame structure
# ---------------------------------------------------------------------------


class TestLoadNSLKDDFrameStructure:
    def test_n_feature_columns(self, tmp_path: Path) -> None:
        rows = [_make_nsl_row("normal"), _make_nsl_row("neptune")]
        p = _write_nsl_file(tmp_path, rows)
        frame = load_nsl_kdd(p, schema=_SCHEMA, family_map=_SMALL_FAMILY_MAP)
        assert frame.n_features == 41

    def test_row_ids_aligned(self, tmp_path: Path) -> None:
        rows = [_make_nsl_row("normal"), _make_nsl_row("neptune")]
        p = _write_nsl_file(tmp_path, rows)
        frame = load_nsl_kdd(p, schema=_SCHEMA, family_map=_SMALL_FAMILY_MAP)
        assert len(frame.row_ids) == 2
        assert list(frame.row_ids) == [0, 1]

    def test_dataset_name(self, tmp_path: Path) -> None:
        p = _write_nsl_file(tmp_path, [_make_nsl_row("normal")])
        frame = load_nsl_kdd(p, schema=_SCHEMA, family_map=_SMALL_FAMILY_MAP)
        assert frame.dataset == "nsl_kdd"

    def test_split_name_default_is_stem(self, tmp_path: Path) -> None:
        p = _write_nsl_file(tmp_path, [_make_nsl_row("normal")])
        frame = load_nsl_kdd(p, schema=_SCHEMA, family_map=_SMALL_FAMILY_MAP)
        assert frame.split_name == p.stem

    def test_split_name_override(self, tmp_path: Path) -> None:
        p = _write_nsl_file(tmp_path, [_make_nsl_row("normal")])
        frame = load_nsl_kdd(
            p, schema=_SCHEMA, family_map=_SMALL_FAMILY_MAP, split_name="KDDTrain+"
        )
        assert frame.split_name == "KDDTrain+"

    def test_metadata_columns_present(self, tmp_path: Path) -> None:
        p = _write_nsl_file(tmp_path, [_make_nsl_row("normal")])
        frame = load_nsl_kdd(p, schema=_SCHEMA, family_map=_SMALL_FAMILY_MAP)
        for col in ("attack_subtype", "attack_family", "is_rare", "difficulty"):
            assert col in frame.metadata.columns

    def test_x_raw_does_not_contain_label_columns(self, tmp_path: Path) -> None:
        p = _write_nsl_file(tmp_path, [_make_nsl_row("normal")])
        frame = load_nsl_kdd(p, schema=_SCHEMA, family_map=_SMALL_FAMILY_MAP)
        assert "attack_subtype" not in frame.X_raw.columns
        assert "difficulty" not in frame.X_raw.columns
