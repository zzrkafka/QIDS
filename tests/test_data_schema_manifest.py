"""Tests for ``configs/data_schema.yaml``, ``idsq.data.schemas``, and ``idsq.data.manifest``."""

from __future__ import annotations

import textwrap
from pathlib import Path

import pandas as pd
import pytest

from idsq.data.manifest import ManifestHashError, compute_file_sha256, load_manifest, verify_manifest
from idsq.data.schemas import (
    DataSchemaError,
    load_data_schema,
    validate_cicids_2017_header,
    validate_dataset_file_schema,
    validate_nsl_kdd_first_row_width,
    validate_unsw_nb15_header,
)


def test_nsl_kdd_schema_counts_and_categoricals() -> None:
    s = load_data_schema()
    assert len(s.nsl_kdd.feature_columns) == 41
    assert s.nsl_kdd.target_column == "attack_subtype"
    assert s.nsl_kdd.metadata_columns == ("difficulty",)
    assert s.nsl_kdd.categorical_columns == ("protocol_type", "service", "flag")
    assert set(s.nsl_kdd.categorical_columns) <= set(s.nsl_kdd.feature_columns)
    assert s.nsl_kdd.expected_column_count == 43


def test_unsw_nb15_schema_counts_and_categoricals() -> None:
    s = load_data_schema()
    assert s.unsw_nb15.target_column == "label"
    assert s.unsw_nb15.metadata_columns == ("attack_cat", "id")
    assert s.unsw_nb15.categorical_columns == ("proto", "service", "state")
    assert set(s.unsw_nb15.categorical_columns) <= set(s.unsw_nb15.feature_columns)
    # 45 columns total (id, dur, ..., attack_cat, label)
    # - 1 target (label) - 2 metadata (attack_cat, id) = 42 features
    assert len(s.unsw_nb15.columns) == 45
    assert len(s.unsw_nb15.feature_columns) == 42


def test_cicids_2017_schema_counts_and_categoricals() -> None:
    s = load_data_schema()
    assert s.cicids_2017.target_column == "Label"
    assert s.cicids_2017.metadata_columns == ()
    assert s.cicids_2017.categorical_columns == ()
    assert len(s.cicids_2017.columns) == 79
    assert len(s.cicids_2017.feature_columns) == 78


def test_validate_nsl_kdd_first_row_width_ok(tmp_path: Path) -> None:
    sch = load_data_schema()
    row = ",".join(["0"] * sch.nsl_kdd.expected_column_count)
    p = tmp_path / "kdd.txt"
    p.write_text(row + "\n", encoding="utf-8")
    validate_nsl_kdd_first_row_width(p, sch.nsl_kdd)


def test_validate_nsl_kdd_first_row_width_bad(tmp_path: Path) -> None:
    sch = load_data_schema()
    p = tmp_path / "kdd.txt"
    p.write_text("a,b\n", encoding="utf-8")
    with pytest.raises(DataSchemaError):
        validate_nsl_kdd_first_row_width(p, sch.nsl_kdd)


def test_validate_unsw_nb15_header_ok(tmp_path: Path) -> None:
    sch = load_data_schema()
    p = tmp_path / "unsw.csv"
    header = ",".join(sch.unsw_nb15.columns)
    p.write_text(header + "\n0\n", encoding="utf-8")
    validate_unsw_nb15_header(p, sch.unsw_nb15)


def test_validate_cicids_2017_header_ok(tmp_path: Path) -> None:
    sch = load_data_schema()
    p = tmp_path / "cic.csv"
    pd.DataFrame(columns=list(sch.cicids_2017.columns)).to_csv(p, index=False)
    validate_cicids_2017_header(p, sch.cicids_2017)


def test_validate_dataset_file_schema_dispatch(tmp_path: Path) -> None:
    bundle = load_data_schema()
    nsl = tmp_path / "t.txt"
    nsl.write_text(",".join(["x"] * bundle.nsl_kdd.expected_column_count) + "\n", encoding="utf-8")
    validate_dataset_file_schema(nsl, "nsl_kdd", bundle)

    csvp = tmp_path / "u.csv"
    csvp.write_text(",".join(bundle.unsw_nb15.columns) + "\n", encoding="utf-8")
    validate_dataset_file_schema(csvp, "unsw_nb15", bundle)

    cicp = tmp_path / "c.csv"
    pd.DataFrame(columns=list(bundle.cicids_2017.columns)).to_csv(cicp, index=False)
    validate_dataset_file_schema(cicp, "cicids_2017", bundle)


def _write_manifest(tmp: Path, rel_name: str, body: str, sha256: str | None) -> Path:
    (tmp / rel_name).write_text(body, encoding="utf-8")
    digest_yaml = "null" if sha256 is None else repr(sha256)
    text = textwrap.dedent(
        f"""\
        version: "1"
        entries:
          - id: t1
            path: {rel_name}
            sha256: {digest_yaml}
        """
    )
    m = tmp / "manifest.yaml"
    m.write_text(text, encoding="utf-8")
    return m


def test_manifest_hash_pass(tmp_path: Path) -> None:
    fbody = "probe-bytes\n"
    fp = tmp_path / "f.bin"
    fp.write_text(fbody, encoding="utf-8")
    digest = compute_file_sha256(fp)
    mpath = _write_manifest(tmp_path, "f.bin", fbody, digest)
    doc = load_manifest(mpath)
    res = verify_manifest(doc, release=True)
    assert res.ok is True
    assert res.release_eligible is True
    assert not res.warnings
    assert not res.errors


def test_manifest_hash_mismatch_release_raises(tmp_path: Path) -> None:
    mpath = _write_manifest(tmp_path, "g.bin", "aaa", "a" * 64)
    doc = load_manifest(mpath)
    with pytest.raises(ManifestHashError):
        verify_manifest(doc, release=True)


def test_manifest_hash_mismatch_development_warns(tmp_path: Path) -> None:
    mpath = _write_manifest(tmp_path, "h.bin", "bbb", "b" * 64)
    doc = load_manifest(mpath)
    with pytest.warns(UserWarning, match="sha256 mismatch"):
        res = verify_manifest(doc, release=False)
    assert res.ok is False
    assert res.release_eligible is False


def test_manifest_missing_hash_release_raises(tmp_path: Path) -> None:
    mpath = _write_manifest(tmp_path, "i.bin", "ccc", None)
    doc = load_manifest(mpath)
    with pytest.raises(ManifestHashError, match="sha256 missing"):
        verify_manifest(doc, release=True)


def test_manifest_missing_hash_development_warns(tmp_path: Path) -> None:
    mpath = _write_manifest(tmp_path, "j.bin", "ddd", None)
    doc = load_manifest(mpath)
    with pytest.warns(UserWarning, match="sha256 missing"):
        res = verify_manifest(doc, release=False)
    assert res.ok is True
    assert res.release_eligible is False
