"""Unit tests for idsq.data.cicids_2017 (synthetic CSV fixtures only)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from idsq.data.cicids_2017 import (
    RARE_ATTACK_LABELS,
    load_cicids_2017,
    normalize_cicids_label,
)
from idsq.data.schemas import load_data_schema


@pytest.fixture
def schema():
    return load_data_schema().cicids_2017


def test_normalize_cicids_label() -> None:
    assert normalize_cicids_label(None) == "BENIGN"
    assert normalize_cicids_label("  BENIGN  ") == "BENIGN"


def test_load_cicids_binary_labels_and_metadata(tmp_path: Path, schema) -> None:
    cols = list(schema.columns)
    df = pd.DataFrame([["0"] * (len(cols) - 1) + ["BENIGN"], ["1"] * (len(cols) - 1) + ["PortScan"]], columns=cols)
    p = tmp_path / "one.csv"
    df.to_csv(p, index=False)

    frame = load_cicids_2017([p], schema=schema, split_name="synthetic")
    assert frame.dataset == "cicids_2017"
    assert frame.split_name == "synthetic"
    assert list(frame.y) == [0, 1]
    assert frame.metadata.loc[0, "attack_cat"] == "BENIGN"
    assert frame.metadata.loc[1, "attack_cat"] == "PortScan"
    assert bool(frame.metadata.loc[1, "is_rare"]) is False


def test_rare_attack_labels_contains_expected_strings() -> None:
    assert "Heartbleed" in RARE_ATTACK_LABELS
    assert "Infiltration" in RARE_ATTACK_LABELS


def test_load_requires_nonempty_paths(schema) -> None:
    with pytest.raises(ValueError, match="at least one CSV"):
        load_cicids_2017([], schema=schema)
