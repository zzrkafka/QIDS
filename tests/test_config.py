"""Unit tests for YAML config loading, merge, and stable hashing."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from idsq.config import (
    deep_merge,
    export_resolved_config,
    hash_resolved_config,
    load_resolved_config,
    resolve_config,
    resolve_export_hash,
)


def test_deep_merge_nested() -> None:
    base = {"a": 1, "nested": {"x": 0, "y": 1}}
    override = {"b": 2, "nested": {"y": 2, "z": 3}}
    assert deep_merge(base, override) == {"a": 1, "b": 2, "nested": {"x": 0, "y": 2, "z": 3}}


def test_deep_merge_list_replaced() -> None:
    assert deep_merge({"items": [1, 2]}, {"items": [3]}) == {"items": [3]}


def test_resolve_config_merge_order(tmp_path: Path) -> None:
    cfg = tmp_path / "configs"
    cfg.mkdir()
    (cfg / "aaa.yaml").write_text("shared: 1\nfrom_aaa: true\n", encoding="utf-8")
    (cfg / "bbb.yaml").write_text("shared: 2\nfrom_bbb: true\n", encoding="utf-8")
    exp = tmp_path / "configs" / "experiments"
    exp.mkdir()
    (exp / "exp.yaml").write_text("shared: 3\nfrom_exp: true\n", encoding="utf-8")

    merged, sources = resolve_config(
        cfg,
        experiment_path=exp / "exp.yaml",
        base_paths=["aaa.yaml", "bbb.yaml"],
    )
    assert merged["from_aaa"] is True
    assert merged["from_bbb"] is True
    assert merged["from_exp"] is True
    assert merged["shared"] == 3
    assert len(sources) == 3


def test_resolve_config_missing_base_raises(tmp_path: Path) -> None:
    cfg = tmp_path / "configs"
    cfg.mkdir()
    with pytest.raises(FileNotFoundError):
        resolve_config(cfg, base_paths=["nope.yaml"])


def test_hash_stable_independent_of_dict_key_order() -> None:
    a = {"z_top": 1, "a_top": {"m": 1, "n": 2}}
    b = {"a_top": {"n": 2, "m": 1}, "z_top": 1}
    assert hash_resolved_config(a) == hash_resolved_config(b)


def test_export_reload_roundtrip_hash_stable(tmp_path: Path) -> None:
    cfg_dir = tmp_path / "c"
    cfg_dir.mkdir()
    (cfg_dir / "only.yaml").write_text("k:\n  inner: 42\n", encoding="utf-8")
    out = tmp_path / "resolved_config.yaml"
    merged, h1 = resolve_export_hash(cfg_dir, out, base_paths=["only.yaml"])
    loaded = load_resolved_config(out)
    assert loaded == merged
    assert hash_resolved_config(loaded) == h1


def test_yaml_key_order_in_file_does_not_change_hash(tmp_path: Path) -> None:
    """Same logical mapping after merge → same canonical hash."""
    d1 = tmp_path / "d1"
    d2 = tmp_path / "d2"
    d1.mkdir()
    d2.mkdir()
    (d1 / "a.yaml").write_text("z: 1\na:\n  m: 1\n", encoding="utf-8")
    (d2 / "a.yaml").write_text("a:\n  m: 1\nz: 1\n", encoding="utf-8")
    m1, _ = resolve_config(d1, base_paths=["a.yaml"])
    m2, _ = resolve_config(d2, base_paths=["a.yaml"])
    assert hash_resolved_config(m1) == hash_resolved_config(m2)


def test_export_resolved_sort_keys(tmp_path: Path) -> None:
    merged = {"zebra": 1, "apple": {"nested": 2}}
    dest = tmp_path / "out.yaml"
    export_resolved_config(merged, dest)
    text = dest.read_text(encoding="utf-8")
    parsed = yaml.safe_load(text)
    assert parsed == merged
    # Sorted keys at top level: "apple" before "zebra" in file body
    assert text.index("apple") < text.index("zebra")
