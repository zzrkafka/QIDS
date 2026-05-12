"""Unit tests for run artifact layout and bootstrap."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from idsq.artifacts import (
    RUN_SUBDIRECTORIES,
    build_run_metadata,
    ensure_run_layout,
    prepare_run_directory,
)
from idsq.artifacts.metadata import write_run_metadata


EXPECTED_REL_DIRS: frozenset[str] = frozenset(
    {
        "data/split_indices",
        "data/split_diagnostics",
        "preprocessing",
        "embeddings",
        "models/encoder",
        "models/linear",
        "models/classical_heads",
        "models/residual_heads",
        "models/qlsh_classifiers",
        "calibrators",
        "thresholds",
        "gates",
        "landmarks",
        "quantum_cache_index",
        "diagnostics/encoder_saturation",
        "diagnostics/landmark",
        "diagnostics/kernel_concentration",
        "diagnostics/rectangular_features",
        "diagnostics/psd_repair",
        "diagnostics/vqc_exact_to_shot",
        "predictions",
        "metrics",
        "tables",
        "figures",
        "logs",
    }
)


def test_run_subdirectories_match_protocol() -> None:
    assert frozenset(RUN_SUBDIRECTORIES) == EXPECTED_REL_DIRS


def test_ensure_run_layout_creates_all_directories(tmp_path: Path) -> None:
    run_root = tmp_path / "runs" / "test_run_001"
    ensure_run_layout(run_root)
    assert (run_root / "resolved_config.yaml").exists() is False
    for rel in RUN_SUBDIRECTORIES:
        p = run_root / rel
        assert p.is_dir(), f"missing directory: {rel}"


def test_prepare_run_directory_writes_config_and_metadata(tmp_path: Path) -> None:
    cfg = tmp_path / "configs"
    cfg.mkdir()
    (cfg / "base.yaml").write_text("protocol:\n  phase: 0\n", encoding="utf-8")
    exp = cfg / "experiments"
    exp.mkdir(parents=True)
    (exp / "my.yaml").write_text("protocol:\n  phase: 99\nextra: true\n", encoding="utf-8")

    run_root = tmp_path / "runs" / "rid-abc"
    merged, h = prepare_run_directory(
        run_root,
        cfg,
        experiment_yaml="experiments/my.yaml",
        base_paths=["base.yaml"],
        release_mode=True,
        repo=tmp_path,
    )

    assert merged["protocol"]["phase"] == 99
    assert merged["extra"] is True
    assert len(h) == 64

    rc = run_root / "resolved_config.yaml"
    assert rc.is_file()
    mj = run_root / "metadata.json"
    assert mj.is_file()
    meta = json.loads(mj.read_text(encoding="utf-8"))
    assert meta["run_id"] == "rid-abc"
    assert meta["resolved_config_hash"] == h
    assert meta["release_mode"] is True
    assert meta["device_summary"] == "placeholder"
    assert "created_at_utc" in meta
    assert "python_version" in meta
    assert "hostname" in meta
    assert "package_versions" in meta
    assert isinstance(meta["package_versions"], dict)
    # tmp_path is not a git repo → optional fields may be null
    assert meta.get("git_commit") is None or isinstance(meta["git_commit"], str)
    assert meta.get("git_dirty") is None or isinstance(meta["git_dirty"], bool)

    for rel in RUN_SUBDIRECTORIES:
        assert (run_root / rel).is_dir()


def test_write_run_metadata_is_valid_json(tmp_path: Path) -> None:
    path = tmp_path / "metadata.json"
    payload = build_run_metadata(
        run_id="x",
        resolved_config_hash="0" * 64,
        release_mode=False,
        repo=tmp_path,
    )
    write_run_metadata(path, payload)
    assert json.loads(path.read_text(encoding="utf-8")) == payload
