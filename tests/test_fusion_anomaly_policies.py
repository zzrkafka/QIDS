"""Tests for the new anomaly-driven safety fusion policies.

Covers:
- ``anomaly_normal_upgrade``
- ``attack_preserving_plus_anomaly_normal_upgrade``
- ``SafetyFusionRuntime`` policy resolution + fallback when anomaly
  artifacts are missing.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from idsq.fusion import (
    DEFAULT_FALLBACK_POLICY,
    DEFAULT_POLICY,
    FusionPolicy,
    SafetyFusionResult,
    apply_safety_fusion,
    resolve_safety_fusion,
)


# ---------------------------------------------------------------------------
# Toy fixture (extends the one in tests/test_fusion.py with an explicit
# normal_stays case for the upgrade rule).
#
# Row | linear | candidate | anomaly | description
#  0  |   1    |     0     |  True   | attack→normal, anomaly ON
#  1  |   1    |     0     |  False  | attack→normal, anomaly OFF
#  2  |   0    |     1     |  True   | normal→attack, anomaly ON
#  3  |   0    |     0     |  True   | normal stays normal, anomaly ON  ← upgrade target
#  4  |   0    |     0     |  False  | normal stays normal, anomaly OFF ← unchanged
#  5  |   1    |     1     |  False  | attack stays, no flip
# ---------------------------------------------------------------------------
LINEAR = [1, 1, 0, 0, 0, 1]
CANDIDATE = [0, 0, 1, 0, 0, 1]
ANOMALY = [True, False, True, True, False, False]


# ---------------------------------------------------------------------------
# anomaly_normal_upgrade
# ---------------------------------------------------------------------------


def test_anomaly_normal_upgrade_promotes_only_flagged_normal_pairs() -> None:
    result = apply_safety_fusion(
        LINEAR,
        CANDIDATE,
        policy="anomaly_normal_upgrade",
        anomaly_flag=ANOMALY,
    )
    expected = [0, 0, 1, 1, 0, 1]
    np.testing.assert_array_equal(result.final_pred, expected)
    assert result.safety_veto_count == 1
    assert result.safety_veto_reason["anomaly_normal_upgrade"] == 1


def test_anomaly_normal_upgrade_does_not_block_attack_to_normal() -> None:
    """The upgrade-only policy must still allow attack→normal flips."""
    result = apply_safety_fusion(
        LINEAR,
        CANDIDATE,
        policy="anomaly_normal_upgrade",
        anomaly_flag=ANOMALY,
    )
    assert int(result.final_pred[0]) == 0
    assert int(result.final_pred[1]) == 0


def test_anomaly_normal_upgrade_requires_flag() -> None:
    with pytest.raises(ValueError, match="anomaly_flag"):
        apply_safety_fusion(LINEAR, CANDIDATE, policy="anomaly_normal_upgrade")


# ---------------------------------------------------------------------------
# attack_preserving_plus_anomaly_normal_upgrade
# ---------------------------------------------------------------------------


def test_combined_policy_blocks_attack_to_normal_and_upgrades_normal() -> None:
    result = apply_safety_fusion(
        LINEAR,
        CANDIDATE,
        policy="attack_preserving_plus_anomaly_normal_upgrade",
        anomaly_flag=ANOMALY,
    )
    expected = [1, 1, 1, 1, 0, 1]
    np.testing.assert_array_equal(result.final_pred, expected)
    assert result.safety_veto_reason["attack_preserving"] == 1   # row 1 only
    assert result.safety_veto_reason["anomaly_veto"] == 1        # row 0 only
    assert result.safety_veto_reason["anomaly_normal_upgrade"] == 1  # row 3
    assert result.safety_veto_count == 3


def test_combined_policy_zero_anomaly_falls_back_to_attack_preserving() -> None:
    """When all anomaly flags are False the upgrade arm should be a no-op."""
    flag_off = [False] * len(LINEAR)
    result = apply_safety_fusion(
        LINEAR,
        CANDIDATE,
        policy="attack_preserving_plus_anomaly_normal_upgrade",
        anomaly_flag=flag_off,
    )
    expected = [1, 1, 1, 0, 0, 1]
    np.testing.assert_array_equal(result.final_pred, expected)
    assert result.safety_veto_reason.get("anomaly_normal_upgrade", 0) == 0


# ---------------------------------------------------------------------------
# resolve_safety_fusion (runtime)
# ---------------------------------------------------------------------------


def _write_anomaly_artifacts(
    run_root: Path,
    *,
    detector_name: str,
    splits: dict[str, tuple[list, list, list]],
    threshold: float,
) -> None:
    """Write minimal Phase 5b-style anomaly artifacts."""
    score_dir = run_root / "anomaly_scores"
    score_dir.mkdir(parents=True, exist_ok=True)
    slug = detector_name.lower()
    for split, (row_ids, scores, y) in splits.items():
        df = pd.DataFrame(
            {
                "row_id": row_ids,
                "split": split,
                "y_true": y,
                "anomaly_score": scores,
            }
        )
        path = score_dir / f"{slug}_{split}.parquet"
        df.to_parquet(path, engine="pyarrow", index=False)
        path.with_suffix(".json").write_text(
            json.dumps(
                {
                    "detector_name": detector_name,
                    "split": split,
                    "threshold": {
                        "value": threshold,
                        "strategy": "normal_fpr_constraint",
                        "split_used": "validation_calibration_threshold",
                    },
                },
                indent=2,
            ),
            encoding="utf-8",
        )


def test_runtime_falls_back_when_anomaly_missing(tmp_path: Path) -> None:
    runtime = resolve_safety_fusion(
        run_root=tmp_path,
        merged_config={
            "safety_fusion": {
                "policy": "attack_preserving_plus_anomaly_normal_upgrade",
                "fallback_when_anomaly_missing": "attack_preserving",
            }
        },
        strict=False,
    )
    assert runtime.fallback_used is True
    assert runtime.policy == FusionPolicy.attack_preserving
    assert (
        runtime.requested_policy
        == FusionPolicy.attack_preserving_plus_anomaly_normal_upgrade
    )
    assert runtime.anomaly is None


def test_runtime_loads_anomaly_artifacts(tmp_path: Path) -> None:
    detector = "normalgaussianmahalanobis"
    _write_anomaly_artifacts(
        tmp_path,
        detector_name=detector,
        splits={
            "validation_calibration_threshold": (
                [10, 11, 12],
                [0.1, 0.9, 0.5],
                [0, 1, 0],
            ),
            "test": (
                [20, 21],
                [0.05, 0.95],
                [0, 1],
            ),
        },
        threshold=0.4,
    )
    runtime = resolve_safety_fusion(
        run_root=tmp_path,
        merged_config={
            "safety_fusion": {
                "policy": "attack_preserving_plus_anomaly_normal_upgrade",
                "anomaly_detector": "normalgaussianmahalanobis",
            }
        },
        strict=True,
    )
    assert runtime.fallback_used is False
    assert (
        runtime.policy
        == FusionPolicy.attack_preserving_plus_anomaly_normal_upgrade
    )
    assert runtime.anomaly is not None
    flag_test = runtime.anomaly.flag_for("test")
    np.testing.assert_array_equal(flag_test, [False, True])


def test_runtime_apply_uses_anomaly_flag(tmp_path: Path) -> None:
    detector = "normalgaussianmahalanobis"
    _write_anomaly_artifacts(
        tmp_path,
        detector_name=detector,
        splits={
            "test": ([0, 1, 2], [0.05, 0.5, 0.9], [0, 0, 0]),
        },
        threshold=0.4,
    )
    runtime = resolve_safety_fusion(
        run_root=tmp_path,
        merged_config={
            "safety_fusion": {
                "policy": "attack_preserving_plus_anomaly_normal_upgrade",
                "anomaly_detector": "normalgaussianmahalanobis",
            }
        },
        strict=True,
    )
    pred_lin = np.array([0, 1, 0], dtype=np.int8)
    pred_cand = np.array([0, 0, 0], dtype=np.int8)
    out: SafetyFusionResult = runtime.apply(pred_lin, pred_cand, split="test")
    # Row 0: lin=0 cand=0 score=0.05 (not flagged) → unchanged 0
    # Row 1: lin=1 cand=0 score=0.5 (flagged) → attack-preserving veto, anomaly subset
    # Row 2: lin=0 cand=0 score=0.9 (flagged) → anomaly_normal_upgrade
    np.testing.assert_array_equal(out.final_pred, [0, 1, 1])
    assert out.safety_veto_reason["attack_preserving"] == 0
    assert out.safety_veto_reason["anomaly_veto"] == 1
    assert out.safety_veto_reason["anomaly_normal_upgrade"] == 1
    assert out.safety_veto_count == 2


def test_runtime_default_constants() -> None:
    assert DEFAULT_POLICY == FusionPolicy.attack_preserving_plus_anomaly_normal_upgrade
    assert DEFAULT_FALLBACK_POLICY == FusionPolicy.attack_preserving
