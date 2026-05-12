"""Tests for safety fusion policies."""

from __future__ import annotations

import numpy as np
import pytest

from idsq.fusion import FusionPolicy, SafetyFusionResult, apply_safety_fusion

# ---------------------------------------------------------------------------
# Shared toy fixture
#
# Row | linear | candidate | anomaly | y_true | description
# ----+--------+-----------+---------+--------+---------------------------
#   0 |   1    |     0     |  True   |   1    | attack→normal, anomaly ON
#   1 |   1    |     0     |  False  |   1    | attack→normal, anomaly OFF
#   2 |   0    |     1     |  True   |   0    | normal→attack, anomaly ON
#   3 |   0    |     1     |  False  |   0    | normal→attack, anomaly OFF
#   4 |   1    |     0     |  True   |   1    | attack→normal, anomaly ON
#   5 |   1    |     1     |  False  |   1    | both attack, no flip
# ---------------------------------------------------------------------------
LINEAR = [1, 1, 0, 0, 1, 1]
CANDIDATE = [0, 0, 1, 1, 0, 1]
ANOMALY = [True, False, True, False, True, False]
Y_TRUE = [1, 1, 0, 0, 1, 1]


# ---------------------------------------------------------------------------
# none
# ---------------------------------------------------------------------------


def test_none_returns_candidate_unchanged() -> None:
    result = apply_safety_fusion(LINEAR, CANDIDATE, policy="none")
    np.testing.assert_array_equal(result.final_pred, CANDIDATE)
    assert result.safety_veto_count == 0
    assert result.safety_veto_reason == {}


def test_none_via_enum() -> None:
    result = apply_safety_fusion(LINEAR, CANDIDATE, policy=FusionPolicy.none)
    np.testing.assert_array_equal(result.final_pred, CANDIDATE)


# ---------------------------------------------------------------------------
# attack_preserving
# ---------------------------------------------------------------------------


def test_attack_preserving_blocks_all_attack_to_normal() -> None:
    """Rows 0, 1, 4 are attack→normal flips — all must be vetoed back to 1."""
    result = apply_safety_fusion(LINEAR, CANDIDATE, policy="attack_preserving")

    expected = [1, 1, 1, 1, 1, 1]
    np.testing.assert_array_equal(result.final_pred, expected)
    assert result.safety_veto_count == 3
    assert result.safety_veto_reason["attack_preserving"] == 3


def test_attack_preserving_does_not_suppress_fn_recovery() -> None:
    """Rows 2 and 3 are normal→attack flips (FN recovery). Must not be blocked."""
    result = apply_safety_fusion(LINEAR, CANDIDATE, policy="attack_preserving")

    assert int(result.final_pred[2]) == 1, "normal→attack flip must remain"
    assert int(result.final_pred[3]) == 1, "normal→attack flip must remain"


def test_attack_preserving_ignores_anomaly_flag() -> None:
    """attack_preserving must not require anomaly_flag and must not be affected by it."""
    result_no_anom = apply_safety_fusion(LINEAR, CANDIDATE, policy="attack_preserving")
    result_with_anom = apply_safety_fusion(
        LINEAR, CANDIDATE, policy="attack_preserving", anomaly_flag=ANOMALY
    )
    np.testing.assert_array_equal(result_no_anom.final_pred, result_with_anom.final_pred)
    assert result_no_anom.safety_veto_count == result_with_anom.safety_veto_count


# ---------------------------------------------------------------------------
# anomaly_veto
# ---------------------------------------------------------------------------


def test_anomaly_veto_blocks_only_flagged_rows() -> None:
    """Rows 0, 4 are attack→normal WITH anomaly=True → vetoed.
    Row 1 is attack→normal WITH anomaly=False → NOT vetoed."""
    result = apply_safety_fusion(
        LINEAR, CANDIDATE, policy="anomaly_veto", anomaly_flag=ANOMALY
    )
    # Row 0 vetoed → 1; Row 1 not vetoed → 0; Rows 2-3 unchanged → 1; Row 4 vetoed → 1
    expected = [1, 0, 1, 1, 1, 1]
    np.testing.assert_array_equal(result.final_pred, expected)
    assert result.safety_veto_count == 2
    assert result.safety_veto_reason["anomaly_veto"] == 2


def test_anomaly_veto_does_not_suppress_normal_to_attack() -> None:
    """normal→attack flips (rows 2, 3) must survive even when anomaly flag is True."""
    result = apply_safety_fusion(
        LINEAR, CANDIDATE, policy="anomaly_veto", anomaly_flag=ANOMALY
    )
    assert int(result.final_pred[2]) == 1
    assert int(result.final_pred[3]) == 1


def test_anomaly_veto_requires_anomaly_flag() -> None:
    with pytest.raises(ValueError, match="anomaly_flag"):
        apply_safety_fusion(LINEAR, CANDIDATE, policy="anomaly_veto")


def test_anomaly_veto_wrong_length_raises() -> None:
    with pytest.raises(ValueError):
        apply_safety_fusion(
            LINEAR, CANDIDATE, policy="anomaly_veto", anomaly_flag=[True, False]
        )


# ---------------------------------------------------------------------------
# attack_preserving_plus_anomaly_veto
# ---------------------------------------------------------------------------


def test_combined_policy_vetoes_all_attack_to_normal() -> None:
    """Combined policy is identical in effect to attack_preserving for final predictions."""
    result = apply_safety_fusion(
        LINEAR, CANDIDATE,
        policy="attack_preserving_plus_anomaly_veto",
        anomaly_flag=ANOMALY,
    )
    expected = [1, 1, 1, 1, 1, 1]
    np.testing.assert_array_equal(result.final_pred, expected)
    assert result.safety_veto_count == 3


def test_combined_policy_reason_breakdown() -> None:
    """Combined policy tracks anomaly-confirmed vs pure attack_preserving vetoes.

    Rows 0, 4 → anomaly_veto subset (attack→normal AND anomaly=True)
    Row  1   → attack_preserving only (attack→normal, anomaly=False)
    """
    result = apply_safety_fusion(
        LINEAR, CANDIDATE,
        policy="attack_preserving_plus_anomaly_veto",
        anomaly_flag=ANOMALY,
    )
    # anomaly_veto subset: rows 0, 4
    assert result.safety_veto_reason["anomaly_veto"] == 2
    # attack_preserving-only (non-anomaly) vetoes: row 1
    assert result.safety_veto_reason["attack_preserving"] == 1
    # total = 3
    assert result.safety_veto_count == 3


def test_combined_policy_requires_anomaly_flag() -> None:
    with pytest.raises(ValueError, match="anomaly_flag"):
        apply_safety_fusion(
            LINEAR, CANDIDATE, policy="attack_preserving_plus_anomaly_veto"
        )


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


def test_invalid_policy_raises() -> None:
    with pytest.raises(ValueError, match="Unknown fusion policy"):
        apply_safety_fusion(LINEAR, CANDIDATE, policy="bad_policy")


def test_mismatched_lengths_raise() -> None:
    with pytest.raises(ValueError):
        apply_safety_fusion([1, 0], [0, 1, 0], policy="none")


def test_non_binary_input_raises() -> None:
    with pytest.raises(ValueError, match="binary"):
        apply_safety_fusion([2, 0], [0, 1], policy="none")


def test_empty_arrays() -> None:
    result = apply_safety_fusion([], [], policy="attack_preserving")
    assert result.safety_veto_count == 0
    assert result.final_pred.shape == (0,)


def test_result_type() -> None:
    result = apply_safety_fusion(LINEAR, CANDIDATE, policy="none")
    assert isinstance(result, SafetyFusionResult)
    assert isinstance(result.final_pred, np.ndarray)
    assert isinstance(result.safety_veto_count, int)
    assert isinstance(result.safety_veto_reason, dict)
