"""Metric tests."""

from __future__ import annotations

import pytest

from idsq.metrics import (
    SafetyFusionMetrics,
    binary_classification_metrics,
    confusion_counts,
    correction_harm_metrics,
    safety_fusion_metrics,
)


def test_binary_classification_metrics() -> None:
    y = [0, 0, 1, 1, 1]
    pred = [0, 1, 1, 0, 1]

    counts = confusion_counts(y, pred)
    metrics = binary_classification_metrics(y, pred)

    assert counts.tn == 1
    assert counts.fp == 1
    assert counts.fn == 1
    assert counts.tp == 2
    assert metrics["accuracy"] == pytest.approx(0.6)
    assert metrics["precision"] == pytest.approx(2 / 3)
    assert metrics["recall"] == pytest.approx(2 / 3)
    assert metrics["f2"] == pytest.approx(2 / 3)
    assert metrics["macro_f1"] == pytest.approx((0.5 + 2 / 3) / 2)


def test_correction_harm_fixture() -> None:
    metrics = correction_harm_metrics(
        y_true=[1, 1, 0, 1, 0, 1],
        pred_linear=[0, 1, 0, 1, 0, 0],
        pred_mixed=[1, 0, 1, 0, 0, 1],
        gate_mask=[True, True, True, True, True, True],
        rare_attack_mask=[True, True, False, False, False, False],
        novel_attack_mask=[False, False, False, False, False, True],
    )

    assert metrics.successful_correction == 2
    assert metrics.FN_recovered == 2
    assert metrics.rare_attack_FN_recovered == 1
    assert metrics.novel_attack_FN_recovered == 1
    assert metrics.harmful_override == 3
    assert metrics.FP_introduced == 1
    assert metrics.rare_to_normal_override == 1
    assert metrics.net_correction == -1
    assert metrics.as_dict()["FN_recovered"] == 2


# ---------------------------------------------------------------------------
# safety_fusion_metrics
# ---------------------------------------------------------------------------
#
# Toy fixture (all rows are gated):
#
# Row | linear | candidate | final | anomaly | y_true | notes
# ----+--------+-----------+-------+---------+--------+--------------------------
#   0 |   1    |     0     |   1   |  True   |   1    | a2n flip, veto, y=attack
#   1 |   1    |     0     |   0   |  False  |   1    | a2n flip, no veto, y=attack
#   2 |   0    |     1     |   1   |  True   |   0    | n2a flip, unchanged, y=normal
#   3 |   0    |     1     |   1   |  False  |   0    | n2a flip, unchanged, y=normal
#   4 |   1    |     0     |   1   |  True   |   1    | a2n flip, veto, y=attack
#
# Expected:
#   harmful_attack_to_normal  = 3  (rows 0,1,4 — candidate flipped a2n, y=attack)
#   harmful_normal_to_attack  = 2  (rows 2,3 — candidate flipped n2a, y=normal)
#   anomaly_false_alarm       = 1  (row 2 — anomaly=True, y=normal)
#   safety_veto_count         = 2  (rows 0,4 — final != candidate)
#   unknown_safety_catch      = 2  (rows 0,4 — veto applied, y=attack)
#   unknown_safety_miss       = 1  (row 1 — a2n flip, no veto, y=attack)
# ---------------------------------------------------------------------------


def test_safety_fusion_metrics_toy() -> None:
    m = safety_fusion_metrics(
        y_true=[1, 1, 0, 0, 1],
        pred_linear=[1, 1, 0, 0, 1],
        pred_candidate=[0, 0, 1, 1, 0],
        pred_final=[1, 0, 1, 1, 1],
        gate_mask=[True, True, True, True, True],
        anomaly_flag=[True, False, True, False, True],
        safety_veto_reason={"attack_preserving": 1, "anomaly_veto": 1},
    )

    assert isinstance(m, SafetyFusionMetrics)
    assert m.harmful_attack_to_normal == 3
    assert m.harmful_normal_to_attack == 2
    assert m.anomaly_false_alarm == 1
    assert m.safety_veto_count == 2
    assert m.unknown_safety_catch == 2
    assert m.unknown_safety_miss == 1
    assert m.safety_veto_reason == {"attack_preserving": 1, "anomaly_veto": 1}


def test_safety_fusion_metrics_as_dict() -> None:
    m = safety_fusion_metrics(
        y_true=[1, 1, 0, 0, 1],
        pred_linear=[1, 1, 0, 0, 1],
        pred_candidate=[0, 0, 1, 1, 0],
        pred_final=[1, 0, 1, 1, 1],
        gate_mask=[True, True, True, True, True],
        anomaly_flag=[True, False, True, False, True],
    )
    d = m.as_dict()
    assert d["harmful_attack_to_normal"] == 3
    assert d["harmful_normal_to_attack"] == 2
    assert d["anomaly_false_alarm"] == 1
    assert d["safety_veto_count"] == 2
    assert isinstance(d["safety_veto_reason"], dict)


def test_safety_fusion_metrics_none_policy() -> None:
    """When no vetoes are applied (final == candidate), catches=0 and misses=all a2n."""
    m = safety_fusion_metrics(
        y_true=[1, 1],
        pred_linear=[1, 1],
        pred_candidate=[0, 0],
        pred_final=[0, 0],
        gate_mask=[True, True],
    )
    assert m.safety_veto_count == 0
    assert m.unknown_safety_catch == 0
    assert m.unknown_safety_miss == 2
    assert m.harmful_attack_to_normal == 2


def test_safety_fusion_metrics_no_anomaly_false_alarm_without_flag() -> None:
    """Without anomaly_flag, anomaly_false_alarm is 0."""
    m = safety_fusion_metrics(
        y_true=[1, 0],
        pred_linear=[1, 0],
        pred_candidate=[0, 1],
        pred_final=[1, 1],
        gate_mask=[True, True],
        anomaly_flag=None,
    )
    assert m.anomaly_false_alarm == 0


def test_safety_fusion_metrics_gate_mask_filters_ungated_rows() -> None:
    """Harmful counts must only include gated rows."""
    m = safety_fusion_metrics(
        y_true=[1, 1],
        pred_linear=[1, 1],
        pred_candidate=[0, 0],
        pred_final=[0, 0],
        gate_mask=[True, False],
    )
    # Only row 0 is gated; row 1 excluded even though linear==1, candidate==0
    assert m.harmful_attack_to_normal == 1
    assert m.unknown_safety_miss == 1
