"""Safety fusion policies for blending linear and quantum head predictions.

Policy semantics
----------------
``none``
    No safety override; ``final = candidate``.

``attack_preserving``
    Block every ``linear=attack & candidate=normal`` flip.  Restores the
    linear attack label.  Anomaly information is ignored.

``anomaly_veto``
    Block ``attack→normal`` flips only when ``anomaly_flag=True``.  Less
    conservative than ``attack_preserving``: lets the candidate cancel a
    linear false-attack when the anomaly detector also believes the row
    looks normal.

``attack_preserving_plus_anomaly_veto``
    Apply ``attack_preserving`` for every ``attack→normal`` flip, but
    additionally **report** which of those vetoes were anomaly-confirmed
    (i.e. the safer subset).  ``final_pred`` is identical to
    ``attack_preserving``; the breakdown lives in ``safety_veto_reason``.

``anomaly_normal_upgrade``
    Force ``final=attack`` on rows where ``linear=normal`` AND
    ``candidate=normal`` AND ``anomaly_flag=True``.  Designed to catch
    *novel* attacks the linear and the supervised correction head both
    miss but the unsupervised anomaly detector flagged.  Caller is
    expected to pre-AND with the gate mask if upgrade should be
    inspection-budget limited.

``attack_preserving_plus_anomaly_normal_upgrade``
    Composite: blocks every ``attack→normal`` (attack_preserving) and
    *also* upgrades ``normal→attack`` whenever
    ``anomaly_flag=True & linear=normal & candidate=normal``.  This is
    the recommended "linear is precise, quantum and anomaly cooperatively
    extend recall on unseen attacks" policy.

``safety_veto_reason`` keys
---------------------------
``attack_preserving``      — attack→normal flips that were vetoed by the
                              attack-preserving rule (no anomaly info).
``anomaly_veto``           — subset of attack→normal vetoes where the
                              anomaly detector agreed the row is suspicious.
``anomaly_normal_upgrade`` — normal→normal rows the anomaly detector
                              upgraded to attack.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np


class FusionPolicy(str, Enum):
    """Safety fusion policy applied after gate mixing."""

    none = "none"
    attack_preserving = "attack_preserving"
    anomaly_veto = "anomaly_veto"
    attack_preserving_plus_anomaly_veto = "attack_preserving_plus_anomaly_veto"
    anomaly_normal_upgrade = "anomaly_normal_upgrade"
    attack_preserving_plus_anomaly_normal_upgrade = (
        "attack_preserving_plus_anomaly_normal_upgrade"
    )


@dataclass
class SafetyFusionResult:
    """Result of applying a safety fusion policy."""

    final_pred: np.ndarray
    safety_veto_count: int
    safety_veto_reason: dict[str, int] = field(default_factory=dict)


_POLICIES_REQUIRING_ANOMALY: frozenset[FusionPolicy] = frozenset(
    {
        FusionPolicy.anomaly_veto,
        FusionPolicy.attack_preserving_plus_anomaly_veto,
        FusionPolicy.anomaly_normal_upgrade,
        FusionPolicy.attack_preserving_plus_anomaly_normal_upgrade,
    }
)


def apply_safety_fusion(
    pred_linear: np.ndarray | list[int],
    pred_candidate: np.ndarray | list[int],
    *,
    policy: str | FusionPolicy,
    anomaly_flag: np.ndarray | list[bool] | None = None,
) -> SafetyFusionResult:
    """Apply a safety fusion policy to blend linear and candidate predictions.

    Parameters
    ----------
    pred_linear:
        Linear detector predictions (0=normal, 1=attack).
    pred_candidate:
        Candidate final predictions before safety fusion (0=normal, 1=attack).
    policy:
        Safety fusion policy name or :class:`FusionPolicy` value.
    anomaly_flag:
        Boolean array indicating that the unsupervised anomaly detector
        triggered.  Required for every ``*anomaly*`` policy.

    Returns
    -------
    SafetyFusionResult
        Final predictions and veto/upgrade metadata.
    """
    p = _coerce_policy(policy)
    linear = _as_binary(pred_linear, "pred_linear")
    candidate = _as_binary(pred_candidate, "pred_candidate")
    if linear.shape[0] != candidate.shape[0]:
        msg = "pred_linear and pred_candidate must have the same length"
        raise ValueError(msg)

    n = linear.shape[0]
    final = candidate.copy()
    veto_reason: dict[str, int] = {}

    if p == FusionPolicy.none:
        return SafetyFusionResult(
            final_pred=final,
            safety_veto_count=0,
            safety_veto_reason={},
        )

    anom = (
        _require_anomaly_flag(anomaly_flag, n)
        if p in _POLICIES_REQUIRING_ANOMALY
        else None
    )

    flip_a2n = (linear == 1) & (candidate == 0)
    normal_stays = (linear == 0) & (candidate == 0)

    if p == FusionPolicy.attack_preserving:
        final[flip_a2n] = 1
        count = int(np.sum(flip_a2n))
        veto_reason["attack_preserving"] = count
        return SafetyFusionResult(
            final_pred=final,
            safety_veto_count=count,
            safety_veto_reason=veto_reason,
        )

    if p == FusionPolicy.anomaly_veto:
        assert anom is not None
        veto_mask = flip_a2n & anom
        final[veto_mask] = 1
        count = int(np.sum(veto_mask))
        veto_reason["anomaly_veto"] = count
        return SafetyFusionResult(
            final_pred=final,
            safety_veto_count=count,
            safety_veto_reason=veto_reason,
        )

    if p == FusionPolicy.attack_preserving_plus_anomaly_veto:
        assert anom is not None
        final[flip_a2n] = 1
        ap_only_count = int(np.sum(flip_a2n & ~anom))
        av_count = int(np.sum(flip_a2n & anom))
        veto_reason["attack_preserving"] = ap_only_count
        veto_reason["anomaly_veto"] = av_count
        total = int(np.sum(flip_a2n))
        return SafetyFusionResult(
            final_pred=final,
            safety_veto_count=total,
            safety_veto_reason=veto_reason,
        )

    if p == FusionPolicy.anomaly_normal_upgrade:
        assert anom is not None
        upgrade_mask = normal_stays & anom
        final[upgrade_mask] = 1
        count = int(np.sum(upgrade_mask))
        veto_reason["anomaly_normal_upgrade"] = count
        return SafetyFusionResult(
            final_pred=final,
            safety_veto_count=count,
            safety_veto_reason=veto_reason,
        )

    # attack_preserving_plus_anomaly_normal_upgrade
    assert anom is not None
    upgrade_mask = normal_stays & anom
    final[flip_a2n] = 1
    final[upgrade_mask] = 1
    ap_only_count = int(np.sum(flip_a2n & ~anom))
    av_count = int(np.sum(flip_a2n & anom))
    upgrade_count = int(np.sum(upgrade_mask))
    veto_reason["attack_preserving"] = ap_only_count
    veto_reason["anomaly_veto"] = av_count
    veto_reason["anomaly_normal_upgrade"] = upgrade_count
    total = int(np.sum(flip_a2n)) + upgrade_count
    return SafetyFusionResult(
        final_pred=final,
        safety_veto_count=total,
        safety_veto_reason=veto_reason,
    )


def _coerce_policy(policy: str | FusionPolicy) -> FusionPolicy:
    try:
        return FusionPolicy(
            str(policy) if not isinstance(policy, FusionPolicy) else policy.value
        )
    except ValueError:
        valid = [m.value for m in FusionPolicy]
        msg = f"Unknown fusion policy {policy!r}. Valid values: {valid}"
        raise ValueError(msg) from None


def _as_binary(values: np.ndarray | list[int], name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.int8).reshape(-1).copy()
    if not np.isin(arr, [0, 1]).all():
        msg = f"{name} must contain only binary labels 0/1"
        raise ValueError(msg)
    return arr


def _require_anomaly_flag(
    anomaly_flag: np.ndarray | list[bool] | None,
    n: int,
) -> np.ndarray:
    if anomaly_flag is None:
        msg = (
            "anomaly_flag is required for anomaly_veto / "
            "anomaly_normal_upgrade and their combined policies"
        )
        raise ValueError(msg)
    anom = np.asarray(anomaly_flag, dtype=bool).reshape(-1)
    if anom.shape[0] != n:
        msg = f"anomaly_flag must have length {n}, got {anom.shape[0]}"
        raise ValueError(msg)
    return anom
