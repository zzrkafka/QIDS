"""Correction vs harmful override metrics relative to frozen Linear-only."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class CorrectionHarmMetrics:
    """Counts for gated mixed predictions relative to Linear-only."""

    successful_correction: int
    FN_recovered: int
    rare_attack_FN_recovered: int
    novel_attack_FN_recovered: int
    harmful_override: int
    FP_introduced: int
    rare_to_normal_override: int
    net_correction: int

    def as_dict(self) -> dict[str, int]:
        """Return JSON-serializable metric names required by the protocol."""
        return {
            "successful_correction": self.successful_correction,
            "FN_recovered": self.FN_recovered,
            "rare_attack_FN_recovered": self.rare_attack_FN_recovered,
            "novel_attack_FN_recovered": self.novel_attack_FN_recovered,
            "harmful_override": self.harmful_override,
            "FP_introduced": self.FP_introduced,
            "rare_to_normal_override": self.rare_to_normal_override,
            "net_correction": self.net_correction,
        }


def correction_harm_metrics(
    y_true: np.ndarray | list[int],
    pred_linear: np.ndarray | list[int],
    pred_mixed: np.ndarray | list[int],
    gate_mask: np.ndarray | list[bool],
    *,
    rare_attack_mask: np.ndarray | list[bool] | None = None,
    novel_attack_mask: np.ndarray | list[bool] | None = None,
) -> CorrectionHarmMetrics:
    """
    Compute correction/harm counts among invoked rows.

    Labels use the project convention: ``0`` normal, ``1`` attack.
    """
    y = _as_binary(y_true, name="y_true")
    linear = _as_binary(pred_linear, name="pred_linear")
    mixed = _as_binary(pred_mixed, name="pred_mixed")
    gate = np.asarray(gate_mask, dtype=bool).reshape(-1)
    _require_same_length(y, linear, mixed, gate)

    rare = _optional_mask(rare_attack_mask, y.shape[0], name="rare_attack_mask")
    novel = _optional_mask(novel_attack_mask, y.shape[0], name="novel_attack_mask")

    linear_correct = linear == y
    mixed_correct = mixed == y
    successful = gate & ~linear_correct & mixed_correct
    harmful = gate & linear_correct & ~mixed_correct
    fn_recovered = successful & (y == 1) & (linear == 0) & (mixed == 1)
    fp_introduced = harmful & (y == 0) & (linear == 0) & (mixed == 1)
    rare_to_normal = harmful & rare & (y == 1) & (linear == 1) & (mixed == 0)

    successful_count = int(np.sum(successful))
    harmful_count = int(np.sum(harmful))
    return CorrectionHarmMetrics(
        successful_correction=successful_count,
        FN_recovered=int(np.sum(fn_recovered)),
        rare_attack_FN_recovered=int(np.sum(fn_recovered & rare)),
        novel_attack_FN_recovered=int(np.sum(fn_recovered & novel)),
        harmful_override=harmful_count,
        FP_introduced=int(np.sum(fp_introduced)),
        rare_to_normal_override=int(np.sum(rare_to_normal)),
        net_correction=successful_count - harmful_count,
    )


@dataclass
class SafetyFusionMetrics:
    """Metrics specific to safety fusion policy evaluation."""

    harmful_attack_to_normal: int
    harmful_normal_to_attack: int
    anomaly_false_alarm: int
    unknown_safety_catch: int
    unknown_safety_miss: int
    safety_veto_count: int
    safety_veto_reason: dict[str, int] = field(default_factory=dict)

    def as_dict(self) -> dict[str, object]:
        """Return JSON-serializable metric dict."""
        return {
            "harmful_attack_to_normal": self.harmful_attack_to_normal,
            "harmful_normal_to_attack": self.harmful_normal_to_attack,
            "anomaly_false_alarm": self.anomaly_false_alarm,
            "unknown_safety_catch": self.unknown_safety_catch,
            "unknown_safety_miss": self.unknown_safety_miss,
            "safety_veto_count": self.safety_veto_count,
            "safety_veto_reason": dict(self.safety_veto_reason),
        }


def safety_fusion_metrics(
    y_true: np.ndarray | list[int],
    pred_linear: np.ndarray | list[int],
    pred_candidate: np.ndarray | list[int],
    pred_final: np.ndarray | list[int],
    gate_mask: np.ndarray | list[bool],
    *,
    anomaly_flag: np.ndarray | list[bool] | None = None,
    safety_veto_reason: dict[str, int] | None = None,
) -> SafetyFusionMetrics:
    """Compute safety-fusion-specific metrics over gated rows.

    Parameters
    ----------
    y_true:
        Ground-truth binary labels (0=normal, 1=attack).
    pred_linear:
        Frozen linear detector predictions.
    pred_candidate:
        Candidate mixed predictions before safety fusion.
    pred_final:
        Final predictions after safety fusion policy was applied.
    gate_mask:
        Boolean mask; True where the quantum correction gate was invoked.
    anomaly_flag:
        Optional boolean mask; True where the anomaly detector triggered.
    safety_veto_reason:
        Reason-count dict produced by ``apply_safety_fusion``; pass-through
        stored verbatim in the result.

    Metric definitions
    ------------------
    harmful_attack_to_normal:
        Gated rows where candidate flipped attack→normal, y_true=attack.
    harmful_normal_to_attack:
        Gated rows where candidate flipped normal→attack, y_true=normal.
    anomaly_false_alarm:
        Rows where anomaly_flag=True and y_true=normal.
    unknown_safety_catch:
        Rows where safety policy vetoed (final != candidate),
        linear=attack, candidate=normal, y_true=attack.
        The veto correctly preserved the attack label.
    unknown_safety_miss:
        Gated rows where candidate flipped attack→normal, safety did NOT veto,
        and y_true=attack. The policy should have caught this.
    safety_veto_count:
        Total rows where final_pred != pred_candidate.
    safety_veto_reason:
        Pass-through dict from ``apply_safety_fusion``.
    """
    y = _as_binary(y_true, name="y_true")
    linear = _as_binary(pred_linear, name="pred_linear")
    candidate = _as_binary(pred_candidate, name="pred_candidate")
    final = _as_binary(pred_final, name="pred_final")
    gate = np.asarray(gate_mask, dtype=bool).reshape(-1)
    _require_same_length(y, linear, candidate, final, gate)

    n = y.shape[0]
    anom = _optional_mask(anomaly_flag, n, name="anomaly_flag")

    # Candidate-level flip masks (within gated rows)
    cand_flip_a2n = gate & (linear == 1) & (candidate == 0)
    cand_flip_n2a = gate & (linear == 0) & (candidate == 1)

    harmful_a2n = int(np.sum(cand_flip_a2n & (y == 1)))
    harmful_n2a = int(np.sum(cand_flip_n2a & (y == 0)))
    anomaly_fa = int(np.sum(anom & (y == 0)))

    # Safety policy changed the output
    veto_applied = final != candidate
    veto_count = int(np.sum(veto_applied))

    # Correct veto: policy blocked an attack→normal flip that would have been harmful
    safety_catch = int(
        np.sum(veto_applied & (linear == 1) & (candidate == 0) & (y == 1))
    )

    # Missed veto: candidate flipped attack→normal, policy didn't block, y_true=attack
    safety_miss = int(np.sum(~veto_applied & cand_flip_a2n & (y == 1)))

    return SafetyFusionMetrics(
        harmful_attack_to_normal=harmful_a2n,
        harmful_normal_to_attack=harmful_n2a,
        anomaly_false_alarm=anomaly_fa,
        unknown_safety_catch=safety_catch,
        unknown_safety_miss=safety_miss,
        safety_veto_count=veto_count,
        safety_veto_reason=dict(safety_veto_reason) if safety_veto_reason else {},
    )


def _as_binary(values: np.ndarray | list[int], *, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.int8).reshape(-1)
    if not np.isin(arr, [0, 1]).all():
        msg = f"{name} must contain only binary labels 0/1"
        raise ValueError(msg)
    return arr


def _optional_mask(
    values: np.ndarray | list[bool] | None,
    n_rows: int,
    *,
    name: str,
) -> np.ndarray:
    if values is None:
        return np.zeros(n_rows, dtype=bool)
    mask = np.asarray(values, dtype=bool).reshape(-1)
    if mask.shape[0] != n_rows:
        msg = f"{name} must have length {n_rows}"
        raise ValueError(msg)
    return mask


def _require_same_length(*arrays: np.ndarray) -> None:
    lengths = {arr.shape[0] for arr in arrays}
    if len(lengths) != 1:
        msg = "all metric inputs must have the same length"
        raise ValueError(msg)

