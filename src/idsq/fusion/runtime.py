"""Runtime glue between resolved YAML config, anomaly artifacts, and fusion.

Phase 7/8/8b/9 used to call :func:`apply_safety_fusion` directly with a
hard-coded ``policy="attack_preserving"``.  This module centralises:

1. parsing the ``safety_fusion`` block of the resolved YAML config,
2. loading per-run anomaly artifacts (Phase 5b output),
3. picking a fallback policy when anomaly artifacts are unavailable,
4. presenting a single :class:`SafetyFusionRuntime` object that
   downstream phases use to apply fusion uniformly.

The implementation never mutates input arrays and never reads test
labels.  Anomaly thresholds are loaded from the frozen Phase 5b
artifacts (``runs/{run}/anomaly_scores/*.json``); they are *not* refit
here.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from idsq.anomaly.artifact_loader import (
    AnomalyRunArtifacts,
    load_run_anomaly_artifacts,
)
from idsq.fusion.policy import (
    FusionPolicy,
    SafetyFusionResult,
    apply_safety_fusion,
)

_log = logging.getLogger(__name__)

DEFAULT_POLICY = FusionPolicy.attack_preserving_plus_anomaly_normal_upgrade
DEFAULT_FALLBACK_POLICY = FusionPolicy.attack_preserving
DEFAULT_DETECTOR_NAME = "NormalGaussianMahalanobis"


@dataclass(frozen=True)
class SafetyFusionRuntime:
    """Resolved fusion config + (optionally) loaded anomaly artifacts.

    Attributes
    ----------
    policy:
        The policy actually in effect (after fallback resolution).
    requested_policy:
        The policy requested by the YAML config.  May differ from
        ``policy`` if anomaly artifacts were missing and a fallback was
        triggered.
    fallback_used:
        True if a fallback occurred (``policy != requested_policy``).
    anomaly:
        Loaded anomaly artifacts (or None when unavailable).
    detector_name:
        Detector name used / requested.
    """

    policy: FusionPolicy
    requested_policy: FusionPolicy
    fallback_used: bool
    detector_name: str
    anomaly: AnomalyRunArtifacts | None

    def apply(
        self,
        pred_linear: np.ndarray | list[int],
        pred_candidate: np.ndarray | list[int],
        *,
        split: str,
    ) -> SafetyFusionResult:
        """Apply the resolved policy on one split.

        ``pred_linear`` / ``pred_candidate`` must already be aligned with
        the row order this runtime was built against (same row_ids that
        Phase 5b used, otherwise pre-call ``load_with_alignment``).
        """
        flag = None
        if self._policy_needs_anomaly() and self.anomaly is not None:
            flag = self.anomaly.flag_for(split)
        return apply_safety_fusion(
            pred_linear,
            pred_candidate,
            policy=self.policy,
            anomaly_flag=flag,
        )

    def metadata(self) -> dict[str, Any]:
        """Return a JSON-serialisable description for run diagnostics."""
        out: dict[str, Any] = {
            "policy": self.policy.value,
            "requested_policy": self.requested_policy.value,
            "fallback_used": bool(self.fallback_used),
            "detector_name": self.detector_name,
        }
        if self.anomaly is not None:
            out["anomaly_threshold"] = float(self.anomaly.threshold)
            out["anomaly_threshold_strategy"] = (
                self.anomaly.threshold_strategy
            )
            out["anomaly_threshold_split_used"] = (
                self.anomaly.threshold_split_used
            )
        return out

    def _policy_needs_anomaly(self) -> bool:
        return self.policy in {
            FusionPolicy.anomaly_veto,
            FusionPolicy.attack_preserving_plus_anomaly_veto,
            FusionPolicy.anomaly_normal_upgrade,
            FusionPolicy.attack_preserving_plus_anomaly_normal_upgrade,
        }


def _coerce(policy_str: str | None, default: FusionPolicy) -> FusionPolicy:
    if not policy_str:
        return default
    try:
        return FusionPolicy(policy_str)
    except ValueError:
        valid = [m.value for m in FusionPolicy]
        msg = f"Unknown fusion policy {policy_str!r}; valid: {valid}"
        raise ValueError(msg) from None


def resolve_safety_fusion(
    *,
    run_root: Path,
    merged_config: Mapping[str, Any] | None = None,
    row_id_alignment: Mapping[str, np.ndarray] | None = None,
    strict: bool = False,
) -> SafetyFusionRuntime:
    """Resolve a :class:`SafetyFusionRuntime` for the current run.

    The resolution order is:

    1. Read ``safety_fusion`` block from *merged_config* (defaults
       applied if missing).
    2. Discover Phase 5b anomaly artifacts under ``run_root``.
    3. If the requested policy needs anomaly information but no
       artifacts were found, fall back to
       ``safety_fusion.fallback_when_anomaly_missing`` (default
       ``attack_preserving``) and emit a single warning.

    Parameters
    ----------
    run_root:
        Run root directory (``runs/{run_id}``).
    merged_config:
        Resolved YAML mapping (the dict produced by the config loader).
    row_id_alignment:
        Optional mapping ``{split: row_ids}`` used to align anomaly
        scores to the caller's row order.
    strict:
        When True, missing artifacts for an anomaly-policy raise.
    """
    cfg = (merged_config or {}).get("safety_fusion") or {}
    requested = _coerce(cfg.get("policy"), DEFAULT_POLICY)
    fallback = _coerce(
        cfg.get("fallback_when_anomaly_missing"), DEFAULT_FALLBACK_POLICY
    )
    detector_name = str(cfg.get("anomaly_detector") or DEFAULT_DETECTOR_NAME)

    needs_anomaly = requested in {
        FusionPolicy.anomaly_veto,
        FusionPolicy.attack_preserving_plus_anomaly_veto,
        FusionPolicy.anomaly_normal_upgrade,
        FusionPolicy.attack_preserving_plus_anomaly_normal_upgrade,
    }

    artifacts: AnomalyRunArtifacts | None = None
    if needs_anomaly:
        artifacts = load_run_anomaly_artifacts(
            run_root,
            detector_name=detector_name,
            row_id_alignment=row_id_alignment,
            strict=strict,
        )

    fallback_used = False
    final_policy = requested
    if needs_anomaly and artifacts is None:
        if strict:
            msg = (
                f"safety_fusion.policy={requested.value!r} requires anomaly "
                f"artifacts but none were found under {run_root}"
            )
            raise FileNotFoundError(msg)
        _log.warning(
            "safety_fusion: anomaly artifacts missing for detector=%s; "
            "policy %s downgraded to fallback %s. Run phase5b_anomaly_safety "
            "before phase7/8 to enable the anomaly arm.",
            detector_name,
            requested.value,
            fallback.value,
        )
        final_policy = fallback
        fallback_used = True

    return SafetyFusionRuntime(
        policy=final_policy,
        requested_policy=requested,
        fallback_used=fallback_used,
        detector_name=detector_name,
        anomaly=artifacts,
    )
