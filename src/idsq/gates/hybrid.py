"""Anomaly-augmented IDS-FN hybrid risk gate.

Risk score formula
------------------
.. code-block:: text

    risk_score = rank_pct(low_margin_priority)
               + beta  * I[pred_linear = normal]
               + lam   * rank_pct(anomaly_score)

Where:

* ``rank_pct`` maps any score to its percentile in the
  ``validation_calibration_threshold`` distribution (frozen; never refit on
  validation_select or test).
* ``beta`` and ``lam`` (lambda) are selected on ``validation_select`` subject
  to harmful-override and FP-increase constraints.
* The risk threshold is frozen on ``validation_calibration_threshold``.
* Test scoring uses the frozen threshold **and** the frozen
  validation-derived percentile distributions for both components.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from idsq.gates.ids_fn import (
    DEFAULT_BETA_GRID,
    PRIORITY_EPS,
    _as_1d_float,
    _python_scalar,
    _row_sort_key,
    _stable_high_risk_indices,
    _target_count,
    _validate_rho,
    low_margin_priority,
    rank_pct_from_validation,
)
from idsq.gates.selection import MAX_RELATIVE_INCREASE, make_gated_predictions
from idsq.metrics.correction_harm import CorrectionHarmMetrics, correction_harm_metrics

# ── Default grids ─────────────────────────────────────────────────────────────

DEFAULT_LAMBDA_GRID: tuple[float, ...] = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0)


# ── Frozen gate dataclass ─────────────────────────────────────────────────────


@dataclass(frozen=True)
class HybridIDSFNGate:
    """Frozen hybrid IDS-FN + anomaly risk gate.

    Attributes
    ----------
    beta:
        Weight for ``I[pred_linear = normal]`` (encourages inspection of
        borderline normal predictions).
    lam:
        Weight for the anomaly-score rank-percentile term.
    risk_threshold:
        Minimum risk score required to invoke the correction head.
        Frozen on ``validation_calibration_threshold``.
    validation_priority_scores:
        Low-margin priority scores from the calibration split.  Used as the
        reference distribution for ``rank_pct`` on any other split.
    validation_anomaly_scores:
        Anomaly scores from the calibration split.  Used as the reference
        distribution for ``rank_pct`` on any other split.
    rho:
        Target invocation rate used when freezing the threshold.
    detector_id:
        Name of the anomaly detector that produced the anomaly scores.
    validation_row_ids:
        Row identifiers of calibration-split rows selected by the frozen
        threshold (for reproducibility audits).
    validation_invocation_rate:
        Observed invocation rate on ``validation_calibration_threshold``.
    anomaly_driven_rate:
        Fraction of calibration invocations where removing the anomaly term
        would have dropped the row below the threshold.
    split:
        The split on which the threshold was frozen (always
        ``"validation_calibration_threshold"``).
    """

    beta: float
    lam: float
    risk_threshold: float
    validation_priority_scores: np.ndarray
    validation_anomaly_scores: np.ndarray
    rho: float
    detector_id: str
    validation_row_ids: tuple[Any, ...]
    validation_invocation_rate: float
    anomaly_driven_rate: float
    split: str = "validation_calibration_threshold"
    # Samples whose anomaly score rank-pct exceeds this value AND whose linear
    # prediction is normal are routed unconditionally, bypassing the risk
    # threshold.  Set to 1.0 to disable.  Default 0.90 routes the top 10 % of
    # anomalous-normal samples regardless of margin uncertainty.
    forced_anomaly_pct: float = 0.90

    def apply(
        self,
        probabilities: np.ndarray | list[float],
        anomaly_scores: np.ndarray | list[float],
        tau_linear: float,
    ) -> np.ndarray:
        """Apply the frozen gate to any split.

        Parameters
        ----------
        probabilities:
            Calibrated linear probabilities for the target split.
        anomaly_scores:
            Anomaly scores (higher = more anomalous) for the target split.
        tau_linear:
            Linear classifier threshold.

        Returns
        -------
        np.ndarray of bool
            True where the correction head should be invoked.
        """
        probs = _as_1d_float(probabilities, name="probabilities")
        anomaly = _as_1d_float(anomaly_scores, name="anomaly_scores")

        risk = hybrid_risk_scores(
            probs,
            anomaly,
            tau_linear,
            beta=self.beta,
            lam=self.lam,
            validation_priority_scores=self.validation_priority_scores,
            validation_anomaly_scores=self.validation_anomaly_scores,
        )
        gate_mask = risk >= self.risk_threshold

        # Force-route samples in the top (1 - forced_anomaly_pct) of anomaly
        # scores that the linear model also labelled as normal.  These are the
        # candidates most likely to be novel attacks.
        if self.forced_anomaly_pct < 1.0:
            anomaly_rank = rank_pct_from_validation(
                self.validation_anomaly_scores, anomaly
            )
            force_mask = (anomaly_rank >= self.forced_anomaly_pct) & (
                probs < float(tau_linear)
            )
            gate_mask = gate_mask | force_mask

        return gate_mask

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-serializable representation of the frozen gate."""
        return {
            "gate_type": "HybridIDSFNGate",
            "beta": self.beta,
            "lam": self.lam,
            "risk_threshold": self.risk_threshold,
            "rho": self.rho,
            "detector_id": self.detector_id,
            "split": self.split,
            "forced_anomaly_pct": self.forced_anomaly_pct,
            "validation_invocation_rate": self.validation_invocation_rate,
            "anomaly_driven_rate": self.anomaly_driven_rate,
            "validation_priority_scores_shape": list(self.validation_priority_scores.shape),
            "validation_anomaly_scores_shape": list(self.validation_anomaly_scores.shape),
            "validation_row_ids": list(self.validation_row_ids),
        }


@dataclass(frozen=True)
class HybridThresholdFit:
    """Result of freezing the hybrid gate threshold on the calibration split."""

    gate: HybridIDSFNGate
    validation_mask: np.ndarray
    validation_risk_scores: np.ndarray
    validation_anomaly_rank_pct: np.ndarray


# ── Risk score computation ────────────────────────────────────────────────────


def hybrid_risk_scores(
    probabilities: np.ndarray | list[float],
    anomaly_scores: np.ndarray | list[float],
    tau_linear: float,
    *,
    beta: float,
    lam: float,
    validation_priority_scores: np.ndarray | list[float],
    validation_anomaly_scores: np.ndarray | list[float],
) -> np.ndarray:
    """Compute hybrid risk scores for any split.

    .. code-block:: text

        risk = rank_pct(priority; val_priority)
             + beta  * I[pred_linear = normal]
             + lam   * rank_pct(anomaly; val_anomaly)

    The ``rank_pct`` functions use the **validation-calibration** distributions
    as reference, so the score is comparable across splits without refitting.

    Parameters
    ----------
    probabilities:
        Calibrated linear probabilities (any split).
    anomaly_scores:
        Anomaly scores, higher = more anomalous (any split).
    tau_linear:
        Linear classifier threshold.
    beta:
        Weight for the ``I[pred_linear = normal]`` indicator term.
    lam:
        Weight for the anomaly rank-percentile term.
    validation_priority_scores:
        Reference priority distribution (from validation_calibration_threshold).
    validation_anomaly_scores:
        Reference anomaly score distribution (from validation_calibration_threshold).

    Returns
    -------
    np.ndarray of float64, shape ``[n]``.
    """
    probs = _as_1d_float(probabilities, name="probabilities")
    anomaly = _as_1d_float(anomaly_scores, name="anomaly_scores")
    if probs.shape[0] != anomaly.shape[0]:
        msg = "probabilities and anomaly_scores must have the same length"
        raise ValueError(msg)

    priority = low_margin_priority(probs, tau_linear)
    rank_pct_p = rank_pct_from_validation(validation_priority_scores, priority)
    rank_pct_a = rank_pct_from_validation(validation_anomaly_scores, anomaly)
    pred_normal = (probs < float(tau_linear)).astype(np.float64)

    return rank_pct_p + float(beta) * pred_normal + float(lam) * rank_pct_a


# ── Threshold fitting on calibration split ────────────────────────────────────


def fit_hybrid_threshold(
    probabilities: np.ndarray | list[float],
    anomaly_scores: np.ndarray | list[float],
    tau_linear: float,
    row_ids: np.ndarray | list[Any],
    *,
    beta: float,
    lam: float,
    rho: float,
    detector_id: str,
    forced_anomaly_pct: float = 0.90,
) -> HybridThresholdFit:
    """Freeze the hybrid gate risk threshold on ``validation_calibration_threshold``.

    The percentile reference distributions are built from the calibration split
    itself (self-distribution); all subsequent splits use these frozen
    distributions without re-fitting.

    Parameters
    ----------
    probabilities:
        Calibrated linear probabilities for the calibration split.
    anomaly_scores:
        Anomaly scores for the calibration split.
    tau_linear:
        Linear classifier threshold.
    row_ids:
        Row identifiers aligned with *probabilities*.
    beta:
        Weight for ``I[pred_linear = normal]``.
    lam:
        Weight for the anomaly rank-percentile term.
    rho:
        Target fraction of calibration rows to invoke.
    detector_id:
        Identifier for the anomaly detector (stored in the gate artifact).
    """
    probs = _as_1d_float(probabilities, name="probabilities")
    anomaly = _as_1d_float(anomaly_scores, name="anomaly_scores")
    rows = np.asarray(row_ids, dtype=object).reshape(-1)

    if probs.shape[0] != anomaly.shape[0] or probs.shape[0] != rows.shape[0]:
        msg = "probabilities, anomaly_scores, and row_ids must have the same length"
        raise ValueError(msg)

    rho_value = _validate_rho(rho)

    # Build self-distributions from calibration data (frozen for other splits).
    priority = low_margin_priority(probs, tau_linear)

    risk = hybrid_risk_scores(
        probs,
        anomaly,
        tau_linear,
        beta=beta,
        lam=lam,
        validation_priority_scores=priority,
        validation_anomaly_scores=anomaly,
    )
    rank_pct_a = rank_pct_from_validation(anomaly, anomaly)

    target = _target_count(probs.shape[0], rho_value)
    selected = np.asarray(
        _stable_high_risk_indices(risk, rows)[:target],
        dtype=np.int64,
    )

    mask = np.zeros(probs.shape[0], dtype=bool)
    if selected.size:
        mask[selected] = True
        threshold = float(np.min(risk[selected]))
    else:
        threshold = np.inf

    # Anomaly-driven: gated rows that would fall below threshold without the
    # anomaly term.
    risk_without_anomaly = risk - float(lam) * rank_pct_a
    anomaly_driven = mask & (risk_without_anomaly < threshold)
    anomaly_driven_rate = (
        float(np.mean(anomaly_driven[mask])) if mask.any() else 0.0
    )

    gate = HybridIDSFNGate(
        beta=float(beta),
        lam=float(lam),
        risk_threshold=threshold,
        validation_priority_scores=priority.copy(),
        validation_anomaly_scores=anomaly.copy(),
        rho=rho_value,
        detector_id=detector_id,
        validation_row_ids=tuple(
            _python_scalar(v) for v in rows[selected].tolist()
        ),
        validation_invocation_rate=float(np.mean(mask)) if mask.size else 0.0,
        anomaly_driven_rate=anomaly_driven_rate,
        forced_anomaly_pct=float(forced_anomaly_pct),
    )
    return HybridThresholdFit(
        gate=gate,
        validation_mask=mask,
        validation_risk_scores=risk,
        validation_anomaly_rank_pct=rank_pct_a,
    )


# ── Beta/lambda selection on validation_select ────────────────────────────────


@dataclass(frozen=True)
class HybridCandidate:
    """Validation_select metrics for one (beta, lambda) pair."""

    beta: float
    lam: float
    gate: HybridIDSFNGate
    metrics: CorrectionHarmMetrics
    invocation_rate: float
    primary_score: int
    harmful_relative_increase: float
    fp_introduced_relative_increase: float
    eligible: bool


@dataclass(frozen=True)
class HybridBetaLambdaSelection:
    """Selected (beta, lambda) pair and all evaluated candidates."""

    selected: HybridCandidate
    candidates: tuple[HybridCandidate, ...]
    low_margin_reference: CorrectionHarmMetrics


def select_hybrid_beta_lambda(
    *,
    validation_select_probabilities: np.ndarray | list[float],
    validation_select_anomaly_scores: np.ndarray | list[float],
    validation_select_y_true: np.ndarray | list[int],
    validation_select_pred_linear: np.ndarray | list[int],
    validation_select_pred_head: np.ndarray | list[int],
    validation_calibration_probabilities: np.ndarray | list[float],
    validation_calibration_anomaly_scores: np.ndarray | list[float],
    validation_calibration_row_ids: np.ndarray | list[object],
    tau_linear: float,
    rho: float,
    low_margin_validation_select_mask: np.ndarray | list[bool],
    detector_id: str,
    beta_grid: tuple[float, ...] | list[float] = DEFAULT_BETA_GRID,
    lambda_grid: tuple[float, ...] | list[float] = DEFAULT_LAMBDA_GRID,
    rare_attack_mask: np.ndarray | list[bool] | None = None,
    novel_attack_mask: np.ndarray | list[bool] | None = None,
    forced_anomaly_pct: float = 0.90,
) -> HybridBetaLambdaSelection:
    """Select (beta, lambda) on ``validation_select`` under harm constraints.

    For every ``(beta, lambda)`` pair:

    1. Freeze the hybrid threshold on ``validation_calibration_threshold``.
    2. Apply the frozen gate to ``validation_select`` using the frozen
       calibration-split percentile distributions.
    3. Evaluate correction/harm metrics.

    Eligible candidates satisfy both:

    * ``harmful_override_relative_increase`` ≤ 10 % vs low-margin reference.
    * ``FP_introduced_relative_increase`` ≤ 10 % vs low-margin reference.

    Tie-breaking among eligible candidates (descending priority):

    1. Highest ``primary_score`` (= FN_recovered − harmful_override).
    2. Highest ``FN_recovered``.
    3. Lowest ``harmful_override``.
    4. Lowest ``lam`` (prefer less anomaly contribution for parsimony).
    5. Lowest ``beta``.

    Parameters
    ----------
    validation_select_probabilities:
        Linear calibrated probabilities for ``validation_select``.
    validation_select_anomaly_scores:
        Anomaly scores for ``validation_select``.
    validation_select_y_true:
        True labels (0/1) for ``validation_select``.
    validation_select_pred_linear:
        Frozen linear predictions for ``validation_select``.
    validation_select_pred_head:
        Correction head predictions for ``validation_select``.
    validation_calibration_probabilities:
        Linear calibrated probabilities for ``validation_calibration_threshold``.
    validation_calibration_anomaly_scores:
        Anomaly scores for ``validation_calibration_threshold``.
    validation_calibration_row_ids:
        Row identifiers for ``validation_calibration_threshold``.
    tau_linear:
        Linear classifier threshold.
    rho:
        Target invocation rate used for threshold freezing.
    low_margin_validation_select_mask:
        Boolean mask indicating low-margin rows on ``validation_select``
        (used to compute the low-margin baseline reference).
    detector_id:
        Identifier for the anomaly detector.
    beta_grid:
        Grid of beta values to evaluate.
    lambda_grid:
        Grid of lambda values to evaluate.
    rare_attack_mask:
        Optional rare-attack mask for ``validation_select``.
    novel_attack_mask:
        Optional novel-attack mask for ``validation_select``.
    """
    from idsq.gates.selection import _as_binary, _as_1d_float as _sel_1d_float, _require_length

    probs_sel = _as_1d_float(
        validation_select_probabilities,
        name="validation_select_probabilities",
    )
    anomaly_sel = _as_1d_float(
        validation_select_anomaly_scores,
        name="validation_select_anomaly_scores",
    )
    pred_linear = _as_binary(
        validation_select_pred_linear, name="validation_select_pred_linear"
    )
    pred_head = _as_binary(
        validation_select_pred_head, name="validation_select_pred_head"
    )
    low_margin_mask = np.asarray(
        low_margin_validation_select_mask, dtype=bool
    ).reshape(-1)
    _require_length(probs_sel, anomaly_sel, pred_linear, pred_head, low_margin_mask)

    # Low-margin reference (baseline for harm constraints).
    low_margin_mixed = make_gated_predictions(pred_linear, pred_head, low_margin_mask)
    low_margin_reference = correction_harm_metrics(
        validation_select_y_true,
        pred_linear,
        low_margin_mixed,
        low_margin_mask,
        rare_attack_mask=rare_attack_mask,
        novel_attack_mask=novel_attack_mask,
    )

    candidates = tuple(
        _evaluate_hybrid_candidate(
            beta=float(b),
            lam=float(l),
            validation_select_probabilities=probs_sel,
            validation_select_anomaly_scores=anomaly_sel,
            validation_select_y_true=validation_select_y_true,
            validation_select_pred_linear=pred_linear,
            validation_select_pred_head=pred_head,
            validation_calibration_probabilities=validation_calibration_probabilities,
            validation_calibration_anomaly_scores=validation_calibration_anomaly_scores,
            validation_calibration_row_ids=validation_calibration_row_ids,
            tau_linear=tau_linear,
            rho=rho,
            detector_id=detector_id,
            low_margin_reference=low_margin_reference,
            rare_attack_mask=rare_attack_mask,
            novel_attack_mask=novel_attack_mask,
            forced_anomaly_pct=forced_anomaly_pct,
        )
        for b in beta_grid
        for l in lambda_grid
    )

    eligible = tuple(c for c in candidates if c.eligible)
    if not eligible:
        msg = (
            "No (beta, lambda) pair satisfies the harmful-override and "
            "FP-increase constraints.  Consider widening the grids or "
            "relaxing MAX_RELATIVE_INCREASE."
        )
        raise ValueError(msg)

    selected = max(eligible, key=hybrid_candidate_sort_key)
    return HybridBetaLambdaSelection(
        selected=selected,
        candidates=candidates,
        low_margin_reference=low_margin_reference,
    )


def hybrid_candidate_sort_key(
    candidate: HybridCandidate,
) -> tuple[int, int, int, float, float]:
    """Protocol tie-breakers for hybrid gate selection.

    Lambda is no longer penalised: anomaly-signal contribution is desirable
    for novel-attack routing, so we break ties in favour of *higher* lambda.
    """
    return (
        candidate.primary_score,
        candidate.metrics.FN_recovered,
        -candidate.metrics.harmful_override,
        candidate.lam,    # prefer higher lambda (more anomaly sensitivity)
        -candidate.beta,
    )


def _evaluate_hybrid_candidate(
    *,
    beta: float,
    lam: float,
    validation_select_probabilities: np.ndarray,
    validation_select_anomaly_scores: np.ndarray,
    validation_select_y_true: np.ndarray | list[int],
    validation_select_pred_linear: np.ndarray,
    validation_select_pred_head: np.ndarray,
    validation_calibration_probabilities: np.ndarray | list[float],
    validation_calibration_anomaly_scores: np.ndarray | list[float],
    validation_calibration_row_ids: np.ndarray | list[object],
    tau_linear: float,
    rho: float,
    detector_id: str,
    low_margin_reference: CorrectionHarmMetrics,
    rare_attack_mask: np.ndarray | list[bool] | None,
    novel_attack_mask: np.ndarray | list[bool] | None,
    forced_anomaly_pct: float = 0.90,
) -> HybridCandidate:
    # Freeze threshold on calibration.
    threshold_fit = fit_hybrid_threshold(
        validation_calibration_probabilities,
        validation_calibration_anomaly_scores,
        tau_linear,
        validation_calibration_row_ids,
        beta=beta,
        lam=lam,
        rho=rho,
        detector_id=detector_id,
        forced_anomaly_pct=forced_anomaly_pct,
    )
    # Apply frozen gate to validation_select using calibration distributions.
    gate_mask = threshold_fit.gate.apply(
        validation_select_probabilities,
        validation_select_anomaly_scores,
        tau_linear,
    )
    mixed = make_gated_predictions(
        validation_select_pred_linear,
        validation_select_pred_head,
        gate_mask,
    )
    metrics = correction_harm_metrics(
        validation_select_y_true,
        validation_select_pred_linear,
        mixed,
        gate_mask,
        rare_attack_mask=rare_attack_mask,
        novel_attack_mask=novel_attack_mask,
    )
    harmful_increase = _relative_increase(
        metrics.harmful_override,
        low_margin_reference.harmful_override,
    )
    fp_increase = _relative_increase(
        metrics.FP_introduced,
        low_margin_reference.FP_introduced,
    )
    return HybridCandidate(
        beta=beta,
        lam=lam,
        gate=threshold_fit.gate,
        metrics=metrics,
        invocation_rate=float(np.mean(gate_mask)) if gate_mask.size else 0.0,
        primary_score=metrics.FN_recovered - metrics.harmful_override,
        harmful_relative_increase=harmful_increase,
        fp_introduced_relative_increase=fp_increase,
        eligible=(
            harmful_increase <= MAX_RELATIVE_INCREASE
            and fp_increase <= MAX_RELATIVE_INCREASE
        ),
    )


def _relative_increase(candidate: int, reference: int) -> float:
    if candidate <= reference:
        return 0.0
    if reference == 0:
        return np.inf
    return float(candidate - reference) / float(reference)


# ── Diagnostics ───────────────────────────────────────────────────────────────


def hybrid_gate_diagnostics(
    gate_mask: np.ndarray | list[bool],
    risk_scores: np.ndarray | list[float],
    anomaly_rank_pct: np.ndarray | list[float],
    *,
    gate: HybridIDSFNGate,
    split: str,
    extra: dict[str, object] | None = None,
) -> dict[str, object]:
    """Return JSON-ready diagnostics for a hybrid gate application.

    Parameters
    ----------
    gate_mask:
        Boolean invocation mask for *split*.
    risk_scores:
        Full hybrid risk scores for *split*.
    anomaly_rank_pct:
        Anomaly-score rank percentile values for *split* (using the frozen
        validation distribution).
    gate:
        The frozen :class:`HybridIDSFNGate`.
    split:
        Name of the split being diagnosed.
    extra:
        Optional additional fields merged into the output dict.
    """
    mask = np.asarray(gate_mask, dtype=bool).reshape(-1)
    risk = np.asarray(risk_scores, dtype=np.float64).reshape(-1)
    a_pct = np.asarray(anomaly_rank_pct, dtype=np.float64).reshape(-1)

    if not (mask.shape[0] == risk.shape[0] == a_pct.shape[0]):
        msg = "gate_mask, risk_scores, and anomaly_rank_pct must have the same length"
        raise ValueError(msg)

    invoked = int(np.sum(mask))
    n_rows = int(mask.shape[0])
    invocation_rate = float(np.mean(mask)) if n_rows else 0.0

    # Anomaly-driven invocations: rows where removing the anomaly term would
    # drop the risk below the frozen threshold.
    risk_without_anomaly = risk - float(gate.lam) * a_pct
    anomaly_driven = mask & (risk_without_anomaly < gate.risk_threshold)
    anomaly_driven_count = int(np.sum(anomaly_driven))
    anomaly_driven_rate = float(anomaly_driven_count / invoked) if invoked else 0.0

    # Anomaly flag rate: fraction of ALL rows (not just invoked) where the
    # anomaly term exceeds 0.5 (i.e., anomaly rank_pct is meaningfully high).
    anomaly_flag_mask = a_pct >= 0.5
    anomaly_flag_rate = float(np.mean(anomaly_flag_mask)) if n_rows else 0.0

    result: dict[str, object] = {
        "gate": "HybridIDSFNGate",
        "split": split,
        "detector_id": gate.detector_id,
        "beta": gate.beta,
        "lam": gate.lam,
        "risk_threshold": gate.risk_threshold,
        "rho": gate.rho,
        "n_rows": n_rows,
        "invoked": invoked,
        "invocation_rate": invocation_rate,
        "anomaly_driven_invocations": anomaly_driven_count,
        "anomaly_driven_rate": anomaly_driven_rate,
        "anomaly_flag_rate": anomaly_flag_rate,
    }
    if extra is not None:
        result.update(extra)
    return result


def compute_anomaly_rank_pct_for_split(
    anomaly_scores: np.ndarray | list[float],
    gate: HybridIDSFNGate,
) -> np.ndarray:
    """Compute anomaly rank-percentile for any split using the frozen distribution.

    Parameters
    ----------
    anomaly_scores:
        Anomaly scores for the target split.
    gate:
        The frozen :class:`HybridIDSFNGate` (provides the reference
        distribution from ``validation_calibration_threshold``).

    Returns
    -------
    np.ndarray of float64, shape ``[n]``.
    """
    return rank_pct_from_validation(gate.validation_anomaly_scores, anomaly_scores)


# ── Artifact export ───────────────────────────────────────────────────────────


def export_hybrid_gate_artifact(
    path: Path,
    gate: HybridIDSFNGate,
    diagnostics: dict[str, object],
    *,
    dataset: str,
    seed_bundle: dict[str, Any],
    config_hash: str | None = None,
    code_version: dict[str, Any] | None = None,
) -> Path:
    """Write the frozen gate parameters and diagnostics to a JSON file.

    Parameters
    ----------
    path:
        Destination ``.json`` file path.  Parent directories are created.
    gate:
        The frozen :class:`HybridIDSFNGate`.
    diagnostics:
        Output of :func:`hybrid_gate_diagnostics`.

    Returns
    -------
    Path
        Path to the written JSON file.
    """
    payload: dict[str, Any] = {
        "artifact_kind": "hybrid_ids_fn_gate",
        "dataset": dataset,
        "seed_bundle": dict(seed_bundle),
        "config_hash": config_hash,
        "code_version": dict(code_version or {}),
        "gate": gate.to_dict(),
        "diagnostics": diagnostics,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return path
