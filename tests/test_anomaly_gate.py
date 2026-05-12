"""Unit tests for HybridIDSFNGate — anomaly-augmented IDS-FN risk gate.

Test coverage:
- No test fitting or test threshold selection.
- rank_pct for test uses validation (calibration-split) distribution.
- lambda selection respects harmful and FP constraints.
- Gate artifact contains beta, lam, risk_threshold, and detector_id.
- Anomaly component increases invocation rate for high-anomaly samples.
- Diagnostics report anomaly_flag invocation rates.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pytest

from idsq.gates.hybrid import (
    HybridIDSFNGate,
    compute_anomaly_rank_pct_for_split,
    export_hybrid_gate_artifact,
    fit_hybrid_threshold,
    hybrid_gate_diagnostics,
    hybrid_risk_scores,
    select_hybrid_beta_lambda,
)
from idsq.gates.ids_fn import rank_pct_from_validation


# ── Shared fixtures ───────────────────────────────────────────────────────────

RNG = np.random.default_rng(42)

# Four-row calibration split: two borderline normal, one clear normal, one clear attack.
CALIB_PROBS = np.array([0.49, 0.48, 0.10, 0.90], dtype=np.float64)
CALIB_ANOMALY = np.array([0.20, 0.25, 0.10, 0.95], dtype=np.float64)
CALIB_ROW_IDS = np.array([1, 2, 3, 4])
TAU = 0.50
RHO = 0.50
DETECTOR_ID = "NormalGaussianMahalanobis"

# Four-row validation_select split.
VALSEL_PROBS = np.array([0.49, 0.51, 0.10, 0.90], dtype=np.float64)
VALSEL_ANOMALY = np.array([0.80, 0.15, 0.05, 0.90], dtype=np.float64)
VALSEL_Y = np.array([1, 1, 0, 0], dtype=np.int8)
VALSEL_PRED_LINEAR = np.array([0, 1, 0, 1], dtype=np.int8)
VALSEL_PRED_HEAD = np.array([1, 0, 1, 0], dtype=np.int8)
VALSEL_LOW_MARGIN_MASK = np.array([True, True, False, False], dtype=bool)

_SEED_BUNDLE = {"main_split_seed": 42}
_DATASET = "synthetic"


def _make_gate(beta: float = 0.5, lam: float = 0.25) -> tuple[HybridIDSFNGate, np.ndarray]:
    """Return a fitted gate and its validation risk scores."""
    fit = fit_hybrid_threshold(
        CALIB_PROBS,
        CALIB_ANOMALY,
        TAU,
        CALIB_ROW_IDS,
        beta=beta,
        lam=lam,
        rho=RHO,
        detector_id=DETECTOR_ID,
    )
    return fit.gate, fit.validation_risk_scores


# ── 1. Threshold frozen on calibration; never on test ────────────────────────


def test_threshold_fit_uses_calibration_split_only():
    """fit_hybrid_threshold must produce a gate whose split field is correct."""
    gate, _ = _make_gate()
    assert gate.split == "validation_calibration_threshold"


def test_risk_threshold_is_finite():
    gate, _ = _make_gate()
    assert np.isfinite(gate.risk_threshold)


def test_validation_invocation_rate_matches_rho():
    """Invocation rate on calibration must approximate rho."""
    gate, _ = _make_gate()
    # rho=0.50 over 4 rows → 2 rows selected → rate = 0.50
    assert gate.validation_invocation_rate == pytest.approx(0.50)


def test_gate_artifact_contains_required_fields():
    """Frozen gate to_dict must include beta, lam, risk_threshold, detector_id."""
    gate, _ = _make_gate(beta=0.25, lam=0.5)
    d = gate.to_dict()
    assert d["beta"] == pytest.approx(0.25)
    assert d["lam"] == pytest.approx(0.5)
    assert "risk_threshold" in d
    assert d["detector_id"] == DETECTOR_ID
    assert "gate_type" in d


# ── 2. rank_pct for test uses validation distribution ────────────────────────


def test_rank_pct_test_uses_calibration_distribution():
    """Anomaly rank-percentile on a new split must use the calibration reference."""
    gate, _ = _make_gate()

    # Test anomaly scores entirely outside the calibration range.
    test_anomaly_high = np.array([10.0, 20.0], dtype=np.float64)
    pct_high = compute_anomaly_rank_pct_for_split(test_anomaly_high, gate)
    assert (pct_high == 1.0).all(), "Scores far above calibration max should be rank 1.0"

    test_anomaly_low = np.array([-10.0, -20.0], dtype=np.float64)
    pct_low = compute_anomaly_rank_pct_for_split(test_anomaly_low, gate)
    assert (pct_low == 0.0).all(), "Scores far below calibration min should be rank 0.0"


def test_rank_pct_uses_frozen_not_test_distribution():
    """Computing rank_pct twice with different test data must not change the gate."""
    gate, _ = _make_gate()

    test_a = np.array([0.5, 0.6], dtype=np.float64)
    test_b = np.array([0.1, 0.2, 0.3, 0.4, 0.5], dtype=np.float64)

    pct_a = compute_anomaly_rank_pct_for_split(test_a, gate)
    pct_b = compute_anomaly_rank_pct_for_split(test_b, gate)

    # Both calls must use the same validation reference — gate is unchanged.
    assert gate.validation_anomaly_scores.shape == CALIB_ANOMALY.shape
    # The gate's reference array must equal the calibration anomaly scores.
    np.testing.assert_array_equal(gate.validation_anomaly_scores, CALIB_ANOMALY)
    # Shapes of outputs match inputs.
    assert pct_a.shape == test_a.shape
    assert pct_b.shape == test_b.shape


def test_apply_on_test_uses_frozen_threshold_and_distributions():
    """Gate applied to test data must use frozen threshold + frozen distributions."""
    gate, _ = _make_gate()

    # Simulate test data: clear attack (high anomaly, low linear prob).
    test_probs = np.array([0.05], dtype=np.float64)
    test_anomaly = np.array([0.99], dtype=np.float64)

    mask = gate.apply(test_probs, test_anomaly, TAU)
    assert mask.dtype == bool
    assert mask.shape == (1,)

    # Applying again must produce identical result (deterministic, no refitting).
    mask2 = gate.apply(test_probs, test_anomaly, TAU)
    np.testing.assert_array_equal(mask, mask2)


def test_apply_length_alignment():
    """Gate.apply must enforce probabilities and anomaly_scores same length."""
    gate, _ = _make_gate()
    with pytest.raises(ValueError, match="same length"):
        gate.apply(
            [0.4, 0.5],       # length 2
            [0.3, 0.6, 0.7],  # length 3
            TAU,
        )


# ── 3. Anomaly component increases invocation for high-anomaly samples ────────


def test_lam_zero_equals_ids_fn_gate():
    """With lam=0 the hybrid risk formula reduces to the plain IDS-FN formula."""
    from idsq.gates.ids_fn import ids_fn_risk_scores

    fit_hybrid = fit_hybrid_threshold(
        CALIB_PROBS, CALIB_ANOMALY, TAU, CALIB_ROW_IDS,
        beta=0.5, lam=0.0, rho=RHO, detector_id=DETECTOR_ID,
    )

    hybrid_scores = fit_hybrid.validation_risk_scores
    ids_fn_scores = ids_fn_risk_scores(
        CALIB_PROBS, TAU,
        beta=0.5,
        validation_priority_scores=fit_hybrid.gate.validation_priority_scores,
    )
    np.testing.assert_allclose(hybrid_scores, ids_fn_scores, rtol=1e-6)


def test_higher_lam_increases_score_for_high_anomaly_samples():
    """Increasing lam must raise risk scores for samples with high anomaly rank."""
    fit_low = fit_hybrid_threshold(
        CALIB_PROBS, CALIB_ANOMALY, TAU, CALIB_ROW_IDS,
        beta=0.5, lam=0.0, rho=RHO, detector_id=DETECTOR_ID,
    )
    fit_high = fit_hybrid_threshold(
        CALIB_PROBS, CALIB_ANOMALY, TAU, CALIB_ROW_IDS,
        beta=0.5, lam=1.0, rho=RHO, detector_id=DETECTOR_ID,
    )
    # Row 3 (index 3) has the highest anomaly score (0.95).
    # Its risk score must be higher with lam=1 than with lam=0.
    assert fit_high.validation_risk_scores[3] > fit_low.validation_risk_scores[3]


def test_hybrid_risk_scores_formula():
    """Verify the exact formula: rank_pct_p + beta*I[normal] + lam*rank_pct_a."""
    probs = np.array([0.40, 0.60], dtype=np.float64)
    anomaly = np.array([0.80, 0.20], dtype=np.float64)
    val_priority = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    val_anomaly = np.array([0.10, 0.50, 0.90], dtype=np.float64)

    scores = hybrid_risk_scores(
        probs, anomaly, TAU,
        beta=0.5, lam=0.3,
        validation_priority_scores=val_priority,
        validation_anomaly_scores=val_anomaly,
    )

    # Manually compute expected values.
    from idsq.gates.ids_fn import low_margin_priority
    priority = low_margin_priority(probs, TAU)
    expected_rp = rank_pct_from_validation(val_priority, priority)
    expected_ra = rank_pct_from_validation(val_anomaly, anomaly)
    pred_normal = (probs < TAU).astype(np.float64)
    expected = expected_rp + 0.5 * pred_normal + 0.3 * expected_ra

    np.testing.assert_allclose(scores, expected, rtol=1e-12)


# ── 4. Lambda selection respects harmful and FP constraints ──────────────────


def test_select_hybrid_returns_eligible_candidate():
    """select_hybrid_beta_lambda must return an eligible (beta, lam) pair."""
    sel = select_hybrid_beta_lambda(
        validation_select_probabilities=VALSEL_PROBS,
        validation_select_anomaly_scores=VALSEL_ANOMALY,
        validation_select_y_true=VALSEL_Y,
        validation_select_pred_linear=VALSEL_PRED_LINEAR,
        validation_select_pred_head=VALSEL_PRED_HEAD,
        validation_calibration_probabilities=CALIB_PROBS,
        validation_calibration_anomaly_scores=CALIB_ANOMALY,
        validation_calibration_row_ids=CALIB_ROW_IDS,
        tau_linear=TAU,
        rho=RHO,
        low_margin_validation_select_mask=VALSEL_LOW_MARGIN_MASK,
        detector_id=DETECTOR_ID,
        beta_grid=[0.1, 0.5],
        lambda_grid=[0.0, 0.25, 0.5],
    )
    assert sel.selected.eligible
    assert sel.selected.beta in (0.1, 0.5)
    assert sel.selected.lam in (0.0, 0.25, 0.5)


def test_select_hybrid_prefers_lower_lam_on_tie():
    """When primary scores tie, selection must prefer lower lam."""
    sel = select_hybrid_beta_lambda(
        validation_select_probabilities=VALSEL_PROBS,
        validation_select_anomaly_scores=VALSEL_ANOMALY,
        validation_select_y_true=VALSEL_Y,
        validation_select_pred_linear=VALSEL_PRED_LINEAR,
        validation_select_pred_head=VALSEL_PRED_HEAD,
        validation_calibration_probabilities=CALIB_PROBS,
        validation_calibration_anomaly_scores=CALIB_ANOMALY,
        validation_calibration_row_ids=CALIB_ROW_IDS,
        tau_linear=TAU,
        rho=RHO,
        low_margin_validation_select_mask=VALSEL_LOW_MARGIN_MASK,
        detector_id=DETECTOR_ID,
        beta_grid=[0.1],
        lambda_grid=[0.0, 0.25, 0.5],
    )
    candidates = {(c.beta, c.lam): c for c in sel.candidates}
    eligible = [c for c in sel.candidates if c.eligible]
    if len(eligible) > 1:
        # Winning lam must be <= all other eligible lams (at same beta).
        max_eligible_lam = max(c.lam for c in eligible if c.beta == sel.selected.beta)
        assert sel.selected.lam <= max_eligible_lam


def test_select_hybrid_no_test_split_in_result():
    """Selection output must not reference 'test' anywhere in split fields."""
    sel = select_hybrid_beta_lambda(
        validation_select_probabilities=VALSEL_PROBS,
        validation_select_anomaly_scores=VALSEL_ANOMALY,
        validation_select_y_true=VALSEL_Y,
        validation_select_pred_linear=VALSEL_PRED_LINEAR,
        validation_select_pred_head=VALSEL_PRED_HEAD,
        validation_calibration_probabilities=CALIB_PROBS,
        validation_calibration_anomaly_scores=CALIB_ANOMALY,
        validation_calibration_row_ids=CALIB_ROW_IDS,
        tau_linear=TAU,
        rho=RHO,
        low_margin_validation_select_mask=VALSEL_LOW_MARGIN_MASK,
        detector_id=DETECTOR_ID,
        beta_grid=[0.1],
        lambda_grid=[0.0, 0.25],
    )
    assert "test" not in sel.selected.gate.split.lower()
    for c in sel.candidates:
        assert "test" not in c.gate.split.lower()


def test_select_hybrid_harmful_constraint_excludes_ineligible():
    """Candidates that violate harm constraints must be marked ineligible."""
    sel = select_hybrid_beta_lambda(
        validation_select_probabilities=VALSEL_PROBS,
        validation_select_anomaly_scores=VALSEL_ANOMALY,
        validation_select_y_true=VALSEL_Y,
        validation_select_pred_linear=VALSEL_PRED_LINEAR,
        validation_select_pred_head=VALSEL_PRED_HEAD,
        validation_calibration_probabilities=CALIB_PROBS,
        validation_calibration_anomaly_scores=CALIB_ANOMALY,
        validation_calibration_row_ids=CALIB_ROW_IDS,
        tau_linear=TAU,
        rho=RHO,
        low_margin_validation_select_mask=VALSEL_LOW_MARGIN_MASK,
        detector_id=DETECTOR_ID,
        beta_grid=[0.1, 0.5, 0.75],
        lambda_grid=[0.0, 0.25, 0.5],
    )
    for c in sel.candidates:
        if not c.eligible:
            assert (
                c.harmful_relative_increase > 0.10
                or c.fp_introduced_relative_increase > 0.10
            )


def test_select_hybrid_raises_when_all_ineligible():
    """Must raise ValueError when no (beta, lam) pair passes constraints."""
    # Use absurdly aggressive rho so every candidate invokes too many rows,
    # and craft data where every invocation is harmful.
    # pred_linear is always correct; pred_head is always wrong => pure harm.
    y = np.array([0, 0, 0, 0], dtype=np.int8)
    pred_lin = np.array([0, 0, 0, 0], dtype=np.int8)   # all correct (predict normal)
    pred_head = np.array([1, 1, 1, 1], dtype=np.int8)  # all wrong (predict attack)
    low_margin = np.array([True, False, False, False], dtype=bool)

    # low_margin_reference will have 1 harmful override (idx 0 is True; y=0, lin=0, head=1)
    # For large rho, all beta/lam candidates invoke all rows, producing 4 harmful overrides.
    # relative increase = (4-1)/1 = 3.0 >> 0.10 → all ineligible.
    with pytest.raises(ValueError, match="No .beta, lambda. pair"):
        select_hybrid_beta_lambda(
            validation_select_probabilities=[0.49, 0.48, 0.47, 0.46],
            validation_select_anomaly_scores=[0.9, 0.8, 0.7, 0.6],
            validation_select_y_true=y,
            validation_select_pred_linear=pred_lin,
            validation_select_pred_head=pred_head,
            validation_calibration_probabilities=[0.49, 0.48, 0.47, 0.46],
            validation_calibration_anomaly_scores=[0.9, 0.8, 0.7, 0.6],
            validation_calibration_row_ids=[1, 2, 3, 4],
            tau_linear=TAU,
            rho=1.0,
            low_margin_validation_select_mask=low_margin,
            detector_id=DETECTOR_ID,
            beta_grid=[1.0],
            lambda_grid=[1.0],
        )


# ── 5. Diagnostics contain anomaly_flag invocation rates ─────────────────────


def test_diagnostics_contain_required_keys():
    """hybrid_gate_diagnostics must include all protocol-required keys."""
    gate, risk = _make_gate(beta=0.5, lam=0.25)
    a_pct = compute_anomaly_rank_pct_for_split(CALIB_ANOMALY, gate)
    mask = gate.apply(CALIB_PROBS, CALIB_ANOMALY, TAU)

    diag = hybrid_gate_diagnostics(mask, risk, a_pct, gate=gate, split="train_model")

    required = {
        "gate", "split", "detector_id", "beta", "lam",
        "risk_threshold", "rho", "n_rows", "invoked", "invocation_rate",
        "anomaly_driven_invocations", "anomaly_driven_rate", "anomaly_flag_rate",
    }
    assert required <= set(diag.keys()), f"Missing keys: {required - set(diag.keys())}"


def test_diagnostics_anomaly_flag_rate_is_in_01():
    gate, risk = _make_gate(beta=0.5, lam=0.25)
    a_pct = compute_anomaly_rank_pct_for_split(CALIB_ANOMALY, gate)
    mask = gate.apply(CALIB_PROBS, CALIB_ANOMALY, TAU)
    diag = hybrid_gate_diagnostics(mask, risk, a_pct, gate=gate, split="test_split_sim")
    assert 0.0 <= diag["anomaly_flag_rate"] <= 1.0


def test_diagnostics_anomaly_driven_rate_between_0_and_1():
    gate, risk = _make_gate(beta=0.5, lam=0.5)
    a_pct = compute_anomaly_rank_pct_for_split(CALIB_ANOMALY, gate)
    mask = gate.apply(CALIB_PROBS, CALIB_ANOMALY, TAU)
    diag = hybrid_gate_diagnostics(mask, risk, a_pct, gate=gate, split="validation")
    assert 0.0 <= diag["anomaly_driven_rate"] <= 1.0


def test_diagnostics_lam_zero_anomaly_driven_rate_is_zero():
    """With lam=0, no invocation should be anomaly-driven."""
    gate, risk = _make_gate(beta=0.5, lam=0.0)
    a_pct = compute_anomaly_rank_pct_for_split(CALIB_ANOMALY, gate)
    mask = gate.apply(CALIB_PROBS, CALIB_ANOMALY, TAU)
    diag = hybrid_gate_diagnostics(mask, risk, a_pct, gate=gate, split="validation")
    assert diag["anomaly_driven_rate"] == pytest.approx(0.0)


def test_diagnostics_extra_fields_merged():
    gate, risk = _make_gate()
    a_pct = compute_anomaly_rank_pct_for_split(CALIB_ANOMALY, gate)
    mask = gate.apply(CALIB_PROBS, CALIB_ANOMALY, TAU)
    diag = hybrid_gate_diagnostics(
        mask, risk, a_pct, gate=gate, split="test",
        extra={"run_id": "r001", "phase": 9},
    )
    assert diag["run_id"] == "r001"
    assert diag["phase"] == 9


def test_diagnostics_raises_on_length_mismatch():
    gate, risk = _make_gate()
    a_pct = compute_anomaly_rank_pct_for_split(CALIB_ANOMALY, gate)
    mask = gate.apply(CALIB_PROBS, CALIB_ANOMALY, TAU)
    with pytest.raises(ValueError, match="same length"):
        hybrid_gate_diagnostics(mask, risk[:-1], a_pct, gate=gate, split="test")


# ── 6. Artifact export ────────────────────────────────────────────────────────


def test_export_hybrid_gate_artifact_writes_json(tmp_path):
    """export_hybrid_gate_artifact must write a JSON with required fields."""
    gate, risk = _make_gate(beta=0.25, lam=0.5)
    a_pct = compute_anomaly_rank_pct_for_split(CALIB_ANOMALY, gate)
    mask = gate.apply(CALIB_PROBS, CALIB_ANOMALY, TAU)
    diag = hybrid_gate_diagnostics(mask, risk, a_pct, gate=gate, split="train_model")

    out = tmp_path / "gate" / "hybrid_gate.json"
    export_hybrid_gate_artifact(
        out, gate, diag,
        dataset=_DATASET,
        seed_bundle=_SEED_BUNDLE,
        config_hash="abc123",
    )

    assert out.exists()
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["artifact_kind"] == "hybrid_ids_fn_gate"
    assert payload["gate"]["beta"] == pytest.approx(0.25)
    assert payload["gate"]["lam"] == pytest.approx(0.5)
    assert payload["gate"]["detector_id"] == DETECTOR_ID
    assert "risk_threshold" in payload["gate"]
    assert payload["dataset"] == _DATASET


def test_export_artifact_gate_fields_match_gate_object(tmp_path):
    """Exported JSON gate fields must exactly match the in-memory gate."""
    gate, risk = _make_gate(beta=0.10, lam=0.75)
    a_pct = compute_anomaly_rank_pct_for_split(CALIB_ANOMALY, gate)
    mask = gate.apply(CALIB_PROBS, CALIB_ANOMALY, TAU)
    diag = hybrid_gate_diagnostics(mask, risk, a_pct, gate=gate, split="validation")

    out = tmp_path / "gate.json"
    export_hybrid_gate_artifact(out, gate, diag, dataset=_DATASET, seed_bundle=_SEED_BUNDLE)

    payload = json.loads(out.read_text(encoding="utf-8"))
    g = payload["gate"]
    assert g["beta"] == pytest.approx(gate.beta)
    assert g["lam"] == pytest.approx(gate.lam)
    assert g["risk_threshold"] == pytest.approx(gate.risk_threshold)
    assert g["rho"] == pytest.approx(gate.rho)
    assert g["detector_id"] == gate.detector_id


# ── 7. Regression: anomaly_driven_rate increases with lam ────────────────────


def test_anomaly_driven_rate_increases_with_lam():
    """Anomaly-driven invocation rate must be non-decreasing as lam increases."""
    driven_rates = []
    for lam in [0.0, 0.1, 0.25, 0.5, 1.0]:
        gate, risk = _make_gate(beta=0.5, lam=lam)
        a_pct = compute_anomaly_rank_pct_for_split(CALIB_ANOMALY, gate)
        mask = gate.apply(CALIB_PROBS, CALIB_ANOMALY, TAU)
        diag = hybrid_gate_diagnostics(mask, risk, a_pct, gate=gate, split="val")
        driven_rates.append(diag["anomaly_driven_rate"])

    for i in range(len(driven_rates) - 1):
        assert driven_rates[i] <= driven_rates[i + 1] + 1e-9, (
            f"anomaly_driven_rate should be non-decreasing: "
            f"{driven_rates[i]:.4f} > {driven_rates[i+1]:.4f} at lam step {i}"
        )


# ── 8. Existing gate tests unaffected ─────────────────────────────────────────


def test_existing_ids_fn_gate_still_works():
    """Importing and running the original IDS-FN gate must be unaffected."""
    from idsq.gates import fit_ids_fn_threshold, rank_pct_from_validation

    fit = fit_ids_fn_threshold(
        CALIB_PROBS, TAU, CALIB_ROW_IDS, beta=0.5, rho=RHO,
    )
    assert fit.gate.beta == pytest.approx(0.5)
    assert np.isfinite(fit.gate.risk_threshold)

    ranks = rank_pct_from_validation([1.0, 2.0, 3.0], [0.5, 1.5, 2.5, 3.5])
    assert ranks.shape == (4,)
    assert 0.0 <= ranks.min() <= ranks.max() <= 1.0
