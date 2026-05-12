"""Tests for VQC residual head modules.

All tests use tiny synthetic fixtures (no real NSL-KDD / UNSW-NB15 data).
PennyLane must be installed for these tests to run.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

# Skip entire module if PennyLane is not available
pennylane = pytest.importorskip("pennylane", reason="PennyLane not installed")

from idsq.calibration.log_odds import (
    clip_probabilities,
    log_odds_to_probabilities,
    probabilities_to_log_odds,
)
from idsq.residual.objective import (
    EarlyStopping,
    VQCTrainingConfig,
    freeze_vqc_head,
    select_vqc_alpha,
    vqc_residual_targets,
    weighted_mse_loss,
)
from idsq.residual.shot_eval import (
    ShotEvalConfig,
    compute_shot_instability_rate,
    run_shot_evaluations,
)
from idsq.residual.vqc_data_reupload import (
    DataReuploadVQCConfig,
    DataReuploadVQCModel,
    _N_OBSERVABLES,
    _N_QUANTUM_PARAMS,
    _READOUT_PARAMS,
)
from idsq.residual.vqc_standard import (
    StandardVQCConfig,
    StandardVQCModel,
    _N_QUANTUM_PARAMS as STANDARD_N_QUANTUM_PARAMS,
    _N_OBSERVABLES as STANDARD_N_OBSERVABLES,
    _READOUT_PARAMS as STANDARD_READOUT_PARAMS,
)


# ---------------------------------------------------------------------------
# Tiny fixture helpers
# ---------------------------------------------------------------------------


def _make_tiny_data(n: int = 20, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Return (X, y) with X shape (n, 6) and binary y."""
    rng = np.random.default_rng(seed)
    y = (rng.integers(0, 2, size=n)).astype(np.int8)
    sign = np.where(y == 1, 1.0, -1.0)
    X = rng.normal(sign[:, None] * 0.5, 0.3, size=(n, 6)).astype(np.float32)
    return X, y


def _make_linear_scores(y: np.ndarray, seed: int = 1) -> np.ndarray:
    """Return approximate linear log-odds correlated with labels."""
    rng = np.random.default_rng(seed)
    log_odds = np.where(y == 1, 0.5, -0.5) + rng.normal(0, 0.3, size=len(y))
    return log_odds.astype(np.float64)


def _make_oof_frame(train_rows: np.ndarray, probs: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "row_id": train_rows.tolist(),
            "split": "train_model",
            "margin_oof_probability": (np.abs(probs - 0.5) + 0.01).tolist(),
        }
    )


# ---------------------------------------------------------------------------
# Test 1: VQC output shape (StandardVQCModel)
# ---------------------------------------------------------------------------


def test_standard_vqc_output_shape() -> None:
    """StandardVQCModel forward pass must return shape (batch,)."""
    model = StandardVQCModel(diff_method="adjoint")
    x = torch.rand(5, 6, dtype=torch.float64)
    out = model(x)
    assert out.shape == (5,), f"Expected (5,) but got {out.shape}"


def test_data_reupload_vqc_output_shape() -> None:
    """DataReuploadVQCModel forward pass must return shape (batch,)."""
    model = DataReuploadVQCModel(diff_method="adjoint")
    x = torch.rand(4, 6, dtype=torch.float64)
    out = model(x)
    assert out.shape == (4,), f"Expected (4,) but got {out.shape}"


def test_single_sample_output_shape() -> None:
    """VQC model must handle batch_size=1."""
    model = StandardVQCModel(diff_method="adjoint")
    x = torch.rand(1, 6, dtype=torch.float64)
    out = model(x)
    assert out.shape == (1,)


# ---------------------------------------------------------------------------
# Test 2: Parameter counts
# ---------------------------------------------------------------------------


def test_standard_vqc_param_counts() -> None:
    """Standard VQC parameter counts must match protocol constants."""
    model = StandardVQCModel(diff_method="adjoint")
    assert model.n_quantum_params == STANDARD_N_QUANTUM_PARAMS
    assert model.n_readout_params == STANDARD_READOUT_PARAMS
    assert model.n_total_params == STANDARD_N_QUANTUM_PARAMS + STANDARD_READOUT_PARAMS

    # Count actual PyTorch parameters
    quantum_count = model.quantum_params.numel()
    readout_count = sum(p.numel() for p in model.readout.parameters())
    total_count = sum(p.numel() for p in model.parameters())
    assert quantum_count == STANDARD_N_QUANTUM_PARAMS
    assert readout_count == STANDARD_READOUT_PARAMS
    assert total_count == STANDARD_N_QUANTUM_PARAMS + STANDARD_READOUT_PARAMS


def test_data_reupload_vqc_param_counts() -> None:
    """Data-reupload VQC parameter counts must match protocol constants."""
    model = DataReuploadVQCModel(diff_method="adjoint")
    assert model.n_quantum_params == _N_QUANTUM_PARAMS
    assert model.n_readout_params == _READOUT_PARAMS
    assert model.n_total_params == _N_QUANTUM_PARAMS + _READOUT_PARAMS

    quantum_count = model.quantum_params.numel()
    readout_count = sum(p.numel() for p in model.readout.parameters())
    total_count = sum(p.numel() for p in model.parameters())
    assert quantum_count == _N_QUANTUM_PARAMS
    assert readout_count == _READOUT_PARAMS
    assert total_count == _N_QUANTUM_PARAMS + _READOUT_PARAMS


def test_config_reports_correct_counts() -> None:
    """Config objects must report correct parameter counts."""
    std_cfg = StandardVQCConfig()
    assert std_cfg.n_quantum_params == STANDARD_N_QUANTUM_PARAMS
    assert std_cfg.n_readout_params == STANDARD_READOUT_PARAMS
    assert std_cfg.n_total_params == STANDARD_N_QUANTUM_PARAMS + STANDARD_READOUT_PARAMS

    dr_cfg = DataReuploadVQCConfig()
    assert dr_cfg.n_quantum_params == _N_QUANTUM_PARAMS
    assert dr_cfg.n_readout_params == _READOUT_PARAMS
    assert dr_cfg.n_total_params == _N_QUANTUM_PARAMS + _READOUT_PARAMS


# ---------------------------------------------------------------------------
# Test 3: Alpha constraints
# ---------------------------------------------------------------------------


def test_alpha_constraints_fn_not_worse() -> None:
    """VQC alpha selection must reject alphas that increase FN count.

    Setup: linear model correctly classifies all positives as TP (log-odds ≈ 0.405,
    just above threshold).  A bad residual of -5 (max after clip) shifts each to
    logit(0.6) - alpha*5 < 0, flipping them to FN for every alpha in {0.25,0.5,1.0}.
    With harm allowance = 0, all candidates fail → ValueError.
    """
    n = 30
    y = np.array([1, 0] * 15, dtype=np.int8)
    # linear_probs = 0.60 for positives → log_odds ≈ 0.405; barely above threshold.
    # With alpha=0.25 and residual clipped to -5: 0.405 - 1.25 = -0.845 → FN.
    linear_probs = np.where(y == 1, 0.60, 0.10).astype(np.float64)
    linear_log_odds = probabilities_to_log_odds(linear_probs)
    tau = 0.5

    # Residual clipped to -5.0; even alpha=0.25 shifts positives below threshold.
    bad_residual = np.where(y == 1, -10.0, 0.0).astype(np.float64)

    with pytest.raises(ValueError, match="harm constraints"):
        select_vqc_alpha(
            bad_residual,
            y,
            linear_log_odds=linear_log_odds,
            linear_probabilities=linear_probs,
            tau_linear=tau,
            config=VQCTrainingConfig(
                alpha_grid=(0.25, 0.5, 1.0),
                max_harmful_overrides_absolute_allowance=0,
                max_harmful_overrides_relative_allowance=0.0,
            ),
        )


def test_alpha_constraints_eligible_candidate_selected() -> None:
    """VQC alpha selection selects highest AUPRC eligible candidate."""
    n = 40
    y = np.array([1, 0] * 20, dtype=np.int8)
    # Linear model below threshold for positives
    linear_probs = np.where(y == 1, 0.40, 0.15).astype(np.float64)
    linear_log_odds = probabilities_to_log_odds(linear_probs)
    tau = 0.5

    # Residual that recovers positives without introducing much harm
    good_residual = np.where(y == 1, 2.0, -0.5).astype(np.float64)

    cfg = VQCTrainingConfig(
        alpha_grid=(0.25, 0.5, 1.0),
        max_harmful_overrides_absolute_allowance=5,
        max_harmful_overrides_relative_allowance=0.05,
    )
    selection = select_vqc_alpha(
        good_residual,
        y,
        linear_log_odds=linear_log_odds,
        linear_probabilities=linear_probs,
        tau_linear=tau,
        config=cfg,
    )
    assert selection.selected.eligible
    assert len(selection.candidates) == 3
    assert selection.selected.alpha in (0.25, 0.5, 1.0)


def test_alpha_constraints_absolute_fn() -> None:
    """Selected alpha must satisfy FN(mixed) <= FN(linear) constraint."""
    n = 40
    y = np.array([1, 0] * 20, dtype=np.int8)
    linear_probs = np.where(y == 1, 0.40, 0.15).astype(np.float64)
    linear_log_odds = probabilities_to_log_odds(linear_probs)
    tau = 0.5

    # Residual recovers positives
    residual = np.where(y == 1, 2.0, -0.3).astype(np.float64)

    selection = select_vqc_alpha(
        residual,
        y,
        linear_log_odds=linear_log_odds,
        linear_probabilities=linear_probs,
        tau_linear=tau,
        config=VQCTrainingConfig(
            max_harmful_overrides_absolute_allowance=10,
            max_harmful_overrides_relative_allowance=0.5,
        ),
    )
    # FN for selected alpha must not exceed linear FN
    assert selection.selected.fn_ok


def test_alpha_constraints_harm_absolute_allowance() -> None:
    """Harm allowance must be max(absolute, relative) of N_validation_select."""
    n = 100  # N = 100
    y = np.zeros(n, dtype=np.int8)
    y[:50] = 1
    linear_probs = np.full(n, 0.3, dtype=np.float64)
    linear_log_odds = probabilities_to_log_odds(linear_probs)
    tau = 0.5

    # Residual: small positive boost
    residual = np.zeros(n, dtype=np.float64)

    # With 5% of N=100 = 5, absolute=5 → allowance=max(5,5)=5
    cfg = VQCTrainingConfig(
        alpha_grid=(0.25,),
        max_harmful_overrides_absolute_allowance=5,
        max_harmful_overrides_relative_allowance=0.05,
    )
    selection = select_vqc_alpha(
        residual,
        y,
        linear_log_odds=linear_log_odds,
        linear_probabilities=linear_probs,
        tau_linear=tau,
        config=cfg,
    )
    # The harm threshold = 0 (linear has 0 harmful) + max(5, 5) = 5
    assert selection.candidates[0].harmful_threshold == 5


def test_freeze_vqc_head_adapts_alpha_candidates() -> None:
    """freeze_vqc_head must return FrozenResidualHead with full AlphaCandidate fields."""
    n_sel, n_cal = 24, 16
    X_sel, y_sel = _make_tiny_data(n=n_sel, seed=11)
    X_cal, y_cal = _make_tiny_data(n=n_cal, seed=12)
    s_sel = _make_linear_scores(y_sel, seed=13)
    p_sel = clip_probabilities(log_odds_to_probabilities(s_sel))
    s_cal = _make_linear_scores(y_cal, seed=14)
    tau = 0.5
    train_rows = tuple(range(8))

    class _ZeroResidual(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.zeros(x.shape[0], dtype=x.dtype, device=x.device)

    frozen = freeze_vqc_head(
        _ZeroResidual(),
        model_kind="test_zero_residual",
        X_validation_select=X_sel,
        y_validation_select=y_sel,
        linear_log_odds_validation_select=s_sel,
        linear_probability_validation_select=p_sel,
        tau_linear=tau,
        X_validation_calibration_threshold=X_cal,
        y_validation_calibration_threshold=y_cal,
        linear_log_odds_validation_calibration_threshold=s_cal,
        train_rows=train_rows,
    )
    for c in (frozen.alpha_selection.selected, *frozen.alpha_selection.candidates):
        assert isinstance(c.harmful_threshold, int)
        assert isinstance(c.fp_threshold, int)


# ---------------------------------------------------------------------------
# Test 4: Shot instability calculation
# ---------------------------------------------------------------------------


def test_compute_shot_instability_all_agree() -> None:
    """If all runs agree, instability rate should be 0."""
    preds = [np.array([1, 0, 1, 1], dtype=np.int8) for _ in range(5)]
    rate = compute_shot_instability_rate(preds)
    assert rate == 0.0


def test_compute_shot_instability_all_disagree() -> None:
    """Maximum instability: each sample has at least one disagreeing run."""
    preds = [
        np.array([1, 0, 1, 0], dtype=np.int8),
        np.array([0, 1, 0, 1], dtype=np.int8),
        np.array([1, 0, 1, 0], dtype=np.int8),
    ]
    rate = compute_shot_instability_rate(preds)
    assert rate == 1.0


def test_compute_shot_instability_partial() -> None:
    """Partial instability: only some samples disagree."""
    preds = [
        np.array([1, 0, 1, 0], dtype=np.int8),
        np.array([1, 1, 1, 0], dtype=np.int8),  # sample 1 differs
    ]
    rate = compute_shot_instability_rate(preds)
    assert rate == pytest.approx(0.25)  # 1/4 samples differ


def test_compute_shot_instability_single_trial() -> None:
    """Single trial → instability should be 0 (trivially all agree)."""
    preds = [np.array([1, 0, 1, 1], dtype=np.int8)]
    rate = compute_shot_instability_rate(preds)
    assert rate == 0.0


def test_compute_shot_instability_2d_array() -> None:
    """Also accepts 2D array of shape (n_trials, N)."""
    matrix = np.array([[1, 0, 1], [1, 1, 1]], dtype=np.int8)
    rate = compute_shot_instability_rate(matrix)
    assert rate == pytest.approx(1 / 3)  # sample 1 differs


# ---------------------------------------------------------------------------
# Test 5: Exact backend smoke test
# ---------------------------------------------------------------------------


def test_standard_vqc_smoke_tiny_fixture() -> None:
    """End-to-end smoke: Standard VQC forward pass + residual output is finite."""
    X, y = _make_tiny_data(n=8, seed=42)
    model = StandardVQCModel(diff_method="adjoint")
    x_t = torch.as_tensor(X.astype(np.float64), dtype=torch.float64)
    out = model(x_t)
    assert out.shape == (8,)
    assert torch.all(torch.isfinite(out)), "StandardVQCModel output contains NaN/Inf"


def test_data_reupload_vqc_smoke_tiny_fixture() -> None:
    """End-to-end smoke: DataReupload VQC forward pass is finite."""
    X, y = _make_tiny_data(n=6, seed=7)
    model = DataReuploadVQCModel(diff_method="adjoint")
    x_t = torch.as_tensor(X.astype(np.float64), dtype=torch.float64)
    out = model(x_t)
    assert out.shape == (6,)
    assert torch.all(torch.isfinite(out)), "DataReuploadVQCModel output contains NaN/Inf"


def test_vqc_gradient_flows() -> None:
    """Gradients must flow through both quantum params and readout."""
    model = StandardVQCModel(diff_method="adjoint")
    x = torch.rand(3, 6, dtype=torch.float64)
    out = model(x)
    loss = out.mean()
    loss.backward()
    assert model.quantum_params.grad is not None, "No gradient for quantum_params"
    assert model.readout.weight.grad is not None, "No gradient for readout.weight"
    assert torch.all(torch.isfinite(model.quantum_params.grad)), "Quantum param grad has NaN/Inf"


def test_vqc_output_changes_with_different_inputs() -> None:
    """VQC must produce different outputs for different inputs."""
    model = StandardVQCModel(diff_method="adjoint")
    x1 = torch.zeros(1, 6, dtype=torch.float64)
    x2 = torch.ones(1, 6, dtype=torch.float64) * 0.5
    out1 = model(x1).detach()
    out2 = model(x2).detach()
    assert not torch.allclose(out1, out2), "VQC output is identical for different inputs"


# ---------------------------------------------------------------------------
# Test 6: VQC residual targets
# ---------------------------------------------------------------------------


def test_vqc_residual_targets_shape() -> None:
    """vqc_residual_targets must return same shape as inputs."""
    y = torch.tensor([1.0, 0.0, 1.0, 0.0])
    s = torch.tensor([-0.5, 0.5, -1.0, 1.0])
    targets = vqc_residual_targets(y, s)
    assert targets.shape == y.shape


def test_vqc_residual_targets_positive_for_fn() -> None:
    """Targets should be positive for positives predicted as negative (FN recovery)."""
    y = torch.tensor([1.0])
    s = torch.tensor([-2.0])  # negative log-odds → predicted negative
    targets = vqc_residual_targets(y, s)
    assert targets.item() > 0.0, "FN recovery target should be positive"


# ---------------------------------------------------------------------------
# Test 7: Early stopping
# ---------------------------------------------------------------------------


def test_early_stopping_triggers_after_patience() -> None:
    """EarlyStopping must trigger after patience epochs with no improvement."""
    es = EarlyStopping(patience=3)
    # First value establishes best
    assert not es.step(0.5, 0)
    # No improvement for 3 epochs → stop
    assert not es.step(0.4, 1)
    assert not es.step(0.45, 2)
    assert es.step(0.43, 3)  # patience exhausted


def test_early_stopping_resets_on_improvement() -> None:
    """EarlyStopping patience counter must reset on improvement."""
    es = EarlyStopping(patience=2)
    assert not es.step(0.5, 0)
    assert not es.step(0.4, 1)  # no improvement
    assert not es.step(0.6, 2)  # improvement → reset
    assert not es.step(0.5, 3)  # no improvement
    assert es.step(0.5, 4)     # patience exhausted


# ---------------------------------------------------------------------------
# Test 8: Shot evaluation smoke (tiny fixture)
# ---------------------------------------------------------------------------


class _FakeCalibrator:
    """Pass-through calibrator for testing."""

    def transform(self, probabilities: np.ndarray) -> np.ndarray:
        return np.clip(probabilities, 1e-6, 1 - 1e-6)


def test_shot_eval_returns_finite_metrics() -> None:
    """run_shot_evaluations must return finite gap and instability rate."""
    X, y = _make_tiny_data(n=10, seed=42)
    s_linear = _make_linear_scores(y)

    model = StandardVQCModel(diff_method="adjoint")
    calibrator = _FakeCalibrator()

    cfg = ShotEvalConfig(n_shot_trials=2, n_shots=32, seed_base=1234)
    result = run_shot_evaluations(
        model=model,
        X_eval=X.astype(np.float64),
        y_eval=y,
        linear_log_odds_eval=s_linear,
        alpha=0.5,
        final_calibrator=calibrator,
        threshold=0.5,
        config=cfg,
    )
    assert math.isfinite(result.exact_to_shot_gap), "exact_to_shot_gap is not finite"
    assert math.isfinite(result.shot_instability_rate), "shot_instability_rate is not finite"
    assert 0.0 <= result.shot_instability_rate <= 1.0
    assert result.exact_to_shot_gap >= 0.0
    assert len(result.per_trial_gaps) == 2


def test_shot_eval_result_as_dict() -> None:
    """ShotEvalResult.as_dict() must return JSON-serializable content."""
    X, y = _make_tiny_data(n=8, seed=0)
    s_linear = _make_linear_scores(y)
    model = StandardVQCModel(diff_method="adjoint")

    cfg = ShotEvalConfig(n_shot_trials=2, n_shots=16, seed_base=5000)
    result = run_shot_evaluations(
        model=model,
        X_eval=X.astype(np.float64),
        y_eval=y,
        linear_log_odds_eval=s_linear,
        alpha=0.25,
        final_calibrator=_FakeCalibrator(),
        threshold=0.5,
        config=cfg,
    )
    d = result.as_dict()
    json_str = json.dumps(d)  # must not raise
    loaded = json.loads(json_str)
    assert loaded["n_trials"] == 2
    assert loaded["n_shots_per_trial"] == 16


# ---------------------------------------------------------------------------
# Test 9: Phase9 VQC config sane defaults
# ---------------------------------------------------------------------------


def test_phase9_config_defaults() -> None:
    """Phase9VQCConfig must have correct default seeds and hyperparams."""
    from idsq.experiments.phase9_vqc import Phase9VQCConfig  # noqa: PLC0415

    cfg = Phase9VQCConfig()
    assert cfg.standard_vqc.training.seeds == (42,)
    assert cfg.standard_vqc.training.batch_size == 64
    assert cfg.standard_vqc.training.max_epochs == 50
    assert cfg.standard_vqc.training.quantum_parameter_lr == pytest.approx(0.0005)
    assert cfg.standard_vqc.training.readout_lr == pytest.approx(0.001)
    assert cfg.standard_vqc.training.gradient_clip_norm == pytest.approx(5.0)
    assert cfg.standard_vqc.training.early_stopping_patience == 8
    assert cfg.standard_vqc.training.alpha_grid == (0.25, 0.5, 1.0)
    assert cfg.data_reupload_vqc.training.seeds == (42,)
    assert cfg.shot_eval.n_shot_trials == 5
    assert cfg.shot_eval.n_shots == 1024
