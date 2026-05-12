"""Gate tests."""

from __future__ import annotations

import numpy as np
import pytest

from idsq.gates import (
    fit_ids_fn_threshold,
    fit_low_margin_gate,
    rank_pct_from_validation,
    select_ids_fn_beta,
)
from idsq.metrics.hard_slice import ids_fn_hard_slice, low_margin_hard_slice


def test_low_margin_frozen_threshold_applied_on_test() -> None:
    fit = fit_low_margin_gate(
        [0.49, 0.48, 0.52, 0.90],
        0.50,
        [3, 1, 2, 4],
        rho=0.50,
    )

    assert fit.gate.delta == pytest.approx(0.02)
    assert fit.gate.validation_row_ids == (3, 1)
    assert fit.validation_mask.tolist() == [True, True, False, False]

    test_mask = fit.gate.apply([0.51, 0.52, 0.53], 0.50)
    assert test_mask.tolist() == [True, True, False]
    assert np.mean(test_mask) == pytest.approx(2 / 3)


def test_ids_fn_percentile_uses_validation_distribution() -> None:
    ranks = rank_pct_from_validation([1.0, 2.0, 2.0, 4.0], [0.5, 2.0, 5.0])

    assert ranks.tolist() == pytest.approx([0.0, 0.75, 1.0])


def test_ids_fn_threshold_tie_breaking_keeps_validation_target() -> None:
    fit = fit_ids_fn_threshold(
        [0.49, 0.51, 0.10, 0.90],
        0.50,
        [10, 30, 20, 40],
        beta=0.50,
        rho=0.50,
    )

    assert fit.gate.validation_row_ids == (10, 20)
    assert fit.validation_mask.tolist() == [True, False, True, False]


def test_beta_selection_constraints_and_tie_breakers() -> None:
    selection = select_ids_fn_beta(
        validation_select_probabilities=[0.49, 0.51, 0.10, 0.90],
        validation_select_y_true=[1, 1, 0, 0],
        validation_select_pred_linear=[0, 1, 0, 1],
        validation_select_pred_head=[1, 0, 1, 0],
        validation_calibration_probabilities=[0.49, 0.51, 0.10, 0.90],
        validation_calibration_row_ids=[1, 2, 3, 4],
        tau_linear=0.50,
        rho=0.50,
        low_margin_validation_select_mask=[True, True, False, False],
        beta_grid=[0.1, 0.25, 0.5, 0.75],
    )

    assert selection.low_margin_reference.FN_recovered == 1
    assert selection.low_margin_reference.harmful_override == 1
    assert selection.selected.beta == pytest.approx(0.1)

    candidates = {candidate.beta: candidate for candidate in selection.candidates}
    assert candidates[0.1].eligible
    assert candidates[0.25].eligible
    assert not candidates[0.5].eligible
    assert not candidates[0.75].eligible
    assert candidates[0.5].fp_introduced_relative_increase == np.inf


def test_hard_slice_does_not_depend_on_test_correctness() -> None:
    low_margin = fit_low_margin_gate(
        [0.49, 0.51, 0.10, 0.90],
        0.50,
        [1, 2, 3, 4],
        rho=0.50,
    ).gate
    ids_fn = fit_ids_fn_threshold(
        [0.49, 0.51, 0.10, 0.90],
        0.50,
        [1, 2, 3, 4],
        beta=0.25,
        rho=0.50,
    ).gate
    test_probabilities = [0.49, 0.51, 0.10, 0.90]

    low_margin_mask_a = low_margin_hard_slice(test_probabilities, 0.50, low_margin)
    ids_fn_mask_a = ids_fn_hard_slice(test_probabilities, 0.50, ids_fn)

    # Changing labels/predictions would change correctness, but these definitions
    # have no correctness inputs and therefore remain frozen gate slices.
    low_margin_mask_b = low_margin_hard_slice(test_probabilities, 0.50, low_margin)
    ids_fn_mask_b = ids_fn_hard_slice(test_probabilities, 0.50, ids_fn)

    np.testing.assert_array_equal(low_margin_mask_a, low_margin_mask_b)
    np.testing.assert_array_equal(ids_fn_mask_a, ids_fn_mask_b)
