"""Statistical inference tests for Phase 11 credibility reporting (Protocol v3.1).

Acceptance criteria
-------------------
1. Bootstrap pairing is preserved across paired methods (same indices).
2. McNemar contingency counts match the textbook 2x2 layout (and pool across
   seeds correctly).
3. Holm-Bonferroni reproduces a textbook fixture (rejected/not-rejected and
   adjusted p-values).
4. Rare-interval warning levels match the documented sample-size thresholds.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from idsq.artifacts import (
    PROTOCOL_FIGURE_IDS,
    PROTOCOL_TABLE_IDS,
    FigureMetadata,
    TableMetadata,
    parse_table_footer,
    write_protocol_figure,
    write_protocol_table,
)
from idsq.experiments.phase11_reporting import (
    Phase11Result,
    ReportingProvenance,
    SeedPredictionRecord,
    aggregate_seed_metrics,
    negative_conclusion_rule,
    pairwise_mcnemar,
    pairwise_paired_bootstrap,
    run_phase11_reporting,
)
from idsq.stats.bootstrap import (
    BootstrapModelInputs,
    DEFAULT_PRIMARY_SEEDS,
    SUPPORTED_METRICS,
    make_bootstrap_indices,
    paired_bootstrap_ci,
)
from idsq.stats.holm import holm_bonferroni, holm_per_dataset
from idsq.stats.intervals import (
    clopper_pearson,
    rare_proportion_intervals,
    stratified_bootstrap,
    warning_level,
    wilson,
)
from idsq.stats.mcnemar import (
    correctness_from_predictions,
    mcnemar_contingency,
    mcnemar_from_predictions,
    mcnemar_test,
    pooled_contingency,
)


# ---------------------------------------------------------------------------
# Synthetic helpers
# ---------------------------------------------------------------------------


def _make_inputs(name: str, *, seed: int = 0, n_per_seed: int = 50) -> BootstrapModelInputs:
    rng = np.random.default_rng(seed)
    parts_y, parts_score, parts_pred, parts_gate = [], [], [], []
    parts_row, parts_seed = [], []
    parts_rare, parts_linear = [], []
    for s in DEFAULT_PRIMARY_SEEDS:
        y = rng.integers(0, 2, size=n_per_seed).astype(np.int8)
        score = np.clip(0.4 + 0.3 * y + 0.05 * rng.standard_normal(n_per_seed), 0.01, 0.99)
        pred = (score >= 0.5).astype(np.int8)
        gate = rng.random(n_per_seed) < 0.3
        rare = (y == 1) & (rng.random(n_per_seed) < 0.4)
        linear = (np.clip(score + 0.02 * rng.standard_normal(n_per_seed), 0.01, 0.99) >= 0.5).astype(np.int8)
        parts_y.append(y)
        parts_score.append(score.astype(np.float64))
        parts_pred.append(pred)
        parts_gate.append(gate.astype(bool))
        parts_row.append(np.arange(n_per_seed, dtype=np.int64))
        parts_seed.append(np.full(n_per_seed, int(s), dtype=np.int64))
        parts_rare.append(rare.astype(bool))
        parts_linear.append(linear)
    return BootstrapModelInputs(
        name=name,
        y_true=np.concatenate(parts_y),
        score=np.concatenate(parts_score),
        prediction=np.concatenate(parts_pred),
        gate_invoked=np.concatenate(parts_gate),
        seed_bundle=np.concatenate(parts_seed),
        row_id=np.concatenate(parts_row),
        rare_mask=np.concatenate(parts_rare),
        pred_linear=np.concatenate(parts_linear),
    )


def _aligned_pair(seed_a: int = 1, seed_b: int = 2, n_per_seed: int = 40) -> tuple[
    BootstrapModelInputs, BootstrapModelInputs
]:
    """Two methods sharing y_true/seed/row order so pairing is well-defined."""
    a = _make_inputs("method_a", seed=seed_a, n_per_seed=n_per_seed)
    b_score_rng = np.random.default_rng(seed_b)
    b_score = np.clip(a.score + 0.05 * b_score_rng.standard_normal(a.score.shape[0]), 0.01, 0.99)
    b_pred = (b_score >= 0.5).astype(np.int8)
    b_gate = a.gate_invoked.copy()
    b = BootstrapModelInputs(
        name="method_b",
        y_true=a.y_true.copy(),
        score=b_score.astype(np.float64),
        prediction=b_pred,
        gate_invoked=b_gate,
        seed_bundle=a.seed_bundle.copy(),
        row_id=a.row_id.copy(),
        rare_mask=a.rare_mask.copy() if a.rare_mask is not None else None,
        pred_linear=a.pred_linear.copy() if a.pred_linear is not None else None,
    )
    return a, b


# ---------------------------------------------------------------------------
# 1. Bootstrap pairing preservation
# ---------------------------------------------------------------------------


def test_make_bootstrap_indices_shape_and_determinism() -> None:
    idx_a = make_bootstrap_indices(n_units=50, n_resamples=10, rng_seed=42)
    idx_b = make_bootstrap_indices(n_units=50, n_resamples=10, rng_seed=42)
    assert idx_a.shape == (10, 50)
    assert np.array_equal(idx_a, idx_b)


def test_paired_bootstrap_uses_same_indices_for_a_and_b() -> None:
    a, b = _aligned_pair()
    indices = make_bootstrap_indices(n_units=a.y_true.shape[0], n_resamples=20, rng_seed=7)
    result_a_only = paired_bootstrap_ci(
        a, metrics=("auprc", "fn_rate"), indices=indices, ci_level=0.95
    )
    result_paired = paired_bootstrap_ci(
        a, b, metrics=("auprc", "fn_rate"), indices=indices, ci_level=0.95
    )
    for metric in ("auprc", "fn_rate"):
        assert result_a_only.intervals_a[metric].point == pytest.approx(
            result_paired.intervals_a[metric].point
        )
        assert result_a_only.intervals_a[metric].lower == pytest.approx(
            result_paired.intervals_a[metric].lower
        )
        assert result_a_only.intervals_a[metric].upper == pytest.approx(
            result_paired.intervals_a[metric].upper
        )


def test_paired_bootstrap_diff_equals_a_minus_b_pointwise() -> None:
    a, b = _aligned_pair()
    res = paired_bootstrap_ci(a, b, metrics=("fn_rate",), n_resamples=200, rng_seed=3)
    diff = res.intervals_a["fn_rate"].point - res.intervals_b["fn_rate"].point
    assert res.diffs["fn_rate"].point == pytest.approx(diff)


def test_paired_bootstrap_rejects_misaligned_inputs() -> None:
    a = _make_inputs("a")
    b_yt_diff = BootstrapModelInputs(
        name="b",
        y_true=(a.y_true ^ 1).astype(np.int8),
        score=a.score.copy(),
        prediction=a.prediction.copy(),
        gate_invoked=a.gate_invoked.copy(),
        seed_bundle=a.seed_bundle.copy(),
        row_id=a.row_id.copy(),
    )
    with pytest.raises(ValueError, match="paired models must share identical y_true"):
        paired_bootstrap_ci(a, b_yt_diff, metrics=("fn_rate",), n_resamples=10)


def test_paired_bootstrap_metric_supports_known_set() -> None:
    a, b = _aligned_pair()
    res = paired_bootstrap_ci(a, b, metrics=SUPPORTED_METRICS, n_resamples=100, rng_seed=5)
    for m in SUPPORTED_METRICS:
        assert m in res.intervals_a
        assert m in res.intervals_b
        assert m in res.diffs


# ---------------------------------------------------------------------------
# 2. McNemar contingency counts
# ---------------------------------------------------------------------------


def test_mcnemar_contingency_textbook() -> None:
    correct_a = np.array([1, 1, 0, 0, 1, 0, 1, 0], dtype=bool)
    correct_b = np.array([1, 0, 1, 0, 1, 1, 0, 0], dtype=bool)
    c = mcnemar_contingency(correct_a, correct_b)
    assert c.n11 == 2  # both right (rows 0 and 4)
    assert c.n00 == 2  # both wrong (rows 3 and 7)
    assert c.n10 == 2  # A right, B wrong (rows 1 and 6)
    assert c.n01 == 2  # A wrong, B right (rows 2 and 5)
    assert c.n_discordant == c.n01 + c.n10
    assert c.n_total == 8


def test_pooled_contingency_sums_seeds() -> None:
    a_seed1 = np.array([1, 0, 1], dtype=bool)
    b_seed1 = np.array([1, 1, 0], dtype=bool)
    a_seed2 = np.array([0, 1, 1, 0], dtype=bool)
    b_seed2 = np.array([0, 0, 1, 1], dtype=bool)
    pooled = pooled_contingency([a_seed1, a_seed2], [b_seed1, b_seed2])
    c1 = mcnemar_contingency(a_seed1, b_seed1)
    c2 = mcnemar_contingency(a_seed2, b_seed2)
    assert pooled.n00 == c1.n00 + c2.n00
    assert pooled.n01 == c1.n01 + c2.n01
    assert pooled.n10 == c1.n10 + c2.n10
    assert pooled.n11 == c1.n11 + c2.n11


def test_mcnemar_uses_exact_when_below_threshold() -> None:
    correct_a = np.array([1] * 5 + [0] * 5, dtype=bool)
    correct_b = np.array([0] * 5 + [1] * 5, dtype=bool)
    c = mcnemar_contingency(correct_a, correct_b)
    res = mcnemar_test(c, exact_threshold=25)
    assert res.test == "exact_binomial"
    assert 0.0 <= res.p_value <= 1.0


def test_mcnemar_uses_chi2_above_threshold() -> None:
    rng = np.random.default_rng(9)
    n = 200
    correct_a = rng.random(n) < 0.7
    correct_b = rng.random(n) < 0.6
    c = mcnemar_contingency(correct_a, correct_b)
    res = mcnemar_test(c, exact_threshold=25, continuity_correction=True)
    assert res.test == "chi2_continuity"
    assert res.statistic >= 0.0
    assert 0.0 <= res.p_value <= 1.0


def test_mcnemar_zero_discordant_returns_one() -> None:
    correct_a = np.array([1, 0, 1, 0], dtype=bool)
    correct_b = correct_a.copy()
    c = mcnemar_contingency(correct_a, correct_b)
    res = mcnemar_test(c)
    assert res.p_value == pytest.approx(1.0)
    assert res.n_discordant == 0
    assert res.significant is False


def test_mcnemar_from_predictions_pools_seeds() -> None:
    yts = [np.array([1, 0, 1, 0]), np.array([0, 1, 1, 0])]
    yas = [np.array([1, 1, 0, 0]), np.array([0, 0, 1, 0])]
    ybs = [np.array([0, 0, 1, 0]), np.array([0, 1, 0, 0])]
    res = mcnemar_from_predictions(yts, yas, ybs)
    assert res.contingency.n_total == 8


# ---------------------------------------------------------------------------
# 3. Holm-Bonferroni textbook fixture
# ---------------------------------------------------------------------------


def test_holm_bonferroni_textbook_four_hypotheses() -> None:
    """Standard 4-hypothesis textbook example.

    Sorted p-values: 0.005, 0.010, 0.030, 0.040 with thresholds
    alpha/4=0.0125, alpha/3=0.01667, alpha/2=0.025, alpha/1=0.05.
    First failure at rank 3 (0.030 > 0.025) → reject only ranks 1 and 2.
    """
    p_values = {"H1": 0.01, "H2": 0.04, "H3": 0.03, "H4": 0.005}
    out = holm_bonferroni(p_values, alpha=0.05)
    by_label = {c.label: c for c in out}
    assert by_label["H4"].rejected is True
    assert by_label["H1"].rejected is True
    assert by_label["H3"].rejected is False
    assert by_label["H2"].rejected is False
    assert by_label["H4"].adjusted_p == pytest.approx(0.02)
    assert by_label["H1"].adjusted_p == pytest.approx(0.03)
    assert by_label["H3"].adjusted_p == pytest.approx(0.06)
    assert by_label["H2"].adjusted_p == pytest.approx(0.06)


def test_holm_bonferroni_all_below_threshold() -> None:
    out = holm_bonferroni({"a": 0.001, "b": 0.002, "c": 0.003}, alpha=0.05)
    for c in out:
        assert c.rejected is True


def test_holm_bonferroni_none_below_threshold() -> None:
    out = holm_bonferroni({"a": 0.4, "b": 0.5, "c": 0.6}, alpha=0.05)
    for c in out:
        assert c.rejected is False


def test_holm_bonferroni_empty() -> None:
    assert holm_bonferroni({}, alpha=0.05) == []


def test_holm_bonferroni_invalid_p_raises() -> None:
    with pytest.raises(ValueError, match="must be in"):
        holm_bonferroni({"a": 1.2})


def test_holm_per_dataset_independent_correction() -> None:
    out = holm_per_dataset(
        {"nsl_kdd": {"a": 0.005, "b": 0.04}, "unsw_nb15": {"a": 0.06}},
        alpha=0.05,
    )
    assert "nsl_kdd" in out and "unsw_nb15" in out
    nsl_by_label = {c.label: c for c in out["nsl_kdd"]}
    assert nsl_by_label["a"].rejected is True
    unsw_by_label = {c.label: c for c in out["unsw_nb15"]}
    assert unsw_by_label["a"].rejected is False


# ---------------------------------------------------------------------------
# 4. Rare interval estimators and warning levels
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "n,expected",
    [
        (0, "descriptive_only"),
        (29, "descriptive_only"),
        (30, "cautious"),
        (99, "cautious"),
        (100, "stable"),
        (1000, "stable"),
    ],
)
def test_warning_level_thresholds(n: int, expected: str) -> None:
    assert warning_level(n) == expected


def test_clopper_pearson_brackets_point_estimate() -> None:
    res = clopper_pearson(5, 50, ci_level=0.95)
    assert res.method == "clopper_pearson"
    assert res.point == pytest.approx(0.1)
    assert res.lower < res.point < res.upper
    assert 0.0 <= res.lower <= 1.0
    assert 0.0 <= res.upper <= 1.0


def test_clopper_pearson_edge_zero_successes() -> None:
    res = clopper_pearson(0, 10)
    assert res.lower == 0.0
    assert res.upper > 0.0


def test_clopper_pearson_edge_all_successes() -> None:
    res = clopper_pearson(10, 10)
    assert res.lower < 1.0
    assert res.upper == 1.0


def test_wilson_brackets_point_estimate() -> None:
    res = wilson(5, 50, ci_level=0.95)
    assert res.method == "wilson"
    assert res.point == pytest.approx(0.1)
    assert res.lower < res.point < res.upper


def test_wilson_warning_level_for_small_n() -> None:
    res = wilson(1, 10)
    assert res.warning_level == "descriptive_only"


def test_wilson_warning_level_for_medium_n() -> None:
    res = wilson(10, 50)
    assert res.warning_level == "cautious"


def test_wilson_warning_level_for_large_n() -> None:
    res = wilson(20, 200)
    assert res.warning_level == "stable"


def test_clopper_pearson_invalid_inputs_raise() -> None:
    with pytest.raises(ValueError):
        clopper_pearson(20, 10)
    with pytest.raises(ValueError):
        clopper_pearson(-1, 10)


def test_stratified_bootstrap_brackets_point_estimate() -> None:
    rng = np.random.default_rng(0)
    n = 200
    g = rng.integers(0, 3, size=n)
    succ = rng.random(n) < 0.4
    res = stratified_bootstrap(succ, g, n_resamples=200, rng_seed=1)
    assert res.method == "stratified_bootstrap"
    assert res.lower <= res.point <= res.upper
    assert res.warning_level == "stable"


def test_rare_proportion_intervals_returns_three_when_strata_given() -> None:
    rng = np.random.default_rng(11)
    n = 80
    succ = rng.random(n) < 0.2
    strata = rng.integers(0, 4, size=n)
    out = rare_proportion_intervals(succ, strata=strata, n_resamples=100, rng_seed=2)
    assert set(out.keys()) == {"clopper_pearson", "wilson", "stratified_bootstrap"}
    assert out["clopper_pearson"].warning_level == "cautious"


def test_rare_proportion_intervals_omits_stratified_when_no_strata() -> None:
    succ = np.array([True, False, True, False, True])
    out = rare_proportion_intervals(succ)
    assert "stratified_bootstrap" not in out
    assert "clopper_pearson" in out and "wilson" in out


# ---------------------------------------------------------------------------
# 5. Phase 11 reporting end-to-end smoke
# ---------------------------------------------------------------------------


def _seed_records(method: str, *, seed: int, n: int = 30, rng_offset: int = 0) -> SeedPredictionRecord:
    rng = np.random.default_rng(seed + rng_offset)
    y = (rng.random(n) < 0.4).astype(np.int8)
    base_p = np.clip(0.3 + 0.4 * y + 0.05 * rng.standard_normal(n), 0.01, 0.99)
    score = base_p.astype(np.float64)
    pred = (score >= 0.5).astype(np.int8)
    gate = rng.random(n) < 0.4
    rare = (y == 1) & (rng.random(n) < 0.5)
    linear = (np.clip(base_p + 0.02 * rng.standard_normal(n), 0.01, 0.99) >= 0.5).astype(np.int8)
    return SeedPredictionRecord(
        seed=int(seed),
        row_id=np.arange(n, dtype=np.int64),
        y_true=y,
        score=score,
        prediction=pred,
        gate_invoked=gate.astype(bool),
        rare_mask=rare.astype(bool),
        pred_linear=linear,
    )


def _shared_records_pair(n: int = 30) -> dict[str, list[SeedPredictionRecord]]:
    out: dict[str, list[SeedPredictionRecord]] = {"linear_only": [], "gated_rbf": []}
    for s in DEFAULT_PRIMARY_SEEDS:
        rec_a = _seed_records("linear_only", seed=s, n=n)
        # method b: same y_true / row_id, different score noise
        rng = np.random.default_rng(s + 1000)
        score_b = np.clip(rec_a.score + 0.05 * rng.standard_normal(n), 0.01, 0.99)
        pred_b = (score_b >= 0.5).astype(np.int8)
        rec_b = SeedPredictionRecord(
            seed=int(s),
            row_id=rec_a.row_id.copy(),
            y_true=rec_a.y_true.copy(),
            score=score_b.astype(np.float64),
            prediction=pred_b,
            gate_invoked=rec_a.gate_invoked.copy(),
            rare_mask=rec_a.rare_mask.copy() if rec_a.rare_mask is not None else None,
            pred_linear=rec_a.pred_linear.copy() if rec_a.pred_linear is not None else None,
        )
        out["linear_only"].append(rec_a)
        out["gated_rbf"].append(rec_b)
    return out


def _provenance(dataset: str = "synthetic") -> ReportingProvenance:
    return ReportingProvenance(
        run_id="run_test_011",
        dataset=dataset,
        dataset_hash="a" * 64,
        preprocessing_hash="b" * 64,
        encoder_checkpoint_hash="c" * 64,
        model_config_hash="d" * 64,
        seed_tuple=tuple(DEFAULT_PRIMARY_SEEDS),
    )


def test_phase11_reporting_smoke(tmp_path: Path) -> None:
    records = _shared_records_pair()
    result = run_phase11_reporting(
        run_root=tmp_path / "runs/r1",
        provenance=_provenance(),
        primary_records_by_method=records,
        n_bootstrap=80,
        bootstrap_rng_seed=1,
    )
    assert isinstance(result, Phase11Result)
    assert "linear_only" in result.aggregations
    assert "gated_rbf" in result.aggregations
    pair_key = ("gated_rbf", "linear_only")
    assert pair_key in result.bootstrap_results
    assert pair_key in result.mcnemar_results

    # All protocol tables and figures should have been written best-effort
    for tid in PROTOCOL_TABLE_IDS:
        assert any(k.startswith(tid) for k in result.table_paths), f"table {tid} missing"
    for fid in PROTOCOL_FIGURE_IDS:
        assert fid in result.figure_paths, f"figure {fid} missing"
        png = result.figure_paths[fid]
        assert png.exists()
        sidecar = png.with_suffix(".json")
        assert sidecar.exists()
        meta = json.loads(sidecar.read_text(encoding="utf-8"))
        assert meta["run_id"] == "run_test_011"
        assert meta["dataset_hash"] == "a" * 64


def test_phase11_table_footer_contains_provenance(tmp_path: Path) -> None:
    metadata = TableMetadata(
        run_id="rrr",
        dataset="synth",
        dataset_hash="00" * 32,
        preprocessing_hash="11" * 32,
        encoder_checkpoint_hash="22" * 32,
        model_config_hash="33" * 32,
        seed_tuple=(7, 21, 42),
    )
    frame = pd.DataFrame({"metric": ["auprc"], "value": [0.5]})
    csv_path, sidecar_path = write_protocol_table(
        tmp_path / "T01_main_metrics.csv",
        "T01_main_metrics",
        frame,
        metadata=metadata,
    )
    parsed = parse_table_footer(csv_path)
    assert parsed["run_id"] == "rrr"
    assert parsed["dataset_hash"] == "00" * 32
    assert parsed["seed_tuple"] == "[7, 21, 42]"
    sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    assert sidecar["table_id"] == "T01_main_metrics"
    assert sidecar["seed_tuple"] == [7, 21, 42]


def test_protocol_figure_writer_emits_png_and_sidecar(tmp_path: Path) -> None:
    metadata = FigureMetadata(
        run_id="rrr",
        dataset="synth",
        dataset_hash="00" * 32,
        preprocessing_hash="11" * 32,
        encoder_checkpoint_hash="22" * 32,
        model_config_hash="33" * 32,
        seed_tuple=(7, 21, 42),
    )

    def _plot(ax) -> None:
        ax.bar([0, 1, 2], [0.1, 0.5, 0.3])

    png_path, sidecar_path = write_protocol_figure(
        tmp_path / "F01_main_auprc_bars.png",
        "F01_main_auprc_bars",
        metadata=metadata,
        plot_fn=_plot,
    )
    assert png_path.exists()
    assert png_path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    assert sidecar["figure_id"] == "F01_main_auprc_bars"
    assert sidecar["renderer"].startswith("matplotlib")
    assert sidecar["seed_tuple"] == [7, 21, 42]


# ---------------------------------------------------------------------------
# 6. Aggregation and negative-conclusion rule
# ---------------------------------------------------------------------------


def test_aggregate_seed_metrics_primary_and_variance() -> None:
    primary = [{"auprc": 0.8, "fn_rate": 0.1}, {"auprc": 0.7, "fn_rate": 0.2}, {"auprc": 0.9, "fn_rate": 0.05}]
    extras = [{"auprc": 0.85, "fn_rate": 0.15}, {"auprc": 0.78, "fn_rate": 0.18}]
    out = aggregate_seed_metrics(primary, extras)
    assert "auprc" in out["primary"]
    assert out["primary"]["auprc"]["n"] == 3
    assert out["primary"]["auprc"]["mean"] == pytest.approx(0.8)
    assert out["variance_with_extras"]["auprc"]["n"] == 5
    assert out["variance_with_extras"]["auprc"]["variance"] >= 0


def test_negative_conclusion_rule_triggers_when_increase_exceeds_threshold() -> None:
    out = negative_conclusion_rule(110.0, 100.0, max_relative_increase=0.05)
    assert out["applies"] is True
    assert out["relative_increase"] == pytest.approx(0.10)


def test_negative_conclusion_rule_silent_when_below_threshold() -> None:
    out = negative_conclusion_rule(102.0, 100.0, max_relative_increase=0.05)
    assert out["applies"] is False


def test_negative_conclusion_rule_handles_nonpositive_baseline() -> None:
    out = negative_conclusion_rule(0.0, 0.0)
    assert out["applies"] is False
    assert "non-positive" in out["reason"]


# ---------------------------------------------------------------------------
# 7. Pairwise helpers preserve pairing across methods
# ---------------------------------------------------------------------------


def test_pairwise_paired_bootstrap_indices_shared_within_pair() -> None:
    records = _shared_records_pair()
    bootstrap_results = pairwise_paired_bootstrap(
        records, n_resamples=50, rng_seed=0
    )
    pair_key = ("gated_rbf", "linear_only")
    res = bootstrap_results[pair_key]
    # diff = pointA - pointB exactly
    assert res.diffs["fn_rate"].point == pytest.approx(
        res.intervals_a["fn_rate"].point - res.intervals_b["fn_rate"].point
    )


def test_pairwise_mcnemar_returns_p_values() -> None:
    records = _shared_records_pair()
    mc = pairwise_mcnemar(records)
    pair_key = ("gated_rbf", "linear_only")
    assert pair_key in mc
    assert 0.0 <= mc[pair_key].p_value <= 1.0
