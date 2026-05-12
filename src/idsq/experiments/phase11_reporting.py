"""Phase 11 — credibility and statistical reporting (Protocol v3.1).

This phase consumes prediction artifacts from the primary seed bundle plus the
extra classical seed bundle and produces:

* per-seed aggregations (mean ± std for primary; variance for extras),
* paired percentile bootstrap CIs (1000 resamples, 95% CI),
* pooled-McNemar p-values,
* Holm-Bonferroni step-down correction per dataset,
* rare-attack proportion intervals (Clopper-Pearson, Wilson, stratified),
* diagnostic scaffolds (FullKernel-QSVM PSD, QLSH rectangular, K_RR, kernel
  concentration, encoder saturation, train-vs-test cost decomposition, VQC
  exact-to-shot gap, drift-subset reporting, negative-conclusion rule),
* the 15 protocol tables and 8 figures as best-effort artifacts.

The phase never touches raw test data: it operates on already-frozen
predictions exported by Phase 10.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from idsq.artifacts.figures import (
    PROTOCOL_FIGURE_IDS,
    FigureMetadata,
    write_protocol_figure,
)
from idsq.artifacts.layout import ensure_run_layout
from idsq.artifacts.tables import (
    PROTOCOL_TABLE_IDS,
    TableMetadata,
    write_protocol_table,
)
from idsq.stats.bootstrap import (
    DEFAULT_EXTRA_CLASSICAL_SEEDS,
    DEFAULT_PRIMARY_SEEDS,
    SUPPORTED_METRICS,
    BootstrapModelInputs,
    PairedBootstrapResult,
    paired_bootstrap_ci,
)
from idsq.stats.holm import (
    DEFAULT_HOLM_METRICS,
    HolmCorrection,
    holm_per_dataset,
)
from idsq.stats.intervals import IntervalResult, rare_proportion_intervals
from idsq.stats.mcnemar import (
    McNemarResult,
    mcnemar_from_predictions,
)


# ---------------------------------------------------------------------------
# Provenance
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ReportingProvenance:
    """Run-level provenance bundle for Phase 11 artifacts."""

    run_id: str
    dataset: str
    dataset_hash: str
    preprocessing_hash: str
    encoder_checkpoint_hash: str
    model_config_hash: str
    seed_tuple: tuple[int, ...]

    def table_metadata(self, **extra: Any) -> TableMetadata:
        return TableMetadata(
            run_id=self.run_id,
            dataset=self.dataset,
            dataset_hash=self.dataset_hash,
            preprocessing_hash=self.preprocessing_hash,
            encoder_checkpoint_hash=self.encoder_checkpoint_hash,
            model_config_hash=self.model_config_hash,
            seed_tuple=tuple(self.seed_tuple),
            extra=extra,
        )

    def figure_metadata(self, **extra: Any) -> FigureMetadata:
        return FigureMetadata(
            run_id=self.run_id,
            dataset=self.dataset,
            dataset_hash=self.dataset_hash,
            preprocessing_hash=self.preprocessing_hash,
            encoder_checkpoint_hash=self.encoder_checkpoint_hash,
            model_config_hash=self.model_config_hash,
            seed_tuple=tuple(self.seed_tuple),
            extra=extra,
        )


# ---------------------------------------------------------------------------
# Per-seed prediction record (lightweight schema)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SeedPredictionRecord:
    """One method's per-seed prediction frame for Phase 11."""

    seed: int
    row_id: np.ndarray
    y_true: np.ndarray
    score: np.ndarray
    prediction: np.ndarray
    gate_invoked: np.ndarray
    rare_mask: np.ndarray | None = None
    pred_linear: np.ndarray | None = None


def assemble_paired_inputs(
    name: str,
    records: Sequence[SeedPredictionRecord],
    *,
    primary_seeds: Sequence[int] = DEFAULT_PRIMARY_SEEDS,
) -> BootstrapModelInputs:
    """Concatenate per-seed records (in *primary_seeds* order) into bootstrap inputs."""
    by_seed = {int(r.seed): r for r in records}
    parts_y, parts_score, parts_pred, parts_gate = [], [], [], []
    parts_row, parts_seed = [], []
    parts_rare: list[np.ndarray] = []
    parts_linear: list[np.ndarray] = []
    for s in primary_seeds:
        if s not in by_seed:
            msg = f"method {name!r}: missing primary seed {s}"
            raise KeyError(msg)
        rec = by_seed[s]
        n = rec.y_true.shape[0]
        parts_y.append(np.asarray(rec.y_true, dtype=np.int8).reshape(-1))
        parts_score.append(np.asarray(rec.score, dtype=np.float64).reshape(-1))
        parts_pred.append(np.asarray(rec.prediction, dtype=np.int8).reshape(-1))
        parts_gate.append(np.asarray(rec.gate_invoked, dtype=bool).reshape(-1))
        parts_row.append(np.asarray(rec.row_id).reshape(-1))
        parts_seed.append(np.full(n, int(s), dtype=np.int64))
        if rec.rare_mask is not None:
            parts_rare.append(np.asarray(rec.rare_mask, dtype=bool).reshape(-1))
        if rec.pred_linear is not None:
            parts_linear.append(np.asarray(rec.pred_linear, dtype=np.int8).reshape(-1))

    rare = np.concatenate(parts_rare) if parts_rare else None
    linear = np.concatenate(parts_linear) if parts_linear else None
    return BootstrapModelInputs(
        name=name,
        y_true=np.concatenate(parts_y),
        score=np.concatenate(parts_score),
        prediction=np.concatenate(parts_pred),
        gate_invoked=np.concatenate(parts_gate),
        seed_bundle=np.concatenate(parts_seed),
        row_id=np.concatenate(parts_row),
        rare_mask=rare,
        pred_linear=linear,
    )


# ---------------------------------------------------------------------------
# Aggregation: primary mean±std, extra-classical variance only
# ---------------------------------------------------------------------------


def aggregate_seed_metrics(
    primary_metrics: Sequence[Mapping[str, float]],
    extra_metrics: Sequence[Mapping[str, float]] = (),
) -> dict[str, Any]:
    """Aggregate metric dicts across seeds.

    * ``primary``: mean, std (ddof=1), min, max, n
    * ``variance_with_extras``: variance and std (ddof=1) over primary∪extra

    Non-finite values are dropped before aggregation.
    """

    def _stats(values: list[float]) -> dict[str, float]:
        a = np.asarray(values, dtype=np.float64)
        n = int(a.size)
        if n == 0:
            return {"n": 0, "mean": float("nan"), "std": float("nan"),
                    "min": float("nan"), "max": float("nan")}
        return {
            "n": n,
            "mean": float(np.mean(a)),
            "std": float(np.std(a, ddof=1)) if n > 1 else 0.0,
            "min": float(np.min(a)),
            "max": float(np.max(a)),
        }

    keys: set[str] = set()
    for m in list(primary_metrics) + list(extra_metrics):
        keys.update(m.keys())

    out_primary: dict[str, dict[str, float]] = {}
    out_variance: dict[str, dict[str, float]] = {}
    for k in sorted(keys):
        primary_vals = [
            float(m[k]) for m in primary_metrics if k in m and np.isfinite(m[k])
        ]
        out_primary[k] = _stats(primary_vals)
        all_vals = primary_vals + [
            float(m[k]) for m in extra_metrics if k in m and np.isfinite(m[k])
        ]
        if all_vals:
            arr = np.asarray(all_vals, dtype=np.float64)
            out_variance[k] = {
                "n": int(arr.size),
                "variance": float(np.var(arr, ddof=1)) if arr.size > 1 else 0.0,
                "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
            }
        else:
            out_variance[k] = {"n": 0, "variance": float("nan"), "std": float("nan")}

    return {"primary": out_primary, "variance_with_extras": out_variance}


# ---------------------------------------------------------------------------
# Diagnostics scaffolds (best-effort placeholders)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DiagnosticsScaffold:
    """Container for diagnostic outputs.

    Each field is a free-form mapping; downstream phases (or the caller) fill
    in the actual numerical content.  The scaffold is created so that table
    writers can emit consistent placeholders even when a particular diagnostic
    has no data this run.
    """

    psd: dict[str, Any] = field(default_factory=dict)
    qlsh_rectangular: dict[str, Any] = field(default_factory=dict)
    krr: dict[str, Any] = field(default_factory=dict)
    kernel_concentration: dict[str, Any] = field(default_factory=dict)
    encoder_saturation: dict[str, Any] = field(default_factory=dict)
    cost_decomposition: dict[str, Any] = field(default_factory=dict)
    vqc_exact_to_shot: dict[str, Any] = field(default_factory=dict)
    drift_subset: dict[str, Any] = field(default_factory=dict)


def negative_conclusion_rule(
    candidate_cost: float,
    baseline_cost: float,
    *,
    max_relative_increase: float = 0.05,
) -> dict[str, Any]:
    """Apply the negative-conclusion rule from ``configs/costs.yaml``.

    A candidate model is considered ineligible for a positive claim when its
    cost exceeds the frozen Linear-only baseline by more than
    *max_relative_increase* (relative).  The function records the inputs and
    the relative increase so it is fully auditable.
    """
    cand = float(candidate_cost)
    base = float(baseline_cost)
    if not np.isfinite(base) or base <= 0.0:
        return {
            "applies": False,
            "reason": "baseline cost is non-positive or non-finite",
            "candidate_cost": cand,
            "baseline_cost": base,
            "threshold": float(max_relative_increase),
        }
    delta = (cand - base) / base
    return {
        "applies": bool(delta > float(max_relative_increase)),
        "candidate_cost": cand,
        "baseline_cost": base,
        "relative_increase": float(delta),
        "threshold": float(max_relative_increase),
    }


# ---------------------------------------------------------------------------
# Pairwise McNemar across primary seeds
# ---------------------------------------------------------------------------


def pairwise_mcnemar(
    records_by_method: Mapping[str, Sequence[SeedPredictionRecord]],
    *,
    primary_seeds: Sequence[int] = DEFAULT_PRIMARY_SEEDS,
    exact_threshold: int = 25,
    continuity_correction: bool = True,
    alpha: float = 0.05,
) -> dict[tuple[str, str], McNemarResult]:
    """Run McNemar's test for every unordered method pair using pooled contingencies."""
    method_seqs: dict[str, dict[int, SeedPredictionRecord]] = {
        m: {int(r.seed): r for r in seq} for m, seq in records_by_method.items()
    }
    methods = sorted(method_seqs.keys())
    results: dict[tuple[str, str], McNemarResult] = {}
    for i, a in enumerate(methods):
        for b in methods[i + 1 :]:
            y_true_per_seed: list[np.ndarray] = []
            y_pred_a_per_seed: list[np.ndarray] = []
            y_pred_b_per_seed: list[np.ndarray] = []
            for s in primary_seeds:
                if s not in method_seqs[a] or s not in method_seqs[b]:
                    msg = f"missing seed {s} for pair ({a!r}, {b!r})"
                    raise KeyError(msg)
                ra = method_seqs[a][s]
                rb = method_seqs[b][s]
                if not np.array_equal(ra.y_true, rb.y_true):
                    msg = f"y_true mismatch between methods {a!r} and {b!r} at seed {s}"
                    raise ValueError(msg)
                y_true_per_seed.append(np.asarray(ra.y_true).reshape(-1))
                y_pred_a_per_seed.append(np.asarray(ra.prediction).reshape(-1))
                y_pred_b_per_seed.append(np.asarray(rb.prediction).reshape(-1))
            results[(a, b)] = mcnemar_from_predictions(
                y_true_per_seed,
                y_pred_a_per_seed,
                y_pred_b_per_seed,
                exact_threshold=exact_threshold,
                continuity_correction=continuity_correction,
                alpha=alpha,
            )
    return results


# ---------------------------------------------------------------------------
# Pairwise paired bootstrap
# ---------------------------------------------------------------------------


def pairwise_paired_bootstrap(
    records_by_method: Mapping[str, Sequence[SeedPredictionRecord]],
    *,
    metrics: Sequence[str] = SUPPORTED_METRICS,
    n_resamples: int = 1000,
    ci_level: float = 0.95,
    rng_seed: int = 0,
    primary_seeds: Sequence[int] = DEFAULT_PRIMARY_SEEDS,
) -> dict[tuple[str, str], PairedBootstrapResult]:
    """Run paired bootstrap for every unordered method pair using shared indices."""
    inputs_by_method = {
        m: assemble_paired_inputs(m, seq, primary_seeds=primary_seeds)
        for m, seq in records_by_method.items()
    }
    methods = sorted(inputs_by_method.keys())
    out: dict[tuple[str, str], PairedBootstrapResult] = {}
    for i, a in enumerate(methods):
        for b in methods[i + 1 :]:
            out[(a, b)] = paired_bootstrap_ci(
                inputs_by_method[a],
                inputs_by_method[b],
                metrics=metrics,
                n_resamples=n_resamples,
                ci_level=ci_level,
                rng_seed=rng_seed + i,
                primary_seeds=primary_seeds,
            )
    return out


# ---------------------------------------------------------------------------
# Holm correction across (pair, metric) hypotheses
# ---------------------------------------------------------------------------


def holm_from_mcnemar(
    mcnemar_by_pair: Mapping[tuple[str, str], McNemarResult],
    *,
    alpha: float = 0.05,
) -> list[HolmCorrection]:
    """Apply Holm-Bonferroni to a dict of McNemar p-values keyed by pair."""
    family: dict[str, float] = {}
    for (a, b), res in mcnemar_by_pair.items():
        family[f"{a}_vs_{b}__mcnemar"] = float(res.p_value)
    from idsq.stats.holm import holm_bonferroni

    return holm_bonferroni(family, alpha=alpha)


def holm_from_metric_pvalues(
    p_values_by_dataset: Mapping[str, Mapping[str, float]],
    *,
    alpha: float = 0.05,
) -> dict[str, list[HolmCorrection]]:
    """Apply Holm-Bonferroni *per dataset*."""
    return holm_per_dataset(p_values_by_dataset, alpha=alpha)


# ---------------------------------------------------------------------------
# Rare-attack intervals
# ---------------------------------------------------------------------------


def rare_attack_recall_intervals(
    correct_per_method: Mapping[str, np.ndarray],
    *,
    strata_per_method: Mapping[str, np.ndarray] | None = None,
    ci_level: float = 0.95,
    n_resamples: int = 1000,
    rng_seed: int = 0,
) -> dict[str, dict[str, IntervalResult]]:
    """Compute Clopper-Pearson, Wilson, and stratified bootstrap intervals.

    *correct_per_method* maps method label to a boolean ``correct[i]`` array
    (aligned with the rare-attack subset).  When *strata_per_method* is given,
    the stratified bootstrap is included; otherwise only Clopper-Pearson and
    Wilson are returned.
    """
    out: dict[str, dict[str, IntervalResult]] = {}
    for method, correct in correct_per_method.items():
        strata = (
            None
            if strata_per_method is None or method not in strata_per_method
            else strata_per_method[method]
        )
        out[method] = rare_proportion_intervals(
            correct,
            strata=strata,
            ci_level=ci_level,
            n_resamples=n_resamples,
            rng_seed=rng_seed,
        )
    return out


# ---------------------------------------------------------------------------
# Table assembly helpers
# ---------------------------------------------------------------------------


def aggregations_table(
    aggregations_by_method: Mapping[str, Mapping[str, Any]],
) -> pd.DataFrame:
    """Convert nested aggregations into a tidy DataFrame for ``T01_main_metrics``."""
    rows = []
    for method, payload in aggregations_by_method.items():
        primary = payload.get("primary", {})
        for metric, stats in primary.items():
            rows.append(
                {
                    "method": method,
                    "metric": metric,
                    "n": stats.get("n", 0),
                    "mean": stats.get("mean", float("nan")),
                    "std": stats.get("std", float("nan")),
                    "min": stats.get("min", float("nan")),
                    "max": stats.get("max", float("nan")),
                }
            )
    return pd.DataFrame(rows, columns=["method", "metric", "n", "mean", "std", "min", "max"])


def paired_bootstrap_table(
    bootstrap_by_pair: Mapping[tuple[str, str], PairedBootstrapResult],
) -> pd.DataFrame:
    """Tidy difference table for ``T02_paired_diff``."""
    rows = []
    for (a, b), result in bootstrap_by_pair.items():
        for metric, ci in result.diffs.items():
            rows.append(
                {
                    "method_a": a,
                    "method_b": b,
                    "metric": metric,
                    "diff_point": ci.point,
                    "diff_lower": ci.lower,
                    "diff_upper": ci.upper,
                    "ci_level": ci.ci_level,
                    "n_resamples": ci.n_resamples,
                    "n_units": ci.n_units,
                }
            )
    return pd.DataFrame(
        rows,
        columns=[
            "method_a",
            "method_b",
            "metric",
            "diff_point",
            "diff_lower",
            "diff_upper",
            "ci_level",
            "n_resamples",
            "n_units",
        ],
    )


def mcnemar_table(
    mcnemar_by_pair: Mapping[tuple[str, str], McNemarResult],
) -> pd.DataFrame:
    """Tidy McNemar table for ``T04_mcnemar_pairwise``."""
    rows = []
    for (a, b), res in mcnemar_by_pair.items():
        rows.append(
            {
                "method_a": a,
                "method_b": b,
                "test": res.test,
                "statistic": res.statistic,
                "p_value": res.p_value,
                "n_discordant": res.n_discordant,
                "n00": res.contingency.n00,
                "n01": res.contingency.n01,
                "n10": res.contingency.n10,
                "n11": res.contingency.n11,
                "alpha": res.alpha,
                "significant": res.significant,
            }
        )
    return pd.DataFrame(rows)


def holm_table(corrections: Sequence[HolmCorrection]) -> pd.DataFrame:
    """Tidy Holm-corrected table for ``T03_holm_corrected``."""
    rows = [c.as_dict() for c in corrections]
    return pd.DataFrame(rows, columns=["label", "raw_p", "rank", "adjusted_alpha", "adjusted_p", "rejected"])


def rare_intervals_table(
    intervals_by_method: Mapping[str, Mapping[str, IntervalResult]],
) -> pd.DataFrame:
    """Tidy interval table for ``T05_rare_intervals``."""
    rows = []
    for method, methods_intervals in intervals_by_method.items():
        for method_name, ci in methods_intervals.items():
            rows.append(
                {
                    "method": method,
                    "interval_method": ci.method,
                    "n_successes": ci.n_successes,
                    "n_total": ci.n_total,
                    "point": ci.point,
                    "lower": ci.lower,
                    "upper": ci.upper,
                    "ci_level": ci.ci_level,
                    "warning_level": ci.warning_level,
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Top-level reporting result
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Phase11Result:
    """Outputs of Phase 11 reporting."""

    run_root: Path
    provenance: ReportingProvenance
    aggregations: dict[str, dict[str, Any]]
    bootstrap_results: dict[tuple[str, str], PairedBootstrapResult]
    mcnemar_results: dict[tuple[str, str], McNemarResult]
    holm_results: dict[str, list[HolmCorrection]]
    rare_intervals: dict[str, dict[str, IntervalResult]]
    diagnostics: DiagnosticsScaffold
    table_paths: dict[str, Path]
    figure_paths: dict[str, Path]


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def run_phase11_reporting(
    *,
    run_root: Path,
    provenance: ReportingProvenance,
    primary_records_by_method: Mapping[str, Sequence[SeedPredictionRecord]],
    extra_classical_records_by_method: Mapping[str, Sequence[SeedPredictionRecord]] | None = None,
    primary_seeds: Sequence[int] = DEFAULT_PRIMARY_SEEDS,
    extra_classical_seeds: Sequence[int] = DEFAULT_EXTRA_CLASSICAL_SEEDS,
    metric_p_values_by_dataset: Mapping[str, Mapping[str, float]] | None = None,
    diagnostics: DiagnosticsScaffold | None = None,
    bootstrap_metrics: Sequence[str] = SUPPORTED_METRICS,
    holm_metrics: Sequence[str] = DEFAULT_HOLM_METRICS,
    n_bootstrap: int = 1000,
    ci_level: float = 0.95,
    bootstrap_rng_seed: int = 0,
    alpha: float = 0.05,
    write_tables: bool = True,
    write_figures: bool = True,
) -> Phase11Result:
    """Orchestrate Phase 11 credibility and statistical reporting.

    Parameters mirror Protocol v3.1.  Tables and figures are best-effort:
    callers may pre-compute and supply their own per-pair metrics; otherwise
    aggregations and bootstrap results are derived from the prediction records.
    """
    ensure_run_layout(run_root)
    extra = extra_classical_records_by_method or {}

    # 1. Per-method aggregations across primary seeds (mean ± std) and across
    #    primary∪extra (variance only)
    aggregations: dict[str, dict[str, Any]] = {}
    for method, primary_seq in primary_records_by_method.items():
        prim_metrics_per_seed = [_per_record_metrics(r) for r in primary_seq if int(r.seed) in primary_seeds]
        extra_seq = extra.get(method, ())
        extra_metrics_per_seed = [
            _per_record_metrics(r) for r in extra_seq if int(r.seed) in extra_classical_seeds
        ]
        aggregations[method] = aggregate_seed_metrics(
            prim_metrics_per_seed, extra_metrics_per_seed
        )

    # 2. Pairwise paired bootstrap (preserves pairing across primary seeds)
    bootstrap_results = pairwise_paired_bootstrap(
        primary_records_by_method,
        metrics=bootstrap_metrics,
        n_resamples=n_bootstrap,
        ci_level=ci_level,
        rng_seed=bootstrap_rng_seed,
        primary_seeds=primary_seeds,
    )

    # 3. Pairwise pooled McNemar tests
    mcnemar_results = pairwise_mcnemar(
        primary_records_by_method,
        primary_seeds=primary_seeds,
        alpha=alpha,
    )

    # 4. Holm correction per dataset using user-supplied p-values, falling back
    #    to McNemar p-values for the current dataset if none supplied.
    if metric_p_values_by_dataset is None:
        family = {
            f"{a}_vs_{b}__mcnemar": float(res.p_value)
            for (a, b), res in mcnemar_results.items()
        }
        holm_results = holm_per_dataset({provenance.dataset: family}, alpha=alpha)
    else:
        holm_results = holm_per_dataset(metric_p_values_by_dataset, alpha=alpha)

    # 5. Rare-attack proportion intervals (when rare_mask is supplied)
    rare_intervals: dict[str, dict[str, IntervalResult]] = {}
    for method, primary_seq in primary_records_by_method.items():
        success, strata = _collect_rare_attack_correctness(primary_seq)
        if success.size == 0:
            continue
        rare_intervals[method] = rare_proportion_intervals(
            success,
            strata=strata if strata.size == success.size else None,
            ci_level=ci_level,
            n_resamples=n_bootstrap,
            rng_seed=bootstrap_rng_seed,
        )

    # 6. Tables
    table_paths: dict[str, Path] = {}
    if write_tables:
        meta = provenance.table_metadata(phase="phase11_reporting")
        tables_dir = run_root / "tables"
        tables_dir.mkdir(parents=True, exist_ok=True)
        frames: dict[str, pd.DataFrame] = {
            "T01_main_metrics": aggregations_table(aggregations),
            "T02_paired_diff": paired_bootstrap_table(bootstrap_results),
            "T04_mcnemar_pairwise": mcnemar_table(mcnemar_results),
            "T05_rare_intervals": rare_intervals_table(rare_intervals),
        }
        for ds_name, corrections in holm_results.items():
            tid = "T03_holm_corrected"
            frame = holm_table(corrections)
            path = tables_dir / f"{tid}__{ds_name}.csv"
            csv_path, _ = write_protocol_table(
                path, tid, frame, metadata=meta,
                description=f"Holm-Bonferroni for dataset {ds_name}",
            )
            table_paths[f"{tid}__{ds_name}"] = csv_path
        for tid, frame in frames.items():
            csv_path, _ = write_protocol_table(
                tables_dir / f"{tid}.csv",
                tid,
                frame,
                metadata=meta,
                description=f"Protocol v3.1 best-effort {tid}",
            )
            table_paths[tid] = csv_path
        # Diagnostic placeholder tables (T06–T15)
        for tid in PROTOCOL_TABLE_IDS:
            if tid in {"T01_main_metrics", "T02_paired_diff", "T03_holm_corrected",
                       "T04_mcnemar_pairwise", "T05_rare_intervals"}:
                continue
            path = tables_dir / f"{tid}.csv"
            empty = pd.DataFrame({"placeholder": []})
            csv_path, _ = write_protocol_table(
                path,
                tid,
                empty,
                metadata=meta,
                description=f"Protocol v3.1 diagnostic placeholder {tid}",
            )
            table_paths[tid] = csv_path

    # 7. Figures
    figure_paths: dict[str, Path] = {}
    if write_figures:
        fig_meta = provenance.figure_metadata(phase="phase11_reporting")
        figures_dir = run_root / "figures"
        figures_dir.mkdir(parents=True, exist_ok=True)
        for fid in PROTOCOL_FIGURE_IDS:
            png_path, _ = write_protocol_figure(
                figures_dir / f"{fid}.png",
                fid,
                metadata=fig_meta,
                description=f"Protocol v3.1 best-effort {fid}",
            )
            figure_paths[fid] = png_path

    return Phase11Result(
        run_root=run_root,
        provenance=provenance,
        aggregations=aggregations,
        bootstrap_results=bootstrap_results,
        mcnemar_results=mcnemar_results,
        holm_results=holm_results,
        rare_intervals=rare_intervals,
        diagnostics=diagnostics or DiagnosticsScaffold(),
        table_paths=table_paths,
        figure_paths=figure_paths,
    )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _per_record_metrics(rec: SeedPredictionRecord) -> dict[str, float]:
    """Compute per-record scalar metrics for aggregation."""
    y = np.asarray(rec.y_true, dtype=np.int8).reshape(-1)
    pred = np.asarray(rec.prediction, dtype=np.int8).reshape(-1)
    score = np.asarray(rec.score, dtype=np.float64).reshape(-1)

    out: dict[str, float] = {}
    pos = y == 1
    out["fn_rate"] = (
        float(np.sum(pos & (pred == 0)) / pos.sum()) if pos.sum() > 0 else 0.0
    )
    if np.unique(y).size >= 2:
        from sklearn.metrics import average_precision_score, roc_auc_score

        out["auprc"] = float(average_precision_score(y, score))
        out["roc_auc"] = float(roc_auc_score(y, score))
    else:
        out["auprc"] = float("nan")
        out["roc_auc"] = float("nan")

    if rec.rare_mask is not None:
        rare = np.asarray(rec.rare_mask, dtype=bool).reshape(-1)
        rare_pos = pos & rare
        out["rare_attack_recall"] = (
            float(np.sum(rare_pos & (pred == 1)) / rare_pos.sum())
            if rare_pos.sum() > 0
            else float("nan")
        )

    if rec.pred_linear is not None:
        gate = np.asarray(rec.gate_invoked, dtype=bool).reshape(-1)
        linear = np.asarray(rec.pred_linear, dtype=np.int8).reshape(-1)
        linear_correct = linear == y
        mixed_correct = pred == y
        harmful = gate & linear_correct & ~mixed_correct
        out["harmful_override_rate"] = float(harmful.sum()) / float(max(y.size, 1))

    # Hard-slice F1 (over gate_invoked subset)
    gate = np.asarray(rec.gate_invoked, dtype=bool).reshape(-1)
    if gate.sum() > 0:
        yt = y[gate]
        yp = pred[gate]
        tp = int(np.sum((yt == 1) & (yp == 1)))
        fp = int(np.sum((yt == 0) & (yp == 1)))
        fn = int(np.sum((yt == 1) & (yp == 0)))
        p = 0.0 if (tp + fp) == 0 else tp / (tp + fp)
        r = 0.0 if (tp + fn) == 0 else tp / (tp + fn)
        out["hard_f1"] = 0.0 if (p + r) == 0 else 2.0 * p * r / (p + r)
    else:
        out["hard_f1"] = float("nan")

    return out


def _collect_rare_attack_correctness(
    records: Sequence[SeedPredictionRecord],
) -> tuple[np.ndarray, np.ndarray]:
    """Concatenate rare-attack ``correct[i]`` flags + per-seed strata."""
    correct_parts: list[np.ndarray] = []
    strata_parts: list[np.ndarray] = []
    for rec in records:
        if rec.rare_mask is None:
            continue
        rare = np.asarray(rec.rare_mask, dtype=bool).reshape(-1)
        if rare.sum() == 0:
            continue
        y = np.asarray(rec.y_true).reshape(-1)
        pred = np.asarray(rec.prediction).reshape(-1)
        correct = ((y == 1) & (pred == 1) & rare)
        # Restrict to rare-attack rows: success means correctly recovered
        # rare positive; the index space is the rare-positive subset.
        rare_pos = rare & (y == 1)
        correct_parts.append(correct[rare_pos])
        strata_parts.append(np.full(int(rare_pos.sum()), int(rec.seed), dtype=np.int64))
    if not correct_parts:
        return np.array([], dtype=bool), np.array([], dtype=np.int64)
    return np.concatenate(correct_parts), np.concatenate(strata_parts)


__all__ = [
    "DiagnosticsScaffold",
    "Phase11Result",
    "ReportingProvenance",
    "SeedPredictionRecord",
    "aggregate_seed_metrics",
    "aggregations_table",
    "assemble_paired_inputs",
    "holm_from_mcnemar",
    "holm_from_metric_pvalues",
    "holm_table",
    "mcnemar_table",
    "negative_conclusion_rule",
    "paired_bootstrap_table",
    "pairwise_mcnemar",
    "pairwise_paired_bootstrap",
    "rare_attack_recall_intervals",
    "rare_intervals_table",
    "run_phase11_reporting",
]
