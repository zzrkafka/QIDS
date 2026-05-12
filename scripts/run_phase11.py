"""Phase 11: 统计报告 — 从 Phase 10 输出自动构造并运行。

用法::

    # 使用 Phase 10 已写入的预测（推荐）
    python scripts/run_phase11.py --run-id nsl_kdd_run_001 --dataset nsl_kdd

    # 如果有多个 seed 的运行，传入所有 run-id
    python scripts/run_phase11.py \\
        --primary-run-ids nsl_kdd_run_001 nsl_kdd_run_002 nsl_kdd_run_003 \\
        --dataset nsl_kdd

脚本会自动：
1. 从每个 run 的 predictions/phase10_*_test.parquet 读取预测。
   如果 Phase 10 还没运行，则回退到 predictions/*_test.parquet。
2. 构造每个模型的 SeedPredictionRecord（每个 run 对应一个 seed）。
3. 调用 run_phase11_reporting() 计算 bootstrap CI、McNemar、Holm 校正等。
4. 写入 tables/ 和 figures/ 目录。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def _load_run_predictions(
    run_root: Path,
    seed: int,
) -> dict[str, "SeedPredictionRecord"]:
    """从一个 run 目录中加载所有模型的 test 预测，返回 {model_kind: record}。"""
    from idsq.experiments.phase11_reporting import SeedPredictionRecord

    pred_dir = run_root / "predictions"

    # 优先使用 Phase 10 输出（phase10_*_test.parquet）
    phase10_files = sorted(pred_dir.glob("phase10_*_test.parquet"))
    if phase10_files:
        sources = phase10_files
        print(f"  [{run_root.name}] Using Phase 10 predictions ({len(sources)} files)", file=sys.stderr)
    else:
        # 回退到所有 *_test.parquet（非 crossfit、非 phase10）
        sources = [
            p for p in sorted(pred_dir.rglob("*_test.parquet"))
            if not p.stem.startswith("phase10_")
            and "crossfit" not in p.stem
        ]
        print(f"  [{run_root.name}] Phase 10 not found, using raw predictions ({len(sources)} files)", file=sys.stderr)

    # 读取测试 sidecar 获取 rare_mask
    test_sidecar_path = run_root / "embeddings" / "u_test.json"
    rare_mask: np.ndarray | None = None
    if test_sidecar_path.is_file():
        sidecar = json.loads(test_sidecar_path.read_text(encoding="utf-8"))
        am = sidecar.get("attack_metadata") or {}
        if "is_rare" in am:
            rare_mask = np.array(am["is_rare"], dtype=bool)

    records: dict[str, "SeedPredictionRecord"] = {}
    for ppath in sources:
        try:
            df = pd.read_parquet(ppath)
        except Exception as exc:
            print(f"  WARNING: cannot read {ppath.name}: {exc}", file=sys.stderr)
            continue

        model_kind = (
            str(df["model"].iloc[0])
            if "model" in df.columns
            else ppath.stem.removesuffix("_test").removeprefix("phase10_")
        )

        rec = SeedPredictionRecord(
            seed=seed,
            row_id=df["row_id"].to_numpy(),
            y_true=df["y_true"].to_numpy(dtype=np.int8),
            score=df["score_log_odds"].to_numpy(dtype=np.float64),
            prediction=df["prediction"].to_numpy(dtype=np.int8),
            gate_invoked=df["gate_invoked"].to_numpy(dtype=bool),
            rare_mask=rare_mask,
            pred_linear=None,  # 如有需要可在此处加载
        )
        records[model_kind] = rec

    return records


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="run_phase11",
        description="Phase 11: 统计报告（从 Phase 10 输出自动构造）",
    )
    # 单 run 模式
    parser.add_argument(
        "--run-id", default=None,
        help="单个 run 目录名（与 --primary-run-ids 二选一）",
    )
    # 多 seed 模式
    parser.add_argument(
        "--primary-run-ids", nargs="+", default=None,
        help="多个 run 目录名，每个作为一个独立 seed（用于 bootstrap）",
    )
    parser.add_argument("--dataset", default="nsl_kdd", choices=["nsl_kdd", "unsw_nb15", "cicids_2017"])
    parser.add_argument("--seed", type=int, default=42, help="单 run 模式下的 seed 值")
    parser.add_argument(
        "--output-run-id", default=None,
        help="写入报告的目录名（默认与 --run-id 或 --primary-run-ids[0] 相同）",
    )
    parser.add_argument(
        "--runs-dir", default=None,
        help="runs 根目录（默认：项目根目录/runs）",
    )
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--no-figures", action="store_true", help="不生成图表")
    parser.add_argument("--no-tables", action="store_true", help="不生成表格")
    args = parser.parse_args(argv)

    if not args.run_id and not args.primary_run_ids:
        parser.error("需要 --run-id 或 --primary-run-ids 之一")

    # ── 路径解析 ────────────────────────────────────────────────────────────
    try:
        from idsq.utils.paths import repo_root
        repo = repo_root()
    except Exception as exc:
        print(f"ERROR: cannot locate repo root: {exc}", file=sys.stderr)
        return 1

    runs_dir = Path(args.runs_dir) if args.runs_dir else repo / "runs"

    # 构造 (seed, run_root) 列表
    if args.primary_run_ids:
        run_pairs = list(enumerate(args.primary_run_ids, start=1))
        # seed 使用索引 1,2,3,...（可用 --seed-list 扩展，此处简化）
        run_pairs_resolved = [(i, runs_dir / rid) for i, rid in run_pairs]
        output_run_id = args.output_run_id or args.primary_run_ids[0]
    else:
        run_pairs_resolved = [(args.seed, runs_dir / args.run_id)]
        output_run_id = args.output_run_id or args.run_id

    output_run_root = runs_dir / output_run_id
    output_run_root.mkdir(parents=True, exist_ok=True)

    # ── 加载每个 run 的预测 ──────────────────────────────────────────────────
    print(f"Loading predictions from {len(run_pairs_resolved)} run(s)…", file=sys.stderr)
    # primary_records_by_method: {model_kind: [SeedPredictionRecord, ...]}
    primary_records_by_method: dict[str, list] = {}

    for seed, run_root in run_pairs_resolved:
        if not run_root.is_dir():
            print(f"WARNING: run directory not found: {run_root}", file=sys.stderr)
            continue
        records = _load_run_predictions(run_root, seed=seed)
        for model_kind, rec in records.items():
            primary_records_by_method.setdefault(model_kind, []).append(rec)

    if not primary_records_by_method:
        print("ERROR: no predictions loaded.", file=sys.stderr)
        return 1

    print(f"Methods: {sorted(primary_records_by_method)}", file=sys.stderr)
    for m, recs in primary_records_by_method.items():
        print(f"  {m}: {len(recs)} seed(s)", file=sys.stderr)

    # ── 读取 provenance ───────────────────────────────────────────────────────
    # 从第一个 run 取 metadata
    first_run_root = run_pairs_resolved[0][1]
    meta_path = first_run_root / "metadata.json"
    enc_path = first_run_root / "models" / "encoder" / "encoder.json"
    test_sid_path = first_run_root / "embeddings" / "u_test.json"

    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    enc_meta = json.loads(enc_path.read_text(encoding="utf-8")) if enc_path.is_file() else {}
    test_sid = json.loads(test_sid_path.read_text(encoding="utf-8")) if test_sid_path.is_file() else {}

    from idsq.experiments.phase11_reporting import ReportingProvenance

    provenance = ReportingProvenance(
        run_id=output_run_id,
        dataset=args.dataset,
        dataset_hash=str(test_sid.get("config_hash", "unknown")),
        preprocessing_hash=str(enc_meta.get("preprocessing_hash", "unknown")),
        encoder_checkpoint_hash=str(enc_meta.get("checkpoint_hash", "unknown")),
        model_config_hash=str(meta.get("resolved_config_hash", "unknown")),
        seed_tuple=tuple(s for s, _ in run_pairs_resolved),
    )

    # ── 运行 Phase 11 ─────────────────────────────────────────────────────────
    from idsq.experiments.phase11_reporting import run_phase11_reporting
    from idsq.stats.bootstrap import DEFAULT_PRIMARY_SEEDS

    # 如果只有一个 seed，使用该 seed 作为 primary_seeds
    primary_seeds = [s for s, _ in run_pairs_resolved]

    print(f"\nRunning Phase 11 reporting → {output_run_root}", file=sys.stderr)

    try:
        result = run_phase11_reporting(
            run_root=output_run_root,
            provenance=provenance,
            primary_records_by_method=primary_records_by_method,
            primary_seeds=primary_seeds,
            n_bootstrap=args.n_bootstrap,
            write_tables=not args.no_tables,
            write_figures=not args.no_figures,
        )
    except Exception as exc:
        import traceback
        print(f"ERROR in Phase 11: {exc}", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
        return 1

    # ── 输出摘要 ──────────────────────────────────────────────────────────────
    print("\nPhase 11 complete.", file=sys.stderr)

    if result.aggregations:
        print("\n── Aggregated metrics (mean across seeds) ──", file=sys.stderr)
        for method, agg in result.aggregations.items():
            auprc = agg.get("auprc", {}).get("mean", "N/A")
            fn_r = agg.get("fn_rate", {}).get("mean", "N/A")
            print(
                f"  {method:<60}  AUPRC={auprc:.4f}" if isinstance(auprc, float)
                else f"  {method}  AUPRC={auprc}",
                file=sys.stderr,
            )

    if result.bootstrap_results:
        print(f"\n── Bootstrap CI pairs: {len(result.bootstrap_results)} ──", file=sys.stderr)

    if result.holm_results:
        print(f"\n── Holm correction datasets: {list(result.holm_results)} ──", file=sys.stderr)

    tables_dir = output_run_root / "tables"
    figures_dir = output_run_root / "figures"
    if tables_dir.is_dir():
        n_tables = len(list(tables_dir.glob("*.json")))
        print(f"\nTables written: {n_tables} → {tables_dir}", file=sys.stderr)
    if figures_dir.is_dir():
        n_figs = len(list(figures_dir.glob("*.json")))
        print(f"Figures written: {n_figs} → {figures_dir}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
