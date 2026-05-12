"""Phase 10: 最终测试评估 — 自动发现 run 目录中的所有预测 artifact 并运行。

用法::

    python scripts/run_phase10.py --run-id nsl_kdd_run_001 --dataset nsl_kdd
    python scripts/run_phase10.py --run-id nsl_kdd_run_v3  --dataset nsl_kdd

脚本会自动：
1. 读取 runs/{run_id}/metadata.json + encoder.json 获取 hash 信息。
2. 读取 runs/{run_id}/embeddings/u_test.json 获取测试标签、row_ids 和攻击类型。
3. 发现 runs/{run_id}/predictions/*_test.parquet 中的所有模型预测。
4. 构造 FreezeManifest（所有阈值均已在 validation_calibration_threshold 上冻结）。
5. 调用 run_phase10_final_test() 写入 metrics/phase10_*_test.json。

只处理符合 Phase 5 预测列模式的 Parquet（与 ``phase5_prediction_frame`` 一致）；
自动跳过 ``linear_test``、``phase9_vqc`` 等其它 ``*_test.parquet``。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def _discover_test_parquets(pred_dir: Path) -> list[Path]:
    """发现所有 *_test.parquet（包含子目录）。"""
    found = []
    for p in pred_dir.rglob("*_test.parquet"):
        # 排除 phase10_ 重复输出
        if p.stem.startswith("phase10_"):
            continue
        found.append(p)
    return sorted(found)


def _model_kind_from_path(path: Path) -> str:
    """从文件名推断 model_kind。"""
    stem = path.stem  # e.g. "linear_only_test"
    return stem.removesuffix("_test")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="run_phase10",
        description="Phase 10: 最终测试评估（自动发现 artifact）",
    )
    parser.add_argument("--run-id", required=True, help="运行目录名，例如 nsl_kdd_run_001")
    parser.add_argument("--dataset", default="nsl_kdd", choices=["nsl_kdd", "unsw_nb15", "cicids_2017"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--runs-dir", default=None,
        help="runs 根目录（默认：项目根目录/runs）",
    )
    parser.add_argument(
        "--models", nargs="*", default=None,
        help="只评估指定 model_kind（默认评估所有发现的模型）",
    )
    args = parser.parse_args(argv)

    # ── 路径解析 ────────────────────────────────────────────────────────────
    try:
        from idsq.utils.paths import repo_root
        repo = repo_root()
    except Exception as exc:
        print(f"ERROR: cannot locate repo root: {exc}", file=sys.stderr)
        return 1

    runs_dir = Path(args.runs_dir) if args.runs_dir else repo / "runs"
    run_root = runs_dir / args.run_id

    if not run_root.is_dir():
        print(f"ERROR: run directory not found: {run_root}", file=sys.stderr)
        return 1

    # ── 读取 metadata ────────────────────────────────────────────────────────
    meta = json.loads((run_root / "metadata.json").read_text(encoding="utf-8"))
    encoder_meta_path = run_root / "models" / "encoder" / "encoder.json"
    if not encoder_meta_path.is_file():
        print(f"ERROR: encoder.json not found at {encoder_meta_path}", file=sys.stderr)
        return 1
    encoder_meta = json.loads(encoder_meta_path.read_text(encoding="utf-8"))

    config_hash = str(meta.get("resolved_config_hash", "unknown"))
    preprocessing_hash = str(encoder_meta.get("preprocessing_hash", "unknown"))
    checkpoint_hash = str(encoder_meta.get("checkpoint_hash", "unknown"))
    angle_mapping = str(encoder_meta.get("encoder_config", {}).get(
        "angle_mapping_policy", "tanh_q6_to_angles_v1"
    ))

    # ── 读取测试集 embedding sidecar ─────────────────────────────────────────
    test_sidecar_path = run_root / "embeddings" / "u_test.json"
    if not test_sidecar_path.is_file():
        print(f"ERROR: u_test.json not found at {test_sidecar_path}", file=sys.stderr)
        return 1

    print(f"Loading test sidecar: {test_sidecar_path}", file=sys.stderr)
    test_sidecar = json.loads(test_sidecar_path.read_text(encoding="utf-8"))
    test_labels = np.array(test_sidecar["labels"], dtype=np.int8)
    test_row_ids = np.array(test_sidecar["row_ids"])
    attack_meta = dict(test_sidecar.get("attack_metadata") or {})
    dataset_hash = str(test_sidecar.get("config_hash", "unknown"))

    rare_mask = (
        np.array(attack_meta["is_rare"], dtype=bool)
        if "is_rare" in attack_meta else None
    )
    attack_cats = (
        np.array(attack_meta.get("attack_family") or attack_meta.get("attack_cat") or [], dtype=object)
        if ("attack_family" in attack_meta or "attack_cat" in attack_meta) else None
    )

    n_test = len(test_labels)
    print(f"Test rows: {n_test}  attacks: {int(np.sum(test_labels))}  normals: {int(np.sum(test_labels==0))}", file=sys.stderr)

    # ── 发现预测文件 ──────────────────────────────────────────────────────────
    pred_dir = run_root / "predictions"
    all_test_parquets = _discover_test_parquets(pred_dir)
    if not all_test_parquets:
        print(f"ERROR: no *_test.parquet found in {pred_dir}", file=sys.stderr)
        return 1

    if args.models:
        filter_set = set(args.models)
        all_test_parquets = [
            p for p in all_test_parquets
            if _model_kind_from_path(p) in filter_set
        ]

    print(f"Discovered {len(all_test_parquets)} model prediction files:", file=sys.stderr)
    for p in all_test_parquets:
        print(f"  {p.relative_to(run_root)}", file=sys.stderr)

    # ── 构造 ModelPredictionSpec ──────────────────────────────────────────────
    from idsq.experiments.phase10_final_test import ModelPredictionSpec

    model_predictions: list[ModelPredictionSpec] = []
    model_choices: dict[str, str] = {}

    from idsq.artifacts.predictions import PHASE5_PREDICTION_COLUMNS, phase5_prediction_columns_present

    for ppath in all_test_parquets:
        df = pd.read_parquet(ppath)
        if not phase5_prediction_columns_present(df):
            missing = sorted(set(PHASE5_PREDICTION_COLUMNS) - set(df.columns))
            print(
                f"WARNING: skip {ppath.relative_to(run_root)} (not Phase-5 prediction schema; "
                f"missing columns e.g. {missing[:5]}{'…' if len(missing) > 5 else ''})",
                file=sys.stderr,
            )
            continue
        if len(df) != n_test:
            print(
                f"WARNING: {ppath.name} has {len(df)} rows, expected {n_test}. Skipping.",
                file=sys.stderr,
            )
            continue
        model_kind = str(df["model"].iloc[0]) if "model" in df.columns else _model_kind_from_path(ppath)
        threshold = float(df["threshold"].iloc[0])
        spec = ModelPredictionSpec(
            model_kind=model_kind,
            score_log_odds=df["score_log_odds"].to_numpy(dtype=np.float64),
            calibrated_probability=df["calibrated_probability"].to_numpy(dtype=np.float64),
            threshold=threshold,
            gate_invoked=df["gate_invoked"].to_numpy(dtype=bool),
            final_prediction=df["prediction"].to_numpy(dtype=np.int8),
        )
        model_predictions.append(spec)
        model_choices[model_kind] = "frozen_from_validation_calibration_threshold"

    if not model_predictions:
        print("ERROR: no valid model predictions loaded.", file=sys.stderr)
        return 1

    # ── 构造 FreezeManifest ───────────────────────────────────────────────────
    from idsq.experiments.phase10_final_test import FreezeManifest, FinalTestRunConfig

    manifest = FreezeManifest(
        hyperparameters_config_hash=config_hash,
        thresholds_frozen_at_split="validation_calibration_threshold",
        gates_frozen_at_split="validation_calibration_threshold",
        calibrators_frozen_at_split="validation_calibration_threshold",
        references_frozen_at_split="train_model",
        seeds_frozen=(args.seed,),
        model_choices=model_choices,
        angle_mapping_fallback=angle_mapping,
    )

    run_config = FinalTestRunConfig(
        run_id=args.run_id,
        dataset_hash=dataset_hash,
        preprocessing_hash=preprocessing_hash,
        encoder_checkpoint_hash=checkpoint_hash,
        model_config_hash=config_hash,
        seed_tuple=(args.seed,),
    )

    # ── 运行 Phase 10 ─────────────────────────────────────────────────────────
    from idsq.experiments.phase10_final_test import run_phase10_final_test

    print(
        f"\nRunning Phase 10: {len(model_predictions)} models  "
        f"n_test={n_test}  run_id={args.run_id}",
        file=sys.stderr,
    )

    try:
        result = run_phase10_final_test(
            run_root=run_root,
            run_config=run_config,
            test_row_ids=test_row_ids,
            test_labels=test_labels,
            model_predictions=model_predictions,
            freeze_manifest=manifest,
            dataset=args.dataset,
            seed_bundle={"main_split_seed": args.seed, "seed_tuple": [args.seed]},
            rare_attack_mask=rare_mask,
            attack_category_labels=attack_cats,
        )
    except Exception as exc:
        import traceback
        print(f"ERROR in Phase 10: {exc}", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
        return 1

    print(f"\nPhase 10 complete. Models evaluated: {sorted(result.model_exports)}", file=sys.stderr)
    for model_kind, export in result.model_exports.items():
        m = export.metrics
        auprc = m.get("auprc", "N/A")
        fn = m.get("fn", "N/A")
        print(
            f"  {model_kind:<60}  AUPRC={auprc:.4f}  FN={fn}"
            if isinstance(auprc, float) else f"  {model_kind}  AUPRC={auprc}  FN={fn}",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
