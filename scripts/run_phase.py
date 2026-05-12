"""Run a single IDS Quantum v3.1 protocol phase.

Usage::

    python scripts/run_phase.py \\
        --phase phase5_classical \\
        --config configs/experiments/phase5_classical.yaml \\
        --run-id my_run_001 \\
        --dataset nsl_kdd \\
        --seed 42 \\
        --dev

The script:
1. Parses arguments.
2. Resolves and exports ``runs/{run_id}/resolved_config.yaml``.
3. Writes ``runs/{run_id}/metadata.json``.
4. Dispatches to the registered phase runner (see ``_PHASE_HANDLERS``).

Phases that require real datasets print an informative message and return
exit code 2 in dev mode.  In ``--release`` mode they raise immediately.
"""

from __future__ import annotations

import argparse
import sys
import uuid
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_phase",
        description="Run a named IDS Quantum v3.1 protocol phase.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--phase",
        type=str,
        required=True,
        metavar="PHASE",
        help=(
            "Phase identifier, e.g. phase0_smoke, phase1_data_encoder, "
            "phase5_classical, phase6_qlsh_pilot."
        ),
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        metavar="PATH",
        help=(
            "Path to experiment YAML override.  If relative and not found at "
            "the given path, it is resolved against configs/experiments/."
        ),
    )
    parser.add_argument(
        "--run-id",
        type=str,
        default=None,
        metavar="RUN_ID",
        help="Run identifier for runs/{run_id}/.  Auto-generated if omitted.",
    )
    parser.add_argument(
        "--runs-dir",
        type=str,
        default=None,
        metavar="DIR",
        help=(
            "Override the directory that holds run sub-directories "
            "(default: {repo_root}/runs)."
        ),
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        choices=["nsl_kdd", "unsw_nb15", "cicids_2017"],
        metavar="DATASET",
        help="Dataset name: nsl_kdd, unsw_nb15, or cicids_2017.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        metavar="INT",
        help="Integer random seed (overrides config split_seed).",
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--release",
        dest="mode",
        action="store_const",
        const="release",
        help="Release mode: fail hard on missing dataset hashes and strict checks.",
    )
    mode_group.add_argument(
        "--dev",
        dest="mode",
        action="store_const",
        const="dev",
        help="Development mode: warn instead of error where protocol permits (default).",
    )
    parser.set_defaults(mode="dev")
    return parser


# ---------------------------------------------------------------------------
# Public helpers used by run_experiment.py and tests
# ---------------------------------------------------------------------------


def resolve_run_root(run_id: str, runs_dir: Path) -> Path:
    """Return ``{runs_dir}/{run_id}``."""
    return runs_dir / run_id


def _resolve_experiment_path(config_arg: str | None, configs_dir: Path) -> Path | None:
    if config_arg is None:
        return None
    candidate = Path(config_arg)
    if candidate.is_absolute() or candidate.is_file():
        return candidate.resolve()
    # Try resolving relative to configs/experiments/
    via_experiments = (configs_dir / "experiments" / config_arg).resolve()
    if via_experiments.is_file():
        return via_experiments
    # Fall back to the given path as-is (resolve_export_hash will raise clearly)
    return candidate.resolve()


# ---------------------------------------------------------------------------
# Phase dispatcher
# ---------------------------------------------------------------------------


def _dispatch_phase(
    *,
    phase: str,
    run_root: Path,
    merged: dict[str, Any],
    cfg_hash: str,
    args: argparse.Namespace,
    release_mode: bool,
) -> int:
    runner = _PHASE_HANDLERS.get(phase)
    if runner is None:
        known = sorted(_PHASE_HANDLERS)
        print(
            f"ERROR: unknown phase {phase!r}.\nKnown phases: {known}",
            file=sys.stderr,
        )
        return 1
    return runner(
        phase=phase,
        run_root=run_root,
        merged=merged,
        cfg_hash=cfg_hash,
        args=args,
        release_mode=release_mode,
    )


def _run_phase0(*, phase: str, run_root: Path, **_: Any) -> int:
    """Phase 0: Repo structure + config smoke tests via pytest."""
    import subprocess

    try:
        from idsq.utils.paths import repo_root as _repo_root
        repo = _repo_root()
    except Exception:
        print("ERROR: could not locate repo root.", file=sys.stderr)
        return 1

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "tests/test_repo_structure.py",
            "tests/test_config.py",
            "-v",
            "--tb=short",
        ],
        cwd=str(repo),
    )
    return result.returncode


# ---------------------------------------------------------------------------
# Inter-phase helpers
# ---------------------------------------------------------------------------


def _require_dataset(
    args: argparse.Namespace,
    phase: str,
    *,
    release_mode: bool = True,
) -> int | None:
    """Return error code if --dataset is missing, else None.

    In release mode returns 1 (hard error); in dev mode returns 2 (info).
    """
    if not args.dataset:
        if release_mode:
            print(
                f"ERROR: phase {phase!r} requires --dataset (nsl_kdd, unsw_nb15, or cicids_2017).",
                file=sys.stderr,
            )
            return 1
        print(
            f"INFO: phase {phase!r} requires --dataset (nsl_kdd, unsw_nb15, or cicids_2017).",
            file=sys.stderr,
        )
        return 2
    return None


def _load_frames(
    dataset: str,
    repo: "Path",
    *,
    release: bool,
) -> "tuple[Any, Any]":
    """Load train and test DatasetFrames from the repo manifest."""
    from idsq.data.manifest import load_and_verify_manifest
    from idsq.data.cicids_2017 import load_cicids_2017
    from idsq.data.nsl_kdd import load_nsl_kdd
    from idsq.data.unsw_nb15 import load_unsw_nb15

    manifest_path = repo / "data" / "manifest.yaml"
    _, verify = load_and_verify_manifest(manifest_path, release=release)
    for w in verify.warnings:
        print(f"WARNING: manifest: {w}", file=sys.stderr)
    if not verify.ok:
        for e in verify.errors:
            print(f"ERROR: manifest: {e}", file=sys.stderr)
        raise RuntimeError("Dataset manifest verification failed.")

    data_dir = repo / "data"
    if dataset == "nsl_kdd":
        train_frame = load_nsl_kdd(
            data_dir / "raw/nsl_kdd/KDDTrain+.txt", release=release
        )
        test_frame = load_nsl_kdd(
            data_dir / "raw/nsl_kdd/KDDTest+.txt", release=release
        )
    elif dataset == "unsw_nb15":
        from idsq.data.unsw_nb15 import load_unsw_nb15 as _unsw

        train_frame = _unsw(data_dir / "raw/unsw_nb15/UNSW_NB15_training-set.csv")
        test_frame = _unsw(data_dir / "raw/unsw_nb15/UNSW_NB15_testing-set.csv")
    elif dataset == "cicids_2017":
        ml_dir = data_dir / "raw/cicids-2017/MachineLearningCVE"
        train_parts = [
            ml_dir / "Monday-WorkingHours.pcap_ISCX.csv",
            ml_dir / "Tuesday-WorkingHours.pcap_ISCX.csv",
            ml_dir / "Wednesday-workingHours.pcap_ISCX.csv",
        ]
        test_parts = [
            ml_dir / "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
            ml_dir / "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv",
            ml_dir / "Friday-WorkingHours-Morning.pcap_ISCX.csv",
            ml_dir / "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
            ml_dir / "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
        ]
        train_frame = load_cicids_2017(
            train_parts,
            split_name="cicids_2017_train_MonTueWed",
            release=release,
        )
        test_frame = load_cicids_2017(
            test_parts,
            split_name="cicids_2017_test_ThuFri",
            release=release,
        )
    else:
        raise ValueError(f"Unknown dataset: {dataset!r}")
    return train_frame, test_frame


def _save_split_bundle(run_root: "Path", bundle: Any) -> None:
    """Persist SplitBundle index arrays to JSON for inter-phase access."""
    import json as _json

    path = run_root / "splits" / "split_bundle.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = {
        "seed": bundle.seed,
        "source_n": bundle.source_n,
        "train_model": bundle.train_model.indices.tolist(),
        "validation_select": bundle.validation_select.indices.tolist(),
        "validation_calibration_threshold": (
            bundle.validation_calibration_threshold.indices.tolist()
        ),
    }
    path.write_text(_json.dumps(doc, indent=2) + "\n", encoding="utf-8")


def _load_split_bundle(run_root: "Path") -> Any:
    """Reload a SplitBundle from the JSON written by _save_split_bundle."""
    import json as _json

    import numpy as np

    from idsq.data.splits import SplitBundle, SplitIndices

    path = run_root / "splits" / "split_bundle.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"split_bundle.json not found at {path}. "
            "Run phase1_data_encoder first."
        )
    doc = _json.loads(path.read_text(encoding="utf-8"))
    return SplitBundle(
        train_model=SplitIndices(
            name="train_model",
            indices=np.array(doc["train_model"], dtype=np.int64),
        ),
        validation_select=SplitIndices(
            name="validation_select",
            indices=np.array(doc["validation_select"], dtype=np.int64),
        ),
        validation_calibration_threshold=SplitIndices(
            name="validation_calibration_threshold",
            indices=np.array(
                doc["validation_calibration_threshold"], dtype=np.int64
            ),
        ),
        seed=int(doc["seed"]),
        source_n=int(doc["source_n"]),
    )


def _std_embedding_paths(run_root: "Path") -> "dict[str, Path]":
    """Return the standard embedding path dict for a run directory."""
    splits = [
        "train_model",
        "validation_select",
        "validation_calibration_threshold",
        "validation_total",
        "test",
    ]
    return {s: run_root / "embeddings" / f"u_{s}.npy" for s in splits}


def _std_linear_score_paths(run_root: "Path") -> "dict[str, Path]":
    """Return linear prediction parquet paths for all splits."""
    splits = [
        "train_model",
        "validation_select",
        "validation_calibration_threshold",
        "validation_total",
        "test",
    ]
    return {s: run_root / "predictions" / f"linear_{s}.parquet" for s in splits}


def _load_frozen_linear(run_root: "Path") -> Any:
    """Reconstruct FrozenLinearIDS from Phase 2 disk artifacts."""
    import json as _json

    import joblib

    from idsq.calibration.threshold import ThresholdCandidate, ThresholdSelection
    from idsq.linear.train import (
        FrozenLinearIDS,
        LinearCandidate,
        LinearTrainingConfig,
    )

    model = joblib.load(run_root / "models" / "linear" / "linear_ids.joblib")
    model_meta = _json.loads(
        (run_root / "models" / "linear" / "linear_ids.json").read_text(
            encoding="utf-8"
        )
    )
    calibrator = joblib.load(run_root / "calibrators" / "linear_platt.joblib")
    cal_meta = _json.loads(
        (run_root / "calibrators" / "linear_platt.json").read_text(encoding="utf-8")
    )
    tau_meta = _json.loads(
        (run_root / "thresholds" / "tau_linear.json").read_text(encoding="utf-8")
    )
    candidates = tuple(LinearCandidate(**c) for c in model_meta["candidates"])
    sel_cand = ThresholdCandidate(**tau_meta["selected_candidate"])
    threshold_sel = ThresholdSelection(
        threshold=float(tau_meta["tau_linear"]),
        candidate=sel_cand,
        candidates=(),
    )
    return FrozenLinearIDS(
        model=model,
        model_kind=str(model_meta["model_kind"]),
        selected_c=float(model_meta["selected_c"]),
        candidates=candidates,
        calibrator=calibrator,
        tau_linear=float(tau_meta["tau_linear"]),
        threshold_selection=threshold_sel,
        config=LinearTrainingConfig(),
        calibration_fit_rows=tuple(cal_meta["fit_rows"]),
        threshold_selection_rows=tuple(tau_meta["selection_rows"]),
        selection_rows=tuple(model_meta["selection_rows"]),
    )


def _load_oof_margin_frame(run_root: "Path") -> Any:
    """Load the cross-fit OOF margin DataFrame written by Phase 3."""
    import pandas as pd

    path = run_root / "predictions" / "linear_crossfit_train_model.parquet"
    if not path.is_file():
        raise FileNotFoundError(
            f"OOF margin parquet not found at {path}. "
            "Run phase3_crossfit first."
        )
    return pd.read_parquet(path)


def _row_id_alignment_from_embeddings(
    run_root: "Path",
    embedding_paths: "dict[str, Path]",
) -> "dict[str, Any]":
    """Read row_ids from the embedding JSON sidecars for fusion alignment."""
    import json as _json

    import numpy as np

    out: "dict[str, Any]" = {}
    for split, path in embedding_paths.items():
        sidecar = path.with_suffix(".json")
        if not sidecar.is_file():
            continue
        meta = _json.loads(sidecar.read_text(encoding="utf-8"))
        rows = meta.get("row_ids")
        if rows is None:
            continue
        out[split] = np.asarray(rows)
    return out


def _resolve_safety_fusion_runtime(
    run_root: "Path",
    *,
    merged: "dict[str, Any]",
    embedding_paths: "dict[str, Path]",
    release_mode: bool,
) -> "Any":
    """Build a SafetyFusionRuntime aligned with the run's embedding row order."""
    from idsq.fusion import resolve_safety_fusion

    alignment = _row_id_alignment_from_embeddings(run_root, embedding_paths)
    return resolve_safety_fusion(
        run_root=run_root,
        merged_config=merged,
        row_id_alignment=alignment,
        strict=False,
    )


def _load_landmark_selections(run_root: "Path") -> "dict[str, Any]":
    """Load all LandmarkSelection objects saved by Phase 4."""
    import json as _json

    import numpy as np

    from idsq.landmarks.common import DuplicateSummary, LandmarkSelection

    landmark_dir = run_root / "landmarks"
    if not landmark_dir.is_dir():
        return {}
    selections: dict[str, Any] = {}
    for npy_path in landmark_dir.glob("*.npy"):
        json_path = npy_path.with_suffix(".json")
        if not json_path.is_file():
            continue
        meta = _json.loads(json_path.read_text(encoding="utf-8"))
        embeddings = np.load(npy_path).astype(np.float32, copy=False)
        dup = meta.get("duplicates", {})
        dup_summary = DuplicateSummary(
            duplicate_decimals=int(dup.get("duplicate_decimals", 8)),
            source_count=int(dup.get("source_count", 0)),
            unique_count=int(dup.get("unique_count", 0)),
            duplicates_removed=int(dup.get("duplicates_removed", 0)),
            duplicate_groups=int(dup.get("duplicate_groups", 0)),
            conflict_groups=int(dup.get("conflict_groups", 0)),
            conflict_members_removed=int(dup.get("conflict_members_removed", 0)),
            conflict_policy=str(dup.get("conflict_policy", "unknown")),
        )
        sel = LandmarkSelection(
            embeddings=embeddings,
            labels=np.array(meta["labels"], dtype=np.int8),
            row_ids=np.array(meta["row_ids"]),
            categories=np.array(meta["categories"], dtype=object),
            buckets=np.array(
                meta.get("buckets", meta.get("categories", [])), dtype=object
            ),
            source_indices=np.array(meta["source_indices"], dtype=np.int64),
            strategy=str(meta["strategy"]),
            dataset=str(meta["dataset"]),
            split=str(meta["split"]),
            seed=int(meta.get("seed_bundle", {}).get("landmark_seed", 0)),
            m=int(meta["M"]),
            embedding_hash=str(meta["embedding_hash"]),
            algorithm_version=str(
                meta.get("code_version", {}).get(
                    "algorithm_version", "landmarks-v1"
                )
            ),
            artifact_id=str(meta["artifact_id"]),
            duplicate_summary=dup_summary,
            refill_count=int(meta.get("refill_count", 0)),
            rare_exhausted=bool(meta.get("rare_exhausted", False)),
        )
        selections[sel.artifact_id] = sel
    return selections


def _seed_bundle(args: argparse.Namespace, split_seed: int) -> "dict[str, int]":
    """Build a seed_bundle dict; CLI --seed overrides the split seed."""
    seed = args.seed if args.seed is not None else split_seed
    return {"main_split_seed": seed}


# ---------------------------------------------------------------------------
# Per-phase handlers
# ---------------------------------------------------------------------------


def _run_phase1(
    *,
    phase: str,
    run_root: Path,
    merged: dict[str, Any],
    cfg_hash: str,
    args: argparse.Namespace,
    release_mode: bool,
) -> int:
    """Phase 1: preprocessing + q=4 encoder training + embedding export."""
    rc = _require_dataset(args, phase, release_mode=release_mode)
    if rc is not None:
        return rc
    try:
        from idsq.utils.paths import repo_root as _repo_root

        repo = _repo_root()
        print("Loading dataset…", file=sys.stderr)
        train_frame, test_frame = _load_frames(
            args.dataset, repo, release=release_mode
        )
        seeds = _seed_bundle(args, 0)
        from idsq.experiments.phase1_data_encoder import run_phase1_data_encoder

        result = run_phase1_data_encoder(
            train_frame,
            test_frame,
            run_root=run_root,
            seed_bundle=seeds if args.seed is not None else None,
        )
        _save_split_bundle(run_root, result.split_bundle)
        print(
            f"Phase 1 complete. Splits saved. "
            f"Embedding splits: {sorted(result.embedding_paths)}",
            file=sys.stderr,
        )
        return 0
    except Exception as exc:
        import traceback

        print(f"ERROR in {phase}: {exc}", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
        return 1


def _run_phase2(
    *,
    phase: str,
    run_root: Path,
    merged: dict[str, Any],
    cfg_hash: str,
    args: argparse.Namespace,
    release_mode: bool,
) -> int:
    """Phase 2: frozen linear IDS on q=4 embeddings."""
    rc = _require_dataset(args, phase, release_mode=release_mode)
    if rc is not None:
        return rc
    try:
        split_bundle = _load_split_bundle(run_root)
        embedding_paths = _std_embedding_paths(run_root)
        seeds = _seed_bundle(args, split_bundle.seed)
        from idsq.experiments.phase2_linear import run_phase2_linear

        linear_cfg = _build_linear_training_config(merged)
        result = run_phase2_linear(
            run_root=run_root,
            split_bundle=split_bundle,
            embedding_paths=embedding_paths,
            seed_bundle=seeds,
            config=linear_cfg,
        )
        print(
            f"Phase 2 complete. Linear model: {result.model_path.name}  "
            f"tau={result.frozen.tau_linear:.4f}",
            file=sys.stderr,
        )
        return 0
    except Exception as exc:
        import traceback

        print(f"ERROR in {phase}: {exc}", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
        return 1


def _run_phase3(
    *,
    phase: str,
    run_root: Path,
    merged: dict[str, Any],
    cfg_hash: str,
    args: argparse.Namespace,
    release_mode: bool,
) -> int:
    """Phase 3: TRAIN-ONLY cross-fitted linear margins."""
    rc = _require_dataset(args, phase, release_mode=release_mode)
    if rc is not None:
        return rc
    try:
        split_bundle = _load_split_bundle(run_root)
        embedding_paths = _std_embedding_paths(run_root)
        frozen_linear = _load_frozen_linear(run_root)
        seeds = _seed_bundle(args, split_bundle.seed)
        from idsq.experiments.phase3_crossfit import run_phase3_crossfit

        result = run_phase3_crossfit(
            run_root=run_root,
            split_bundle=split_bundle,
            embedding_paths=embedding_paths,
            frozen_linear=frozen_linear,
            seed_bundle=seeds,
        )
        print(
            f"Phase 3 complete. OOF margin parquet: {result.prediction_path.name}",
            file=sys.stderr,
        )
        return 0
    except Exception as exc:
        import traceback

        print(f"ERROR in {phase}: {exc}", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
        return 1


def _run_phase4(
    *,
    phase: str,
    run_root: Path,
    merged: dict[str, Any],
    cfg_hash: str,
    args: argparse.Namespace,
    release_mode: bool,
) -> int:
    """Phase 4: TRAIN-ONLY landmark selection."""
    rc = _require_dataset(args, phase, release_mode=release_mode)
    if rc is not None:
        return rc
    try:
        split_bundle = _load_split_bundle(run_root)
        embedding_paths = _std_embedding_paths(run_root)
        seeds = _seed_bundle(args, split_bundle.seed)
        margins_path = run_root / "predictions" / "linear_crossfit_train_model.parquet"
        from idsq.experiments.phase4_landmarks import run_phase4_landmarks

        result = run_phase4_landmarks(
            run_root=run_root,
            split_bundle=split_bundle,
            embedding_paths=embedding_paths,
            margins_path=margins_path if margins_path.is_file() else None,
            seed_bundle=seeds,
            strict=release_mode,
        )
        print(
            f"Phase 4 complete. Landmark artifact: {result.landmark_path.name}",
            file=sys.stderr,
        )
        return 0
    except Exception as exc:
        import traceback

        print(f"ERROR in {phase}: {exc}", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
        return 1


def _run_phase5(
    *,
    phase: str,
    run_root: Path,
    merged: dict[str, Any],
    cfg_hash: str,
    args: argparse.Namespace,
    release_mode: bool,
) -> int:
    """Phase 5: classical heads + gated fusion."""
    rc = _require_dataset(args, phase, release_mode=release_mode)
    if rc is not None:
        return rc
    try:
        split_bundle = _load_split_bundle(run_root)
        embedding_paths = _std_embedding_paths(run_root)
        frozen_linear = _load_frozen_linear(run_root)
        oof_margin_frame = _load_oof_margin_frame(run_root)
        seeds = _seed_bundle(args, split_bundle.seed)
        from idsq.experiments.phase5_classical import run_phase5_classical

        result = run_phase5_classical(
            run_root=run_root,
            split_bundle=split_bundle,
            embedding_paths=embedding_paths,
            linear_frozen=frozen_linear,
            oof_margin_frame=oof_margin_frame,
            seed_bundle=seeds,
        )
        print(
            f"Phase 5 complete. Gated heads: {sorted(result.gated_heads)}",
            file=sys.stderr,
        )
        return 0
    except Exception as exc:
        import traceback

        print(f"ERROR in {phase}: {exc}", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
        return 1


def _run_phase5b(
    *,
    phase: str,
    run_root: Path,
    merged: dict[str, Any],
    cfg_hash: str,
    args: argparse.Namespace,
    release_mode: bool,
) -> int:
    """Phase 5b: anomaly safety net on classical heads."""
    rc = _require_dataset(args, phase, release_mode=release_mode)
    if rc is not None:
        return rc
    try:
        split_bundle = _load_split_bundle(run_root)
        embedding_paths = _std_embedding_paths(run_root)
        frozen_linear = _load_frozen_linear(run_root)
        seeds = _seed_bundle(args, split_bundle.seed)

        # Load Phase 5 prediction paths for all classical head models.
        phase5_prediction_paths = _load_phase5b_prediction_paths(run_root)

        from idsq.experiments.phase5b_anomaly_safety import (
            Phase5bAnomalySafetyConfig,
            AnomalyDetectorSpec,
            run_phase5b_anomaly_safety,
        )

        # Build config from resolved YAML if provided.
        cfg = _build_phase5b_config(merged)

        result = run_phase5b_anomaly_safety(
            run_root=run_root,
            split_bundle=split_bundle,
            embedding_paths=embedding_paths,
            linear_frozen=frozen_linear,
            phase5_prediction_paths=phase5_prediction_paths,
            seed_bundle=seeds,
            config=cfg,
        )
        print(
            f"Phase 5b complete. "
            f"Detectors: {list(result.detectors)}  "
            f"Hybrid gates: {len(result.hybrid_gates)}  "
            f"Prediction models: {sorted(result.prediction_paths)}",
            file=sys.stderr,
        )
        return 0
    except Exception as exc:
        import traceback

        print(f"ERROR in {phase}: {exc}", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
        return 1


def _load_phase5b_prediction_paths(run_root: "Path") -> "dict[str, dict[str, Path]]":
    """Build Phase 5 prediction path dict from the standard run layout."""
    # Phase 5 public model names and their parquet slug prefixes.
    head_slugs = {
        "Linear-only": "linear_only",
        "RBF-SVM full": "rbf_svm_full",
        "XGBoost full": "xgboost_full",
        "Gated-RBF": "gated_rbf",
        "Gated-XGBoost": "gated_xgboost",
    }
    splits = [
        "train_model",
        "validation_select",
        "validation_calibration_threshold",
        "validation_total",
        "test",
    ]
    pred_root = run_root / "predictions"
    paths: dict[str, dict[str, Path]] = {}
    for head_name, slug in head_slugs.items():
        paths[head_name] = {}
        for split in splits:
            p = pred_root / f"{slug}_{split}.parquet"
            if p.is_file():
                paths[head_name][split] = p
    return paths


def _build_linear_training_config(merged: "dict[str, Any]") -> "Any":
    """Build a :class:`LinearTrainingConfig` from the resolved config."""
    from idsq.linear.train import LinearTrainingConfig

    if not merged:
        return LinearTrainingConfig()
    linear_block = merged.get("linear")
    if not isinstance(linear_block, dict):
        return LinearTrainingConfig()

    model = linear_block.get("model") or {}
    selection = linear_block.get("selection") or {}  # noqa: F841 (reserved)
    calibration = linear_block.get("calibration") or {}
    threshold_block = linear_block.get("threshold") or {}

    kwargs: "dict[str, Any]" = {}
    if "c_grid" in model:
        kwargs["c_grid"] = tuple(model["c_grid"])
    for src_key, dst_key in (
        ("penalty", "penalty"),
        ("solver", "solver"),
        ("max_iter", "max_iter"),
        ("class_weight", "class_weight"),
        ("sklearn_n_jobs", "sklearn_n_jobs"),
        ("fallback", "fallback_model"),
    ):
        if src_key in model and model[src_key] is not None:
            kwargs[dst_key] = model[src_key]
    if "method" in calibration:
        kwargs["calibration_method"] = calibration["method"]
    if "metric" in threshold_block:
        kwargs["threshold_metric"] = threshold_block["metric"]
    return LinearTrainingConfig(**kwargs)


def _build_phase5b_config(merged: "dict[str, Any]") -> "Any":
    """Build a Phase5bAnomalySafetyConfig from a merged YAML dict."""
    from idsq.experiments.phase5b_anomaly_safety import (
        AnomalyDetectorSpec,
        Phase5bAnomalySafetyConfig,
    )

    if not merged:
        return Phase5bAnomalySafetyConfig()

    # Parse detectors if present.
    # Supports both:
    # 1) list[{"name": "...", "hyperparameters": {...}}] (phase5b experiment yaml),
    # 2) mapping style from configs/anomaly.yaml.
    raw_detectors = merged.get("detectors")
    detectors: tuple["AnomalyDetectorSpec", ...] | None = None
    if raw_detectors is not None:
        detector_specs: list["AnomalyDetectorSpec"] = []
        if isinstance(raw_detectors, list):
            for d in raw_detectors:
                if isinstance(d, str):
                    detector_specs.append(
                        AnomalyDetectorSpec(name=str(d), hyperparameters={})
                    )
                    continue
                if not isinstance(d, dict):
                    msg = "phase5b detectors list entries must be string or mapping"
                    raise TypeError(msg)
                detector_specs.append(
                    AnomalyDetectorSpec(
                        name=str(d["name"]),
                        hyperparameters=dict(d.get("hyperparameters", {})),
                    )
                )
        elif isinstance(raw_detectors, dict):
            for _, detector_cfg in raw_detectors.items():
                if not isinstance(detector_cfg, dict):
                    continue
                if not bool(detector_cfg.get("enabled", True)):
                    continue
                name = detector_cfg.get("name")
                if name is None:
                    continue
                reserved = {
                    "enabled",
                    "name",
                    "fit_split",
                    "fit_normal_only",
                    "score_direction",
                    "sklearn_n_jobs",
                }
                hyper = {
                    str(k): v
                    for k, v in detector_cfg.items()
                    if str(k) not in reserved
                }
                # sklearn_n_jobs → n_jobs only for estimators that expose n_jobs.
                # OneClassSVM has no n_jobs; passing it breaks OneClassSVMAnomaly.
                if "sklearn_n_jobs" in detector_cfg and "n_jobs" not in hyper:
                    if str(name) == "IsolationForestAnomaly":
                        hyper["n_jobs"] = detector_cfg["sklearn_n_jobs"]
                detector_specs.append(
                    AnomalyDetectorSpec(name=str(name), hyperparameters=hyper)
                )
        else:
            msg = "phase5b detectors must be a list or mapping"
            raise TypeError(msg)

        detectors = tuple(detector_specs)

    kwargs: "dict[str, Any]" = {}
    if detectors is not None:
        kwargs["detectors"] = detectors
    for key in (
        "threshold_strategy",
        "max_fpr",
        "threshold_beta",
        "gate_rho",
    ):
        if key in merged:
            kwargs[key] = merged[key]
    for key, as_type in (
        ("beta_grid", tuple),
        ("lambda_grid", tuple),
        ("head_names_for_hybrid", tuple),
    ):
        if key in merged:
            kwargs[key] = as_type(merged[key])

    return Phase5bAnomalySafetyConfig(**kwargs)


def _run_phase6(
    *,
    phase: str,
    run_root: Path,
    merged: dict[str, Any],
    cfg_hash: str,
    args: argparse.Namespace,
    release_mode: bool,
) -> int:
    """Phase 6: QLSH pilot (small-scale quantum kernel validation)."""
    rc = _require_dataset(args, phase, release_mode=release_mode)
    if rc is not None:
        return rc
    try:
        split_bundle = _load_split_bundle(run_root)
        embedding_paths = _std_embedding_paths(run_root)
        seeds = _seed_bundle(args, split_bundle.seed)
        margins_path = run_root / "predictions" / "linear_crossfit_train_model.parquet"
        from idsq.experiments.phase6_qlsh_pilot import run_phase6_qlsh_pilot

        result = run_phase6_qlsh_pilot(
            run_root=run_root,
            split_bundle=split_bundle,
            embedding_paths=embedding_paths,
            margins_path=margins_path if margins_path.is_file() else None,
            seed_bundle=seeds,
            strict=release_mode,
        )
        print(
            f"Phase 6 complete. Pilot runs: {sorted(result.runs)}",
            file=sys.stderr,
        )
        return 0
    except Exception as exc:
        import traceback

        print(f"ERROR in {phase}: {exc}", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
        return 1


def _run_phase7(
    *,
    phase: str,
    run_root: Path,
    merged: dict[str, Any],
    cfg_hash: str,
    args: argparse.Namespace,
    release_mode: bool,
) -> int:
    """Phase 7: gated QLSH main experiment."""
    rc = _require_dataset(args, phase, release_mode=release_mode)
    if rc is not None:
        return rc
    try:
        split_bundle = _load_split_bundle(run_root)
        embedding_paths = _std_embedding_paths(run_root)
        linear_score_paths = _std_linear_score_paths(run_root)
        seeds = _seed_bundle(args, split_bundle.seed)
        landmark_selections = _load_landmark_selections(run_root) or None
        margins_path = run_root / "predictions" / "linear_crossfit_train_model.parquet"
        frozen_linear = _load_frozen_linear(run_root)
        from idsq.experiments.phase7_qlsh_main import run_phase7_qlsh_main

        safety_runtime = _resolve_safety_fusion_runtime(
            run_root,
            merged=merged,
            embedding_paths=embedding_paths,
            release_mode=release_mode,
        )
        print(
            f"phase7 | safety_fusion policy={safety_runtime.policy.value} "
            f"(requested={safety_runtime.requested_policy.value}, "
            f"fallback={safety_runtime.fallback_used}, "
            f"detector={safety_runtime.detector_name}, "
            f"anomaly_loaded={safety_runtime.anomaly is not None})",
            file=sys.stderr,
        )
        result = run_phase7_qlsh_main(
            run_root=run_root,
            split_bundle=split_bundle,
            embedding_paths=embedding_paths,
            linear_score_paths=linear_score_paths,
            linear_frozen=frozen_linear,
            landmark_selections=landmark_selections if landmark_selections else None,
            margins_path=margins_path if margins_path.is_file() else None,
            seed_bundle=seeds,
            strict=release_mode,
            safety_fusion=safety_runtime,
        )
        print(
            f"Phase 7 complete. QLSH heads: {sorted(result.heads)}",
            file=sys.stderr,
        )
        return 0
    except Exception as exc:
        import traceback

        print(f"ERROR in {phase}: {exc}", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
        return 1


def _run_phase8(
    *,
    phase: str,
    run_root: Path,
    merged: dict[str, Any],
    cfg_hash: str,
    args: argparse.Namespace,
    release_mode: bool,
) -> int:
    """Phase 8: sensitivity sweep and kernel ablations."""
    rc = _require_dataset(args, phase, release_mode=release_mode)
    if rc is not None:
        return rc
    try:
        split_bundle = _load_split_bundle(run_root)
        embedding_paths = _std_embedding_paths(run_root)
        linear_score_paths = _std_linear_score_paths(run_root)
        seeds = _seed_bundle(args, split_bundle.seed)
        landmark_selections = _load_landmark_selections(run_root) or None
        from idsq.experiments.phase8_ablations import run_phase8_ablations

        safety_runtime = _resolve_safety_fusion_runtime(
            run_root,
            merged=merged,
            embedding_paths=embedding_paths,
            release_mode=release_mode,
        )
        print(
            f"phase8 | safety_fusion policy={safety_runtime.policy.value} "
            f"(requested={safety_runtime.requested_policy.value}, "
            f"fallback={safety_runtime.fallback_used}, "
            f"detector={safety_runtime.detector_name}, "
            f"anomaly_loaded={safety_runtime.anomaly is not None})",
            file=sys.stderr,
        )
        result = run_phase8_ablations(
            run_root=run_root,
            split_bundle=split_bundle,
            embedding_paths=embedding_paths,
            linear_score_paths=linear_score_paths,
            landmark_selections=landmark_selections if landmark_selections else None,
            seed_bundle=seeds,
            safety_fusion=safety_runtime,
        )
        print(
            f"Phase 8 complete. "
            f"Sensitivity M_grid={list(result.sensitivity.m_grid_used)}  "
            f"Kernel variants={list(result.kernel_ablation.variants)}",
            file=sys.stderr,
        )
        return 0
    except Exception as exc:
        import traceback

        print(f"ERROR in {phase}: {exc}", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
        return 1


def _run_phase8b(
    *,
    phase: str,
    run_root: Path,
    merged: dict[str, Any],
    cfg_hash: str,
    args: argparse.Namespace,
    release_mode: bool,
) -> int:
    """Phase 8b: Hybrid QLSH ablation with anomaly safety extensions."""
    rc = _require_dataset(args, phase, release_mode=release_mode)
    if rc is not None:
        return rc
    try:
        split_bundle = _load_split_bundle(run_root)
        embedding_paths = _std_embedding_paths(run_root)
        linear_score_paths = _std_linear_score_paths(run_root)
        seeds = _seed_bundle(args, split_bundle.seed)
        landmark_selections = _load_landmark_selections(run_root) or None
        from idsq.experiments.phase8b_hybrid_ablation import (
            Phase8bHybridConfig,
            AnomalyDetectorSpec,
            run_phase8b_hybrid_ablation,
        )

        cfg = _build_phase8b_config(merged)
        result = run_phase8b_hybrid_ablation(
            run_root=run_root,
            split_bundle=split_bundle,
            embedding_paths=embedding_paths,
            linear_score_paths=linear_score_paths,
            landmark_selections=landmark_selections if landmark_selections else None,
            seed_bundle=seeds,
            config=cfg,
            strict=release_mode,
        )
        print(
            f"Phase 8b complete. "
            f"Cells={list(result.cells)}  "
            f"Conditions={list(result.cells[next(iter(result.cells))].condition_results) if result.cells else []}",
            file=sys.stderr,
        )
        return 0
    except Exception as exc:
        import traceback

        print(f"ERROR in {phase}: {exc}", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
        return 1


def _build_phase8b_config(merged: "dict[str, Any]") -> "Any":
    """Build a Phase8bHybridConfig from a merged YAML dict."""
    from idsq.experiments.phase8b_hybrid_ablation import AnomalyDetectorSpec, Phase8bHybridConfig
    from idsq.qlsh.classifier import QLSHClassifierConfig, QLSHSubsampleConfig
    from idsq.quantum.feature_maps import FidelityZZFeatureMapConfig

    if not merged:
        return Phase8bHybridConfig()

    kwargs: "dict[str, Any]" = {}
    for key in (
        "rho",
        "shots",
        "quantum_seed",
        "gate_seed",
        "anomaly_beta",
        "anomaly_lam",
        "auto_select_beta_lam",
    ):
        if key in merged:
            kwargs[key] = merged[key]
    for key in ("m_grid", "kernel_grid", "beta_grid", "lambda_grid"):
        if key in merged:
            kwargs[key] = tuple(merged[key])
    if "bandwidth_gamma_grid" in merged:
        kwargs["bandwidth_gamma_grid"] = tuple(float(g) for g in merged["bandwidth_gamma_grid"])
    if "anomaly_detector" in merged:
        ad = merged["anomaly_detector"]
        kwargs["anomaly_detector"] = AnomalyDetectorSpec(
            name=str(ad["name"]),
            hyperparameters=dict(ad.get("hyperparameters", {})),
        )
    return Phase8bHybridConfig(**kwargs)


def _run_phase9(
    *,
    phase: str,
    run_root: Path,
    merged: dict[str, Any],
    cfg_hash: str,
    args: argparse.Namespace,
    release_mode: bool,
) -> int:
    """Phase 9: VQC residual correction heads."""
    rc = _require_dataset(args, phase, release_mode=release_mode)
    if rc is not None:
        return rc
    try:
        import json as _json

        import numpy as np
        import pandas as pd

        split_bundle = _load_split_bundle(run_root)
        embedding_paths = _std_embedding_paths(run_root)
        seeds = _seed_bundle(args, split_bundle.seed)
        frozen_linear = _load_frozen_linear(run_root)
        oof_margin_frame = _load_oof_margin_frame(run_root)

        def _load_emb(split: str) -> np.ndarray:
            return np.load(embedding_paths[split]).astype(np.float32, copy=False)

        def _load_log_odds(split: str) -> np.ndarray:
            p = run_root / "predictions" / f"linear_{split}.parquet"
            df = pd.read_parquet(p)
            return df["linear_calibrated_log_odds"].to_numpy(dtype=np.float32)

        def _load_prob(split: str) -> np.ndarray:
            p = run_root / "predictions" / f"linear_{split}.parquet"
            df = pd.read_parquet(p)
            return df["linear_calibrated_probability"].to_numpy(dtype=np.float32)

        def _load_labels(split: str) -> np.ndarray:
            sidecar = embedding_paths[split].with_suffix(".json")
            meta = _json.loads(sidecar.read_text(encoding="utf-8"))
            return np.array(meta["labels"], dtype=np.int8)

        from idsq.config.hashing import config_hash as _cfg_hash
        from idsq.experiments.phase9_vqc import run_phase9_vqc

        safety_runtime = _resolve_safety_fusion_runtime(
            run_root,
            merged=merged,
            embedding_paths=embedding_paths,
            release_mode=release_mode,
        )
        print(
            f"phase9 | safety_fusion policy={safety_runtime.policy.value} "
            f"(requested={safety_runtime.requested_policy.value}, "
            f"fallback={safety_runtime.fallback_used}, "
            f"detector={safety_runtime.detector_name}, "
            f"anomaly_loaded={safety_runtime.anomaly is not None})",
            file=sys.stderr,
        )

        # Build inference_splits dict that lets phase9 export per-row predictions.
        align = _row_id_alignment_from_embeddings(run_root, embedding_paths)
        inference_splits: dict[str, dict[str, np.ndarray]] = {}
        for split in ("validation_select", "validation_calibration_threshold"):
            if split not in embedding_paths:
                continue
            inference_splits[split] = {
                "X": _load_emb(split),
                "linear_log_odds": _load_log_odds(split),
                "linear_probability": _load_prob(split),
                "y_true": _load_labels(split),
                "row_ids": align.get(split, np.arange(_load_labels(split).shape[0])),
            }

        result = run_phase9_vqc(
            run_root=run_root,
            dataset=str(args.dataset),
            X_train=_load_emb("train_model"),
            y_train=_load_labels("train_model"),
            linear_log_odds_train=_load_log_odds("train_model"),
            oof_margin_frame=oof_margin_frame,
            X_validation_select=_load_emb("validation_select"),
            y_validation_select=_load_labels("validation_select"),
            linear_log_odds_validation_select=_load_log_odds("validation_select"),
            linear_probability_validation_select=_load_prob("validation_select"),
            tau_linear=frozen_linear.tau_linear,
            X_validation_calibration_threshold=_load_emb(
                "validation_calibration_threshold"
            ),
            y_validation_calibration_threshold=_load_labels(
                "validation_calibration_threshold"
            ),
            linear_log_odds_validation_calibration_threshold=_load_log_odds(
                "validation_calibration_threshold"
            ),
            train_rows=split_bundle.train_model.indices,
            validation_select_rows=split_bundle.validation_select.indices,
            validation_calibration_threshold_rows=(
                split_bundle.validation_calibration_threshold.indices
            ),
            seed_bundle=seeds,
            config_hash=cfg_hash,
            safety_fusion=safety_runtime,
            inference_splits=inference_splits,
        )
        vqc_summary = {
            name: f"alpha={r.selected_alpha:.4f}  tau={r.threshold:.4f}  "
                  f"val_auprc={r.best_val_auprc:.4f}"
            for name, r in result.vqc_results.items()
        }
        print(
            f"Phase 9 complete. VQC variants: {vqc_summary}",
            file=sys.stderr,
        )
        return 0
    except Exception as exc:
        import traceback

        print(f"ERROR in {phase}: {exc}", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
        return 1


def _run_phase10(
    *,
    phase: str,
    run_root: Path,
    merged: dict[str, Any],
    cfg_hash: str,
    args: argparse.Namespace,
    release_mode: bool,
) -> int:
    """Phase 10: final frozen test evaluation.

    This phase requires manually assembling FinalTestRunConfig and
    ModelPredictionSpec objects from the frozen artifacts of phases 1-9,
    then calling run_phase10_final_test().  A CLI wrapper that auto-discovers
    all frozen models is planned; for now, call run_phase10_final_test()
    directly from a notebook or script after all choices are frozen.
    """
    msg = (
        "Phase 10 (final test evaluation) requires all model choices to be frozen.\n"
        "Assemble FinalTestRunConfig + ModelPredictionSpec from runs/{run_id}/ "
        "and call idsq.experiments.phase10_final_test.run_phase10_final_test() "
        "directly.  Automated CLI wiring for Phase 10 is a planned TODO."
    )
    if release_mode:
        print(f"ERROR: {msg}", file=sys.stderr)
        return 1
    print(f"INFO: {msg}", file=sys.stderr)
    return 2


def _run_phase11(
    *,
    phase: str,
    run_root: Path,
    merged: dict[str, Any],
    cfg_hash: str,
    args: argparse.Namespace,
    release_mode: bool,
) -> int:
    """Phase 11: aggregate reporting and table/figure generation.

    Requires SeedPredictionRecord objects assembled from Phase 10 outputs.
    Call idsq.experiments.phase11_reporting.run_phase11_reporting() directly
    after Phase 10 is complete.  Automated CLI wiring is a planned TODO.
    """
    msg = (
        "Phase 11 (reporting) requires SeedPredictionRecord objects assembled "
        "from Phase 10 outputs.  Call run_phase11_reporting() directly from a "
        "notebook or script.  Automated CLI wiring for Phase 11 is a planned TODO."
    )
    if release_mode:
        print(f"ERROR: {msg}", file=sys.stderr)
        return 1
    print(f"INFO: {msg}", file=sys.stderr)
    return 2


_PHASE_HANDLERS: dict[str, Any] = {
    "phase0_smoke": _run_phase0,
    "phase1_data_encoder": _run_phase1,
    "phase2_linear": _run_phase2,
    "phase3_crossfit": _run_phase3,
    "phase4_landmarks": _run_phase4,
    "phase5_classical": _run_phase5,
    "phase5b_anomaly_safety": _run_phase5b,
    "phase6_qlsh_pilot": _run_phase6,
    "phase7_qlsh_main": _run_phase7,
    "phase8_ablations": _run_phase8,
    "phase8b_hybrid_ablation": _run_phase8b,
    "phase9_vqc": _run_phase9,
    "phase10_final_test": _run_phase10,
    "phase11_reporting": _run_phase11,
}

KNOWN_PHASES: tuple[str, ...] = tuple(sorted(_PHASE_HANDLERS))


# ---------------------------------------------------------------------------
# main()
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:  # noqa: PLR0911
    parser = build_parser()
    args = parser.parse_args(argv)
    release_mode = args.mode == "release"

    try:
        from idsq.utils.paths import repo_root as _repo_root
        repo = _repo_root()
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    configs_dir = repo / "configs"
    runs_dir = Path(args.runs_dir) if args.runs_dir else repo / "runs"
    run_id = args.run_id or f"{args.phase}_{uuid.uuid4().hex[:8]}"
    run_root = resolve_run_root(run_id, runs_dir)
    experiment_path = _resolve_experiment_path(args.config, configs_dir)

    # Resolve config ----------------------------------------------------------
    try:
        from idsq.config.loader import resolve_export_hash

        run_root.mkdir(parents=True, exist_ok=True)
        resolved_path = run_root / "resolved_config.yaml"
        merged, cfg_hash = resolve_export_hash(
            configs_dir,
            resolved_path,
            experiment_path=experiment_path,
        )
    except Exception as exc:
        print(f"ERROR resolving config: {exc}", file=sys.stderr)
        return 1

    # Write run metadata ------------------------------------------------------
    try:
        from idsq.artifacts.metadata import build_run_metadata, write_run_metadata

        metadata = build_run_metadata(
            run_id=run_id,
            resolved_config_hash=cfg_hash,
            release_mode=release_mode,
            repo=repo,
        )
        write_run_metadata(run_root / "metadata.json", metadata)
    except Exception as exc:
        # Metadata is best-effort; never abort the phase for it.
        print(f"WARNING: could not write run metadata: {exc}", file=sys.stderr)

    # Log run parameters to stderr -------------------------------------------
    print(f"run_id:      {run_id}", file=sys.stderr)
    print(f"phase:       {args.phase}", file=sys.stderr)
    print(f"config_hash: {cfg_hash}", file=sys.stderr)
    print(f"mode:        {args.mode}", file=sys.stderr)
    print(f"run_root:    {run_root}", file=sys.stderr)
    if args.dataset:
        print(f"dataset:     {args.dataset}", file=sys.stderr)
    if args.seed is not None:
        print(f"seed:        {args.seed}", file=sys.stderr)

    return _dispatch_phase(
        phase=args.phase,
        run_root=run_root,
        merged=merged,
        cfg_hash=cfg_hash,
        args=args,
        release_mode=release_mode,
    )


if __name__ == "__main__":
    raise SystemExit(main())
