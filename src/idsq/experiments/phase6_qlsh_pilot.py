"""Phase 6: QLSH pilot over reference strategies, M, and shot counts."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import yaml

from idsq.artifacts.layout import ensure_run_layout
from idsq.artifacts.predictions import PredictionExport, export_phase5_predictions, phase5_prediction_frame
from idsq.calibration.log_odds import probabilities_to_log_odds
from idsq.config.hashing import config_hash
from idsq.data.splits import NoLeakageAssertion, SplitBundle
from idsq.encoder.export import sidecar_path
from idsq.landmarks.common import LandmarkSelection
from idsq.landmarks.ids_aware import select_ids_aware_landmarks
from idsq.landmarks.random_stratified import select_random_stratified_landmarks
from idsq.qlsh.classifier import (
    QLSHClassifierConfig,
    QLSHSubsampleConfig,
    calibrated_probabilities,
    qlsh_classifier_config_payload,
    qlsh_subsample_config_payload,
)
from idsq.qlsh.features import QLSHFeatureConfig
from idsq.qlsh.pipeline import QLSHPipelineConfig, QLSHPipelineResult, run_qlsh_pipeline
from idsq.quantum.feature_maps import FidelityZZFeatureMapConfig
from idsq.utils.logging import get_logger
from idsq.utils.paths import repo_root

_log = get_logger(__name__)


@dataclass(frozen=True)
class Phase6QLSHPilotConfig:
    """Resolved Phase 6 QLSH pilot configuration."""

    m_values: tuple[int, ...] = (128, 256)
    shots_values: tuple[int, ...] = (256, 1024)
    strategies: tuple[str, ...] = ("ids_aware", "random")
    exact_statevector_sanity: bool = False
    quantum_seed: int = 2027
    transpiler_seed: int = 2028
    classifier: QLSHClassifierConfig = QLSHClassifierConfig()
    subsample: QLSHSubsampleConfig = QLSHSubsampleConfig()
    feature_map: FidelityZZFeatureMapConfig = FidelityZZFeatureMapConfig()


@dataclass(frozen=True)
class QLSHPilotRun:
    """One frozen pilot run and exported artifact locations."""

    key: str
    strategy: str
    m: int
    backend: str
    shots: int | None
    selection: LandmarkSelection
    pipeline: QLSHPipelineResult
    model_path: Path
    diagnostics_path: Path
    prediction_exports: dict[str, PredictionExport]


@dataclass(frozen=True)
class Phase6QLSHPilotResult:
    """All Phase 6 QLSH pilot runs."""

    run_root: Path
    runs: dict[str, QLSHPilotRun]
    config_hash: str


def load_qlsh_config(path: Path | None = None) -> Phase6QLSHPilotConfig:
    """Load ``configs/qlsh.yaml``."""

    p = path or repo_root() / "configs" / "qlsh.yaml"
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        msg = f"qlsh.yaml must be a YAML mapping: {p}"
        raise ValueError(msg)
    classifier_raw = dict(raw.get("classifier") or {})
    subsample_raw = dict(raw.get("classifier_subsample") or {})
    fmap_raw = dict(raw.get("feature_map") or {})
    pilot_raw = dict(raw.get("pilot") or {})
    return Phase6QLSHPilotConfig(
        m_values=tuple(int(v) for v in pilot_raw.get("M_values", raw.get("M_values", (128, 256)))),
        shots_values=tuple(int(v) for v in pilot_raw.get("shots_values", raw.get("shots_values", (256, 1024)))),
        strategies=tuple(str(v) for v in pilot_raw.get("strategies", raw.get("strategies", ("ids_aware", "random")))),
        exact_statevector_sanity=bool(pilot_raw.get("exact_statevector_sanity", raw.get("exact_statevector_sanity", False))),
        quantum_seed=int(raw.get("quantum_seed", 2027)),
        transpiler_seed=int(raw.get("transpiler_seed", 2028)),
        classifier=QLSHClassifierConfig(
            c_grid=tuple(float(v) for v in classifier_raw.get("C_grid", classifier_raw.get("c_grid", (0.1, 1.0, 10.0)))),
            class_weight=str(classifier_raw.get("class_weight", "balanced")),
            solver=str(classifier_raw.get("solver", "lbfgs")),
            penalty=str(classifier_raw.get("penalty", "l2")),
            max_iter=int(classifier_raw.get("max_iter", 5000)),
            standardize=bool(classifier_raw.get("standardize", True)),
        ),
        subsample=QLSHSubsampleConfig(
            main_size=int(subsample_raw.get("main_size", 8000)),
            sensitivity_sizes=tuple(int(v) for v in subsample_raw.get("sensitivity_sizes", (4000, 8000, 16000))),
            seed=int(subsample_raw.get("seed", 1337)),
        ),
        feature_map=FidelityZZFeatureMapConfig(
            n_qubits=int(fmap_raw.get("q", fmap_raw.get("n_qubits", 4))),
            reps=int(fmap_raw.get("reps", 2)),
            entanglement=str(fmap_raw.get("entanglement", "linear")),  # type: ignore[arg-type]
            gamma=float(fmap_raw.get("gamma", 1.0)),
            angle_mapping=str(fmap_raw.get("angle_mapping", "pi")),  # type: ignore[arg-type]
        ),
    )


def run_phase6_qlsh_pilot(
    *,
    run_root: Path,
    split_bundle: SplitBundle,
    embedding_paths: dict[str, Path],
    sidecar_paths: dict[str, Path] | None = None,
    margins_path: Path | None = None,
    seed_bundle: dict[str, int] | None = None,
    config: Phase6QLSHPilotConfig | None = None,
    strict: bool = True,
) -> Phase6QLSHPilotResult:
    """Run the QLSH pilot without using test data for any fitting decision."""

    ensure_run_layout(run_root)
    cfg = config or load_qlsh_config()
    seeds = dict(seed_bundle or {"main_split_seed": split_bundle.seed})
    cfg_hash = config_hash({"phase6_qlsh": phase6_config_payload(cfg), "seed_bundle": seeds})
    no_leakage = NoLeakageAssertion.from_bundle(split_bundle)
    no_leakage.assert_landmark_selection(split_bundle.train_model.indices)
    no_leakage.assert_calibrator_fit(split_bundle.validation_calibration_threshold.indices)
    no_leakage.assert_threshold_selection(split_bundle.validation_calibration_threshold.indices)
    no_leakage.assert_test_isolation([])

    payloads = _load_split_payloads(embedding_paths, sidecar_paths)
    train = payloads["train_model"]
    if list(map(int, train["row_ids"])) != split_bundle.train_model.indices.tolist():
        msg = "train_model sidecar row_ids must align with SplitBundle.train_model indices"
        raise ValueError(msg)

    embeddings_by_split = {split: payload["embeddings"] for split, payload in payloads.items()}
    labels_by_split = {split: payload["labels"] for split, payload in payloads.items()}
    row_ids_by_split = {split: payload["row_ids"] for split, payload in payloads.items()}
    categories = _category_column(train["attack_metadata"])
    is_rare = train["attack_metadata"].get("is_rare")

    total_runs = len(cfg.strategies) * len(cfg.m_values) * (len(cfg.shots_values) + (1 if cfg.exact_statevector_sanity else 0))
    _log.info(
        "phase6 | QLSH pilot | strategies=%s  M_values=%s  shots_values=%s  total_runs=%d",
        list(cfg.strategies),
        list(cfg.m_values),
        list(cfg.shots_values),
        total_runs,
    )
    run_idx = 0
    runs: dict[str, QLSHPilotRun] = {}
    for strategy in cfg.strategies:
        for m in cfg.m_values:
            selection = _select_references(
                strategy,
                m,
                cfg,
                train,
                categories=categories,
                is_rare=is_rare,
                margins_path=margins_path,
                strict=strict,
            )
            no_leakage.assert_landmark_selection([int(v) for v in selection.row_ids.tolist()])
            specs: list[tuple[str, int | None]] = [("shot", int(shots)) for shots in cfg.shots_values]
            if cfg.exact_statevector_sanity:
                specs.append(("statevector", None))
            for backend, shots in specs:
                run_idx += 1
                key = _run_key(strategy=strategy, m=m, backend=backend, shots=shots)
                _log.info(
                    "phase6 | run %d/%d | key=%s", run_idx, total_runs, key
                )
                feature_cfg = QLSHFeatureConfig(
                    backend=backend,
                    shots=shots,
                    quantum_seed=cfg.quantum_seed,
                    transpiler_seed=cfg.transpiler_seed,
                    feature_map=cfg.feature_map,
                )
                pipeline = run_qlsh_pipeline(
                    embeddings_by_split=embeddings_by_split,
                    labels_by_split=labels_by_split,
                    row_ids_by_split=row_ids_by_split,
                    references=selection.embeddings,
                    reference_labels=selection.labels,
                    train_categories=np.asarray(categories, dtype=object) if categories is not None else None,
                    config=QLSHPipelineConfig(
                        features=feature_cfg,
                        classifier=cfg.classifier,
                        subsample=cfg.subsample,
                    ),
                )
                model_path = _write_model_artifact(
                    run_root,
                    key,
                    pipeline,
                    dataset=str(train["dataset"]),
                    split="train_model",
                    seed_bundle=seeds,
                    config_hash_value=cfg_hash,
                    selection=selection,
                )
                diagnostics_path = _write_diagnostics(run_root, key, pipeline.diagnostics)
                prediction_exports = _export_predictions(
                    run_root=run_root,
                    key=key,
                    pipeline=pipeline,
                    payloads=payloads,
                    seed_bundle=seeds,
                    config_hash_value=cfg_hash,
                )
                runs[key] = QLSHPilotRun(
                    key=key,
                    strategy=strategy,
                    m=int(m),
                    backend=backend,
                    shots=shots,
                    selection=selection,
                    pipeline=pipeline,
                    model_path=model_path,
                    diagnostics_path=diagnostics_path,
                    prediction_exports=prediction_exports,
                )
    _log.info("phase6 | complete | runs=%d  keys=%s", len(runs), sorted(runs))
    return Phase6QLSHPilotResult(run_root=run_root, runs=runs, config_hash=cfg_hash)


def phase6_config_payload(config: Phase6QLSHPilotConfig) -> dict[str, Any]:
    """JSON-serializable Phase 6 config."""

    return {
        "pilot": {
            "M_values": [int(v) for v in config.m_values],
            "shots_values": [int(v) for v in config.shots_values],
            "strategies": list(config.strategies),
            "exact_statevector_sanity": bool(config.exact_statevector_sanity),
        },
        "quantum_seed": int(config.quantum_seed),
        "transpiler_seed": int(config.transpiler_seed),
        "classifier": qlsh_classifier_config_payload(config.classifier),
        "classifier_subsample": qlsh_subsample_config_payload(config.subsample),
        "feature_map": config.feature_map.metadata(),
    }


def _select_references(
    strategy: str,
    m: int,
    cfg: Phase6QLSHPilotConfig,
    train: dict[str, Any],
    *,
    categories: list[Any] | None,
    is_rare: list[Any] | None,
    margins_path: Path | None,
    strict: bool = True,
) -> LandmarkSelection:
    normalized = strategy.lower().replace("-", "_")
    kwargs = {
        "m": int(m),
        "seed": int(cfg.subsample.seed),
        "dataset": str(train["dataset"]),
        "split": "train_model",
        "categories": categories,
        "is_rare": is_rare,
        "algorithm_version": "qlsh-pilot-references-v1",
    }
    if normalized in {"random", "random_stratified"}:
        return select_random_stratified_landmarks(
            train["embeddings"],
            train["labels"],
            train["row_ids"],
            strict=strict,
            **kwargs,
        )
    if normalized in {"ids_aware", "ids"}:
        if margins_path is None:
            msg = "ids_aware QLSH pilot requires train_model margins_path"
            raise ValueError(msg)
        margins = _load_margins(margins_path, train["row_ids"])
        return select_ids_aware_landmarks(
            train["embeddings"],
            train["labels"],
            train["row_ids"],
            margins=margins,
            strict=strict,
            **kwargs,
        )
    msg = f"unknown QLSH reference strategy: {strategy!r}"
    raise ValueError(msg)


def _load_split_payloads(
    embedding_paths: dict[str, Path],
    sidecar_paths: dict[str, Path] | None,
) -> dict[str, dict[str, Any]]:
    required = {"train_model", "validation_select", "validation_calibration_threshold"}
    missing = required - set(embedding_paths)
    if missing:
        msg = f"missing required embedding splits: {sorted(missing)}"
        raise ValueError(msg)
    payloads: dict[str, dict[str, Any]] = {}
    for split, emb_path in embedding_paths.items():
        metadata_path = (
            sidecar_paths[split]
            if sidecar_paths is not None and split in sidecar_paths
            else sidecar_path(emb_path)
        )
        sidecar = json.loads(metadata_path.read_text(encoding="utf-8"))
        if sidecar.get("split") != split:
            msg = f"embedding sidecar split mismatch for {split!r}"
            raise ValueError(msg)
        embeddings = np.load(emb_path).astype(np.float32, copy=False)
        row_ids = np.asarray(sidecar["row_ids"])
        labels = np.asarray(sidecar["labels"], dtype=np.int8)
        if embeddings.shape[0] != row_ids.shape[0] or embeddings.shape[0] != labels.shape[0]:
            msg = f"embedding sidecar alignment failure for split {split!r}"
            raise ValueError(msg)
        payloads[split] = {
            "embeddings": embeddings,
            "row_ids": row_ids,
            "labels": labels,
            "dataset": sidecar["dataset"],
            "attack_metadata": dict(sidecar.get("attack_metadata") or {}),
        }
    return payloads


def _category_column(attack_metadata: dict[str, Any]) -> list[Any] | None:
    for key in ("attack_family", "attack_cat", "category"):
        if key in attack_metadata:
            return list(attack_metadata[key])
    return None


def _load_margins(path: Path, row_ids: np.ndarray) -> np.ndarray:
    frame = pd.read_parquet(path)
    if "split" in frame.columns and set(frame["split"].unique()) != {"train_model"}:
        msg = "IDS-aware QLSH pilot margins must be train_model only"
        raise ValueError(msg)
    # Accepted column names in preference order:
    #   "margin"               – generic margin column
    #   "score"                – generic score column
    #   "margin_oof_probability" – written by crossfit pipeline (phase 2b)
    #   "linear_margin"        – written by linear prediction pipeline
    _SCORE_CANDIDATES = ("margin", "score", "margin_oof_probability", "linear_margin")
    score_col = next((c for c in _SCORE_CANDIDATES if c in frame.columns), None)
    if score_col is None:
        msg = (
            "margins parquet must contain a 'margin', 'score', "
            "'margin_oof_probability', or 'linear_margin' column; "
            f"found: {list(frame.columns)}"
        )
        raise ValueError(msg)
    by_row = frame.set_index("row_id")[score_col]
    try:
        return by_row.loc[row_ids.tolist()].to_numpy(dtype=np.float64)
    except KeyError as exc:
        msg = "margins parquet does not cover every train_model row_id"
        raise ValueError(msg) from exc


def _write_model_artifact(
    run_root: Path,
    key: str,
    pipeline: QLSHPipelineResult,
    *,
    dataset: str,
    split: str,
    seed_bundle: dict[str, int],
    config_hash_value: str,
    selection: LandmarkSelection,
) -> Path:
    path = run_root / "models" / "qlsh_classifiers" / f"{key}.joblib"
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline.classifier, path)
    metadata = {
        "dataset": dataset,
        "split": split,
        "seed_bundle": dict(seed_bundle),
        "config_hash": config_hash_value,
        "code_version": {"algorithm_version": "qlsh-pilot-v1"},
        "model_kind": pipeline.classifier.model_kind,
        "reference_artifact_id": selection.artifact_id,
        "reference_strategy": selection.strategy,
        "M": int(selection.m),
        "train_rows": list(pipeline.classifier.train_rows),
        "standardizer_fit_rows": list(pipeline.classifier.standardizer_fit_rows),
    }
    path.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return path


def _write_diagnostics(run_root: Path, key: str, diagnostics: dict[str, Any]) -> Path:
    path = run_root / "diagnostics" / "rectangular_features" / f"{key}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(diagnostics, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return path


def _export_predictions(
    *,
    run_root: Path,
    key: str,
    pipeline: QLSHPipelineResult,
    payloads: dict[str, dict[str, Any]],
    seed_bundle: dict[str, int],
    config_hash_value: str,
) -> dict[str, PredictionExport]:
    exports: dict[str, PredictionExport] = {}
    for split, payload in payloads.items():
        probs = calibrated_probabilities(pipeline.classifier, pipeline.features_by_split[split])
        frame = phase5_prediction_frame(
            model="QLSH-LR",
            split=split,
            row_ids=payload["row_ids"],
            labels=payload["labels"],
            score_log_odds=probabilities_to_log_odds(probs),
            calibrated_probability=probs,
            threshold=pipeline.classifier.threshold,
        )
        exports[split] = export_phase5_predictions(
            run_root / "predictions" / f"{key}_{split}.parquet",
            frame,
            dataset=str(payload["dataset"]),
            split=split,
            seed_bundle=seed_bundle,
            config_hash=config_hash_value,
            model_kind=pipeline.classifier.model_kind,
            extra_metadata={"phase": "phase6_qlsh_pilot"},
        )
    return exports


def _run_key(*, strategy: str, m: int, backend: str, shots: int | None) -> str:
    shot_label = "exact" if shots is None else f"shots{int(shots)}"
    normalized = strategy.lower().replace("-", "_")
    return f"qlsh_{normalized}_M{int(m)}_{backend}_{shot_label}"

