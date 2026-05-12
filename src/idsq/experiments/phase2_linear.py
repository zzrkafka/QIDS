"""Phase 2: frozen linear IDS on shared q=4 embeddings."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from idsq.artifacts.layout import ensure_run_layout
from idsq.config.hashing import config_hash
from idsq.data.splits import NoLeakageAssertion, SplitBundle
from idsq.encoder.export import sidecar_path
from idsq.linear.scores import export_linear_scores
from idsq.linear.train import (
    FrozenLinearIDS,
    LinearTrainingConfig,
    fit_linear_ids,
    linear_config_payload,
)
from idsq.utils.logging import get_logger

_log = get_logger(__name__)


@dataclass(frozen=True)
class Phase2LinearResult:
    """Frozen Phase 2 artifacts and exported prediction locations."""

    run_root: Path
    frozen: FrozenLinearIDS
    model_path: Path
    model_metadata_path: Path
    calibrator_path: Path
    calibrator_metadata_path: Path
    threshold_path: Path
    prediction_paths: dict[str, Path]
    prediction_sidecar_paths: dict[str, Path]
    config_hash: str


def run_phase2_linear(
    *,
    run_root: Path,
    split_bundle: SplitBundle,
    embedding_paths: dict[str, Path],
    sidecar_paths: dict[str, Path] | None = None,
    seed_bundle: dict[str, int] | None = None,
    config: LinearTrainingConfig | None = None,
) -> Phase2LinearResult:
    """
    Train, calibrate, threshold, and export the frozen Phase 2 linear baseline.

    Required fitting discipline:
    - LogisticRegression is fit on ``train_model`` q=4 embeddings.
    - C is selected on ``validation_select`` AUPRC.
    - Calibration and ``tau_linear`` selection use only
      ``validation_calibration_threshold``.
    """
    ensure_run_layout(run_root)
    cfg = config or LinearTrainingConfig()
    cfg_hash = config_hash(linear_config_payload(cfg))
    seeds = seed_bundle or {"main_split_seed": split_bundle.seed}
    no_leakage = NoLeakageAssertion.from_bundle(split_bundle)
    no_leakage.assert_calibrator_fit(split_bundle.validation_calibration_threshold.indices)
    no_leakage.assert_threshold_selection(split_bundle.validation_calibration_threshold.indices)
    no_leakage.assert_test_isolation([])

    split_payloads = _load_split_payloads(embedding_paths, sidecar_paths)
    train = split_payloads["train_model"]
    validation_select = split_payloads["validation_select"]
    validation_cal = split_payloads["validation_calibration_threshold"]

    _log.info(
        "phase2 | fitting linear IDS | train=%d  val_select=%d  val_cal=%d",
        train["embeddings"].shape[0],
        validation_select["embeddings"].shape[0],
        validation_cal["embeddings"].shape[0],
    )
    frozen = fit_linear_ids(
        train["embeddings"],
        train["labels"],
        validation_select["embeddings"],
        validation_select["labels"],
        validation_cal["embeddings"],
        validation_cal["labels"],
        validation_select_rows=split_bundle.validation_select.indices,
        validation_calibration_threshold_rows=split_bundle.validation_calibration_threshold.indices,
        config=cfg,
    )

    _log.info(
        "phase2 | linear IDS fitted | selected_C=%.4g  tau_linear=%.4f",
        frozen.selected_c,
        frozen.tau_linear,
    )

    model_path = run_root / "models" / "linear" / "linear_ids.joblib"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(frozen.model, model_path)
    model_metadata_path = model_path.with_suffix(".json")
    _write_json(
        model_metadata_path,
        _model_metadata(
            frozen,
            dataset=str(train["dataset"]),
            seed_bundle=seeds,
            config_hash_value=cfg_hash,
        ),
    )

    calibrator_path = run_root / "calibrators" / "linear_platt.joblib"
    joblib.dump(frozen.calibrator, calibrator_path)
    calibrator_metadata_path = calibrator_path.with_suffix(".json")
    _write_json(
        calibrator_metadata_path,
        {
            "dataset": train["dataset"],
            "split": "validation_calibration_threshold",
            "seed_bundle": seeds,
            "config_hash": cfg_hash,
            "code_version": {},
            "model_kind": frozen.model_kind,
            "selected_c": frozen.selected_c,
            "calibration_method": cfg.calibration_method,
            "fit_rows": list(frozen.calibration_fit_rows),
        },
    )

    threshold_path = run_root / "thresholds" / "tau_linear.json"
    _write_json(
        threshold_path,
        {
            "dataset": train["dataset"],
            "split": "validation_calibration_threshold",
            "seed_bundle": seeds,
            "config_hash": cfg_hash,
            "code_version": {},
            "tau_linear": frozen.tau_linear,
            "selection_rows": list(frozen.threshold_selection_rows),
            "criterion": cfg.threshold_metric,
            "selected_candidate": frozen.threshold_selection.candidate.__dict__,
        },
    )

    _log.info("phase2 | exporting linear scores for %d splits…", len(split_payloads))
    prediction_paths: dict[str, Path] = {}
    prediction_sidecar_paths: dict[str, Path] = {}
    for split, payload in split_payloads.items():
        _log.info("phase2 |   split=%s  n=%d", split, payload["embeddings"].shape[0])
        export = export_linear_scores(
            run_root / "predictions" / f"linear_{split}.parquet",
            frozen,
            payload["embeddings"],
            dataset=str(payload["dataset"]),
            split=split,
            row_ids=payload["row_ids"],
            labels=payload["labels"],
            seed_bundle=seeds,
            config_hash=cfg_hash,
        )
        prediction_paths[split] = export.parquet_path
        prediction_sidecar_paths[split] = export.sidecar_path

    _log.info("phase2 | complete | tau_linear=%.4f  splits=%s", frozen.tau_linear, sorted(prediction_paths))
    return Phase2LinearResult(
        run_root=run_root,
        frozen=frozen,
        model_path=model_path,
        model_metadata_path=model_metadata_path,
        calibrator_path=calibrator_path,
        calibrator_metadata_path=calibrator_metadata_path,
        threshold_path=threshold_path,
        prediction_paths=prediction_paths,
        prediction_sidecar_paths=prediction_sidecar_paths,
        config_hash=cfg_hash,
    )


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
        embeddings = np.load(emb_path).astype(np.float32, copy=False)
        row_ids = np.asarray(sidecar["row_ids"])
        labels = np.asarray(sidecar["labels"], dtype=np.int8)
        if embeddings.shape[0] != len(row_ids) or embeddings.shape[0] != len(labels):
            msg = f"embedding sidecar alignment failure for split {split!r}"
            raise ValueError(msg)
        payloads[split] = {
            "embeddings": embeddings,
            "row_ids": row_ids,
            "labels": labels,
            "dataset": sidecar["dataset"],
        }
    return payloads


def _model_metadata(
    frozen: FrozenLinearIDS,
    *,
    dataset: str,
    seed_bundle: dict[str, int],
    config_hash_value: str,
) -> dict[str, Any]:
    return {
        "dataset": dataset,
        "split": "train_model",
        "seed_bundle": seed_bundle,
        "config_hash": config_hash_value,
        "code_version": {},
        "model_kind": frozen.model_kind,
        "selected_c": frozen.selected_c,
        "selection_split": "validation_select",
        "selection_rows": list(frozen.selection_rows),
        "candidates": [candidate.__dict__ for candidate in frozen.candidates],
        "tau_linear": frozen.tau_linear,
    }


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

