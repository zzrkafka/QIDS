"""Phase 1: train-only preprocessing plus shared q=4 encoder export."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from idsq.artifacts.layout import ensure_run_layout
from idsq.config.hashing import config_hash
from idsq.data.frame import DatasetFrame
from idsq.data.splits import NoLeakageAssertion, SplitBundle, generate_splits
from idsq.encoder.export import export_embeddings, sidecar_path
from idsq.encoder.saturation import (
    write_duplicate_label_conflict_diagnostics,
    write_saturation_diagnostics,
)
from idsq.encoder.train import EncoderTrainingConfig, train_encoder
from idsq.preprocessing import (
    FeatureSchema,
    PreprocessingConfig,
    fit_preprocessor,
    fit_dataset_preprocessor,
    write_preprocessing_artifact,
)
from idsq.utils.logging import get_logger

_log = get_logger(__name__)


@dataclass(frozen=True)
class Phase1DataEncoderResult:
    """Artifact locations and hashes from phase 1."""

    run_root: Path
    split_bundle: SplitBundle
    preprocessing_hash: str
    checkpoint_hash: str
    embedding_paths: dict[str, Path]
    sidecar_paths: dict[str, Path]
    saturation_paths: dict[str, Path]
    preprocessed_duplicate_diagnostics_path: Path
    encoder_path: Path
    encoder_metadata_path: Path


def run_phase1_data_encoder(
    train_frame: DatasetFrame,
    test_frame: DatasetFrame,
    *,
    run_root: Path,
    split_bundle: SplitBundle | None = None,
    seed_bundle: dict[str, int] | None = None,
    encoder_config: EncoderTrainingConfig | None = None,
    preprocessing_config: PreprocessingConfig | None = None,
    feature_schema: FeatureSchema | None = None,
) -> Phase1DataEncoderResult:
    """
    Fit preprocessing/encoder without leakage and export frozen embeddings.

    ``train_model`` is the only fitting split. ``validation_select`` is used
    only for encoder early stopping. Test rows are transformed/exported after
    training choices are frozen.
    """
    if train_frame.dataset != test_frame.dataset:
        msg = "train_frame and test_frame must come from the same dataset"
        raise ValueError(msg)

    ensure_run_layout(run_root)
    bundle = split_bundle if split_bundle is not None else generate_splits(train_frame)
    no_leakage = NoLeakageAssertion.from_bundle(bundle)
    no_leakage.assert_preprocessing_fit(bundle.train_model.indices)
    no_leakage.assert_encoder_fit(bundle.train_model.indices)
    no_leakage.assert_test_isolation([])

    dataset = train_frame.dataset
    seeds = seed_bundle or {"main_split_seed": bundle.seed}

    _log.info(
        "phase1 | dataset=%s  n_train=%d  n_test=%d  splits: train_model=%d  "
        "val_select=%d  val_cal=%d",
        dataset,
        len(train_frame.y),
        len(test_frame.y),
        len(bundle.train_model.indices),
        len(bundle.validation_select.indices),
        len(bundle.validation_calibration_threshold.indices),
    )

    _log.info("phase1 | fitting preprocessor on train_model (%d rows)…", len(bundle.train_model.indices))
    train_model_raw = _raw_split(train_frame, bundle.train_model.indices)
    if feature_schema is None:
        fitted = fit_dataset_preprocessor(
            train_model_raw,
            dataset=dataset,  # type: ignore[arg-type]
            config=preprocessing_config,
        )
    else:
        fitted = fit_preprocessor(
            train_model_raw,
            schema=feature_schema,
            config=preprocessing_config,
        )
    _log.info("phase1 | preprocessor fitted  hash=%s", fitted.preprocessing_hash[:12])
    write_preprocessing_artifact(
        run_root / "preprocessing" / "preprocessing.json",
        fitted,
        seed_bundle=seeds,
        config_hash=None,
    )

    arrays = {
        "train_model": _transform_split(fitted, train_frame, bundle.train_model.indices),
        "validation_select": _transform_split(fitted, train_frame, bundle.validation_select.indices),
        "validation_calibration_threshold": _transform_split(
            fitted,
            train_frame,
            bundle.validation_calibration_threshold.indices,
        ),
        "test": (
            fitted.transform(test_frame.X_raw),
            test_frame.y,
            np.asarray(test_frame.row_ids),
            test_frame.metadata.reset_index(drop=True),
        ),
    }
    validation_total_indices = np.sort(
        np.concatenate(
            [
                bundle.validation_select.indices,
                bundle.validation_calibration_threshold.indices,
            ]
        )
    )
    arrays["validation_total"] = _transform_split(fitted, train_frame, validation_total_indices)

    _log.info("phase1 | transforming all splits…")
    for split in arrays:
        _log.info("phase1 |   split=%s  n=%d", split, len(arrays[split][1]))

    preprocessed_duplicate_diagnostics_path = (
        run_root
        / "diagnostics"
        / "encoder_saturation"
        / "train_model_preprocessed_duplicates.json"
    )
    write_duplicate_label_conflict_diagnostics(
        preprocessed_duplicate_diagnostics_path,
        arrays["train_model"][0],
        arrays["train_model"][1],
        arrays["train_model"][2],
    )

    _log.info("phase1 | starting encoder training…")
    result = train_encoder(
        arrays["train_model"][0],
        arrays["train_model"][1],
        arrays["validation_select"][0],
        arrays["validation_select"][1],
        dataset=dataset,  # type: ignore[arg-type]
        seed_bundle=seeds,
        config=encoder_config,
    )
    enc_hash = config_hash(_encoder_config_payload(result.config))

    # Save encoder weights for reproducibility
    encoder_path = run_root / "models" / "encoder" / "encoder.pt"
    encoder_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(result.model.state_dict(), encoder_path)
    encoder_metadata = {
        "dataset": dataset,
        "split": "train_model",
        "seed_bundle": result.seed_bundle,
        "config_hash": enc_hash,
        "code_version": {},
        "checkpoint_hash": result.checkpoint_hash,
        "preprocessing_hash": fitted.preprocessing_hash,
        "best_epoch": result.best_epoch,
        "best_validation_auprc": result.best_validation_auprc,
        "class_weights": result.class_weights,
        "encoder_config": _encoder_config_payload(result.config),
        "history": [
            {"epoch": h.epoch, "train_loss": h.train_loss, "validation_auprc": h.validation_auprc}
            for h in result.history
        ],
    }
    encoder_metadata_path = encoder_path.with_suffix(".json")
    encoder_metadata_path.write_text(
        json.dumps(encoder_metadata, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    _log.info(
        "phase1 | encoder weights saved → %s  (best_epoch=%d  val_auprc=%.4f)",
        encoder_path,
        result.best_epoch,
        result.best_validation_auprc,
    )

    _log.info("phase1 | exporting embeddings for %d splits…", len(arrays))
    embedding_paths: dict[str, Path] = {}
    sidecar_paths: dict[str, Path] = {}
    for split, (X, y, row_ids, metadata) in arrays.items():
        _log.info("phase1 |   exporting split=%s  n=%d", split, len(y))
        out_path = run_root / "embeddings" / f"u_{split}.npy"
        export_embeddings(
            out_path,
            result.model,
            X,
            dataset=dataset,
            split=split,
            seed_bundle=result.seed_bundle,
            row_ids=row_ids,
            labels=y,
            attack_metadata=_metadata_payload(metadata),
            checkpoint_hash=result.checkpoint_hash,
            preprocessing_hash=fitted.preprocessing_hash,
            angle_mapping_policy=result.config.angle_mapping_policy,
            config_hash=enc_hash,
        )
        embedding_paths[split] = out_path
        sidecar_paths[split] = sidecar_path(out_path)

    saturation_paths: dict[str, Path] = {}
    for split in ("train_model", "validation_total", "test"):
        _log.info("phase1 | computing encoder saturation diagnostics for split=%s…", split)
        emb = np.load(embedding_paths[split])
        diag_path = run_root / "diagnostics" / "encoder_saturation" / f"{split}.json"
        write_saturation_diagnostics(
            diag_path,
            emb,
            dataset=dataset,
            split=split,
        )
        saturation_paths[split] = diag_path

    _log.info(
        "phase1 | complete | preprocessing_hash=%s  checkpoint_hash=%s",
        fitted.preprocessing_hash[:12],
        result.checkpoint_hash[:12],
    )
    return Phase1DataEncoderResult(
        run_root=run_root,
        split_bundle=bundle,
        preprocessing_hash=fitted.preprocessing_hash,
        checkpoint_hash=result.checkpoint_hash,
        embedding_paths=embedding_paths,
        sidecar_paths=sidecar_paths,
        saturation_paths=saturation_paths,
        preprocessed_duplicate_diagnostics_path=preprocessed_duplicate_diagnostics_path,
        encoder_path=encoder_path,
        encoder_metadata_path=encoder_metadata_path,
    )


def _raw_split(frame: DatasetFrame, indices: np.ndarray) -> pd.DataFrame:
    return frame.X_raw.iloc[indices].reset_index(drop=True)


def _transform_split(
    fitted: Any,
    frame: DatasetFrame,
    indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    return (
        fitted.transform(_raw_split(frame, indices)),
        frame.y[indices],
        np.asarray(frame.row_ids)[indices],
        frame.metadata.iloc[indices].reset_index(drop=True),
    )


def _metadata_payload(metadata: pd.DataFrame) -> dict[str, list[Any]]:
    return {
        str(col): metadata[col].where(pd.notna(metadata[col]), None).tolist()
        for col in metadata.columns
    }


def _encoder_config_payload(config: EncoderTrainingConfig) -> dict[str, Any]:
    return {
        "hidden_dims": list(config.hidden_dims),
        "dropout": config.dropout,
        "embedding_dim": config.embedding_dim,
        "learning_rate": config.learning_rate,
        "weight_decay": config.weight_decay,
        "batch_size_by_dataset": config.batch_size_by_dataset,
        "max_epochs": config.max_epochs,
        "gradient_clip_norm": config.gradient_clip_norm,
        "early_stopping_patience": config.early_stopping_patience,
        "early_stopping_min_delta": config.early_stopping_min_delta,
        "dataloader_num_workers": config.dataloader_num_workers,
        "torch_num_threads": config.torch_num_threads,
        "angle_mapping_policy": config.angle_mapping_policy,
    }

