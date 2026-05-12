"""Phase 3: cross-fitted TRAIN-ONLY linear margin estimation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from idsq.artifacts.layout import ensure_run_layout
from idsq.config.hashing import config_hash
from idsq.data.splits import NoLeakageAssertion, SplitBundle
from idsq.encoder.export import sidecar_path
from idsq.experiments.phase2_linear import Phase2LinearResult
from idsq.linear.crossfit import (
    CrossFitConfig,
    CrossFitExport,
    CrossFitMarginResult,
    crossfit_margin_frame,
    export_crossfit_margins,
)
from idsq.linear.train import FrozenLinearIDS, linear_config_payload
from idsq.utils.logging import get_logger

_log = get_logger(__name__)


@dataclass(frozen=True)
class Phase3CrossFitResult:
    """Phase 3 TRAIN-ONLY OOF margin artifact locations."""

    run_root: Path
    export: CrossFitExport
    crossfit: CrossFitMarginResult
    config_hash: str

    @property
    def prediction_path(self) -> Path:
        return self.export.parquet_path

    @property
    def prediction_sidecar_path(self) -> Path:
        return self.export.sidecar_path


def run_phase3_crossfit(
    *,
    run_root: Path,
    split_bundle: SplitBundle,
    embedding_paths: dict[str, Path],
    sidecar_paths: dict[str, Path] | None = None,
    phase2_result: Phase2LinearResult | None = None,
    frozen_linear: FrozenLinearIDS | None = None,
    seed_bundle: dict[str, int] | None = None,
    crossfit_config: CrossFitConfig | None = None,
) -> Phase3CrossFitResult:
    """
    Estimate train_model OOF margins using the frozen Phase 2 linear threshold.

    This phase never loads validation or test embeddings. The resulting margins
    are TRAIN-ONLY diagnostics and must not define the final test hard slice.
    """
    ensure_run_layout(run_root)
    frozen = _resolve_frozen(phase2_result=phase2_result, frozen_linear=frozen_linear)
    cfg = crossfit_config or CrossFitConfig(random_state=split_bundle.seed)
    cfg_hash = config_hash(
        {
            "crossfit": {
                "n_splits": cfg.n_splits,
                "random_state": cfg.random_state,
            },
            "linear": linear_config_payload(frozen.config),
            "phase2_tau_linear": frozen.tau_linear,
            "phase2_selected_c": frozen.selected_c,
        }
    )
    seeds = seed_bundle or {"main_split_seed": split_bundle.seed}
    no_leakage = NoLeakageAssertion.from_bundle(split_bundle)
    no_leakage.assert_landmark_selection(split_bundle.train_model.indices)
    no_leakage.assert_test_isolation([])

    train_payload = _load_train_model_payload(embedding_paths, sidecar_paths)
    if list(map(int, train_payload["row_ids"])) != split_bundle.train_model.indices.tolist():
        msg = "train_model sidecar row_ids must align with SplitBundle.train_model indices"
        raise ValueError(msg)

    _log.info(
        "phase3 | crossfit OOF margins | n_train=%d  n_splits=%d  tau_linear=%.4f",
        train_payload["embeddings"].shape[0],
        cfg.n_splits,
        frozen.tau_linear,
    )
    crossfit = crossfit_margin_frame(
        train_payload["embeddings"],
        train_payload["labels"],
        row_ids=train_payload["row_ids"],
        tau_linear=frozen.tau_linear,
        selected_c=frozen.selected_c,
        linear_config=frozen.config,
        crossfit_config=cfg,
    )
    export = export_crossfit_margins(
        run_root / "predictions" / "linear_crossfit_train_model.parquet",
        crossfit,
        dataset=str(train_payload["dataset"]),
        seed_bundle=seeds,
        config_hash=cfg_hash,
    )
    _log.info("phase3 | complete | parquet → %s", export.parquet_path.name)
    return Phase3CrossFitResult(
        run_root=run_root,
        export=export,
        crossfit=crossfit,
        config_hash=cfg_hash,
    )


def _resolve_frozen(
    *,
    phase2_result: Phase2LinearResult | None,
    frozen_linear: FrozenLinearIDS | None,
) -> FrozenLinearIDS:
    if frozen_linear is not None:
        return frozen_linear
    if phase2_result is not None:
        return phase2_result.frozen
    msg = "run_phase3_crossfit requires phase2_result or frozen_linear"
    raise ValueError(msg)


def _load_train_model_payload(
    embedding_paths: dict[str, Path],
    sidecar_paths: dict[str, Path] | None,
) -> dict[str, Any]:
    if "train_model" not in embedding_paths:
        msg = "missing required train_model embedding split"
        raise ValueError(msg)
    emb_path = embedding_paths["train_model"]
    metadata_path = (
        sidecar_paths["train_model"]
        if sidecar_paths is not None and "train_model" in sidecar_paths
        else sidecar_path(emb_path)
    )
    sidecar = json.loads(metadata_path.read_text(encoding="utf-8"))
    embeddings = np.load(emb_path).astype(np.float32, copy=False)
    row_ids = np.asarray(sidecar["row_ids"])
    labels = np.asarray(sidecar["labels"], dtype=np.int8)
    if embeddings.shape[0] != len(row_ids) or embeddings.shape[0] != len(labels):
        msg = "embedding sidecar alignment failure for split 'train_model'"
        raise ValueError(msg)
    return {
        "embeddings": embeddings,
        "row_ids": row_ids,
        "labels": labels,
        "dataset": sidecar["dataset"],
    }

