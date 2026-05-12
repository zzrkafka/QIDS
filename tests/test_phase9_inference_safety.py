"""Verify Phase 9 VQC inference applies safety fusion at the row level.

This is a focused unit test on
``idsq.experiments.phase9_vqc._run_inference_with_safety_fusion``.  It
fakes the inner PyTorch model and the ``FrozenResidualHead`` so the test
runs without requiring PennyLane training.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from idsq.calibration.log_odds import (
    log_odds_to_probabilities,
    probabilities_to_log_odds,
)
from idsq.experiments.phase9_vqc import _run_inference_with_safety_fusion
from idsq.fusion import resolve_safety_fusion


class _FakeInnerModel:
    """Returns a constant residual large enough to flip many predictions."""

    def __init__(self, residual: float) -> None:
        self.residual = float(residual)

    def predict_numpy(self, X: np.ndarray) -> np.ndarray:
        return np.full(X.shape[0], self.residual, dtype=np.float64)


class _IdentityCalibrator:
    """Pass-through calibrator (no rescaling)."""

    @staticmethod
    def transform(p: np.ndarray) -> np.ndarray:
        return np.asarray(p, dtype=np.float64).reshape(-1)


def _frozen_head(*, alpha: float, threshold: float) -> SimpleNamespace:
    return SimpleNamespace(
        selected_alpha=alpha,
        threshold=threshold,
        final_calibrator=_IdentityCalibrator(),
    )


def _split_payload() -> dict[str, np.ndarray]:
    # 5 rows: linear says attack on rows 0,1, normal on 2,3,4.
    # We make linear's calibrated probability cross 0.5 on row 0,1 and stay below on others.
    linear_prob = np.array([0.9, 0.8, 0.2, 0.3, 0.4], dtype=np.float64)
    linear_log_odds = probabilities_to_log_odds(linear_prob)
    return {
        "X": np.zeros((5, 6), dtype=np.float64),
        "linear_log_odds": linear_log_odds,
        "linear_probability": linear_prob,
        "y_true": np.array([1, 1, 0, 1, 1], dtype=np.int8),
        "row_ids": np.arange(5),
    }


def test_inference_attack_preserving_blocks_attack_to_normal(tmp_path: Path) -> None:
    """If VQC tries to flip linear-attack rows to normal, fusion must veto."""
    inner = _FakeInnerModel(residual=-5.0)  # strong push toward normal
    frozen = _frozen_head(alpha=1.0, threshold=0.5)
    payload = _split_payload()
    inference_splits = {"validation_select": payload}

    metrics, paths = _run_inference_with_safety_fusion(
        run_root=tmp_path,
        dataset="synthetic",
        model_name="VQC-Standard",
        model_kind="vqc_standard",
        inner_model=inner,
        frozen_head=frozen,
        tau_linear=0.5,
        inference_splits=inference_splits,
        safety_fusion=None,  # None → defaults to attack_preserving
        seed_bundle={"seed": 42},
        config_hash="cfg-test",
    )

    assert "validation_select" in metrics
    m = metrics["validation_select"]
    # All linear-attack rows must remain attack after fusion.
    assert m["attack_to_normal_post_fusion"] == 0
    assert m["attack_to_normal_pre_fusion"] >= 1
    assert m["safety_fusion"]["policy"] == "attack_preserving"
    assert m["safety_fusion"]["veto_count"] >= 1

    parquet_path = paths["validation_select"]
    assert parquet_path.is_file()
    frame = pd.read_parquet(parquet_path)
    assert (frame.loc[frame["linear_prediction"] == 1, "prediction"] == 1).all()
    sidecar = json.loads(parquet_path.with_suffix(".json").read_text(encoding="utf-8"))
    assert sidecar["safety_fusion"]["policy"] == "attack_preserving"


def test_inference_anomaly_normal_upgrade(tmp_path: Path) -> None:
    """When the runtime policy is anomaly_normal_upgrade, normal rows
    flagged as anomaly must be upgraded to attack."""
    # Build a Phase 5b-style anomaly artifact directory.
    detector = "normalgaussianmahalanobis"
    score_dir = tmp_path / "anomaly_scores"
    score_dir.mkdir(parents=True, exist_ok=True)
    payload = _split_payload()
    n = payload["X"].shape[0]
    # Mark rows 3, 4 as strongly anomalous (above threshold).
    scores = np.array([0.05, 0.10, 0.15, 0.95, 0.92], dtype=np.float64)
    score_path = score_dir / f"{detector}_validation_select.parquet"
    pd.DataFrame(
        {
            "row_id": payload["row_ids"].tolist(),
            "split": "validation_select",
            "y_true": payload["y_true"].tolist(),
            "anomaly_score": scores.tolist(),
        }
    ).to_parquet(score_path, engine="pyarrow", index=False)
    score_path.with_suffix(".json").write_text(
        json.dumps(
            {
                "detector_name": detector,
                "threshold": {
                    "value": 0.5,
                    "strategy": "normal_fpr_constraint",
                    "split_used": "validation_calibration_threshold",
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    runtime = resolve_safety_fusion(
        run_root=tmp_path,
        merged_config={
            "safety_fusion": {
                "policy": "attack_preserving_plus_anomaly_normal_upgrade",
                "anomaly_detector": detector,
            }
        },
        row_id_alignment={"validation_select": payload["row_ids"]},
        strict=True,
    )

    inner = _FakeInnerModel(residual=0.0)  # VQC says nothing
    frozen = _frozen_head(alpha=1.0, threshold=0.5)
    metrics, _ = _run_inference_with_safety_fusion(
        run_root=tmp_path,
        dataset="synthetic",
        model_name="VQC-Standard",
        model_kind="vqc_standard",
        inner_model=inner,
        frozen_head=frozen,
        tau_linear=0.5,
        inference_splits={"validation_select": payload},
        safety_fusion=runtime,
        seed_bundle={"seed": 42},
        config_hash="cfg-test",
    )

    m = metrics["validation_select"]
    assert m["safety_fusion"]["policy"] == "attack_preserving_plus_anomaly_normal_upgrade"
    # Two anomaly-flagged normal rows (3, 4) should be upgraded.
    assert m["safety_fusion"]["veto_reason"].get("anomaly_normal_upgrade", 0) == 2
    assert m["attack_to_normal_post_fusion"] == 0
