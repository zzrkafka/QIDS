from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from idsq.data.frame import DatasetFrame
from idsq.data.splits import SplitBundle, SplitIndices
from idsq.encoder.export import embedding_sidecar_payload, encode_embeddings
from idsq.encoder.model import EncoderArchitecture, Q4Encoder
from idsq.encoder.saturation import (
    duplicate_label_conflict_diagnostics,
    saturation_diagnostics,
)
from idsq.encoder.train import (
    EncoderTrainingConfig,
    _embedding_saturation_loss,
    train_encoder,
)
from idsq.experiments.phase1_data_encoder import run_phase1_data_encoder
from idsq.preprocessing import FeatureSchema, PreprocessingConfig


def _small_training_config() -> EncoderTrainingConfig:
    return EncoderTrainingConfig(
        hidden_dims=(8, 4),
        dropout=0.0,
        batch_size_by_dataset={"nsl_kdd": 4, "unsw_nb15": 4, "cicids_2017": 4},
        max_epochs=4,
        early_stopping_patience=3,
        early_stopping_min_delta=0.0,
    )


def _toy_matrix() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    X_train = np.array(
        [
            [-2.0, 0.0, 1.0],
            [-1.0, 0.2, 1.0],
            [-0.5, 0.1, 0.5],
            [0.0, -0.2, 0.0],
            [0.5, 0.1, -0.5],
            [1.0, 0.2, -1.0],
            [1.5, 0.4, -1.0],
            [2.0, 0.5, -1.5],
        ],
        dtype=np.float32,
    )
    y_train = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int8)
    X_val = np.array([[-1.5, 0.1, 1.0], [1.5, 0.3, -1.0]], dtype=np.float32)
    y_val = np.array([0, 1], dtype=np.int8)
    return X_train, y_train, X_val, y_val


def test_model_output_shape_and_range() -> None:
    model = Q4Encoder(EncoderArchitecture(input_dim=5))
    model.eval()
    out = model(torch.randn(7, 5))

    assert out.embedding.shape == (7, 6)
    assert out.logit.shape == (7,)
    assert torch.all(out.embedding <= 1.0)
    assert torch.all(out.embedding >= -1.0)


def test_embedding_saturation_loss_penalizes_near_binary_shell() -> None:
    embeddings = torch.tensor(
        [[-0.7, -0.8, 0.0, 0.5, 0.8, 0.95]],
        dtype=torch.float32,
        requires_grad=True,
    )

    loss = _embedding_saturation_loss(embeddings)

    expected = torch.mean(embeddings.pow(4)) + torch.tensor((0.15**2) / 6.0)
    assert torch.isclose(loss, expected)
    loss.backward()
    assert embeddings.grad is not None
    assert torch.count_nonzero(embeddings.grad).item() == 5
    assert embeddings.grad[0, 5] > 0.0


def test_deterministic_tiny_training_smoke() -> None:
    X_train, y_train, X_val, y_val = _toy_matrix()
    seeds = {"python": 11, "numpy": 11, "torch": 11, "torch_cuda": 11}

    first = train_encoder(
        X_train,
        y_train,
        X_val,
        y_val,
        dataset="nsl_kdd",
        seed_bundle=seeds,
        config=_small_training_config(),
    )
    second = train_encoder(
        X_train,
        y_train,
        X_val,
        y_val,
        dataset="nsl_kdd",
        seed_bundle=seeds,
        config=_small_training_config(),
    )

    assert first.checkpoint_hash == second.checkpoint_hash
    assert first.class_weights == {"negative": 1.0, "positive": 1.0}
    np.testing.assert_allclose(
        encode_embeddings(first.model, X_val),
        encode_embeddings(second.model, X_val),
        atol=0.0,
    )


def test_saturation_diagnostic_schema() -> None:
    embeddings = np.array(
        [
            [-0.9, -0.2, 0.0, 0.9, 0.2, -0.3],
            [0.96, 0.1, -0.1, -0.96, 0.4, -0.5],
        ],
        dtype=np.float32,
    )

    payload = saturation_diagnostics(embeddings, dataset="nsl_kdd", split="train_model")

    assert payload["dataset"] == "nsl_kdd"
    assert payload["split"] == "train_model"
    assert payload["embedding_dim"] == 6
    assert payload["n_rows"] == 2
    assert 0.0 <= payload["fraction_abs_gt_0_8"] <= 1.0
    assert 0.0 <= payload["fraction_abs_gt_0_95"] <= 1.0
    assert payload["histogram"]["bins"] == 20
    assert len(payload["histogram"]["counts"]) == 20
    assert len(payload["histogram"]["bin_edges"]) == 21


def test_preprocessed_duplicate_conflict_diagnostics() -> None:
    features = np.array(
        [
            [0.1, 0.2],
            [0.1, 0.2 + 1e-10],
            [0.3, 0.4],
            [0.3, 0.4],
        ],
        dtype=np.float32,
    )
    labels = np.array([0, 1, 1, 1], dtype=np.int8)
    row_ids = np.array([10, 11, 12, 13])

    payload = duplicate_label_conflict_diagnostics(features, labels, row_ids)

    assert payload["source_count"] == 4
    assert payload["feature_dim"] == 2
    assert payload["duplicate_groups"] == 2
    assert payload["duplicates_removed"] == 2
    assert payload["conflict_groups"] == 1
    assert payload["conflict_members"] == 2
    assert payload["row_ids_preview_first_groups"] == [[10, 11]]


def test_embedding_sidecar_schema() -> None:
    embeddings = np.zeros((2, 6), dtype=np.float32)

    payload = embedding_sidecar_payload(
        embeddings,
        dataset="nsl_kdd",
        split="validation_select",
        seed_bundle={"python": 1, "numpy": 1, "torch": 1, "torch_cuda": 1},
        row_ids=np.array([10, 11]),
        labels=np.array([0, 1]),
        attack_metadata={"attack_family": ["normal", "dos"]},
        checkpoint_hash="a" * 64,
        preprocessing_hash="b" * 64,
        angle_mapping_policy="tanh_q6_to_angles_v1",
        config_hash="c" * 64,
    )

    assert payload["shape"] == [2, 6]
    assert payload["dtype"] == "float32"
    assert payload["row_ids"] == [10, 11]
    assert payload["labels"] == [0, 1]
    assert payload["attack_metadata"]["attack_family"] == ["normal", "dos"]
    assert payload["checkpoint_hash"] == "a" * 64
    assert payload["preprocessing_hash"] == "b" * 64
    assert payload["angle_mapping_policy"] == "tanh_q6_to_angles_v1"


def test_phase1_runs_on_synthetic_tiny_fixture(tmp_path: Path) -> None:
    train_frame = _dataset_frame(n=12, split_name="synthetic_train")
    test_frame = _dataset_frame(n=4, split_name="synthetic_test")
    bundle = SplitBundle(
        train_model=SplitIndices("train_model", np.array([0, 1, 2, 3, 4, 5, 6, 7])),
        validation_select=SplitIndices("validation_select", np.array([8, 9])),
        validation_calibration_threshold=SplitIndices(
            "validation_calibration_threshold",
            np.array([10, 11]),
        ),
        seed=123,
        source_n=12,
    )

    result = run_phase1_data_encoder(
        train_frame,
        test_frame,
        run_root=tmp_path / "run",
        split_bundle=bundle,
        seed_bundle={"python": 5, "numpy": 5, "torch": 5, "torch_cuda": 5},
        encoder_config=_small_training_config(),
        preprocessing_config=PreprocessingConfig(
            rare_thresholds={"nsl_kdd": 1, "unsw_nb15": 1, "cicids_2017": 1},
            output_dtype="float32",
        ),
        feature_schema=FeatureSchema(
            dataset="nsl_kdd",
            feature_columns=("num_a", "num_b", "proto"),
            categorical_columns=("proto",),
        ),
    )

    for split in ("train_model", "validation_select", "validation_calibration_threshold", "validation_total", "test"):
        embeddings = np.load(result.embedding_paths[split])
        assert embeddings.dtype == np.float32
        assert embeddings.shape[1] == 6
        sidecar = json.loads(result.sidecar_paths[split].read_text(encoding="utf-8"))
        assert sidecar["split"] == split
        assert sidecar["preprocessing_hash"] == result.preprocessing_hash
        assert sidecar["checkpoint_hash"] == result.checkpoint_hash

    assert set(result.saturation_paths) == {"train_model", "validation_total", "test"}
    assert json.loads(result.saturation_paths["test"].read_text(encoding="utf-8"))["histogram"]["bins"] == 20
    duplicate_diag = json.loads(
        result.preprocessed_duplicate_diagnostics_path.read_text(encoding="utf-8")
    )
    assert duplicate_diag["source_count"] == 8
    assert duplicate_diag["feature_dim"] > 0


def _dataset_frame(*, n: int, split_name: str) -> DatasetFrame:
    labels = np.array([0, 1] * ((n + 1) // 2), dtype=np.int8)[:n]
    X_raw = pd.DataFrame(
        {
            "num_a": np.linspace(-1.0, 1.0, n),
            "num_b": np.linspace(1.0, -1.0, n),
            "proto": ["tcp" if i % 2 == 0 else "udp" for i in range(n)],
        }
    )
    metadata = pd.DataFrame(
        {
            "attack_subtype": ["normal" if y == 0 else "synthetic_attack" for y in labels],
            "attack_family": ["normal" if y == 0 else "synthetic" for y in labels],
            "is_rare": [False] * n,
        }
    )
    return DatasetFrame(
        X_raw=X_raw,
        y=labels,
        metadata=metadata,
        row_ids=pd.RangeIndex(n),
        dataset="nsl_kdd",
        split_name=split_name,
        source_path=Path(f"{split_name}.csv"),
    )
