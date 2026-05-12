"""Encoder API."""

from idsq.encoder.export import (
    embedding_sidecar_payload,
    encode_embeddings,
    export_embeddings,
)
from idsq.encoder.model import EncoderArchitecture, EncoderOutput, Q4Encoder
from idsq.encoder.saturation import (
    saturation_diagnostics,
    write_saturation_diagnostics,
)
from idsq.encoder.train import (
    EncoderTrainingConfig,
    EncoderTrainResult,
    compute_class_weights,
    load_encoder_config,
    train_encoder,
)

__all__ = [
    "EncoderArchitecture",
    "EncoderOutput",
    "EncoderTrainResult",
    "EncoderTrainingConfig",
    "Q4Encoder",
    "compute_class_weights",
    "embedding_sidecar_payload",
    "encode_embeddings",
    "export_embeddings",
    "load_encoder_config",
    "saturation_diagnostics",
    "train_encoder",
    "write_saturation_diagnostics",
]
