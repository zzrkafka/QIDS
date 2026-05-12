"""Shared q=6 encoder model."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class EncoderArchitecture:
    """Resolved feedforward q=6 encoder architecture."""

    input_dim: int
    hidden_dims: tuple[int, ...] = (128, 64)
    dropout: float = 0.15
    embedding_dim: int = 6


@dataclass(frozen=True)
class EncoderOutput:
    """Forward pass output including the train-only auxiliary head."""

    embedding: torch.Tensor
    logit: torch.Tensor


class Q4Encoder(nn.Module):
    """Feedforward encoder with tanh-bounded q=6 embedding output."""

    def __init__(self, architecture: EncoderArchitecture) -> None:
        super().__init__()
        if architecture.input_dim <= 0:
            msg = "input_dim must be positive"
            raise ValueError(msg)
        if architecture.embedding_dim != 6:
            msg = "Protocol v3.1 requires q=6 embedding_dim"
            raise ValueError(msg)

        layers: list[nn.Module] = []
        in_dim = architecture.input_dim
        for hidden_dim in architecture.hidden_dims:
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(p=architecture.dropout))
            in_dim = hidden_dim

        self.architecture = architecture
        self.trunk = nn.Sequential(*layers)
        self.embedding_head = nn.Linear(in_dim, architecture.embedding_dim)
        self.auxiliary_head = nn.Linear(architecture.embedding_dim, 1)

    def forward(self, x: torch.Tensor) -> EncoderOutput:
        h = self.trunk(x)
        embedding = 0.9 * torch.tanh(self.embedding_head(h)/ 1.5)
        logit = self.auxiliary_head(embedding).squeeze(-1)
        return EncoderOutput(embedding=embedding, logit=logit)

    @torch.no_grad()
    def embed(self, x: torch.Tensor) -> torch.Tensor:
        """Return only the frozen tanh embedding u(x)."""
        return self.forward(x).embedding

