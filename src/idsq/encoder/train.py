"""Deterministic training loop for the shared q=4 encoder."""

from __future__ import annotations

import copy
import hashlib
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import yaml
from sklearn.metrics import average_precision_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from idsq.encoder.model import EncoderArchitecture, Q4Encoder
from idsq.utils.logging import get_logger
from idsq.utils.paths import repo_root

_log = get_logger(__name__)

DatasetName = Literal["nsl_kdd", "unsw_nb15", "cicids_2017"]


@dataclass(frozen=True)
class EncoderTrainingConfig:
    """Resolved encoder training schedule."""

    hidden_dims: tuple[int, ...] = (128, 64)
    dropout: float = 0.15
    embedding_dim: int = 6
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    batch_size_by_dataset: dict[DatasetName, int] = field(
        default_factory=lambda: {"nsl_kdd": 256, "unsw_nb15": 512, "cicids_2017": 512}
    )
    max_epochs: int = 50
    gradient_clip_norm: float = 5.0
    early_stopping_patience: int = 8
    early_stopping_min_delta: float = 0.0005
    dataloader_num_workers: int = 0
    torch_num_threads: int = 1
    angle_mapping_policy: str = "tanh_q6_to_angles_v1"
    # Embedding regularisation.  BCE reads from the q=6 embedding, so this is a
    # light anti-saturation term rather than the main objective.
    lambda_saturation: float = 0.01
    # Optional OOD separation regularisation.  Disabled by default because the
    # bounded tanh interface can otherwise collapse into +/-1 corners.
    lambda_ood: float = 0.0
    ood_anomaly_pct: float = 0.75

    def batch_size_for(self, dataset: DatasetName) -> int:
        return int(self.batch_size_by_dataset[dataset])


@dataclass(frozen=True)
class EncoderTrainHistoryEntry:
    """Per-epoch training diagnostics."""

    epoch: int
    train_loss: float
    validation_auprc: float


@dataclass(frozen=True)
class EncoderTrainResult:
    """Frozen best encoder and metadata needed for downstream exports."""

    model: Q4Encoder
    config: EncoderTrainingConfig
    dataset: str
    seed_bundle: dict[str, int]
    class_weights: dict[str, float]
    best_epoch: int
    best_validation_auprc: float
    checkpoint_hash: str
    history: tuple[EncoderTrainHistoryEntry, ...]


def load_encoder_config(path: Path | None = None) -> EncoderTrainingConfig:
    """Load ``configs/encoder.yaml``."""
    p = path if path is not None else repo_root() / "configs" / "encoder.yaml"
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        msg = f"encoder.yaml must be a YAML mapping: {p}"
        raise ValueError(msg)

    architecture = raw.get("architecture", {})
    training = raw.get("training", {})
    early = training.get("early_stopping", {})
    batch = training.get("batch_size", {})
    determinism = raw.get("determinism", {})
    export = raw.get("export", {})
    if not isinstance(architecture, dict) or not isinstance(training, dict):
        msg = "encoder.yaml must define architecture and training mappings"
        raise ValueError(msg)

    return EncoderTrainingConfig(
        hidden_dims=tuple(int(v) for v in architecture.get("hidden_dims", [128, 64])),
        dropout=float(architecture.get("dropout", 0.15)),
        embedding_dim=int(architecture.get("embedding_dim", 4)),
        learning_rate=float(training.get("learning_rate", 0.001)),
        weight_decay=float(training.get("weight_decay", 0.0001)),
        batch_size_by_dataset={
            "nsl_kdd": int(batch.get("nsl_kdd", 256)),
            "unsw_nb15": int(batch.get("unsw_nb15", 512)),
            "cicids_2017": int(batch.get("cicids_2017", 512)),
        },
        max_epochs=int(training.get("max_epochs", 50)),
        gradient_clip_norm=float(training.get("gradient_clip_norm", 5.0)),
        early_stopping_patience=int(early.get("patience", 8)),
        early_stopping_min_delta=float(early.get("min_delta", 0.0005)),
        dataloader_num_workers=int(determinism.get("dataloader_num_workers", 0)),
        torch_num_threads=int(determinism.get("torch_num_threads", 1)),
        angle_mapping_policy=str(export.get("angle_mapping_policy", "tanh_q6_to_angles_v1")),
        lambda_saturation=float(training.get("lambda_saturation", 0.01)),
        lambda_ood=float(training.get("lambda_ood", 0.0)),
        ood_anomaly_pct=float(training.get("ood_anomaly_pct", 0.75)),
    )


def train_encoder(
    X_train_model: np.ndarray,
    y_train_model: np.ndarray,
    X_validation_select: np.ndarray,
    y_validation_select: np.ndarray,
    *,
    dataset: DatasetName,
    seed_bundle: dict[str, int] | None = None,
    config: EncoderTrainingConfig | None = None,
    device: torch.device | str = "cpu",
) -> EncoderTrainResult:
    """Fit the encoder on ``train_model`` only and early-stop on validation AUPRC."""
    cfg = config if config is not None else load_encoder_config()
    seeds = _normalize_seed_bundle(seed_bundle)
    _seed_everything(seeds)
    _log.info(
        "encoder training start | dataset=%s  max_epochs=%d  patience=%d  "
        "hidden=%s  emb_dim=%d  lr=%.4f  n_train=%d  n_val=%d",
        dataset,
        cfg.max_epochs,
        cfg.early_stopping_patience,
        list(cfg.hidden_dims),
        cfg.embedding_dim,
        cfg.learning_rate,
        X_train_model.shape[0],
        X_validation_select.shape[0],
    )

    X_train = _as_float32_matrix(X_train_model, "X_train_model")
    y_train = _as_binary_vector(y_train_model, X_train.shape[0], "y_train_model")
    X_val = _as_float32_matrix(X_validation_select, "X_validation_select")
    y_val = _as_binary_vector(y_validation_select, X_val.shape[0], "y_validation_select")
    if X_train.shape[1] != X_val.shape[1]:
        msg = "train_model and validation_select feature dimensions must match"
        raise ValueError(msg)

    class_weights = compute_class_weights(y_train)
    model = Q4Encoder(
        EncoderArchitecture(
            input_dim=X_train.shape[1],
            hidden_dims=cfg.hidden_dims,
            dropout=cfg.dropout,
            embedding_dim=cfg.embedding_dim,
        )
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
    )
    criterion = nn.BCEWithLogitsLoss(reduction="none")

    # Pre-compute OOD flags from input-space Mahalanobis distance.
    # Normal-labelled samples above the ood_anomaly_pct percentile are
    # considered "suspicious normal" and receive the separation regularisation.
    ood_flags_np = _compute_ood_flags(X_train, y_train, cfg.ood_anomaly_pct)

    torch.set_num_threads(cfg.torch_num_threads)
    generator = torch.Generator()
    generator.manual_seed(seeds["torch"])
    dataset_tensor = TensorDataset(
        torch.from_numpy(X_train),
        torch.from_numpy(y_train.astype(np.float32, copy=False)),
        torch.from_numpy(ood_flags_np),
    )
    loader = DataLoader(
        dataset_tensor,
        batch_size=min(cfg.batch_size_for(dataset), len(dataset_tensor)),
        shuffle=True,
        generator=generator,
        num_workers=cfg.dataloader_num_workers,
    )

    X_val_t = torch.from_numpy(X_val).to(device)
    best_score = -np.inf
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    stale_epochs = 0
    history: list[EncoderTrainHistoryEntry] = []

    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        loss_sum = 0.0
        seen = 0
        for xb, yb, ood_b in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            ood_b = ood_b.to(device)
            optimizer.zero_grad(set_to_none=True)
            out = model(xb)
            sample_weights = torch.where(
                yb > 0.5,
                torch.tensor(class_weights["positive"], dtype=torch.float32, device=device),
                torch.tensor(class_weights["negative"], dtype=torch.float32, device=device),
            )
            loss_vec = criterion(out.logit, yb) * sample_weights
            loss = loss_vec.mean()
            if cfg.lambda_saturation > 0.0:
                loss = loss + cfg.lambda_saturation * _embedding_saturation_loss(
                    out.embedding
                )

            # OOD separation regularisation.
            if cfg.lambda_ood > 0.0:
                loss = loss + cfg.lambda_ood * _ood_separation_loss(
                    out.embedding, ood_b, yb
                )

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.gradient_clip_norm)
            optimizer.step()
            batch_n = int(yb.shape[0])
            loss_sum += float(loss.detach().cpu()) * batch_n
            seen += batch_n

        score = _validation_auprc(model, X_val_t, y_val)
        history.append(
            EncoderTrainHistoryEntry(
                epoch=epoch,
                train_loss=loss_sum / max(seen, 1),
                validation_auprc=score,
            )
        )
        improved = score > best_score + cfg.early_stopping_min_delta
        if improved:
            best_score = score
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1

        if epoch == 1 or epoch % 5 == 0 or improved or stale_epochs >= cfg.early_stopping_patience:
            _log.info(
                "epoch %3d/%d  loss=%.4f  val_auprc=%.4f  best=%.4f@ep%d  stale=%d",
                epoch,
                cfg.max_epochs,
                loss_sum / max(seen, 1),
                score,
                best_score,
                best_epoch,
                stale_epochs,
            )

        if stale_epochs >= cfg.early_stopping_patience:
            _log.info("early stopping at epoch %d (patience=%d)", epoch, cfg.early_stopping_patience)
            break

    model.load_state_dict(best_state)
    model.eval()
    _log.info(
        "encoder training done | best_epoch=%d  best_val_auprc=%.4f  checkpoint_hash=%s",
        best_epoch,
        float(best_score),
        checkpoint_hash(best_state)[:12],
    )
    return EncoderTrainResult(
        model=model,
        config=cfg,
        dataset=dataset,
        seed_bundle=seeds,
        class_weights=class_weights,
        best_epoch=best_epoch,
        best_validation_auprc=float(best_score),
        checkpoint_hash=checkpoint_hash(best_state),
        history=tuple(history),
    )


def compute_class_weights(y_train_model: np.ndarray) -> dict[str, float]:
    """Return train_model-only balanced class weights for binary BCE."""
    y = np.asarray(y_train_model).astype(np.int64)
    n_total = int(y.shape[0])
    n_negative = int(np.sum(y == 0))
    n_positive = int(np.sum(y == 1))
    if n_total == 0 or n_negative == 0 or n_positive == 0:
        msg = "train_model labels must contain both binary classes"
        raise ValueError(msg)
    return {
        "negative": n_total / (2.0 * n_negative),
        "positive": n_total / (2.0 * n_positive),
    }


def checkpoint_hash(state_dict: dict[str, torch.Tensor]) -> str:
    """Stable SHA256 over a checkpoint state dict."""
    h = hashlib.sha256()
    for key in sorted(state_dict):
        tensor = state_dict[key].detach().cpu().contiguous()
        h.update(key.encode("utf-8"))
        h.update(str(tuple(tensor.shape)).encode("utf-8"))
        h.update(str(tensor.numpy().dtype).encode("utf-8"))
        h.update(tensor.numpy().tobytes())
    return h.hexdigest()


def _normalize_seed_bundle(seed_bundle: dict[str, int] | None) -> dict[str, int]:
    base = dict(seed_bundle or {})
    seed = int(base.get("python", base.get("main_split_seed", 42)))
    return {
        "python": int(base.get("python", seed)),
        "numpy": int(base.get("numpy", seed)),
        "torch": int(base.get("torch", seed)),
        "torch_cuda": int(base.get("torch_cuda", seed)),
    }


def _seed_everything(seeds: dict[str, int]) -> None:
    random.seed(seeds["python"])
    np.random.seed(seeds["numpy"])
    torch.manual_seed(seeds["torch"])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seeds["torch_cuda"])
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def _as_float32_matrix(values: np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0:
        msg = f"{name} must be a non-empty 2D matrix"
        raise ValueError(msg)
    return arr


def _as_binary_vector(values: np.ndarray, expected_n: int, name: str) -> np.ndarray:
    arr = np.asarray(values).reshape(-1)
    if arr.shape[0] != expected_n:
        msg = f"{name} length must match feature rows"
        raise ValueError(msg)
    unique = set(int(v) for v in np.unique(arr))
    if not unique.issubset({0, 1}):
        msg = f"{name} must contain binary labels 0/1"
        raise ValueError(msg)
    return arr.astype(np.int8, copy=False)


@torch.no_grad()
def _validation_auprc(model: Q4Encoder, X_val: torch.Tensor, y_val: np.ndarray) -> float:
    model.eval()
    logits = model(X_val).logit.detach().cpu().numpy()
    if len(np.unique(y_val)) < 2:
        return 0.0
    return float(average_precision_score(y_val, logits))


def _embedding_saturation_loss(embeddings: torch.Tensor) -> torch.Tensor:
    """Penalise q=6 coordinates drifting into a near-binary shell."""
    boundary = torch.tensor(0.8, dtype=embeddings.dtype, device=embeddings.device)
    excess = torch.relu(torch.abs(embeddings) - boundary)
    return torch.mean(embeddings.pow(4)) + torch.mean(excess.pow(2))


def _compute_ood_flags(
    X_train: np.ndarray,
    y_train: np.ndarray,
    ood_anomaly_pct: float,
    *,
    regularization: float = 1e-6,
) -> np.ndarray:
    """Return float32 OOD flags for each training sample.

    A sample is flagged (1.0) when it is normal-labelled and its input-space
    Mahalanobis distance from the normal centroid exceeds the
    ``ood_anomaly_pct`` percentile of all normal samples.  Attack-labelled
    samples are always 0.0 — they already receive explicit supervision.
    """
    X = X_train.astype(np.float64)
    y = y_train.reshape(-1)
    normal_mask = y == 0
    flags = np.zeros(X.shape[0], dtype=np.float32)
    if not normal_mask.any():
        return flags

    X_normal = X[normal_mask]
    mean = X_normal.mean(axis=0)
    cov = np.cov(X_normal, rowvar=False)
    if cov.ndim == 0:
        cov = np.array([[float(cov)]])
    cov += regularization * np.eye(cov.shape[0])
    cov_inv = np.linalg.inv(cov)

    diff = X_normal - mean
    left = diff @ cov_inv
    maha_normal = np.einsum("ij,ij->i", left, diff)

    threshold = np.percentile(maha_normal, ood_anomaly_pct * 100.0)
    normal_indices = np.flatnonzero(normal_mask)
    flags[normal_indices[maha_normal >= threshold]] = 1.0
    return flags


def _ood_separation_loss(
    embeddings: torch.Tensor,
    ood_flags: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:
    """Push suspicious-normal embeddings away from the typical-normal centroid.

    For each batch we compute the mean embedding of non-suspicious normal
    samples (the "typical-normal centroid") and then minimise the negative
    mean squared distance between suspicious-normal embeddings and that
    centroid.  This encourages novel-attack proxies to occupy a distinct region
    of embedding space.

    Returns 0 when the batch has no suspicious or no typical normals.
    """
    normal_mask = labels < 0.5            # float label: 0.0 = normal
    suspicious_mask = (ood_flags > 0.5) & normal_mask
    typical_mask = (ood_flags < 0.5) & normal_mask

    if not suspicious_mask.any() or not typical_mask.any():
        return embeddings.sum() * 0.0     # differentiable zero

    typical_centroid = embeddings[typical_mask].mean(dim=0, keepdim=True)
    suspicious_embs = embeddings[suspicious_mask]

    # Squared Euclidean distance from centroid; we want this to be LARGE.
    dist_sq = ((suspicious_embs - typical_centroid) ** 2).sum(dim=-1)
    # Minimising the negative distance maximises separation.
    return -dist_sq.mean()

