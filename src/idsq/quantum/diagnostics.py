"""Diagnostics for quantum kernel concentration and geometry."""

from __future__ import annotations

from typing import Any

import numpy as np


def kernel_diagnostics(
    K_RR: np.ndarray,
    *,
    labels: np.ndarray | None = None,
    K_rbf: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute concentration, rank, alignment, and RBF comparison diagnostics."""
    k = _as_square_kernel(K_RR, name="K_RR")
    diagnostics: dict[str, Any] = {
        "K_RR_off_diagonal": off_diagonal_summary(k),
        "effective_rank": effective_rank(k),
        "effective_rank_99": effective_rank_at_99(k),
    }
    if labels is not None:
        diagnostics["centered_kernel_target_alignment"] = centered_kernel_target_alignment(k, labels)
    if K_rbf is not None:
        diagnostics["geometric_difference_to_rbf"] = geometric_difference_to_rbf(k, K_rbf)
    return diagnostics


def off_diagonal_summary(kernel: np.ndarray) -> dict[str, float]:
    """Return mean/std/min/max of K_RR off-diagonal entries."""
    k = _as_square_kernel(kernel, name="kernel")
    if k.shape[0] <= 1:
        values = np.asarray([], dtype=np.float64)
    else:
        values = k[~np.eye(k.shape[0], dtype=bool)].astype(np.float64)
    if values.size == 0:
        return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
    }


def effective_rank(kernel: np.ndarray, *, tolerance: float = 1e-12) -> float:
    """Return entropy effective rank from non-negative eigenvalue mass."""
    eigenvalues = _kernel_eigenvalues(kernel)
    eigenvalues = eigenvalues[eigenvalues > tolerance]
    total = float(np.sum(eigenvalues))
    if total <= 0.0:
        return 0.0
    probabilities = eigenvalues / total
    entropy = -float(np.sum(probabilities * np.log(probabilities)))
    return float(np.exp(entropy))


def effective_rank_at_99(kernel: np.ndarray, *, tolerance: float = 1e-12) -> int:
    """Return the smallest eigenvalue count explaining 99% positive mass."""
    eigenvalues = _kernel_eigenvalues(kernel)
    eigenvalues = eigenvalues[eigenvalues > tolerance]
    if eigenvalues.size == 0:
        return 0
    values = np.sort(eigenvalues)[::-1]
    cumulative = np.cumsum(values)
    cutoff = 0.99 * float(cumulative[-1])
    return int(np.searchsorted(cumulative, cutoff, side="left") + 1)


def centered_kernel_target_alignment(kernel: np.ndarray, labels: np.ndarray) -> float:
    """Compute centered kernel target alignment against binary labels."""
    k = center_kernel(_as_square_kernel(kernel, name="kernel"))
    y = np.asarray(labels).reshape(-1)
    if y.shape[0] != k.shape[0]:
        msg = "labels must align with kernel rows"
        raise ValueError(msg)
    signed = np.where(y.astype(np.int64) > 0, 1.0, -1.0)
    yy = center_kernel(np.outer(signed, signed))
    return _frobenius_alignment(k, yy)


def geometric_difference_to_rbf(kernel: np.ndarray, K_rbf: np.ndarray) -> float:
    """Return relative centered Frobenius distance to an RBF kernel."""
    k = center_kernel(_as_square_kernel(kernel, name="kernel"))
    rbf = center_kernel(_as_square_kernel(K_rbf, name="K_rbf"))
    if k.shape != rbf.shape:
        msg = "kernel and K_rbf must have the same shape"
        raise ValueError(msg)
    denom = float(np.linalg.norm(rbf, ord="fro"))
    if denom == 0.0:
        return 0.0 if float(np.linalg.norm(k, ord="fro")) == 0.0 else float("inf")
    return float(np.linalg.norm(k - rbf, ord="fro") / denom)


def center_kernel(kernel: np.ndarray) -> np.ndarray:
    """Double-center a square kernel matrix."""
    k = _as_square_kernel(kernel, name="kernel").astype(np.float64)
    row_mean = np.mean(k, axis=1, keepdims=True)
    col_mean = np.mean(k, axis=0, keepdims=True)
    grand_mean = float(np.mean(k))
    return k - row_mean - col_mean + grand_mean


def _frobenius_alignment(left: np.ndarray, right: np.ndarray) -> float:
    denom = float(np.linalg.norm(left, ord="fro") * np.linalg.norm(right, ord="fro"))
    if denom == 0.0:
        return 0.0
    return float(np.sum(left * right) / denom)


def _kernel_eigenvalues(kernel: np.ndarray) -> np.ndarray:
    k = _as_square_kernel(kernel, name="kernel").astype(np.float64)
    sym = 0.5 * (k + k.T)
    return np.clip(np.linalg.eigvalsh(sym), 0.0, None)


def _as_square_kernel(kernel: np.ndarray, *, name: str) -> np.ndarray:
    k = np.asarray(kernel, dtype=np.float64)
    if k.ndim != 2 or k.shape[0] != k.shape[1]:
        msg = f"{name} must be a square matrix"
        raise ValueError(msg)
    if not np.isfinite(k).all():
        msg = f"{name} contains NaN or inf values"
        raise ValueError(msg)
    return k

