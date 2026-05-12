"""Normal-only anomaly safety-net detectors operating on frozen q=6 embeddings.

All detectors:
- Are fit exclusively on ``train_model`` rows where ``y == 0`` (normal).
- Expose a ``score(X)`` method where **higher score means more anomalous**.
- Do not store or access test labels.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

try:
    from sklearn.ensemble import IsolationForest
    from sklearn.svm import OneClassSVM
except ImportError as exc:
    msg = "scikit-learn is required for anomaly detectors"
    raise ImportError(msg) from exc


# ── Protocol constant ─────────────────────────────────────────────────────────
_NORMAL_LABEL: int = 0
_FIT_SPLIT: str = "train_model"


# ── Dataclass for fit metadata ────────────────────────────────────────────────

@dataclass(frozen=True)
class AnomalyFitMetadata:
    """Provenance metadata recorded at fit time."""

    detector_name: str
    fit_split: str
    fit_normal_only: bool
    n_fit_rows: int
    embedding_dim: int
    dataset: str
    seed_bundle: dict[str, Any]
    config_hash: str | None
    code_version: dict[str, Any]
    hyperparameters: dict[str, Any]


# ── Base protocol ─────────────────────────────────────────────────────────────

class AnomalyDetector:
    """Abstract base for normal-only anomaly detectors."""

    #: Subclasses override this name.
    detector_name: str = "AnomalyDetector"

    def fit(
        self,
        embeddings: np.ndarray,
        labels: np.ndarray | list[int],
        *,
        dataset: str,
        seed_bundle: dict[str, Any],
        config_hash: str | None = None,
        code_version: dict[str, Any] | None = None,
    ) -> AnomalyFitMetadata:
        """Fit on train_model normal-only rows.

        Parameters
        ----------
        embeddings:
            Float32 array ``[n, q]`` for the **entire train_model split**.
        labels:
            Integer labels aligned with *embeddings* (0 = normal, 1 = attack).
        """
        X = np.asarray(embeddings, dtype=np.float32)
        y = np.asarray(labels, dtype=np.int8).reshape(-1)
        if X.ndim != 2:
            msg = "embeddings must be a 2-D array"
            raise ValueError(msg)
        if y.shape[0] != X.shape[0]:
            msg = "labels must align with embeddings"
            raise ValueError(msg)

        normal_mask = y == _NORMAL_LABEL
        X_normal = X[normal_mask]
        if X_normal.shape[0] == 0:
            msg = "No normal-label rows found in embeddings; cannot fit anomaly detector"
            raise ValueError(msg)

        self._fit_normal(X_normal)
        meta = AnomalyFitMetadata(
            detector_name=self.detector_name,
            fit_split=_FIT_SPLIT,
            fit_normal_only=True,
            n_fit_rows=int(X_normal.shape[0]),
            embedding_dim=int(X_normal.shape[1]),
            dataset=dataset,
            seed_bundle=dict(seed_bundle),
            config_hash=config_hash,
            code_version=dict(code_version or {}),
            hyperparameters=self._hyperparameters(),
        )
        self._fit_metadata = meta
        return meta

    def score(self, embeddings: np.ndarray) -> np.ndarray:
        """Return anomaly scores; **higher means more anomalous**.

        Parameters
        ----------
        embeddings:
            Float32 array ``[n, q]``.  May be from any split.

        Returns
        -------
        np.ndarray
            Float32 scores of shape ``[n]``.
        """
        X = np.asarray(embeddings, dtype=np.float32)
        if X.ndim != 2:
            msg = "embeddings must be a 2-D array"
            raise ValueError(msg)
        if not self._is_fitted():
            msg = f"{self.detector_name} has not been fit yet"
            raise RuntimeError(msg)
        return self._score_normal(X).astype(np.float32)

    @property
    def fit_metadata(self) -> AnomalyFitMetadata:
        """Return fit-time provenance metadata."""
        if not self._is_fitted():
            msg = f"{self.detector_name} has not been fit yet"
            raise RuntimeError(msg)
        return self._fit_metadata  # type: ignore[attr-defined]

    # ── Subclass interface ────────────────────────────────────────────────────

    def _fit_normal(self, X_normal: np.ndarray) -> None:
        raise NotImplementedError

    def _score_normal(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def _hyperparameters(self) -> dict[str, Any]:
        raise NotImplementedError

    def _is_fitted(self) -> bool:
        return hasattr(self, "_fit_metadata")

    # ── Persistence ──────────────────────────────────────────────────────────

    def save(self, path: Path) -> None:
        """Pickle the fitted detector to *path* (creates parent dirs)."""
        if not self._is_fitted():
            msg = f"{self.detector_name} has not been fit yet"
            raise RuntimeError(msg)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as fh:
            pickle.dump(self, fh, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path: Path) -> "AnomalyDetector":
        """Load a pickled detector from *path*."""
        with path.open("rb") as fh:
            obj = pickle.load(fh)  # noqa: S301
        if not isinstance(obj, AnomalyDetector):
            msg = f"Expected AnomalyDetector, got {type(obj)}"
            raise TypeError(msg)
        return obj


# ── Concrete detectors ────────────────────────────────────────────────────────


class NormalGaussianMahalanobis(AnomalyDetector):
    """Mahalanobis distance to the normal-class Gaussian.

    Score = squared Mahalanobis distance from the normal-class centroid.
    Higher score = more anomalous (further from normal distribution).

    Covariance is regularized with ``regularization * I`` before inversion.
    """

    detector_name = "NormalGaussianMahalanobis"

    def __init__(self, *, regularization: float = 1e-6) -> None:
        if regularization < 0.0:
            msg = "regularization must be >= 0"
            raise ValueError(msg)
        self.regularization = float(regularization)
        self._mean: np.ndarray | None = None
        self._cov_inv: np.ndarray | None = None

    def _fit_normal(self, X_normal: np.ndarray) -> None:
        X = X_normal.astype(np.float64)
        self._mean = X.mean(axis=0)
        cov = np.cov(X, rowvar=False)
        if cov.ndim == 0:
            cov = np.array([[float(cov)]])
        cov += self.regularization * np.eye(cov.shape[0])
        self._cov_inv = np.linalg.inv(cov)

    def _score_normal(self, X: np.ndarray) -> np.ndarray:
        diff = X.astype(np.float64) - self._mean  # type: ignore[operator]
        # Mahalanobis squared: diag(diff @ cov_inv @ diff.T)
        left = diff @ self._cov_inv  # type: ignore[operator]
        scores = np.einsum("ij,ij->i", left, diff)
        return scores.astype(np.float32)

    def _hyperparameters(self) -> dict[str, Any]:
        return {"regularization": self.regularization}


@dataclass
class _SVMState:
    model: OneClassSVM


class OneClassSVMAnomaly(AnomalyDetector):
    """One-Class SVM anomaly detector wrapping ``sklearn.svm.OneClassSVM``.

    Score = ``-decision_function(X)``.
    Negative decision scores (outside the hypersphere) are most anomalous.
    Higher score = more anomalous.
    """

    detector_name = "OneClassSVMAnomaly"

    def __init__(
        self,
        *,
        kernel: str = "rbf",
        nu: float = 0.05,
        gamma: str | float = "scale",
    ) -> None:
        self.kernel = kernel
        self.nu = float(nu)
        self.gamma = gamma
        self._state: _SVMState | None = None

    def _fit_normal(self, X_normal: np.ndarray) -> None:
        svm = OneClassSVM(kernel=self.kernel, nu=self.nu, gamma=self.gamma)
        svm.fit(X_normal.astype(np.float64))
        self._state = _SVMState(model=svm)

    def _score_normal(self, X: np.ndarray) -> np.ndarray:
        raw = self._state.model.decision_function(X.astype(np.float64))  # type: ignore[union-attr]
        return (-raw).astype(np.float32)

    def _hyperparameters(self) -> dict[str, Any]:
        return {"kernel": self.kernel, "nu": self.nu, "gamma": self.gamma}


@dataclass
class _IFState:
    model: IsolationForest


class IsolationForestAnomaly(AnomalyDetector):
    """Isolation Forest anomaly detector wrapping ``sklearn.ensemble.IsolationForest``.

    Score = ``-score_samples(X)`` (sklearn returns negative of average
    log path length; negating makes higher = more anomalous).
    """

    detector_name = "IsolationForestAnomaly"

    def __init__(
        self,
        *,
        n_estimators: int = 100,
        max_samples: int | str = "auto",
        contamination: float = 0.05,
        random_state: int = 42,
        n_jobs: int = 1,
    ) -> None:
        self.n_estimators = int(n_estimators)
        self.max_samples = max_samples
        self.contamination = float(contamination)
        self.random_state = int(random_state)
        self.n_jobs = int(n_jobs)
        self._state: _IFState | None = None

    def _fit_normal(self, X_normal: np.ndarray) -> None:
        iso = IsolationForest(
            n_estimators=self.n_estimators,
            max_samples=self.max_samples,
            contamination=self.contamination,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
        )
        iso.fit(X_normal.astype(np.float64))
        self._state = _IFState(model=iso)

    def _score_normal(self, X: np.ndarray) -> np.ndarray:
        raw = self._state.model.score_samples(X.astype(np.float64))  # type: ignore[union-attr]
        return (-raw).astype(np.float32)

    def _hyperparameters(self) -> dict[str, Any]:
        return {
            "n_estimators": self.n_estimators,
            "max_samples": self.max_samples,
            "contamination": self.contamination,
            "random_state": self.random_state,
            "n_jobs": self.n_jobs,
        }


# ── Factory ───────────────────────────────────────────────────────────────────

_DETECTOR_REGISTRY: dict[str, type[AnomalyDetector]] = {
    "NormalGaussianMahalanobis": NormalGaussianMahalanobis,
    "OneClassSVMAnomaly": OneClassSVMAnomaly,
    "IsolationForestAnomaly": IsolationForestAnomaly,
}


def build_detector(name: str, hyperparameters: dict[str, Any]) -> AnomalyDetector:
    """Instantiate an anomaly detector by name with the given hyperparameters."""
    cls = _DETECTOR_REGISTRY.get(name)
    if cls is None:
        available = sorted(_DETECTOR_REGISTRY)
        msg = f"Unknown anomaly detector {name!r}. Available: {available}"
        raise ValueError(msg)
    return cls(**hyperparameters)
