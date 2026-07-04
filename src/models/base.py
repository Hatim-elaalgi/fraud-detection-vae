"""Abstract base classes for the three anomaly detection models.

Hierarchy::

    AnomalyDetector (ABC)
    ├── IsolationForestDetector     (src/models/isolation_forest.py)
    └── DeepAnomalyDetector (ABC)
        ├── VAE                     (src/models/vae.py)
        └── LSTMAnomalyDetector     (src/models/lstm_ae.py)
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Self

import numpy as np
import torch


class AnomalyDetector(ABC):
    """Shared interface for all anomaly detection models in the PFE.

    Subclasses must implement :meth:`fit`, :meth:`score`, :meth:`save`,
    :meth:`load`, and the :attr:`name` property.  :meth:`predict` is
    concrete and derives binary labels from :meth:`score`.

    Example:
        >>> class MyDet(AnomalyDetector):
        ...     @property
        ...     def name(self) -> str: return "my_det"
        ...     def fit(self, X): return self
        ...     def score(self, X): return np.linalg.norm(X, axis=1)
        ...     def save(self, path): ...
        ...     @classmethod
        ...     def load(cls, path): ...
        >>> preds = MyDet().fit(np.eye(4)).predict(np.eye(4), threshold=0.5)
        >>> preds.shape
        (4,)
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Short human-readable identifier (e.g. ``"vae"``, ``"isolation_forest"``)."""

    @abstractmethod
    def fit(self, X_train: np.ndarray) -> Self:
        """Train the detector on normal (non-fraudulent) samples.

        Args:
            X_train: Feature matrix of shape ``(n_samples, n_features)``.
                     Should contain predominantly normal transactions.

        Returns:
            self, to allow method chaining:
            ``detector.fit(X_normal).predict(X_test, threshold=0.5)``.
        """

    @abstractmethod
    def score(self, X: np.ndarray) -> np.ndarray:
        """Compute a continuous anomaly score for each sample.

        Higher values indicate a greater likelihood of fraud.

        Args:
            X: Feature matrix of shape ``(n_samples, n_features)``.

        Returns:
            1-D array of shape ``(n_samples,)``.
        """

    def predict(self, X: np.ndarray, threshold: float) -> np.ndarray:
        """Return binary fraud labels by thresholding :meth:`score`.

        Args:
            X: Feature matrix of shape ``(n_samples, n_features)``.
            threshold: Decision boundary τ.  Samples with
                ``score(X) > threshold`` are labelled 1 (fraud).

        Returns:
            ``np.int32`` array of shape ``(n_samples,)`` with values in {0, 1}.

        Example:
            >>> preds = detector.predict(X_test, threshold=0.5)
            >>> assert set(np.unique(preds)).issubset({0, 1})
        """
        return (self.score(X) > threshold).astype(np.int32)

    @abstractmethod
    def save(self, path: Path) -> None:
        """Persist the trained model to *path*.

        Implementations must create any missing parent directories.

        Args:
            path: Destination file path (e.g. ``models/vae.pt``).
        """

    @classmethod
    @abstractmethod
    def load(cls, path: Path) -> Self:
        """Load a previously saved model from *path*.

        Args:
            path: File written by :meth:`save`.

        Returns:
            A fully initialised instance of the calling class.
        """


class DeepAnomalyDetector(AnomalyDetector):
    """Abstract base for PyTorch-based anomaly detectors (VAE, LSTM-AE).

    Extends :class:`AnomalyDetector` with device management and parameter
    counting.  Concrete subclasses must also inherit from
    ``torch.nn.Module`` and initialise ``self._device`` in ``__init__``.

    Note:
        When using multiple inheritance
        (``class VAE(nn.Module, DeepAnomalyDetector)``), call
        ``nn.Module.__init__(self)`` explicitly before setting
        ``self._device``, so that PyTorch's internal registration runs
        before any attribute is written.

    Example:
        >>> class VAE(nn.Module, DeepAnomalyDetector):
        ...     def __init__(self):
        ...         nn.Module.__init__(self)
        ...         self._device = torch.device("cpu")
        ...         self.encoder = nn.Linear(30, 8)
    """

    @property
    def device(self) -> torch.device:
        """Current device for model parameters.

        Returns ``cpu`` by default until :meth:`to` is called.
        """
        return getattr(self, "_device", torch.device("cpu"))

    @abstractmethod
    def to(self, device: torch.device | str) -> "DeepAnomalyDetector":
        """Move the model and its buffers to *device*.

        Args:
            device: Target device, e.g. ``torch.device("cuda")`` or ``"cpu"``.

        Returns:
            self (for chaining).

        Note:
            Implementations must update ``self._device`` **and** call
            ``nn.Module.to(self, device)`` so that PyTorch parameter
            bookkeeping stays consistent.
        """

    @property
    def n_parameters(self) -> dict[str, int]:
        """Parameter counts for the underlying ``nn.Module``.

        Returns:
            Dict with keys ``"total"``, ``"trainable"``, ``"non_trainable"``.
            All values are ``-1`` when the subclass does not expose
            ``parameters()`` (i.e. does not inherit from ``nn.Module``).

        Example:
            >>> counts = model.n_parameters
            >>> print(f"Trainable: {counts['trainable']:,}")
        """
        try:
            params = list(self.parameters())  # type: ignore[attr-defined]
        except AttributeError:
            return {"total": -1, "trainable": -1, "non_trainable": -1}
        total = sum(p.numel() for p in params)
        trainable = sum(p.numel() for p in params if p.requires_grad)
        return {"total": total, "trainable": trainable, "non_trainable": total - trainable}
