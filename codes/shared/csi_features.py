"""
Generic CSI feature-extraction helpers shared by all four projects:
amplitude/phase extraction, null-subcarrier dropping, and PCA fit/apply.

Paper-specific extras (Hampel filtering, rolling-mean smoothing,
min-max normalization, Savitzky-Golay smoothing, subcarrier-energy
selection, ...) live in :mod:`shared.filters` since each of the four papers
combines them differently.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA

from .config import NULL_SUBCARRIER_IDX


def amplitude(csi_complex: np.ndarray) -> np.ndarray:
    """(n_samples, n_subcarriers) complex -> amplitude (magnitude)."""
    return np.abs(csi_complex).astype(np.float32)


def phase(csi_complex: np.ndarray) -> np.ndarray:
    """(n_samples, n_subcarriers) complex -> unwrapped phase (per column,
    unwrapped along the time axis to remove +-2*pi jump discontinuities)."""
    raw_phase = np.angle(csi_complex).astype(np.float64)
    return np.unwrap(raw_phase, axis=0).astype(np.float32)


def drop_null_subcarriers(mat: np.ndarray, null_idx=NULL_SUBCARRIER_IDX) -> np.ndarray:
    """Drop the always-null/guard subcarrier columns, e.g. turning a
    ``(n_samples, 64)`` matrix into ``(n_samples, 52)``."""
    keep = [i for i in range(mat.shape[1]) if i not in set(null_idx)]
    return mat[:, keep]


class PCAReducer:
    """Thin, picklable wrapper around :class:`sklearn.decomposition.PCA`
    matching the "fit on train, apply to val/test" pattern used throughout
    WiPT-ML's preprocessing."""

    def __init__(self, n_components: int):
        self.n_components = n_components
        self._pca: PCA | None = None

    def fit_transform(self, x_train: np.ndarray) -> np.ndarray:
        self._pca = PCA(n_components=self.n_components)
        return self._pca.fit_transform(x_train).astype(np.float32)

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self._pca is None:
            raise RuntimeError("PCAReducer must be fit before calling transform().")
        return self._pca.transform(x).astype(np.float32)

    def save(self, path: str | Path):
        with open(path, "wb") as fh:
            pickle.dump(self._pca, fh)

    def load(self, path: str | Path):
        with open(path, "rb") as fh:
            self._pca = pickle.load(fh)
        self.n_components = self._pca.n_components_
        return self
