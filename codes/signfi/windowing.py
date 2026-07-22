"""Sliding-window CSI-image construction for SignFi with the fair 180/30/3
drop-frame protocol used in the multi-dataset comparative study."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared.fair_windowing import MODEL_INPUT_LEN, fair_window_slice


def make_window_fn(stride_train: int = 10, stride_eval: int = 10, seed: int | None = None):
    def window_fn(X: np.ndarray, y: np.ndarray, split: str, link: str):
        t, n_sub, n_ch = X.shape
        flat = X.reshape(t, n_sub * n_ch)
        Xw, yw = fair_window_slice(flat, y, split, stride_train, stride_eval, seed=seed)
        # (n, 150, n_sub*n_ch) -> (n, 150, n_sub, n_ch)
        Xw = Xw.reshape(Xw.shape[0], MODEL_INPUT_LEN, n_sub, n_ch)
        return Xw, yw
    return window_fn
