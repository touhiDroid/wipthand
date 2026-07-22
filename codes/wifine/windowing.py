"""Sliding-window construction for WiFine with fair 180/30/3 drop-frame aug."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared.fair_windowing import fair_window_slice


def make_window_fn(stride_train: int = 10, stride_eval: int = 10, seed: int | None = None):
    def window_fn(X: np.ndarray, y: np.ndarray, split: str, link: str):
        return fair_window_slice(X, y, split, stride_train, stride_eval, seed=seed)
    return window_fn
