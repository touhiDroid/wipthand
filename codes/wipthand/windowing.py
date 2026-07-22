"""Fixed 200-frame sliding windows for the ACM Wi-PT-Hand DNN (no drop-frame
aug / no DTW — matching the simpler wipthand.pdf classification pipeline)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared.windowing import window_slice

from .config import WINDOW_SIZE, WINDOW_STRIDE_EVAL, WINDOW_STRIDE_TRAIN


def make_window_fn(stride_train: int = WINDOW_STRIDE_TRAIN,
                   stride_eval: int = WINDOW_STRIDE_EVAL,
                   seed: int | None = None):
    def window_fn(X: np.ndarray, y: np.ndarray, split: str, link: str):
        stride = stride_train if split == "train" else stride_eval
        return window_slice(
            X, y,
            window_size=WINDOW_SIZE,
            stride=stride,
            drop_frames=0,
            n_augs=1,
            seed=seed,
        )
    return window_fn
