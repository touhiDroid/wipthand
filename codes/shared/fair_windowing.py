"""
Fair-comparison sliding-window protocol shared by all four projects under
multi-dataset training (clinical_wipthand.pdf Sec. III-D-4 / IV-E):

  raw window = 180 CSI frames
  on train: drop 30 frames at random, repeat 3x -> 150-frame inputs (~3x data)
  on val/test: contiguous 150-frame windows (no augmentation)
"""
from __future__ import annotations

import numpy as np

from .windowing import window_slice

RAW_WINDOW_SIZE = 180
DROP_FRAMES = 30
N_AUGS_TRAIN = 3
MODEL_INPUT_LEN = RAW_WINDOW_SIZE - DROP_FRAMES  # 150

WINDOW_STRIDE_TRAIN = 10
WINDOW_STRIDE_EVAL = 10
VOTING_WINDOW = 100


def fair_window_slice(
    X: np.ndarray,
    y: np.ndarray,
    split: str,
    stride_train: int = WINDOW_STRIDE_TRAIN,
    stride_eval: int = WINDOW_STRIDE_EVAL,
    seed: int | None = None,
):
    """Apply the 180/30/3 drop-frame protocol. ``X`` is ``(T, F)`` flat features."""
    if split == "train":
        return window_slice(
            X, y,
            window_size=RAW_WINDOW_SIZE,
            stride=stride_train,
            drop_frames=DROP_FRAMES,
            n_augs=N_AUGS_TRAIN,
            seed=seed,
        )
    return window_slice(
        X, y,
        window_size=MODEL_INPUT_LEN,
        stride=stride_eval,
        drop_frames=0,
        n_augs=1,
        seed=seed,
    )
