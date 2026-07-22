"""
Sliding-window slicing with optional drop-frame-based data augmentation, as
described in clinical_wipthand.pdf Section III-D-4 and used identically for
every baseline in this ``codes`` folder (the clinical paper trains all
baselines "using the same datasets, four-link sensing configuration,
validation-weighted ensemble strategy, and temporal majority-voting scheme").
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def window_slice(
    x: np.ndarray,
    y: np.ndarray | pd.Series,
    window_size: int,
    stride: int = 1,
    drop_frames: int = 0,
    n_augs: int = 1,
    seed: int | None = None,
):
    """Slide a window of length ``window_size`` over ``x`` (shape
    ``(T, n_features)``) with the given ``stride``, keeping only windows
    whose labels ``y`` are uniform. If ``drop_frames > 0``, for each raw
    window ``n_augs`` augmented samples are produced by randomly dropping
    ``drop_frames`` frames, yielding fixed-length sequences of
    ``window_size - drop_frames`` frames (tripling dataset size by default
    with ``n_augs=3``, matching the paper's data-augmentation ablation).

    Returns ``(X_windows, y_windows)`` with
    ``X_windows.shape == (n_windows, window_size - drop_frames, n_features)``.
    """
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=np.float32)
    y = np.asarray(y)

    n_frames, n_features = x.shape
    final_len = window_size - drop_frames if drop_frames > 0 else window_size
    max_start = n_frames - window_size + 1
    if max_start <= 0:
        raise ValueError(
            f"Signal too short ({n_frames} frames) for window_size={window_size}."
        )

    windows, labels = [], []
    for start in range(0, max_start, stride):
        y_win = y[start:start + window_size]
        if not np.all(y_win == y_win[0]):
            continue
        x_win = x[start:start + window_size]

        if drop_frames > 0 and n_augs > 0:
            for _ in range(n_augs):
                drop_idx = rng.choice(window_size, drop_frames, replace=False)
                mask = np.ones(window_size, dtype=bool)
                mask[drop_idx] = False
                windows.append(x_win[mask][:final_len])
                labels.append(y_win[0])
        else:
            windows.append(x_win[:final_len])
            labels.append(y_win[0])

    if not windows:
        raise ValueError("No valid uniform-label windows were produced.")

    X = np.stack(windows, axis=0).astype(np.float32)
    Y = np.asarray(labels)
    return X, Y
