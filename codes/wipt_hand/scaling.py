"""
Speed-invariant scaling (clinical_wipthand.pdf Section III-D-2, Eqs. 3-4):
local-optima-based resampling factor ``Rs``, Butterworth anti-alias
filtering, and offset-candidate generation.
"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
from scipy.signal import argrelextrema

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared.filters import butter_lowpass_filtfilt

from .config import FS_HZ


def project_1d(window: np.ndarray) -> np.ndarray:
    """Project a multi-channel ``(T, C)`` window to a 1-D signal via the
    l2-norm of its channels (used both for local-optima counting and DTW),
    matching Section III-D-3 ("projected onto a one-dimensional signal by
    computing the l2 norm of its 32 principal components")."""
    return np.linalg.norm(window, axis=1)


def count_local_optima(window_1d: np.ndarray) -> int:
    if len(window_1d) < 3:
        return 0
    maxima = argrelextrema(window_1d, np.greater)[0]
    minima = argrelextrema(window_1d, np.less)[0]
    return int(len(maxima) + len(minima))


def compute_resampling_factor(o_fast: float, o_current: float) -> int:
    """Rs = O_f / O_c, clamped to >= 1 (Eq. 3)."""
    if o_current <= 0:
        return 1
    return max(1, int(round(o_fast / o_current)))


def anti_alias_filter(window: np.ndarray, rs: int, fs_hz: float = FS_HZ, order: int = 4) -> np.ndarray:
    """4th-order zero-phase Butterworth low-pass with cutoff
    ``fc = 0.5 * fs / Rs`` (Eq. 4). No-op when ``Rs <= 1``."""
    if rs <= 1:
        return window
    cutoff = 0.5 * (fs_hz / float(rs))
    return butter_lowpass_filtfilt(window, cutoff_hz=cutoff, fs_hz=fs_hz, order=order)


def generate_offset_candidates(window: np.ndarray, rs: int) -> list[np.ndarray]:
    """``Rs`` candidate sequences ``{S_1, ..., S_Rs}`` obtained by taking
    every ``Rs``-th sample starting at each offset (Section III-D-2)."""
    return [window[offset::rs] for offset in range(rs)]
