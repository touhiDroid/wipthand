"""
Generic 1-D/2-D signal-processing filters reused across the four papers:

- Hampel outlier filter               (clinical_wipthand.pdf, sakpoonsup2025.pdf)
- Rolling-mean smoothing              (clinical_wipthand.pdf)
- Savitzky-Golay smoothing            (sakpoonsup2025.pdf)
- Min-max normalization               (sakpoonsup2025.pdf, wifine.pdf)
- Butterworth low-pass (anti-alias)   (clinical_wipthand.pdf speed-invariant scaling)
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, filtfilt, savgol_filter


def hampel_filter(x: np.ndarray, window_size: int = 10, n_sigmas: float = 3.0) -> np.ndarray:
    """Vectorized Hampel filter applied independently to every column of a
    ``(n_samples, n_features)`` (or 1-D) array. Replaces samples that deviate
    from the local median by more than ``n_sigmas`` scaled-MADs with that
    local median.
    """
    x = np.asarray(x, dtype=np.float32)
    squeeze = x.ndim == 1
    if squeeze:
        x = x[:, None]

    n = x.shape[0]
    half = window_size // 2
    k = 1.4826  # consistency constant for Gaussian data
    idx = np.arange(n)
    windows = np.clip(idx[:, None] + np.arange(-half, half + 1), 0, n - 1)

    out = x.copy()
    for c in range(x.shape[1]):
        col = x[:, c]
        win_vals = col[windows]  # (n, window_size)
        med = np.median(win_vals, axis=1)
        mad = k * np.median(np.abs(win_vals - med[:, None]), axis=1)
        mask = np.abs(col - med) > (n_sigmas * mad)
        col_out = col.copy()
        col_out[mask] = med[mask]
        out[:, c] = col_out

    return out[:, 0] if squeeze else out


def rolling_mean(x: np.ndarray, window: int = 10, n_passes: int = 2) -> np.ndarray:
    """Simple causal rolling-mean smoothing applied ``n_passes`` times along
    axis 0, matching WiPT-ML's ``rolling_mean_fast``. Output has
    ``window - 1`` fewer rows per pass (``n_passes * (window - 1)`` total).
    """
    x = np.asarray(x, dtype=np.float32)
    for _ in range(n_passes):
        cumsum = np.cumsum(np.insert(x, 0, 0, axis=0), axis=0)
        x = (cumsum[window:] - cumsum[:-window]) / float(window)
    return x


def savitzky_golay(x: np.ndarray, window: int = 5, polyorder: int = 3) -> np.ndarray:
    """Savitzky-Golay smoothing applied along axis 0, per-column."""
    x = np.asarray(x, dtype=np.float32)
    if window % 2 == 0:
        window += 1
    window = max(window, polyorder + 1 + (polyorder % 2 == 0))
    if x.ndim == 1:
        return savgol_filter(x, window_length=min(window, len(x) if len(x) % 2 else len(x) - 1), polyorder=polyorder)
    out = np.zeros_like(x)
    win = min(window, x.shape[0] - (1 - x.shape[0] % 2))
    win = max(win, polyorder + 1 + ((polyorder + 1) % 2 == 0))
    if win % 2 == 0:
        win += 1
    win = min(win, x.shape[0] if x.shape[0] % 2 else x.shape[0] - 1)
    win = max(win, 3)
    for c in range(x.shape[1]):
        out[:, c] = savgol_filter(x[:, c], window_length=win, polyorder=min(polyorder, win - 1))
    return out


def min_max_normalize(x: np.ndarray, eps: float = 1e-8, axis=None):
    """Scale ``x`` to ``[0, 1]`` using ``(x - min) / (max - min)``. If
    ``axis`` is given, min/max are computed along that axis (e.g. per
    sample); otherwise a single global min/max is used."""
    x = np.asarray(x, dtype=np.float32)
    x_min = x.min(axis=axis, keepdims=axis is not None)
    x_max = x.max(axis=axis, keepdims=axis is not None)
    return (x - x_min) / (x_max - x_min + eps)


def butter_lowpass_coeffs(cutoff_hz: float, fs_hz: float, order: int = 4):
    nyq = 0.5 * fs_hz
    normal_cutoff = np.clip(cutoff_hz / nyq, 0.01, 0.99)
    return butter(order, normal_cutoff, btype="low", analog=False)


def butter_lowpass_filtfilt(x: np.ndarray, cutoff_hz: float, fs_hz: float, order: int = 4) -> np.ndarray:
    """Zero-phase Butterworth low-pass filtering, applied per-column for 2-D
    input, used as the anti-aliasing step before downsampling."""
    b, a = butter_lowpass_coeffs(cutoff_hz, fs_hz, order=order)
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        return filtfilt(b, a, x).astype(np.float32)
    out = np.zeros_like(x)
    for c in range(x.shape[1]):
        out[:, c] = filtfilt(b, a, x[:, c])
    return out.astype(np.float32)
