"""
DTW-based candidate alignment (clinical_wipthand.pdf Section III-D-3,
Eqs. 5-6): picks the resampling offset whose 1-D projection best aligns with
the fast reference signal ``Sg``, then linearly interpolates the winner to a
fixed length of ``MODEL_INPUT_LEN`` frames.

Uses ``dtaidistance``'s C-accelerated, Sakoe-Chiba-banded DTW instead of the
pure-Python ``fastdtw`` package: both compute the same windowed dynamic-time-
-warping alignment, but ``dtaidistance`` is ~1000x faster for the short
(<=200-frame) windows used here, which is what makes running this pipeline
over the full recording session (thousands of windows x multiple candidates
each) tractable on a CPU.
"""
from __future__ import annotations

import numpy as np
from dtaidistance import dtw as _dtaidtw

from .config import MODEL_INPUT_LEN, SAKOE_CHIBA_RADIUS
from .scaling import project_1d


def dtw_alignment_weight(template_1d: np.ndarray, candidate_1d: np.ndarray,
                          radius: int = SAKOE_CHIBA_RADIUS) -> float:
    """``walign = 1 / (1 + cost_norm)`` where ``cost_norm = d_DTW / L_path``
    (Eqs. 5-6). ``L_path`` (the warping path length) is approximated as
    ``max(len(template), len(candidate))`` for speed, which is a standard
    lower-bound estimate for the true DTW warping-path length."""
    if len(candidate_1d) < 2 or len(template_1d) < 2:
        return 0.0
    a = np.ascontiguousarray(template_1d, dtype=np.double)
    b = np.ascontiguousarray(candidate_1d, dtype=np.double)
    distance = _dtaidtw.distance_fast(a, b, window=radius, use_pruning=False)
    path_len = max(1, len(a), len(b))
    cost_norm = distance / path_len
    return 1.0 / (1.0 + cost_norm)


def resample_to_length(window: np.ndarray, target_len: int = MODEL_INPUT_LEN) -> np.ndarray:
    """Linear interpolation of a ``(T, C)`` window to ``(target_len, C)``."""
    t_old = np.linspace(0.0, 1.0, num=len(window))
    t_new = np.linspace(0.0, 1.0, num=target_len)
    if window.ndim == 1:
        return np.interp(t_new, t_old, window).astype(np.float32)
    return np.stack(
        [np.interp(t_new, t_old, window[:, c]) for c in range(window.shape[1])], axis=1
    ).astype(np.float32)


def choose_best_candidate(candidates: list[np.ndarray], template_window: np.ndarray,
                           radius: int = SAKOE_CHIBA_RADIUS):
    """Selects the candidate (multi-channel window) with the highest DTW
    alignment weight against ``template_window`` (also multi-channel; both
    are projected to 1-D internally). Returns ``(best_candidate, best_idx,
    weights)``."""
    template_1d = project_1d(template_window)
    weights = [dtw_alignment_weight(template_1d, project_1d(c), radius=radius) for c in candidates]
    best_idx = int(np.argmax(weights))
    return candidates[best_idx], best_idx, weights
