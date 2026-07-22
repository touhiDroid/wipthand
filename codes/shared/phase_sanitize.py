"""
CSI phase sanitization shared by SignFi and WiFine reconstructions.

Implements the linear-regression correction for Sampling Time Offset (STO) /
Sampling Frequency Offset (SFO) described in SignFi Section 3.1 (Eqs. 3-5):
for each CSI frame, fit ``Θ_k ≈ -2π f_δ (k-1) ξ - β`` across subcarriers and
subtract the estimated linear term so that residual phase captures multipath
structure rather than hardware clock drift. Phases are then unwrapped along
the time axis.
"""
from __future__ import annotations

import numpy as np

from .csi_features import drop_null_subcarriers, phase


def sanitize_phase_frame(phase_row: np.ndarray) -> np.ndarray:
    """Correct STO/SFO for a single frame of wrapped (or unwrapped) phases
    of shape ``(n_subcarriers,)`` by least-squares linear fit vs. subcarrier
    index, then return the residual phase."""
    k = np.arange(len(phase_row), dtype=np.float64)
    # Design matrix: [subcarrier_index, 1] for slope + intercept
    A = np.column_stack([k, np.ones_like(k)])
    try:
        coef, *_ = np.linalg.lstsq(A, phase_row.astype(np.float64), rcond=None)
    except np.linalg.LinAlgError:
        return phase_row.astype(np.float32)
    fitted = A @ coef
    return (phase_row.astype(np.float64) - fitted).astype(np.float32)


def sanitize_phase_matrix(csi_complex: np.ndarray, drop_nulls: bool = True) -> np.ndarray:
    """Apply per-frame STO/SFO correction then unwrap along time.

    Parameters
    ----------
    csi_complex : (n_frames, n_subcarriers) complex
    drop_nulls : if True, drop ESP32 null/guard subcarriers first.

    Returns
    -------
    (n_frames, n_usable_subcarriers) float32 sanitized+unwrapped phase.
    """
    raw = np.angle(csi_complex).astype(np.float64)
    if drop_nulls:
        raw = drop_null_subcarriers(raw)
    corrected = np.empty_like(raw, dtype=np.float32)
    for i in range(raw.shape[0]):
        corrected[i] = sanitize_phase_frame(raw[i])
    return np.unwrap(corrected.astype(np.float64), axis=0).astype(np.float32)


def temporal_phase_difference(phase_mat: np.ndarray) -> np.ndarray:
    """Frame-to-frame phase difference (WiFine-style phase-difference signal
    adapted to single-antenna ESP32 links that cannot form cross-antenna
    differences). Length is preserved by prepending a zero row."""
    diff = np.diff(phase_mat, axis=0)
    return np.vstack([np.zeros((1, phase_mat.shape[1]), dtype=np.float32),
                      diff.astype(np.float32)])
