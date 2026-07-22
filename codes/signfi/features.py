"""
Per-frame SignFi features: usable-subcarrier amplitude concatenated with
STO/SFO-sanitized unwrapped phase (SignFi Sec. 3.1).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shared.csi_features import amplitude, drop_null_subcarriers
from shared.data_loading import load_link_dataset
from shared.phase_sanitize import sanitize_phase_matrix


def compute_link_frame_features(data_dir: str, link_name: str):
    """Return ``{split: (X, y)}`` where ``X`` has shape
    ``(n_frames, n_subcarriers, 2)`` with channel 0 = amplitude and
    channel 1 = sanitized phase."""
    raw = load_link_dataset(data_dir, link_name)
    out = {}
    for split in ("train", "val", "test"):
        complex_mat, labels = raw[split]
        if len(labels) == 0:
            out[split] = (np.zeros((0, 52, 2), dtype=np.float32), np.asarray([], dtype=object))
            continue
        amp = drop_null_subcarriers(amplitude(complex_mat))
        ph = sanitize_phase_matrix(complex_mat, drop_nulls=True)
        n = min(len(amp), len(ph), len(labels))
        X = np.stack([amp[:n], ph[:n]], axis=-1).astype(np.float32)
        out[split] = (X, np.asarray(labels)[:n])
    return out


def _features_from_raw(raw: dict):
    out = {}
    for split in ("train", "val", "test"):
        complex_mat, labels = raw[split]
        if len(labels) == 0:
            out[split] = (np.zeros((0, 52, 2), dtype=np.float32), np.asarray([], dtype=object))
            continue
        amp = drop_null_subcarriers(amplitude(complex_mat))
        ph = sanitize_phase_matrix(complex_mat, drop_nulls=True)
        n = min(len(amp), len(ph), len(labels))
        X = np.stack([amp[:n], ph[:n]], axis=-1).astype(np.float32)
        out[split] = (X, np.asarray(labels)[:n])
    return out


def compute_multi_session_features(session_dirs, link_name: str, artifacts_dir=None):
    from shared.multi_data import concat_train_sessions
    return _features_from_raw(concat_train_sessions(session_dirs, link_name))


def transform_session_features(session_dir, link_name: str, artifacts_dir=None):
    from pathlib import Path
    from shared.multi_data import load_eval_session
    return _features_from_raw(load_eval_session(Path(session_dir), link_name))
