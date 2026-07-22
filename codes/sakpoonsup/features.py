"""
Sakpoonsup preprocessing (Sec. 3.2.1 / Figs. 9-11): amplitude-only pipeline
with high-energy subcarrier selection, min-max normalization, Hampel outlier
rejection and Savitzky-Golay smoothing.
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shared.csi_features import amplitude, drop_null_subcarriers
from shared.data_loading import load_link_dataset
from shared.filters import hampel_filter, min_max_normalize, savitzky_golay

from .config import (HAMPEL_NSIGMAS, HAMPEL_WINDOW, HIGH_ENERGY_FRACTION,
                      SAVGOL_POLY, SAVGOL_WINDOW)


def select_high_energy_subcarriers(amp_train: np.ndarray,
                                    fraction: float = HIGH_ENERGY_FRACTION) -> np.ndarray:
    """Return column indices of the top-``fraction`` subcarriers by mean
    amplitude on the training split (Sakpoonsup Sec. 3.2.1)."""
    means = amp_train.mean(axis=0)
    n_keep = max(1, int(round(amp_train.shape[1] * fraction)))
    return np.argsort(means)[-n_keep:]


def _preprocess(amp: np.ndarray, keep_idx: np.ndarray) -> np.ndarray:
    x = amp[:, keep_idx]
    x = min_max_normalize(x)  # global [0,1] over the matrix
    x = hampel_filter(x, window_size=HAMPEL_WINDOW, n_sigmas=HAMPEL_NSIGMAS)
    x = savitzky_golay(x, window=SAVGOL_WINDOW, polyorder=SAVGOL_POLY)
    return x.astype(np.float32)


def compute_link_frame_features(data_dir: str, link_name: str,
                                 artifacts_dir: str | Path | None = None):
    """Return ``{split: (X, y)}`` with ``X`` of shape
    ``(n_frames, n_kept_subcarriers)`` (amplitude image rows)."""
    raw = load_link_dataset(data_dir, link_name)

    amp_by, lab_by = {}, {}
    for split in ("train", "val", "test"):
        complex_mat, labels = raw[split]
        if len(labels) == 0:
            amp_by[split] = np.zeros((0, 52), dtype=np.float32)
            lab_by[split] = np.asarray([], dtype=object)
            continue
        amp = drop_null_subcarriers(amplitude(complex_mat))
        n = min(len(amp), len(labels))
        amp_by[split] = amp[:n]
        lab_by[split] = np.asarray(labels)[:n]

    keep_idx = select_high_energy_subcarriers(amp_by["train"])
    out = {}
    for split in ("train", "val", "test"):
        if len(amp_by[split]) == 0:
            out[split] = (np.zeros((0, len(keep_idx)), dtype=np.float32), lab_by[split])
        else:
            out[split] = (_preprocess(amp_by[split], keep_idx), lab_by[split])

    if artifacts_dir is not None:
        artifacts_dir = Path(artifacts_dir)
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        with open(artifacts_dir / f"keep_idx_{link_name}.pkl", "wb") as fh:
            pickle.dump(keep_idx, fh)
    return out


def _amp_from_raw(raw: dict):
    amp_by, lab_by = {}, {}
    for split in ("train", "val", "test"):
        complex_mat, labels = raw[split]
        if len(labels) == 0:
            amp_by[split] = np.zeros((0, 52), dtype=np.float32)
            lab_by[split] = np.asarray([], dtype=object)
            continue
        amp = drop_null_subcarriers(amplitude(complex_mat))
        n = min(len(amp), len(labels))
        amp_by[split] = amp[:n]
        lab_by[split] = np.asarray(labels)[:n]
    return amp_by, lab_by


def compute_multi_session_features(session_dirs, link_name: str, artifacts_dir=None):
    from shared.multi_data import concat_train_sessions
    raw = concat_train_sessions(session_dirs, link_name)
    amp_by, lab_by = _amp_from_raw(raw)
    keep_idx = select_high_energy_subcarriers(amp_by["train"])
    out = {}
    for split in ("train", "val", "test"):
        if len(amp_by[split]) == 0:
            out[split] = (np.zeros((0, len(keep_idx)), dtype=np.float32), lab_by[split])
        else:
            out[split] = (_preprocess(amp_by[split], keep_idx), lab_by[split])
    if artifacts_dir is not None:
        artifacts_dir = Path(artifacts_dir)
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        with open(artifacts_dir / f"keep_idx_{link_name}.pkl", "wb") as fh:
            pickle.dump(keep_idx, fh)
    return out


def transform_session_features(session_dir, link_name: str, artifacts_dir):
    from shared.multi_data import load_eval_session
    raw = load_eval_session(Path(session_dir), link_name)
    amp_by, lab_by = _amp_from_raw(raw)
    with open(Path(artifacts_dir) / f"keep_idx_{link_name}.pkl", "rb") as fh:
        keep_idx = pickle.load(fh)
    out = {}
    for split in ("train", "val", "test"):
        if len(amp_by[split]) == 0:
            out[split] = (np.zeros((0, len(keep_idx)), dtype=np.float32), lab_by[split])
        else:
            out[split] = (_preprocess(amp_by[split], keep_idx), lab_by[split])
    return out
