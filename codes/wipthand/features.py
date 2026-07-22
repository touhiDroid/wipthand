"""
Per-frame features for the ACM Wi-PT-Hand DNN: 52-SC amplitudes -> Hampel ->
rolling mean -> PCA with **10** components (wipthand.pdf Sec. 3.4).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shared.csi_features import PCAReducer, amplitude, drop_null_subcarriers
from shared.data_loading import load_link_dataset
from shared.filters import hampel_filter, rolling_mean

from .config import HAMPEL_WINDOW, N_PC, ROLLING_PASSES, ROLLING_WINDOW


def _denoise(amp_mat: np.ndarray, labels):
    denoised = hampel_filter(amp_mat, window_size=HAMPEL_WINDOW)
    smoothed = rolling_mean(denoised, window=ROLLING_WINDOW, n_passes=ROLLING_PASSES)
    return smoothed, np.asarray(labels)[: len(smoothed)]


def _features_from_raw(raw: dict, link_name: str, artifacts_dir=None, pca=None):
    amp_by, lab_by = {}, {}
    for split in ("train", "val", "test"):
        complex_mat, labels = raw[split]
        if len(labels) == 0:
            amp_by[split] = np.zeros((0, 52), dtype=np.float32)
            lab_by[split] = np.asarray([], dtype=object)
            continue
        amp = drop_null_subcarriers(amplitude(complex_mat))
        amp_by[split], lab_by[split] = _denoise(amp, labels)

    if pca is None:
        pca = PCAReducer(n_components=N_PC)
        if len(amp_by["train"]) > 0:
            X_train = pca.fit_transform(amp_by["train"])
        else:
            X_train = amp_by["train"]
    else:
        X_train = pca.transform(amp_by["train"]) if len(amp_by["train"]) else amp_by["train"]

    out = {"train": (X_train, lab_by["train"])}
    for split in ("val", "test"):
        X = amp_by[split]
        out[split] = (pca.transform(X) if len(X) else X, lab_by[split])

    if artifacts_dir is not None:
        artifacts_dir = Path(artifacts_dir)
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        pca.save(artifacts_dir / f"pca_{link_name}.pkl")
    return out


def compute_link_frame_features(data_dir: str, link_name: str, artifacts_dir=None):
    return _features_from_raw(load_link_dataset(data_dir, link_name), link_name, artifacts_dir)


def compute_multi_session_features(session_dirs, link_name: str, artifacts_dir=None):
    from shared.multi_data import concat_train_sessions
    return _features_from_raw(concat_train_sessions(session_dirs, link_name), link_name, artifacts_dir)


def transform_session_features(session_dir, link_name: str, artifacts_dir):
    from shared.multi_data import load_eval_session
    pca = PCAReducer(n_components=N_PC).load(Path(artifacts_dir) / f"pca_{link_name}.pkl")
    return _features_from_raw(load_eval_session(Path(session_dir), link_name),
                               link_name, artifacts_dir=None, pca=pca)
