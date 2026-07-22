"""
Per-frame feature extraction for one WiFi link (clinical_wipthand.pdf
Section III-D-1): 52 usable-subcarrier amplitudes -> Hampel filter -> rolling
mean (W=10, 2 passes) -> PCA (32 components, fit on train / applied to
val+test).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # allow `import shared`

from shared.csi_features import PCAReducer, amplitude, drop_null_subcarriers
from shared.data_loading import load_link_dataset
from shared.filters import hampel_filter, rolling_mean

from .config import HAMPEL_WINDOW, N_PC, ROLLING_PASSES, ROLLING_WINDOW


def _denoise_and_truncate_labels(amp_mat: np.ndarray, labels, no_hampel: bool = False):
    """Hampel-filter + rolling-mean-smooth an amplitude matrix, then
    front-align the labels to the (shorter) smoothed output length."""
    denoised = amp_mat if no_hampel else hampel_filter(amp_mat, window_size=HAMPEL_WINDOW)
    smoothed = rolling_mean(denoised, window=ROLLING_WINDOW, n_passes=ROLLING_PASSES)
    aligned_labels = np.asarray(labels)[: len(smoothed)]
    return smoothed, aligned_labels


def compute_link_frame_features(data_dir: str, link_name: str, artifacts_dir: str | Path | None = None,
                                 no_hampel: bool = False, no_pca: bool = False):
    """Load raw CSI for ``link_name``, and produce per-frame
    ``(n_frames, N_PC)`` feature matrices + aligned label arrays for the
    train/val/test splits.

    ``no_hampel``/``no_pca`` reproduce the "No Hampel" / "No PCA" ablations
    of Table II in clinical_wipthand.pdf.
    """
    raw = load_link_dataset(data_dir, link_name)

    amp_by_split = {}
    labels_by_split = {}
    for split in ("train", "val", "test"):
        complex_mat, labels = raw[split]
        if len(labels) == 0:
            amp_by_split[split] = np.zeros((0, N_PC), dtype=np.float32)
            labels_by_split[split] = np.asarray([], dtype=object)
            continue
        amp = amplitude(complex_mat)
        amp = drop_null_subcarriers(amp)  # (n_frames, 52)
        smoothed, aligned_labels = _denoise_and_truncate_labels(amp, labels, no_hampel=no_hampel)
        amp_by_split[split] = smoothed
        labels_by_split[split] = aligned_labels

    if no_pca:
        return {split: (amp_by_split[split], labels_by_split[split]) for split in ("train", "val", "test")}

    pca = PCAReducer(n_components=N_PC)
    out = {}
    if len(amp_by_split["train"]) > 0:
        X_train_pca = pca.fit_transform(amp_by_split["train"])
    else:
        X_train_pca = amp_by_split["train"]
    out["train"] = (X_train_pca, labels_by_split["train"])

    for split in ("val", "test"):
        X = amp_by_split[split]
        X_pca = pca.transform(X) if len(X) > 0 else X
        out[split] = (X_pca, labels_by_split[split])

    if artifacts_dir is not None:
        artifacts_dir = Path(artifacts_dir)
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        pca.save(artifacts_dir / f"pca_{link_name}.pkl")

    return out


def _features_from_raw(raw: dict, link_name: str, artifacts_dir=None,
                        no_hampel: bool = False, no_pca: bool = False, pca=None):
    """Shared body used by single- and multi-session entry points."""
    amp_by_split, labels_by_split = {}, {}
    for split in ("train", "val", "test"):
        complex_mat, labels = raw[split]
        if len(labels) == 0:
            amp_by_split[split] = np.zeros((0, 52), dtype=np.float32)
            labels_by_split[split] = np.asarray([], dtype=object)
            continue
        amp = drop_null_subcarriers(amplitude(complex_mat))
        smoothed, aligned_labels = _denoise_and_truncate_labels(amp, labels, no_hampel=no_hampel)
        amp_by_split[split] = smoothed
        labels_by_split[split] = aligned_labels

    if no_pca:
        return {s: (amp_by_split[s], labels_by_split[s]) for s in ("train", "val", "test")}

    if pca is None:
        pca = PCAReducer(n_components=N_PC)
        if len(amp_by_split["train"]) > 0:
            X_train = pca.fit_transform(amp_by_split["train"])
        else:
            X_train = amp_by_split["train"]
    else:
        X_train = pca.transform(amp_by_split["train"]) if len(amp_by_split["train"]) else amp_by_split["train"]

    out = {"train": (X_train, labels_by_split["train"])}
    for split in ("val", "test"):
        X = amp_by_split[split]
        out[split] = (pca.transform(X) if len(X) else X, labels_by_split[split])

    if artifacts_dir is not None:
        artifacts_dir = Path(artifacts_dir)
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        pca.save(artifacts_dir / f"pca_{link_name}.pkl")
    return out


def compute_multi_session_features(session_dirs, link_name: str, artifacts_dir=None,
                                    no_hampel: bool = False, no_pca: bool = False):
    """Fit PCA on the concatenated 16-session train split."""
    from shared.multi_data import concat_train_sessions
    raw = concat_train_sessions(session_dirs, link_name)
    return _features_from_raw(raw, link_name, artifacts_dir, no_hampel, no_pca)


def transform_session_features(session_dir, link_name: str, artifacts_dir,
                                no_hampel: bool = False, no_pca: bool = False):
    """Apply a previously-fit PCA to one held-out session (all frames as test)."""
    from shared.multi_data import load_eval_session
    raw = load_eval_session(Path(session_dir), link_name)
    pca = None
    if not no_pca:
        pca = PCAReducer(n_components=N_PC).load(Path(artifacts_dir) / f"pca_{link_name}.pkl")
    return _features_from_raw(raw, link_name, artifacts_dir=None, no_hampel=no_hampel,
                               no_pca=no_pca, pca=pca)
