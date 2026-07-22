"""
WiFine CSI enhancement (Sec. 3.2) adapted to single-antenna ESP32 links:

1. Amplitude calibration via mean-calibration-on-sliding-window (MCW /
   Algorithm 2), using adjacent-subcarrier trend agreement.
2. Phase-difference via frame-to-frame sanitized-phase differences
   (temporal substitute for the multi-antenna phase difference of PSG /
   Algorithm 1, which is unavailable on 1x1 ESP32 links).
3. Cross-dimensional fusion via (linear) CCA of amp and phase views,
   approximating the KCCA mapping of Sec. 3.3 with a tractable fit on
   the training split.
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
from sklearn.cross_decomposition import CCA

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shared.csi_features import amplitude, drop_null_subcarriers
from shared.data_loading import load_link_dataset
from shared.filters import min_max_normalize
from shared.phase_sanitize import sanitize_phase_matrix, temporal_phase_difference

from .config import MCW_SUBCARRIER_WIN, N_CCA_COMPONENTS


def mean_calibrate_amplitude(amp: np.ndarray, win: int = MCW_SUBCARRIER_WIN) -> np.ndarray:
    """MCW-style amplitude calibration (WiFine Algorithm 2) for a single
    antenna: wherever ``win`` consecutive subcarriers share the same
    rising/falling trend across neighbouring frames, replace them with their
    local mean to suppress body-size / position-induced magnitude drift."""
    amp = np.asarray(amp, dtype=np.float32).copy()
    t, n_sub = amp.shape
    if t < 2 or n_sub < win:
        return amp

    # Per-frame binary trend across subcarriers: 1 if next subcarrier is higher
    trend = (amp[:, 1:] > amp[:, :-1]).astype(np.int8)  # (T, n_sub-1)

    out = amp.copy()
    for j in range(0, n_sub - win + 1):
        # Agreeing trends within the window for this frame vs previous frame
        block = trend[:, j:j + win - 1]
        if block.shape[1] == 0:
            continue
        # Frames where the trend pattern equals that of the previous frame
        same = np.ones(t, dtype=bool)
        same[0] = False
        same[1:] = np.all(block[1:] == block[:-1], axis=1)
        if not np.any(same):
            continue
        local = amp[same][:, j:j + win]
        means = local.mean(axis=1, keepdims=True)
        out[same, j:j + win] = means
    return out


def _fit_cca(amp_train: np.ndarray, phase_train: np.ndarray, n_comp: int,
              max_fit_rows: int = 8000, seed: int = 42):
    """Fit CCA; subsample long recordings so the O(n) CCA fit stays tractable
    on the ~200k-frame ESP32 sessions without changing the projection rank."""
    n_comp = min(n_comp, amp_train.shape[1], phase_train.shape[1],
                 max(1, amp_train.shape[0] // 4))
    if len(amp_train) > max_fit_rows:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(amp_train), size=max_fit_rows, replace=False)
        amp_fit, phase_fit = amp_train[idx], phase_train[idx]
    else:
        amp_fit, phase_fit = amp_train, phase_train
    cca = CCA(n_components=n_comp, max_iter=500)
    cca.fit(amp_fit, phase_fit)
    return cca


def _fuse(cca: CCA, amp: np.ndarray, phase: np.ndarray) -> np.ndarray:
    if len(amp) == 0:
        return np.zeros((0, 2 * cca.n_components), dtype=np.float32)
    u, v = cca.transform(amp, phase)
    return np.hstack([u, v]).astype(np.float32)


def compute_link_frame_features(data_dir: str, link_name: str,
                                 artifacts_dir: str | Path | None = None):
    """Return ``{split: (X, y)}`` with fused CCA features of shape
    ``(n_frames, 2 * N_CCA_COMPONENTS)``."""
    raw = load_link_dataset(data_dir, link_name)

    amp_by, ph_by, lab_by = {}, {}, {}
    for split in ("train", "val", "test"):
        complex_mat, labels = raw[split]
        if len(labels) == 0:
            amp_by[split] = np.zeros((0, 52), dtype=np.float32)
            ph_by[split] = np.zeros((0, 52), dtype=np.float32)
            lab_by[split] = np.asarray([], dtype=object)
            continue
        amp = drop_null_subcarriers(amplitude(complex_mat))
        amp = mean_calibrate_amplitude(amp)
        amp = min_max_normalize(amp, axis=0)
        ph = sanitize_phase_matrix(complex_mat, drop_nulls=True)
        ph = temporal_phase_difference(ph)
        ph = min_max_normalize(ph, axis=0)
        n = min(len(amp), len(ph), len(labels))
        amp_by[split] = amp[:n]
        ph_by[split] = ph[:n]
        lab_by[split] = np.asarray(labels)[:n]

    cca = _fit_cca(amp_by["train"], ph_by["train"], N_CCA_COMPONENTS)
    out = {}
    for split in ("train", "val", "test"):
        out[split] = (_fuse(cca, amp_by[split], ph_by[split]), lab_by[split])

    if artifacts_dir is not None:
        artifacts_dir = Path(artifacts_dir)
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        with open(artifacts_dir / f"cca_{link_name}.pkl", "wb") as fh:
            pickle.dump(cca, fh)
    return out


def _amp_phase_from_raw(raw: dict):
    amp_by, ph_by, lab_by = {}, {}, {}
    for split in ("train", "val", "test"):
        complex_mat, labels = raw[split]
        if len(labels) == 0:
            amp_by[split] = np.zeros((0, 52), dtype=np.float32)
            ph_by[split] = np.zeros((0, 52), dtype=np.float32)
            lab_by[split] = np.asarray([], dtype=object)
            continue
        amp = drop_null_subcarriers(amplitude(complex_mat))
        amp = mean_calibrate_amplitude(amp)
        amp = min_max_normalize(amp, axis=0)
        ph = sanitize_phase_matrix(complex_mat, drop_nulls=True)
        ph = temporal_phase_difference(ph)
        ph = min_max_normalize(ph, axis=0)
        n = min(len(amp), len(ph), len(labels))
        amp_by[split], ph_by[split] = amp[:n], ph[:n]
        lab_by[split] = np.asarray(labels)[:n]
    return amp_by, ph_by, lab_by


def compute_multi_session_features(session_dirs, link_name: str, artifacts_dir=None):
    from shared.multi_data import concat_train_sessions
    raw = concat_train_sessions(session_dirs, link_name)
    amp_by, ph_by, lab_by = _amp_phase_from_raw(raw)
    cca = _fit_cca(amp_by["train"], ph_by["train"], N_CCA_COMPONENTS)
    out = {s: (_fuse(cca, amp_by[s], ph_by[s]), lab_by[s]) for s in ("train", "val", "test")}
    if artifacts_dir is not None:
        artifacts_dir = Path(artifacts_dir)
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        with open(artifacts_dir / f"cca_{link_name}.pkl", "wb") as fh:
            pickle.dump(cca, fh)
    return out


def transform_session_features(session_dir, link_name: str, artifacts_dir):
    from shared.multi_data import load_eval_session
    raw = load_eval_session(Path(session_dir), link_name)
    amp_by, ph_by, lab_by = _amp_phase_from_raw(raw)
    with open(Path(artifacts_dir) / f"cca_{link_name}.pkl", "rb") as fh:
        cca = pickle.load(fh)
    return {s: (_fuse(cca, amp_by[s], ph_by[s]), lab_by[s]) for s in ("train", "val", "test")}
