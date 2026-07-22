"""
Stateful ``window_fn`` combining sliding-window slicing + drop-frame
augmentation (train only) with speed-invariant downsampling + DTW alignment,
matching the ordering of the processing pipeline in Fig. 2a of
clinical_wipthand.pdf.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared.windowing import window_slice

from .config import (DROP_FRAMES, MODEL_INPUT_LEN, N_AUGS_TRAIN, RAW_WINDOW_SIZE,
                      SAKOE_CHIBA_RADIUS, WINDOW_STRIDE_EVAL, WINDOW_STRIDE_TRAIN)
from .dtw import choose_best_candidate, resample_to_length
from .scaling import (anti_alias_filter, compute_resampling_factor, count_local_optima,
                       generate_offset_candidates, project_1d)


class SpeedInvariantWindowFn:
    """One instance per WiFi link. Call order per link is train -> val ->
    test (enforced by ``shared.experiment.run_experiment``); the fastest
    training window is cached as the reference signal ``Sg`` the first time
    the instance is called, then reused for every subsequent split.

    Supported ablation flags (mirroring Table II of clinical_wipthand.pdf):
        no_aug   - disable drop-frame training augmentation
        no_ds    - force Rs=1 (disable speed-invariant downsampling)
        no_dtw   - skip DTW candidate selection (always take offset 0)
        diff_sg  - use the *slowest* window (instead of the fastest) as Sg
    """

    def __init__(self, ablation: dict | None = None, seed: int | None = None,
                 stride_train: int = WINDOW_STRIDE_TRAIN, stride_eval: int = WINDOW_STRIDE_EVAL):
        self.ablation = ablation or {}
        self.templates: dict[str, np.ndarray] = {}
        self.o_fast: dict[str, float] = {}
        self.seed = seed
        self.stride_train = stride_train
        self.stride_eval = stride_eval

    def _raw_windows(self, X, y, split):
        is_train = split == "train" and not self.ablation.get("no_aug")
        n_augs = N_AUGS_TRAIN if is_train else 0
        drop_frames = DROP_FRAMES if is_train else 0
        stride = self.stride_train if split == "train" else self.stride_eval
        if is_train:
            return window_slice(X, y, window_size=RAW_WINDOW_SIZE, stride=stride,
                                 drop_frames=drop_frames, n_augs=max(n_augs, 1), seed=self.seed)
        # Val/test: contiguous MODEL_INPUT_LEN windows (no random drop-frame).
        return window_slice(X, y, window_size=MODEL_INPUT_LEN, stride=stride,
                             drop_frames=0, n_augs=1, seed=self.seed)

    def _pick_template(self, windows: np.ndarray, link: str):
        counts = [count_local_optima(project_1d(w)) for w in windows]
        idx = int(np.argmin(counts)) if self.ablation.get("diff_sg") else int(np.argmax(counts))
        self.templates[link] = windows[idx]
        self.o_fast[link] = max(counts[idx], 1)

    def _scale_one(self, window: np.ndarray, link: str) -> np.ndarray:
        o_c = max(count_local_optima(project_1d(window)), 1)
        rs = 1 if self.ablation.get("no_ds") else compute_resampling_factor(self.o_fast[link], o_c)
        filtered = anti_alias_filter(window, rs)
        candidates = generate_offset_candidates(filtered, rs)
        if self.ablation.get("no_dtw") or len(candidates) == 1:
            best = candidates[0]
        else:
            best, _, _ = choose_best_candidate(candidates, self.templates[link], radius=SAKOE_CHIBA_RADIUS)
        return resample_to_length(best, MODEL_INPUT_LEN)

    def __call__(self, X: np.ndarray, y: np.ndarray, split: str, link: str):
        windows, labels = self._raw_windows(X, y, split)
        if link not in self.templates:
            self._pick_template(windows, link)
        scaled = np.stack([self._scale_one(w, link) for w in windows], axis=0).astype(np.float32)
        return scaled, labels
