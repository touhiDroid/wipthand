"""
Temporal majority voting over a sliding window of the most recent K
per-window ensemble predictions (clinical_wipthand.pdf Section III-D-6),
used to smooth transient misclassifications for both the real-time inference
demos and the offline evaluation of all four projects.
"""
from __future__ import annotations

import collections

import numpy as np


class MajorityVoter:
    """Streaming majority-vote buffer for real-time / online inference."""

    def __init__(self, window_len: int = 100):
        self.window_len = window_len
        self.buffer: collections.deque = collections.deque(maxlen=window_len)

    def reset(self):
        self.buffer.clear()

    def append(self, pred: int) -> int:
        self.buffer.append(pred)
        return self.vote()

    def vote(self) -> int | None:
        if not self.buffer:
            return None
        counts = collections.Counter(self.buffer)
        return counts.most_common(1)[0][0]


def sliding_majority_vote(preds: np.ndarray, window_len: int, n_classes: int) -> np.ndarray:
    """Vectorized offline equivalent of :class:`MajorityVoter`: for every
    position ``i`` in ``preds``, replaces it with the majority class among
    ``preds[max(0, i-window_len+1) : i+1]``. Positions before the window is
    filled use whatever history is available (matching the paper's warm-up
    behaviour during the first ~2.8s of a session).
    """
    preds = np.asarray(preds, dtype=np.int64)
    n = len(preds)
    out = np.empty(n, dtype=np.int64)
    for i in range(n):
        start = max(0, i - window_len + 1)
        window = preds[start:i + 1]
        counts = np.bincount(window, minlength=n_classes)
        out[i] = int(np.argmax(counts))
    return out
