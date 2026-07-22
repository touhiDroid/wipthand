"""
Multi-session raw CSI loading and concatenation.

Uses the same repetition-aware 60/20/20 split as
``WiPT-ML/core/preprocess.py::split`` (via :func:`shared.data_loading.split_by_repetition`)
independently inside every train/internal-val session, then concatenates the
resulting train / val / test frame matrices across the 16 training folders.

Held-out external and clinical sessions are loaded with *all* interested-class
frames placed in the ``test`` bucket (no train/val leakage).
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .config import TEST_SPLIT, VAL_SPLIT, resolve_csi_csv
from .data_loading import (
    annotate_csi,
    dataframe_to_complex_matrix,
    load_link_dataset,
    load_raw,
    select_interested_classes,
)


RawSplit = Dict[str, Tuple[np.ndarray, np.ndarray]]  # split -> (X_complex, y)


def load_link_eval_only(data_dir: str | Path, link_name: str, ann_file: str = "annotations.csv") -> RawSplit:
    """Load one link and put every interested-class frame into ``test``
    (empty train/val). Used for external / clinical cohort evaluation."""
    data_dir = Path(data_dir)
    csi_df, ann_df = load_raw(resolve_csi_csv(data_dir, link_name), data_dir / ann_file)
    labeled = select_interested_classes(annotate_csi(csi_df, ann_df))
    empty_x = np.zeros((0, 64), dtype=np.complex64)
    empty_y = np.asarray([], dtype=object)
    if len(labeled) == 0:
        return {"train": (empty_x, empty_y), "val": (empty_x, empty_y), "test": (empty_x, empty_y)}
    X = dataframe_to_complex_matrix(labeled)
    y = labeled["current_action"].to_numpy()
    return {"train": (empty_x, empty_y), "val": (empty_x, empty_y), "test": (X, y)}


def _concat_xy(parts: List[Tuple[np.ndarray, np.ndarray]]) -> Tuple[np.ndarray, np.ndarray]:
    xs = [x for x, y in parts if len(y) > 0]
    ys = [np.asarray(y) for x, y in parts if len(y) > 0]
    if not xs:
        return np.zeros((0, 64), dtype=np.complex64), np.asarray([], dtype=object)
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)


def concat_train_sessions(
    session_dirs: Sequence[Path],
    link_name: str,
    val_portion: float = VAL_SPLIT,
    test_portion: float = TEST_SPLIT,
) -> RawSplit:
    """Per-session 60/20/20 repetition split, then concatenate across sessions.

    Returns ``{"train": (X,y), "val": (X,y), "test": (X,y)}`` of complex CSI.
    The concatenated ``test`` split is the paper's *Internal Validation*
    holdout (20% of repetitions from each of the 16 train sessions).
    """
    buckets = {"train": [], "val": [], "test": []}
    for d in session_dirs:
        print(f"  loading [{link_name}] {Path(d).name} ...")
        raw = load_link_dataset(d, link_name, val_portion=val_portion, test_portion=test_portion)
        for split in buckets:
            buckets[split].append(raw[split])
    return {split: _concat_xy(parts) for split, parts in buckets.items()}


def load_eval_session(session_dir: Path, link_name: str) -> RawSplit:
    print(f"  loading-eval [{link_name}] {session_dir.name} ...")
    return load_link_eval_only(session_dir, link_name)
