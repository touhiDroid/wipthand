"""
Raw CSI + annotation loading, cleaning, labeling and repetition-aware
train/val/test splitting.

This module is an independent re-implementation of the data-loading
conventions used by ``WiPT-ML/core/preprocess.py`` (same CSV column layout,
same annotation-propagation logic, same per-repetition stratified split), so
that every project in this ``codes`` folder consumes the
``40f_touhid_Sg_1Oct2025`` dataset identically. No code or file from the
``WiPT-ML`` folder is imported or modified.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

from .config import CLASS_NAMES, CSI_COLUMN_TITLES, TEST_SPLIT, VAL_SPLIT, resolve_csi_csv


def load_raw(csi_csv_path: str | Path, ann_csv_path: str | Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load a single link's raw CSI capture CSV and its shared annotations CSV."""
    csi_csv_path, ann_csv_path = str(csi_csv_path), str(ann_csv_path)

    annotation_df = pd.read_csv(ann_csv_path)
    csi_df = pd.read_csv(csi_csv_path, on_bad_lines="skip", low_memory=False)

    csi_df.columns = CSI_COLUMN_TITLES[: len(csi_df.columns)]
    csi_df = csi_df.dropna(subset=["timestamp"])
    return csi_df, annotation_df


def annotate_csi(csi_df: pd.DataFrame, annotation_df: pd.DataFrame) -> pd.DataFrame:
    """Attach the currently-active exercise label to every CSI frame based on
    the timestamped annotation events (label stays active until the next
    annotation event).

    Vectorized via ``np.searchsorted`` on the annotation timestamps; the
    resulting labels are identical to the sequential WiPT-ML ``annotate_csi``
    walk (each annotation's ``current_action`` remains active until the next
    annotation timestamp).
    """
    ann_ts = annotation_df["timestamp"].astype(str).to_numpy()
    # Sort annotation events just in case the CSV is not strictly ordered.
    order = np.argsort(ann_ts, kind="mergesort")
    ann_ts = ann_ts[order]
    ann_actions = annotation_df["current_action"].to_numpy()[order]

    csi_ts = csi_df["timestamp"].astype(str).to_numpy()
    # searchsorted: index of the rightmost annotation with ts <= csi_ts
    idx = np.searchsorted(ann_ts, csi_ts, side="right") - 1
    idx = np.clip(idx, 0, len(ann_actions) - 1)
    return pd.DataFrame({
        "timestamp": csi_ts,
        "current_action": ann_actions[idx],
        "csi_data": csi_df["CSI_DATA"].to_numpy(),
    })


def select_interested_classes(ann_csi_df: pd.DataFrame, class_names=CLASS_NAMES) -> pd.DataFrame:
    """Keep only frames whose action is one of the target exercise classes."""
    return ann_csi_df.loc[ann_csi_df["current_action"].isin(class_names)].reset_index(drop=True)


def split_by_repetition(
    labeled_df: pd.DataFrame,
    val_portion: float = VAL_SPLIT,
    test_portion: float = TEST_SPLIT,
    label_col: str = "current_action",
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split a labeled CSI dataframe into train/val/test by *repetition*
    (contiguous runs of the same label), so that entire exercise repetitions
    stay together in a single split - matching the 60/20/20 protocol
    described in the clinical_wipthand.pdf paper.
    """
    total_reps: dict[str, int] = {}
    prev_action = None
    for action in labeled_df[label_col]:
        if action != prev_action:
            total_reps[action] = total_reps.get(action, 0) + 1
            prev_action = action

    actions = labeled_df[label_col].to_numpy()
    n = len(actions)
    split_ids = np.empty(n, dtype=np.int8)  # 0=train, 1=val, 2=test
    curr_reps = {a: 0 for a in labeled_df[label_col].unique()}
    prev_action, current_split = None, 0

    for i, action in enumerate(actions):
        if action != prev_action:
            curr_reps[action] += 1
            prev_action = action
            n_total = total_reps[action]
            n_test = math.ceil(n_total * test_portion)
            n_val = math.ceil(n_total * val_portion)
            if curr_reps[action] <= n_test:
                current_split = 2
            elif curr_reps[action] <= n_test + n_val:
                current_split = 1
            else:
                current_split = 0
        split_ids[i] = current_split

    return (
        labeled_df.iloc[split_ids == 0].reset_index(drop=True),
        labeled_df.iloc[split_ids == 1].reset_index(drop=True),
        labeled_df.iloc[split_ids == 2].reset_index(drop=True),
    )


def parse_csi_complex(csi_str: str, n_subcarriers: int = 64) -> np.ndarray:
    """Parse a raw ``"[84 -64 4 0 ... ]"`` CSI_DATA string into a complex
    array of shape ``(n_subcarriers,)``. Each ESP32 CSI frame packs
    ``2 * n_subcarriers`` int16 values (interleaved real/imag per
    subcarrier); the leading and trailing few subcarriers are always-null
    guard bands that get dropped later by :func:`drop_null_subcarriers`.
    """
    s = str(csi_str).strip()
    if s.startswith("["):
        s = s[1:]
    if s.endswith("]"):
        s = s[:-1]
    vals = np.fromstring(s, sep=" ", dtype=np.float32)
    need = 2 * n_subcarriers
    if vals.size < need:
        vals = np.pad(vals, (0, need - vals.size))
    vals = vals[:need]
    return vals[0::2] + 1j * vals[1::2]


def dataframe_to_complex_matrix(df: pd.DataFrame, n_subcarriers: int = 64) -> np.ndarray:
    """Turn a ``csi_data`` column of raw strings into a
    ``(n_samples, n_subcarriers)`` complex64 matrix."""
    strings = df["csi_data"].to_numpy()
    out = np.empty((len(strings), n_subcarriers), dtype=np.complex64)
    for i, csi_str in enumerate(strings):
        try:
            out[i] = parse_csi_complex(csi_str, n_subcarriers)
        except Exception:
            out[i] = 0
    return out


def load_link_dataset(
    data_dir: str | Path,
    link_name: str,
    ann_file: str = "annotations.csv",
    val_portion: float = VAL_SPLIT,
    test_portion: float = TEST_SPLIT,
):
    """Full pipeline for one WiFi link: load -> annotate -> filter classes ->
    split by repetition -> parse raw CSI into complex subcarrier matrices.

    Returns a dict with keys ``train``, ``val``, ``test``, each mapping to a
    ``(complex_csi_matrix, label_series)`` tuple.
    """
    data_dir = Path(data_dir)
    csi_csv = resolve_csi_csv(data_dir, link_name)
    ann_csv = data_dir / ann_file

    csi_df, ann_df = load_raw(csi_csv, ann_csv)
    ann_csi_df = annotate_csi(csi_df, ann_df)
    labeled_df = select_interested_classes(ann_csi_df)
    train_df, val_df, test_df = split_by_repetition(labeled_df, val_portion, test_portion)

    out = {}
    for name, split_df in (("train", train_df), ("val", val_df), ("test", test_df)):
        if len(split_df) == 0:
            out[name] = (np.zeros((0, 64), dtype=np.complex64), pd.Series(dtype=object))
            continue
        complex_mat = dataframe_to_complex_matrix(split_df)
        out[name] = (complex_mat, split_df["current_action"].reset_index(drop=True))
    return out
