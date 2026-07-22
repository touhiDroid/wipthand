#!/usr/bin/env python3
"""Replay the test split through a trained Sakpoonsup run."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared.config import CLASS_NAMES, LABEL_TO_ID, LINK_NAMES, NUM_CLASSES
from shared.ensemble import ValidationWeightedEnsemble
from shared.metrics import classification_metrics
from shared.voting import MajorityVoter

from .config import VOTING_WINDOW, WINDOW_SIZE
from .features import compute_link_frame_features


def main():
    parser = argparse.ArgumentParser(description="Sakpoonsup inference demo.")
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--run_dir", required=True)
    parser.add_argument("--stride", type=int, default=30)
    parser.add_argument("--voting_window", type=int, default=VOTING_WINDOW)
    parser.add_argument("--max_windows", type=int, default=300)
    args = parser.parse_args()

    from tensorflow.keras.models import load_model

    run_dir = Path(args.run_dir)
    models = {link: load_model(str(run_dir / "models" / f"{link}_model.keras")) for link in LINK_NAMES}
    ensemble = ValidationWeightedEnsemble.load(run_dir / "models" / "ensemble.pkl")

    frames, y_ref = {}, None
    for link in LINK_NAMES:
        X, y = compute_link_frame_features(args.data_dir, link,
                                            artifacts_dir=run_dir / "artifacts_infer")["test"]
        frames[link] = X
        if y_ref is None or len(y) < len(y_ref):
            y_ref = y

    n_frames = min(len(frames[l]) for l in LINK_NAMES)
    n_win = (n_frames - WINDOW_SIZE) // args.stride
    if args.max_windows:
        n_win = min(n_win, args.max_windows)

    voter = MajorityVoter(args.voting_window)
    preds, truths, lats = [], [], []
    for w in range(n_win):
        s, e = w * args.stride, w * args.stride + WINDOW_SIZE
        t0 = time.perf_counter()
        probs = {link: models[link].predict(frames[link][s:e][None, ..., None], verbose=0)
                 for link in LINK_NAMES}
        pred = int(ensemble.predict(probs, LINK_NAMES)[0])
        voted = voter.append(pred)
        lats.append((time.perf_counter() - t0) * 1000.0)
        preds.append(voted)
        truths.append(LABEL_TO_ID.get(y_ref[min(e - 1, len(y_ref) - 1)], -1))

    valid = [i for i, t in enumerate(truths) if t >= 0]
    m = classification_metrics([truths[i] for i in valid], [preds[i] for i in valid], NUM_CLASSES)
    print(f"Windows={n_win}  mean_latency={np.mean(lats):.2f} ms  "
          f"acc={m['accuracy']:.4f}  f1={m['f1_macro']:.4f}")
    print("Classes:", CLASS_NAMES)


if __name__ == "__main__":
    main()
