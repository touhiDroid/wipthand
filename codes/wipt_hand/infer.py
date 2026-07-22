#!/usr/bin/env python3
"""
Real-time-style inference demo for a trained wipt_hand model: replays the
test split of every WiFi link frame-by-frame through a sliding
MODEL_INPUT_LEN buffer, applies the speed-invariant DTW scaling with the
reference signal ``Sg`` learned at train time, fuses per-link CNN outputs
with the validation-weighted ensemble, and reports the end-to-end per-window
latency plus the temporally majority-voted running prediction - mirroring
Section III-D-6/IV-D of clinical_wipthand.pdf.

Usage
-----
python infer.py --data_dir ../WiPT-ML/data/40f_touhid_Sg_1Oct2025 --run_dir ./runs/base
"""
from __future__ import annotations

import argparse
import pickle
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared.config import CLASS_NAMES, LABEL_TO_ID, LINK_NAMES, NUM_CLASSES
from shared.ensemble import ValidationWeightedEnsemble
from shared.metrics import classification_metrics
from shared.voting import MajorityVoter

from .config import MODEL_INPUT_LEN, SAKOE_CHIBA_RADIUS, VOTING_WINDOW
from .dtw import choose_best_candidate, resample_to_length
from .features import compute_link_frame_features
from .scaling import anti_alias_filter, compute_resampling_factor, count_local_optima, \
    generate_offset_candidates, project_1d


def load_artifacts(run_dir: Path):
    from tensorflow.keras.models import load_model

    models = {link: load_model(str(run_dir / "models" / f"{link}_model.keras")) for link in LINK_NAMES}
    ensemble = ValidationWeightedEnsemble.load(run_dir / "models" / "ensemble.pkl")
    with open(run_dir / "artifacts" / "dtw_templates.pkl", "rb") as fh:
        dtw_state = pickle.load(fh)
    return models, ensemble, dtw_state


def scale_window(window: np.ndarray, template: np.ndarray, o_fast: float) -> np.ndarray:
    o_c = max(count_local_optima(project_1d(window)), 1)
    rs = compute_resampling_factor(o_fast, o_c)
    filtered = anti_alias_filter(window, rs)
    candidates = generate_offset_candidates(filtered, rs)
    best = candidates[0] if len(candidates) == 1 else choose_best_candidate(candidates, template,
                                                                              radius=SAKOE_CHIBA_RADIUS)[0]
    return resample_to_length(best, MODEL_INPUT_LEN)


def main():
    parser = argparse.ArgumentParser(description="Simulated real-time inference for wipt_hand.")
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--run_dir", required=True, help="Directory produced by train.py (contains models/, artifacts/)")
    parser.add_argument("--stride", type=int, default=10, help="Frame stride between successive live windows")
    parser.add_argument("--voting_window", type=int, default=VOTING_WINDOW)
    parser.add_argument("--max_windows", type=int, default=300, help="Cap number of simulated windows (0 = no cap)")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    models, ensemble, dtw_state = load_artifacts(run_dir)
    templates, o_fast = dtw_state["templates"], dtw_state["o_fast"]

    per_link_frames = {}
    y_ref = None
    for link in LINK_NAMES:
        feats = compute_link_frame_features(args.data_dir, link, artifacts_dir=run_dir / "artifacts_infer",
                                              no_hampel=dtw_state["ablation"].get("no_hampel", False),
                                              no_pca=dtw_state["ablation"].get("no_pca", False))
        X_test, y_test = feats["test"]
        per_link_frames[link] = X_test
        if y_ref is None or len(y_test) < len(y_ref):
            y_ref = y_test

    n_frames = min(len(per_link_frames[link]) for link in LINK_NAMES)
    voter = MajorityVoter(window_len=args.voting_window)

    latencies_ms, preds, truths = [], [], []
    n_windows = (n_frames - MODEL_INPUT_LEN) // args.stride
    if args.max_windows:
        n_windows = min(n_windows, args.max_windows)

    print(f"Simulating {n_windows} live windows (stride={args.stride} frames) ...")
    for w in range(n_windows):
        start = w * args.stride
        end = start + MODEL_INPUT_LEN
        t0 = time.perf_counter()

        link_probs = {}
        for link in LINK_NAMES:
            raw_window = per_link_frames[link][start:end]
            scaled = scale_window(raw_window, templates[link], o_fast[link])
            link_probs[link] = models[link].predict(scaled[None, ...], verbose=0)

        ens_pred = int(ensemble.predict(link_probs, LINK_NAMES)[0])
        voted_pred = voter.append(ens_pred)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        latencies_ms.append(latency_ms)
        preds.append(voted_pred)
        # ground truth = majority label observed within this frame window
        label_str = y_ref[min(end - 1, len(y_ref) - 1)]
        truths.append(LABEL_TO_ID[label_str] if label_str in LABEL_TO_ID else -1)

        if w % 25 == 0:
            print(f"  window {w:4d}: pred={CLASS_NAMES[voted_pred]:<24s} latency={latency_ms:6.1f} ms")

    valid = [i for i, t in enumerate(truths) if t >= 0]
    metrics = classification_metrics([truths[i] for i in valid], [preds[i] for i in valid], NUM_CLASSES)
    print("\n=== Simulated real-time inference summary ===")
    print(f"Windows simulated       : {n_windows}")
    print(f"Mean latency            : {np.mean(latencies_ms):.2f} ms (std {np.std(latencies_ms):.2f} ms)")
    print(f"Accuracy (post-voting)  : {metrics['accuracy']:.4f}")
    print(f"F1-macro (post-voting)  : {metrics['f1_macro']:.4f}")


if __name__ == "__main__":
    main()
