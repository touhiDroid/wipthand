#!/usr/bin/env python3
"""
End-to-end training + evaluation for the wipt_hand system (our full
proposed pipeline from clinical_wipthand.pdf): per-link CNNs -> validation-
weighted ensemble -> temporal majority voting.

Usage
-----
python train.py --data_dir ../WiPT-ML/data/40f_touhid_Sg_1Oct2025 \
                 --output_dir ./runs/base --epochs 20

Ablation studies (Table II of the paper) can be reproduced with:
    --ablation no_hampel | no_pca | no_aug | no_ds | no_dtw | diff_sg | unwt_ens | k_plus_50 | k_minus_50
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # allow `import shared`

from shared.experiment import ExperimentConfig, run_experiment

from .config import BATCH_SIZE, EPOCHS, VOTING_WINDOW
from .features import compute_link_frame_features
from .model import build_wipt_hand_cnn
from .pipeline_window import SpeedInvariantWindowFn

ABLATION_FLAGS = {
    "none": {},
    "no_hampel": {"no_hampel": True},
    "no_pca": {"no_pca": True},
    "no_aug": {"no_aug": True},
    "no_ds": {"no_ds": True},
    "no_dtw": {"no_dtw": True},
    "diff_sg": {"diff_sg": True},
    "unwt_ens": {"unwt_ens": True},
    # Paper Table II sweeps K=50 and K=150 around a base K=100 (i.e. -50%
    # and +50%). We reproduce that as a +/-50% *relative* change around our
    # own (stride-rescaled) base VOTING_WINDOW rather than a literal +/-50
    # windows, since our base K is itself already much smaller than 100
    # (see the comment on VOTING_WINDOW in config.py).
    "k_plus_50": {"voting_scale": 1.5},
    "k_minus_50": {"voting_scale": 0.5},
}


def build_feature_fn(ablation: dict, artifacts_dir: Path):
    def feature_fn(data_dir, link_name):
        return compute_link_frame_features(
            data_dir, link_name, artifacts_dir=artifacts_dir,
            no_hampel=ablation.get("no_hampel", False),
            no_pca=ablation.get("no_pca", False),
        )
    return feature_fn


def main():
    parser = argparse.ArgumentParser(description="Train the wipt_hand system.")
    parser.add_argument("--data_dir", required=True, help="Path to a WiPT-ML style dataset folder "
                                                            "(e.g. WiPT-ML/data/40f_touhid_Sg_1Oct2025)")
    parser.add_argument("--output_dir", default="./runs/base")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE)
    parser.add_argument("--voting_window", type=int, default=VOTING_WINDOW)
    parser.add_argument("--ablation", default="none", choices=list(ABLATION_FLAGS.keys()))
    args = parser.parse_args()

    ablation = ABLATION_FLAGS[args.ablation]
    voting_window = max(1, round(args.voting_window * ablation.get("voting_scale", 1.0)))

    out_dir = Path(args.output_dir)
    artifacts_dir = out_dir / "artifacts"

    window_fn = SpeedInvariantWindowFn(ablation=ablation)
    feature_fn = build_feature_fn(ablation, artifacts_dir)

    cfg = ExperimentConfig(
        data_dir=args.data_dir,
        output_dir=str(out_dir),
        project_name=f"wipt_hand[{args.ablation}]",
        epochs=args.epochs,
        batch_size=args.batch_size,
        voting_window=voting_window,
        use_unweighted_ensemble=ablation.get("unwt_ens", False),
    )
    run_experiment(cfg, feature_fn=feature_fn, window_fn=window_fn, build_model_fn=build_wipt_hand_cnn)

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    with open(artifacts_dir / "dtw_templates.pkl", "wb") as fh:
        pickle.dump({"templates": window_fn.templates, "o_fast": window_fn.o_fast,
                     "ablation": ablation}, fh)
    print(f"Saved DTW reference templates to {artifacts_dir / 'dtw_templates.pkl'}")


if __name__ == "__main__":
    main()
