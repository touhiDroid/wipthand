#!/usr/bin/env python3
"""
Train + evaluate the Sakpoonsup et al. baseline on a WiPT-Hand style dataset.

Usage
-----
python train.py --data_dir ../WiPT-ML/data/40f_touhid_Sg_1Oct2025 \
                --output_dir ./runs/base --epochs 60
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shared.experiment import ExperimentConfig, run_experiment

from .config import BATCH_SIZE, EPOCHS, VOTING_WINDOW
from .features import compute_link_frame_features
from .model import build_sakpoonsup_cnn
from .windowing import make_window_fn


def build_feature_fn(artifacts_dir: Path):
    def feature_fn(data_dir, link_name):
        return compute_link_frame_features(data_dir, link_name, artifacts_dir=artifacts_dir)
    return feature_fn


def main():
    parser = argparse.ArgumentParser(description="Train the Sakpoonsup baseline.")
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--output_dir", default="./runs/base")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE)
    parser.add_argument("--voting_window", type=int, default=VOTING_WINDOW)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    cfg = ExperimentConfig(
        data_dir=args.data_dir,
        output_dir=str(out_dir),
        project_name="sakpoonsup",
        epochs=args.epochs,
        batch_size=args.batch_size,
        voting_window=args.voting_window,
    )
    run_experiment(
        cfg,
        feature_fn=build_feature_fn(out_dir / "artifacts"),
        window_fn=make_window_fn(),
        build_model_fn=build_sakpoonsup_cnn,
    )


if __name__ == "__main__":
    main()
