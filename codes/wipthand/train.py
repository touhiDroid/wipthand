#!/usr/bin/env python3
"""Single-session train entry for the ACM Wi-PT-Hand DNN baseline."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shared.experiment import ExperimentConfig, run_experiment

from .config import BATCH_SIZE, EPOCHS, VOTING_WINDOW
from .features import compute_link_frame_features
from .model import build_wipthand_dnn
from .windowing import make_window_fn


def main():
    parser = argparse.ArgumentParser(description="Train ACM Wi-PT-Hand DNN baseline.")
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--output_dir", default="./runs/base")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE)
    parser.add_argument("--voting_window", type=int, default=VOTING_WINDOW)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    artifacts = out_dir / "artifacts"

    def feature_fn(data_dir, link):
        return compute_link_frame_features(data_dir, link, artifacts_dir=artifacts)

    cfg = ExperimentConfig(
        data_dir=args.data_dir,
        output_dir=str(out_dir),
        project_name="wipthand",
        epochs=args.epochs,
        batch_size=args.batch_size,
        voting_window=args.voting_window,
    )
    run_experiment(cfg, feature_fn=feature_fn, window_fn=make_window_fn(),
                   build_model_fn=build_wipthand_dnn)


if __name__ == "__main__":
    main()
