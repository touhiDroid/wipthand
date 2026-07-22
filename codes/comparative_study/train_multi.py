#!/usr/bin/env python3
"""
Multi-dataset training + three-cohort evaluation for one project.

Trains on the 16 ``is_train`` sessions (60/20/20 repetition splits, concatenated),
with 180-frame windows / 30 drop-frames / 3 augmentations (= 150-frame inputs,
~3x training windows). Then reports accuracy and inference latency on:

  * internal_val  – 20% holdout of the 16 train sessions
  * external_test – mean over the 24 flag=0 volunteer sessions
  * clinical_test – mean over the 11 T-Y patient sessions

Usage
-----
cd codes
python comparative_study/train_multi.py \\
    --project wipt_hand \\
    --data_root /path/to/parent/of/all/session/folders \\
    --output_dir comparative_study/runs/multi/wipt_hand \\
    --epochs 20
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

CODES = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODES))

from shared.fair_windowing import VOTING_WINDOW, WINDOW_STRIDE_EVAL, WINDOW_STRIDE_TRAIN
from shared.multi_experiment import MultiExperimentConfig, run_multi_experiment


def _build_project(name: str, artifacts_dir: Path, stride_train: int, stride_eval: int):
    """Returns (feature_multi, feature_eval, window_fn, build_model, extra, default_batch)."""
    if name == "wipthand":
        from wipthand.config import BATCH_SIZE as WH_BATCH
        from wipthand.features import compute_multi_session_features, transform_session_features
        from wipthand.model import build_wipthand_dnn
        from wipthand.windowing import make_window_fn
        return (
            lambda dirs, link: compute_multi_session_features(dirs, link, artifacts_dir=artifacts_dir),
            lambda d, link: transform_session_features(d, link, artifacts_dir=artifacts_dir),
            make_window_fn(stride_train, stride_eval),
            build_wipthand_dnn,
            None,
            WH_BATCH,
        )

    if name == "wipt_hand":
        from wipt_hand.features import compute_multi_session_features, transform_session_features
        from wipt_hand.model import build_wipt_hand_cnn
        from wipt_hand.pipeline_window import SpeedInvariantWindowFn

        window_fn = SpeedInvariantWindowFn(stride_train=stride_train, stride_eval=stride_eval)

        def feature_multi(dirs, link):
            return compute_multi_session_features(dirs, link, artifacts_dir=artifacts_dir)

        def feature_eval(d, link):
            return transform_session_features(d, link, artifacts_dir=artifacts_dir)

        return feature_multi, feature_eval, window_fn, build_wipt_hand_cnn, window_fn, 64

    if name == "signfi":
        from signfi.features import compute_multi_session_features, transform_session_features
        from signfi.model import build_signfi_cnn
        from signfi.windowing import make_window_fn
        return (
            lambda dirs, link: compute_multi_session_features(dirs, link),
            lambda d, link: transform_session_features(d, link),
            make_window_fn(stride_train, stride_eval),
            build_signfi_cnn,
            None,
            64,
        )

    if name == "wifine":
        from wifine.features import compute_multi_session_features, transform_session_features
        from wifine.model import build_wifine_cnn
        from wifine.windowing import make_window_fn
        return (
            lambda dirs, link: compute_multi_session_features(dirs, link, artifacts_dir=artifacts_dir),
            lambda d, link: transform_session_features(d, link, artifacts_dir=artifacts_dir),
            make_window_fn(stride_train, stride_eval),
            build_wifine_cnn,
            None,
            64,
        )

    if name == "sakpoonsup":
        from sakpoonsup.features import compute_multi_session_features, transform_session_features
        from sakpoonsup.model import build_sakpoonsup_cnn
        from sakpoonsup.windowing import make_window_fn
        return (
            lambda dirs, link: compute_multi_session_features(dirs, link, artifacts_dir=artifacts_dir),
            lambda d, link: transform_session_features(d, link, artifacts_dir=artifacts_dir),
            make_window_fn(stride_train, stride_eval),
            build_sakpoonsup_cnn,
            None,
            16,
        )

    raise ValueError(f"Unknown project: {name}")


def main():
    parser = argparse.ArgumentParser(description="Multi-dataset train + 3-cohort eval.")
    parser.add_argument("--project", required=True,
                        choices=["wipthand", "wipt_hand", "signfi", "wifine", "sakpoonsup"])
    parser.add_argument("--data_root", required=True,
                        help="Parent directory containing all session folders "
                             "(1_D11_..., 40f_touhid_..., T1_..., ...)")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=None,
                        help="Override project default batch size")
    parser.add_argument("--voting_window", type=int, default=VOTING_WINDOW)
    parser.add_argument("--stride_train", type=int, default=WINDOW_STRIDE_TRAIN)
    parser.add_argument("--stride_eval", type=int, default=WINDOW_STRIDE_EVAL)
    parser.add_argument("--latency_sample", type=int, default=200)
    parser.add_argument("--skip_external", action="store_true")
    parser.add_argument("--skip_clinical", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    artifacts_dir = out_dir / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    feature_multi, feature_eval, window_fn, build_model, wipt_window, default_batch = _build_project(
        args.project, artifacts_dir, args.stride_train, args.stride_eval,
    )
    batch_size = args.batch_size if args.batch_size is not None else default_batch

    cfg = MultiExperimentConfig(
        data_root=args.data_root,
        output_dir=str(out_dir),
        project_name=args.project,
        epochs=args.epochs,
        batch_size=batch_size,
        voting_window=args.voting_window,
        latency_sample=args.latency_sample,
        skip_external=args.skip_external,
        skip_clinical=args.skip_clinical,
    )
    result = run_multi_experiment(cfg, feature_multi, feature_eval, window_fn, build_model)

    if wipt_window is not None:
        with open(artifacts_dir / "dtw_templates.pkl", "wb") as fh:
            pickle.dump({"templates": wipt_window.templates, "o_fast": wipt_window.o_fast,
                         "ablation": {}}, fh)

    fig7 = result[args.project]["fig7_percent"]
    print("\n======== Fig. 7 style summary (%) ========")
    print(f"  Internal Validation : {fig7['internal_val']:.2f}%  "
          f"(latency {fig7['internal_latency_ms']:.1f} ms)")
    print(f"  External Test       : {fig7['external_test']:.2f}%  "
          f"(latency {fig7['external_latency_ms']:.1f} ms)")
    print(f"  Clinical Test       : {fig7['clinical_test']:.2f}%  "
          f"(latency {fig7['clinical_latency_ms']:.1f} ms)")


if __name__ == "__main__":
    main()
