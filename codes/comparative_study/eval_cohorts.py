#!/usr/bin/env python3
"""
Re-run three-cohort inference on an already-trained project run directory
(without retraining). Useful for collecting accuracy / latency after the fact.

Usage
-----
python comparative_study/eval_cohorts.py \\
    --project wipt_hand \\
    --data_root /data/wipthand/sessions \\
    --run_dir comparative_study/runs/multi/wipt_hand
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

CODES = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODES))

from shared.cohorts import CLINICAL_SESSIONS, EXTERNAL_SESSIONS, TRAIN_SESSIONS, resolve_cohort
from shared.config import LABEL_TO_ID, LINK_NAMES, NUM_CLASSES
from shared.ensemble import ValidationWeightedEnsemble
from shared.fair_windowing import VOTING_WINDOW
from shared.multi_experiment import _align, _eval_aligned

import numpy as np


def _encode(y):
    return np.asarray([LABEL_TO_ID[label] for label in y], dtype=np.int64)


def _load_project(project: str, run_dir: Path, stride_train: int, stride_eval: int):
    from tensorflow.keras.models import load_model
    artifacts = run_dir / "artifacts"
    models = {link: load_model(str(run_dir / "models" / f"{link}_model.keras")) for link in LINK_NAMES}
    ensemble = ValidationWeightedEnsemble.load(run_dir / "models" / "ensemble.pkl")

    if project == "wipthand":
        from wipthand.features import transform_session_features, compute_multi_session_features
        from wipthand.windowing import make_window_fn
        window_fn = make_window_fn(stride_train, stride_eval)
        feature_eval = lambda d, link: transform_session_features(d, link, artifacts)
        feature_multi = lambda dirs, link: compute_multi_session_features(dirs, link, artifacts_dir=artifacts)
    elif project == "wipt_hand":
        from wipt_hand.features import transform_session_features, compute_multi_session_features
        from wipt_hand.pipeline_window import SpeedInvariantWindowFn
        window_fn = SpeedInvariantWindowFn(stride_train=stride_train, stride_eval=stride_eval)
        # Restore DTW templates if present so eval uses the train-time Sg.
        tpl = artifacts / "dtw_templates.pkl"
        if tpl.exists():
            import pickle
            with open(tpl, "rb") as fh:
                state = pickle.load(fh)
            window_fn.templates = state.get("templates", {})
            window_fn.o_fast = state.get("o_fast", {})
        feature_eval = lambda d, link: transform_session_features(d, link, artifacts)
        feature_multi = lambda dirs, link: compute_multi_session_features(dirs, link, artifacts_dir=artifacts)
    elif project == "signfi":
        from signfi.features import transform_session_features, compute_multi_session_features
        from signfi.windowing import make_window_fn
        window_fn = make_window_fn(stride_train, stride_eval)
        feature_eval = lambda d, link: transform_session_features(d, link)
        feature_multi = lambda dirs, link: compute_multi_session_features(dirs, link)
    elif project == "wifine":
        from wifine.features import transform_session_features, compute_multi_session_features
        from wifine.windowing import make_window_fn
        window_fn = make_window_fn(stride_train, stride_eval)
        feature_eval = lambda d, link: transform_session_features(d, link, artifacts)
        feature_multi = lambda dirs, link: compute_multi_session_features(dirs, link, artifacts)
    elif project == "sakpoonsup":
        from sakpoonsup.features import transform_session_features, compute_multi_session_features
        from sakpoonsup.windowing import make_window_fn
        window_fn = make_window_fn(stride_train, stride_eval)
        feature_eval = lambda d, link: transform_session_features(d, link, artifacts)
        feature_multi = lambda dirs, link: compute_multi_session_features(dirs, link, artifacts)
    else:
        raise ValueError(project)

    return models, ensemble, window_fn, feature_eval, feature_multi


def main():
    parser = argparse.ArgumentParser(description="Evaluate a trained run on 3 cohorts.")
    parser.add_argument("--project", required=True,
                        choices=["wipthand", "wipt_hand", "signfi", "wifine", "sakpoonsup"])
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--run_dir", required=True)
    parser.add_argument("--voting_window", type=int, default=VOTING_WINDOW)
    parser.add_argument("--stride_train", type=int, default=10)
    parser.add_argument("--stride_eval", type=int, default=10)
    parser.add_argument("--latency_sample", type=int, default=200)
    parser.add_argument("--skip_external", action="store_true")
    parser.add_argument("--skip_clinical", action="store_true")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    data_root = Path(args.data_root)
    models, ensemble, window_fn, feature_eval, feature_multi = _load_project(
        args.project, run_dir, args.stride_train, args.stride_eval,
    )

    # Internal: rebuild concatenated test holdout of available train sessions
    print("Resolving TRAIN / INTERNAL sessions:")
    train_res = resolve_cohort(data_root, TRAIN_SESSIONS, "train_internal")
    train_dirs = train_res.found
    if not train_dirs:
        raise SystemExit("No training sessions available for internal-val rebuild.")
    link_X, link_y = {}, {}
    for link in LINK_NAMES:
        feats = feature_multi(train_dirs, link)
        X, y = feats["test"]
        y_int = _encode(y)
        Xw, yw = window_fn(X, y_int, "test", link)
        link_X[link], link_y[link] = Xw, yw
    X_al, y_al = _align(link_X, link_y)
    internal = _eval_aligned(
        models, ensemble, X_al, y_al, LINK_NAMES,
        args.voting_window, args.latency_sample, "internal_val", run_dir,
        save_per_link_cm=True,
    )
    print(f"INTERNAL acc={internal['accuracy']:.4f}  latency={internal['mean_inference_latency_ms']:.1f} ms  "
          f"({train_res.n_present}/{train_res.expected} sessions)")

    results = {
        "internal_val": {"aggregate": internal, "availability": train_res.summary_dict()},
        "cohort_coverage": {"train_internal": f"{train_res.n_present}/{train_res.expected}"},
    }

    def cohort(sessions, tag, cohort_label):
        print(f"\nResolving {cohort_label}:")
        res = resolve_cohort(data_root, sessions, cohort_label)
        results["cohort_coverage"][cohort_label] = f"{res.n_present}/{res.expected}"
        dirs = res.found
        per, accs, lats = {}, [], []
        for d in dirs:
            lx, ly = {}, {}
            ok = True
            for link in LINK_NAMES:
                feats = feature_eval(d, link)
                X, y = feats["test"]
                if len(y) == 0:
                    ok = False
                    break
                Xw, yw = window_fn(X, _encode(y), "test", link)
                lx[link], ly[link] = Xw, yw
            if not ok:
                per[d.name] = {"error": "empty"}
                continue
            Xa, ya = _align(lx, ly)
            m = _eval_aligned(models, ensemble, Xa, ya, LINK_NAMES,
                              args.voting_window, args.latency_sample, f"{tag}_{d.name}", run_dir)
            per[d.name] = m
            accs.append(m["accuracy"])
            lats.append(m["mean_inference_latency_ms"])
            print(f"  {tag} {d.name}: acc={m['accuracy']:.4f}")
        return {
            "aggregate": {
                "mean_accuracy": float(np.mean(accs)) if accs else float("nan"),
                "std_accuracy": float(np.std(accs)) if accs else float("nan"),
                "mean_inference_latency_ms": float(np.mean(lats)) if lats else float("nan"),
                "n_sessions": len(accs),
                "n_present": res.n_present,
                "n_expected": res.expected,
            },
            "per_session": per,
            "availability": res.summary_dict(),
        }

    if not args.skip_external:
        results["external_test"] = cohort(EXTERNAL_SESSIONS, "external", "external_test")
    if not args.skip_clinical:
        results["clinical_test"] = cohort(CLINICAL_SESSIONS, "clinical", "clinical_test")

    out = run_dir / "cohort_eval_only.json"
    out.write_text(json.dumps(results, indent=2, default=float))
    print("\nDataset coverage (present/listed):")
    for k, v in results["cohort_coverage"].items():
        print(f"  {k}: {v}")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
