#!/usr/bin/env python3
"""
Run multi-dataset training + 3-cohort evaluation for all five projects, then
aggregate a Fig. 7-style accuracy / latency bar chart.

Bar / run order (clinical_wipthand.pdf comparative study + ACM prior work):
  1. wipt_hand   – Our System (clinical_wipthand.pdf)
  2. wipthand    – ACM Wi-PT-Hand DNN (wipthand.pdf; 10 PCs, window=200)
  3. signfi
  4. wifine
  5. sakpoonsup

Usage (from ``codes/``)
-----------------------
python comparative_study/run_all.py \\
    --data_root /data/wipthand/sessions \\
    --output_root comparative_study/runs/multi \\
    --epochs 20
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

CODES = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODES))

from shared.cohorts import (CLINICAL_SESSIONS, EXTERNAL_SESSIONS, TRAIN_SESSIONS,
                             resolve_cohort, summarize_cohorts)
from shared.discord_notify import notify_discord
from shared.fair_windowing import VOTING_WINDOW, WINDOW_STRIDE_EVAL, WINDOW_STRIDE_TRAIN

# Display / run order requested for the final comparative bar chart.
PROJECTS = ["wipt_hand", "wipthand", "signfi", "wifine", "sakpoonsup"]

DISPLAY_NAMES = {
    "wipt_hand": "Our System",
    "wipthand": "Wi-PT-Hand (DNN)",
    "signfi": "SignFi",
    "wifine": "WiFine",
    "sakpoonsup": "Sakpoonsup et. al.",
}

# Published clinical_wipthand.pdf Fig. 7 numbers (ACM DNN has no Fig. 7 entry).
PAPER_FIG7 = {
    "wipt_hand": {"internal_val": 94.18, "external_test": 91.37, "clinical_test": 86.29},
    "wipthand": {"internal_val": None, "external_test": None, "clinical_test": None},
    "signfi": {"internal_val": 52.35, "external_test": 30.07, "clinical_test": 24.22},
    "wifine": {"internal_val": 68.22, "external_test": 57.42, "clinical_test": 31.13},
    "sakpoonsup": {"internal_val": 33.52, "external_test": 24.67, "clinical_test": 21.19},
}


def _scan_data_root(data_root: Path) -> dict:
    """Soft-scan cohorts: warn on missing folders, never abort."""
    print(f"Scanning data_root={data_root}")
    availability = {}
    for label, sessions in (("train_internal", TRAIN_SESSIONS),
                            ("external_test", EXTERNAL_SESSIONS),
                            ("clinical_test", CLINICAL_SESSIONS)):
        print(f"\n--- {label} (listed={len(sessions)}) ---")
        res = resolve_cohort(data_root, sessions, label)
        availability[label] = res.summary_dict()
    print("\nCoverage summary:")
    for label, info in availability.items():
        print(f"  {label}: {info['present']}/{info['expected']} present "
              f"({info['missing_count']} missing, {info['incomplete_count']} incomplete)")
    if availability["train_internal"]["present"] == 0:
        raise SystemExit(
            f"No usable training sessions under {data_root}. "
            f"Need at least one of the {availability['train_internal']['expected']} train folders."
        )
    return availability


def run_project(name: str, data_root: Path, out_root: Path, args) -> dict:
    out_dir = out_root / name
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        args.python, str(CODES / "comparative_study" / "train_multi.py"),
        "--project", name,
        "--data_root", str(data_root),
        "--output_dir", str(out_dir),
        "--epochs", str(args.epochs),
        "--voting_window", str(args.voting_window),
        "--stride_train", str(args.stride_train),
        "--stride_eval", str(args.stride_eval),
        "--latency_sample", str(args.latency_sample),
    ]
    # Only override project-default batch size when the user passes --batch_size.
    if args.batch_size is not None:
        cmd.extend(["--batch_size", str(args.batch_size)])
    if args.skip_external:
        cmd.append("--skip_external")
    if args.skip_clinical:
        cmd.append("--skip_clinical")
    print(f"\n######## {name} ########\n$ {' '.join(cmd)}\n")
    notify_discord(
        f"Launching train_multi for `{name}`. out={out_dir}",
        title=f"run_all · {name} start",
    )
    try:
        subprocess.run(cmd, check=True, cwd=str(CODES))
    except subprocess.CalledProcessError as exc:
        notify_discord(
            f"`{name}` failed exit={exc.returncode}. Check server logs.",
            title=f"run_all · {name} FAILED",
        )
        raise
    rp = out_dir / "results.json"
    return json.loads(rp.read_text()) if rp.exists() else {name: {"error": "missing results"}}


def main():
    parser = argparse.ArgumentParser(description="Multi-dataset comparative study (5 systems).")
    parser.add_argument("--data_root", required=True,
                        help="Parent dir of all session folders (D* and T*)")
    parser.add_argument("--output_root", default="./comparative_study/runs/multi")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=None,
                        help="Override every project's default batch size")
    parser.add_argument("--voting_window", type=int, default=VOTING_WINDOW)
    parser.add_argument("--stride_train", type=int, default=WINDOW_STRIDE_TRAIN)
    parser.add_argument("--stride_eval", type=int, default=WINDOW_STRIDE_EVAL)
    parser.add_argument("--latency_sample", type=int, default=200)
    parser.add_argument("--projects", nargs="*", default=PROJECTS)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--skip_external", action="store_true")
    parser.add_argument("--skip_clinical", action="store_true")
    parser.add_argument("--validate_only", action="store_true",
                        help="Only check that all session folders exist, then exit")
    args = parser.parse_args()

    data_root = Path(args.data_root).resolve()
    out_root = Path(args.output_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    _scan_data_root(data_root)
    (out_root / "dataset_registry.json").write_text(
        json.dumps(summarize_cohorts(data_root), indent=2)
    )
    if args.validate_only:
        print("Scan complete (missing folders were warned, not fatal).")
        return

    # Preserve requested order even if --projects is a subset.
    ordered = [p for p in PROJECTS if p in args.projects]
    for p in args.projects:
        if p not in ordered:
            ordered.append(p)

    aggregated = {}
    for name in ordered:
        if args.skip_train:
            rp = out_root / name / "results.json"
            aggregated.update(json.loads(rp.read_text()) if rp.exists() else {name: {"error": "missing"}})
        else:
            aggregated.update(run_project(name, data_root, out_root, args))

    summary = {
        "project_order": ordered,
        "display_names": DISPLAY_NAMES,
        "paper_fig7_percent": PAPER_FIG7,
        "measured_fig7_percent": {},
        "measured_latency_ms": {},
        "cohort_coverage": {},
        "full": aggregated,
        "protocol": {
            "train_sessions_listed": len(TRAIN_SESSIONS),
            "external_sessions_listed": len(EXTERNAL_SESSIONS),
            "clinical_sessions_listed": len(CLINICAL_SESSIONS),
            "split": "60/20/20 by repetition (preprocess.split)",
            "wipt_hand_window": "180 frames, drop 30, 3 augs -> 150 (+ DTW)",
            "wipthand_window": "200 frames, 10 PCA components, Dense DNN (no DTW)",
            "baseline_window": "180 frames, drop 30, 3 augs -> 150",
            "missing_policy": "skip listed folders that are absent/incomplete; warn in log",
            "voting_window": args.voting_window,
            "stride_train": args.stride_train,
            "stride_eval": args.stride_eval,
        },
    }
    for name in ordered:
        entry = aggregated.get(name) or next(
            (v for k, v in aggregated.items() if k.startswith(name)), None
        )
        if not entry or "fig7_percent" not in entry:
            continue
        f7 = entry["fig7_percent"]
        summary["measured_fig7_percent"][name] = {
            "internal_val": f7.get("internal_val"),
            "external_test": f7.get("external_test"),
            "clinical_test": f7.get("clinical_test"),
        }
        summary["measured_latency_ms"][name] = {
            "internal_val": f7.get("internal_latency_ms"),
            "external_test": f7.get("external_latency_ms"),
            "clinical_test": f7.get("clinical_latency_ms"),
        }
        if "cohort_coverage" in entry:
            summary["cohort_coverage"][name] = entry["cohort_coverage"]
        elif "availability" in entry:
            summary["cohort_coverage"][name] = {
                k: f"{v.get('present', 0)}/{v.get('expected', '?')}"
                for k, v in entry["availability"].items()
            }

    summary_path = out_root / "comparative_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, default=float))

    print("\n======== Comparative summary (measured MJV % vs paper Fig. 7) ========")
    # Prefer coverage from the first project that reported it.
    cov = next(iter(summary["cohort_coverage"].values()), {})
    if cov:
        print("Dataset coverage (present/listed):")
        for k in ("train_internal", "external_test", "clinical_test"):
            if k in cov:
                print(f"  {k}: {cov[k]}")
    hdr = (f"{'System':<22} {'Int(meas)':>10} {'Int(pap)':>10} "
           f"{'Ext(meas)':>10} {'Ext(pap)':>10} {'Clin(meas)':>11} {'Clin(pap)':>10}")
    print(hdr)
    for name in ordered:
        m = summary["measured_fig7_percent"].get(name, {})
        p = PAPER_FIG7.get(name, {})
        disp = DISPLAY_NAMES.get(name, name)

        def _fmt(v):
            return f"{v:10.2f}" if isinstance(v, (int, float)) and v == v else f"{'—':>10}"

        print(f"{disp:<22} "
              f"{_fmt(m.get('internal_val'))} {_fmt(p.get('internal_val'))} "
              f"{_fmt(m.get('external_test'))} {_fmt(p.get('external_test'))} "
              f"{_fmt(m.get('clinical_test'))} {_fmt(p.get('clinical_test'))}")
    print(f"\nWrote {summary_path}")
    lines = []
    for name in ordered:
        m = summary["measured_fig7_percent"].get(name, {})
        disp = DISPLAY_NAMES.get(name, name)
        lines.append(
            f"{disp}: Int={m.get('internal_val', float('nan'))} "
            f"Ext={m.get('external_test', float('nan'))} "
            f"Clin={m.get('clinical_test', float('nan'))}"
        )
    notify_discord(
        "Comparative run complete. " + " | ".join(lines) + f" Summary={summary_path}",
        title="run_all · finished",
    )

    try:
        from compare_results import plot_comparison
        plot_comparison(
            summary["measured_fig7_percent"],
            out_root / "comparative_accuracy_results.pdf",
            paper_fig7=PAPER_FIG7,
            project_order=ordered,
            display_names=DISPLAY_NAMES,
        )
    except Exception as exc:
        print(f"(plot skipped: {exc})")


if __name__ == "__main__":
    main()
