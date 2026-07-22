#!/usr/bin/env python3
"""
Aggregate per-project cohort metrics and produce the 5-system comparative
accuracy bar chart (Internal / External / Clinical).

Bar order:
  Our System | Wi-PT-Hand (DNN) | SignFi | WiFine | Sakpoonsup et. al.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DEFAULT_ORDER = ["wipt_hand", "wipthand", "signfi", "wifine", "sakpoonsup"]

DEFAULT_DISPLAY = {
    "wipt_hand": "Our System",
    "wipthand": "Wi-PT-Hand (DNN)",
    "signfi": "SignFi",
    "wifine": "WiFine",
    "sakpoonsup": "Sakpoonsup et. al.",
}

DEFAULT_PAPER = {
    "wipt_hand": [94.18, 91.37, 86.29],
    "wipthand": [None, None, None],
    "signfi": [52.35, 30.07, 24.22],
    "wifine": [68.22, 57.42, 31.13],
    "sakpoonsup": [33.52, 24.67, 21.19],
}

CATEGORIES = ["Internal Validation", "External Test", "Clinical Test"]
COHORT_KEYS = ["internal_val", "external_test", "clinical_test"]

COLORS = ["#7fc7d4", "#b8d4a8", "#dee7e8", "#ffbf4e", "#ffdbb8"]
HATCHES = ["/", "\\\\", ".", "x", "|-"]


def _paper_list(paper_fig7: dict, name: str) -> List[Optional[float]]:
    p = paper_fig7.get(name)
    if p is None:
        return DEFAULT_PAPER.get(name, [None, None, None])
    if isinstance(p, dict):
        return [p.get(k) for k in COHORT_KEYS]
    return list(p)


def _measured_list(measured: dict, name: str) -> List[Optional[float]]:
    m = measured.get(name) or {}
    if "fig7_percent" in m:
        m = m["fig7_percent"]
    # Also accept legacy single-session overlay shape
    if "test_majority_vote_metrics" in m:
        acc = 100.0 * float(m["test_majority_vote_metrics"]["accuracy"])
        return [acc, None, None]
    return [m.get(k) for k in COHORT_KEYS]


def plot_comparison(
    measured: dict | None,
    out_pdf: str | Path,
    also_png: bool = True,
    paper_fig7: dict | None = None,
    project_order: Sequence[str] | None = None,
    display_names: dict | None = None,
    prefer_measured: bool = True,
):
    """
    Draw grouped bars for each system x cohort.

    If ``prefer_measured`` and measured values exist, those fill the bars
    (final server chart). Paper Fig. 7 numbers are used as fallback / hatched
    reference when a measured cell is missing.
    """
    order = list(project_order or DEFAULT_ORDER)
    names = display_names or DEFAULT_DISPLAY
    paper = paper_fig7 or DEFAULT_PAPER
    measured = measured or {}

    x = np.arange(len(CATEGORIES))
    n = len(order)
    width = min(0.15, 0.8 / max(n, 1))

    fig, ax = plt.subplots(figsize=(15, 6))
    for i, key in enumerate(order):
        meas = _measured_list(measured, key)
        pap = _paper_list(paper, key)
        heights = []
        for j in range(3):
            v = meas[j] if prefer_measured else pap[j]
            if v is None or (isinstance(v, float) and np.isnan(v)):
                v = pap[j] if prefer_measured else meas[j]
            heights.append(0.0 if v is None or (isinstance(v, float) and np.isnan(v)) else float(v))

        positions = x + (i - n / 2) * width + width / 2
        rects = ax.bar(
            positions, heights, width,
            label=names.get(key, key),
            hatch=HATCHES[i % len(HATCHES)],
            color=COLORS[i % len(COLORS)],
            edgecolor="black", linewidth=0.4,
        )
        for rect, h, mval, pval in zip(rects, heights, meas, pap):
            if h <= 0:
                continue
            # Annotate measured value when present, else paper value with *
            label = f"{h:.1f}%"
            if prefer_measured and (mval is None or (isinstance(mval, float) and np.isnan(mval))):
                if pval is not None:
                    label = f"{h:.1f}%*"
            ax.annotate(
                label,
                xy=(rect.get_x() + rect.get_width() / 2, h),
                xytext=(0, 3), textcoords="offset points",
                ha="center", va="bottom", fontsize=8,
            )

    ax.set_ylabel("Classification Accuracy (%)", fontsize=12, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(CATEGORIES, fontsize=12, fontweight="bold")
    ax.set_ylim(0, 110)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend(loc="upper right", fontsize=10, ncol=min(n, 5))
    fig.tight_layout()

    out_pdf = Path(out_pdf)
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, format="pdf", dpi=300, bbox_inches="tight")
    if also_png:
        fig.savefig(out_pdf.with_suffix(".png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_pdf}")


def main():
    parser = argparse.ArgumentParser(description="Plot 5-system comparative accuracy chart.")
    parser.add_argument("--results_root", default="./comparative_study/runs/multi")
    parser.add_argument("--summary", default=None,
                        help="Path to comparative_summary.json (preferred over scanning)")
    parser.add_argument("--output", default=None)
    parser.add_argument("--paper_only", action="store_true")
    args = parser.parse_args()

    root = Path(args.results_root)
    summary_path = Path(args.summary) if args.summary else root / "comparative_summary.json"
    out = Path(args.output) if args.output else root / "comparative_accuracy_results.pdf"

    measured, paper, order, display = {}, DEFAULT_PAPER, DEFAULT_ORDER, DEFAULT_DISPLAY
    if summary_path.exists():
        summary = json.loads(summary_path.read_text())
        measured = summary.get("measured_fig7_percent", {})
        paper = summary.get("paper_fig7_percent", DEFAULT_PAPER)
        order = summary.get("project_order", DEFAULT_ORDER)
        display = summary.get("display_names", DEFAULT_DISPLAY)
    else:
        for name in DEFAULT_ORDER:
            rp = root / name / "results.json"
            if rp.exists():
                data = json.loads(rp.read_text())
                entry = data.get(name) or next(iter(data.values()))
                if isinstance(entry, dict) and "fig7_percent" in entry:
                    measured[name] = entry["fig7_percent"]

    plot_comparison(
        None if args.paper_only else measured,
        out,
        paper_fig7=paper,
        project_order=order,
        display_names=display,
        prefer_measured=not args.paper_only,
    )


if __name__ == "__main__":
    main()
