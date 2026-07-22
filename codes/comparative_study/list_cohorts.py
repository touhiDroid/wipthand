#!/usr/bin/env python3
"""Print / verify the train, external, and clinical session folder lists."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

CODES = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODES))

from shared.cohorts import (CLINICAL_SESSIONS, EXTERNAL_SESSIONS, TRAIN_SESSIONS,
                             resolve_cohort, summarize_cohorts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", default=None,
                        help="If set, soft-check which folders exist under this root "
                             "(missing folders are warned, not fatal)")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    summary = summarize_cohorts(args.data_root)
    if args.json:
        print(json.dumps(summary, indent=2))
        return

    def _show(title, sessions, cohort_label):
        print(f"\n=== {title} (listed={len(sessions)}) ===")
        if args.data_root:
            res = resolve_cohort(Path(args.data_root), sessions, cohort_label, warn=False)
            present = {p.name for p in res.found}
            incomplete = {s.split(" (")[0] for s in res.incomplete}
            for s in sessions:
                if s.folder in present:
                    status = " OK"
                elif s.folder in incomplete:
                    status = " INCOMPLETE"
                else:
                    status = " MISSING"
                print(f"  {s.code:<6}  {s.folder}{status}")
            print(f"  -> {res.n_present}/{res.expected} present "
                  f"({len(res.missing_folders)} missing, {len(res.incomplete)} incomplete)")
        else:
            for s in sessions:
                print(f"  {s.code:<6}  {s.folder}")

    _show("TRAIN + INTERNAL VAL", TRAIN_SESSIONS, "train_internal")
    _show("EXTERNAL TEST", EXTERNAL_SESSIONS, "external_test")
    _show("CLINICAL TEST", CLINICAL_SESSIONS, "clinical_test")

    if args.data_root:
        print("\nCoverage summary (present/listed):")
        for label in ("train_internal", "external_test", "clinical_test"):
            info = summary["availability"][label]
            print(f"  {label}: {info['present']}/{info['expected']}")


if __name__ == "__main__":
    main()
