"""
Evaluation helpers: confusion-matrix plotting, classification metrics, and a
small JSON result-log format shared by all four projects so that
``comparative_study/compare_results.py`` can uniformly aggregate them.
"""
from __future__ import annotations

import json
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np


def classification_metrics(y_true, y_pred, n_classes: int) -> dict:
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    labels = list(range(n_classes))
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "precision_macro": float(precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "n_samples": int(len(y_true)),
    }


def save_confusion_matrix_png(y_true, y_pred, class_names, out_path: str | Path, title: str = "Confusion Matrix"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    row_sums = cm.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    cm_pct = 100.0 * cm / row_sums

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm_pct, cmap="Blues", vmin=0, vmax=100)
    short_names = [n.replace(" Dish", "").replace(" to ", "-") for n in class_names]
    ax.set_xticks(np.arange(len(class_names)))
    ax.set_yticks(np.arange(len(class_names)))
    ax.set_xticklabels(short_names, rotation=45, ha="right")
    ax.set_yticklabels(short_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    for i in range(cm_pct.shape[0]):
        for j in range(cm_pct.shape[1]):
            ax.text(j, i, f"{cm_pct[i, j]:.1f}", ha="center", va="center",
                     color="white" if cm_pct[i, j] > 50 else "black", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="% of true class")
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


@contextmanager
def timer():
    """Usage: ``with timer() as t: ...`` then ``t.elapsed_s`` / ``t.elapsed_ms``."""
    state = {"elapsed_s": None}

    class _T:
        elapsed_s = None
        elapsed_ms = None

    t0 = time.perf_counter()
    holder = _T()
    try:
        yield holder
    finally:
        holder.elapsed_s = time.perf_counter() - t0
        holder.elapsed_ms = holder.elapsed_s * 1000.0


def save_run_result(out_path: str | Path, result: dict):
    """Append/merge a project's result dict into a shared-format JSON file
    consumed by ``comparative_study/compare_results.py``."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    existing = {}
    if out_path.exists():
        try:
            existing = json.loads(out_path.read_text())
        except Exception:
            existing = {}
    existing.update(result)
    out_path.write_text(json.dumps(existing, indent=2, default=float))
