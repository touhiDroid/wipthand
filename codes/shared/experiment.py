"""
Generic multi-link train + validation-weighted-ensemble + majority-vote
experiment driver, shared by ``wipt_hand``, ``wifine``, ``sakpoonsup`` and
``signfi``.

Each project supplies two small, paper-specific callbacks:

``feature_fn(data_dir, link_name) -> {"train": (X, y), "val": (X, y), "test": (X, y)}``
    Loads + denoises/normalizes one WiFi link's raw CSI into a per-frame
    feature matrix ``X`` of shape ``(n_frames, n_features)`` and its aligned
    label array ``y`` (before any windowing).

``window_fn(X, y, split_name, link_name) -> (X_windows, y_windows)``
    Turns the per-frame features into fixed-size model-input windows
    (applying that paper's specific augmentation/reshaping, e.g. into a 1-D
    sequence for a Conv1D model or a 2-D "CSI image" for a Conv2D model).
    ``link_name`` is passed through so stateful window functions (e.g. the
    per-link DTW reference signal in ``wipt_hand``) can keep separate state
    per WiFi link.

``build_model_fn(input_shape, n_classes) -> tf.keras.Model``
    Builds & compiles that paper's classifier architecture.

Everything else - the 4-link training loop, validation-F1 ensemble weights,
multinomial-logistic-regression fusion, temporal majority voting, latency
measurement, confusion matrices and JSON result logging - is identical
across all four projects and lives here, matching the "fair comparison"
protocol described in clinical_wipthand.pdf Section IV-E (same dataset,
four-link configuration, validation-weighted ensemble, and majority-voting
scheme for every baseline).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from .config import CLASS_NAMES, LABEL_TO_ID, LINK_NAMES, NUM_CLASSES
from .ensemble import UnweightedEnsemble, ValidationWeightedEnsemble
from .metrics import classification_metrics, save_confusion_matrix_png, save_run_result
from .voting import sliding_majority_vote


@dataclass
class ExperimentConfig:
    data_dir: str
    output_dir: str
    project_name: str
    links: Sequence[str] = field(default_factory=lambda: list(LINK_NAMES))
    epochs: int = 20
    batch_size: int = 64
    voting_window: int = 100
    use_unweighted_ensemble: bool = False
    verbose: int = 2


def _encode_labels(y) -> np.ndarray:
    return np.asarray([LABEL_TO_ID[label] for label in y], dtype=np.int64)


def _align_across_links(per_link_X: dict, per_link_y: dict):
    """Truncate every link to the shortest split length and drop any index
    where the (already-integer-encoded) labels disagree across links, so
    that ``X[link][i]`` and ``y[i]`` always refer to the very same
    underlying exercise repetition for every link."""
    links = list(per_link_y.keys())
    n = min(len(per_link_y[link]) for link in links)
    if n == 0:
        return {link: per_link_X[link][:0] for link in links}, np.zeros(0, dtype=np.int64)

    y_ref = per_link_y[links[0]][:n]
    mask = np.ones(n, dtype=bool)
    for link in links[1:]:
        mask &= (per_link_y[link][:n] == y_ref)

    aligned_X = {link: per_link_X[link][:n][mask] for link in links}
    aligned_y = y_ref[mask]
    return aligned_X, aligned_y


def run_experiment(
    cfg: ExperimentConfig,
    feature_fn: Callable[[str, str], dict],
    window_fn: Callable[[np.ndarray, np.ndarray, str, str], tuple],
    build_model_fn: Callable[[tuple, int], "tf.keras.Model"],
    ann_file: str = "annotations.csv",
) -> dict:
    out_dir = Path(cfg.output_dir)
    (out_dir / "models").mkdir(parents=True, exist_ok=True)
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)

    per_link_X = {split: {} for split in ("train", "val", "test")}
    per_link_y = {split: {} for split in ("train", "val", "test")}
    per_link_models = {}
    per_link_val_probs = {}
    per_link_metrics = {}
    input_shape = None

    for link in cfg.links:
        print(f"\n=== [{cfg.project_name}] Link '{link}': loading + feature extraction ===")
        raw = feature_fn(cfg.data_dir, link)

        for split in ("train", "val", "test"):
            X_raw, y_raw = raw[split]
            y_int = _encode_labels(y_raw)
            X_win, y_win = window_fn(X_raw, y_int, split, link)
            per_link_X[split][link] = X_win
            per_link_y[split][link] = y_win
            print(f"  [{link}][{split}] windows: X={X_win.shape}, y={y_win.shape}")

        input_shape = per_link_X["train"][link].shape[1:]

        model = build_model_fn(input_shape, NUM_CLASSES)
        model.fit(
            per_link_X["train"][link], per_link_y["train"][link],
            validation_data=(per_link_X["val"][link], per_link_y["val"][link]),
            epochs=cfg.epochs, batch_size=cfg.batch_size, verbose=cfg.verbose,
        )
        model.save(str(out_dir / "models" / f"{link}_model.keras"))
        per_link_models[link] = model

        val_probs = model.predict(per_link_X["val"][link], verbose=0)
        per_link_val_probs[link] = val_probs

        base_val_acc = classification_metrics(
            per_link_y["val"][link], np.argmax(val_probs, axis=1), NUM_CLASSES
        )
        test_probs_solo = model.predict(per_link_X["test"][link], verbose=0)
        base_val_acc["test_accuracy_solo_link"] = classification_metrics(
            per_link_y["test"][link], np.argmax(test_probs_solo, axis=1), NUM_CLASSES
        )["accuracy"]
        per_link_metrics[link] = base_val_acc
        print(f"  [{link}] validation accuracy: {base_val_acc['accuracy']:.4f}, "
              f"solo-link test accuracy: {base_val_acc['test_accuracy_solo_link']:.4f}")

    # --- align val probs across links (for fitting the ensemble meta-model) ---
    val_probs_aligned, y_val = _align_across_links(per_link_val_probs, per_link_y["val"])

    # --- align RAW test windows across links (real per-window inference input) ---
    test_X_aligned, y_test = _align_across_links(per_link_X["test"], per_link_y["test"])

    # --- fit validation-weighted ensemble ---
    ensemble_cls = UnweightedEnsemble if cfg.use_unweighted_ensemble else ValidationWeightedEnsemble
    ensemble = ensemble_cls(NUM_CLASSES)
    ensemble.fit(val_probs_aligned, y_val, cfg.links)
    ensemble.save(out_dir / "models" / "ensemble.pkl")
    print(f"\n[{cfg.project_name}] Ensemble link weights: {ensemble.link_weights}")

    # --- per-link confusion matrices on the aligned test set (one sample CM per link) ---
    for link in cfg.links:
        link_preds = np.argmax(
            per_link_models[link].predict(test_X_aligned[link], verbose=0), axis=1
        )
        save_confusion_matrix_png(
            y_test, link_preds, CLASS_NAMES,
            out_dir / "figures" / f"confusion_link_{link}.png",
            title=f"{cfg.project_name} - Link '{link}'",
        )

    # --- per-window inference latency + predictions on the test split ---
    n_test = len(y_test)
    per_window_latencies_ms = []
    ens_preds = np.zeros(n_test, dtype=np.int64)
    for i in range(n_test):
        t0 = time.perf_counter()
        window_probs = {link: per_link_models[link].predict(
            test_X_aligned[link][i:i + 1], verbose=0) for link in cfg.links}
        pred = ensemble.predict(window_probs, cfg.links)[0]
        per_window_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        ens_preds[i] = pred

    mjv_preds = sliding_majority_vote(ens_preds, cfg.voting_window, NUM_CLASSES)

    ensemble_metrics = classification_metrics(y_test, ens_preds, NUM_CLASSES)
    mjv_metrics = classification_metrics(y_test, mjv_preds, NUM_CLASSES)

    save_confusion_matrix_png(
        y_test, ens_preds, CLASS_NAMES,
        out_dir / "figures" / "confusion_ensemble.png",
        title=f"{cfg.project_name} - Ensemble (per-window)",
    )
    save_confusion_matrix_png(
        y_test, mjv_preds, CLASS_NAMES,
        out_dir / "figures" / "confusion_majority_vote.png",
        title=f"{cfg.project_name} - Ensemble + Majority Vote",
    )

    result = {
        cfg.project_name: {
            "per_link_val_metrics": per_link_metrics,
            "ensemble_val_link_weights": {k: v.tolist() for k, v in ensemble.link_weights.items()},
            "test_ensemble_metrics": ensemble_metrics,
            "test_majority_vote_metrics": mjv_metrics,
            "mean_inference_latency_ms": float(np.mean(per_window_latencies_ms)),
            "std_inference_latency_ms": float(np.std(per_window_latencies_ms)),
            "n_test_windows": n_test,
            "input_shape": list(input_shape),
        }
    }
    save_run_result(out_dir / "results.json", result)

    print(f"\n[{cfg.project_name}] TEST (per-window ensemble): acc={ensemble_metrics['accuracy']:.4f}, "
          f"f1_macro={ensemble_metrics['f1_macro']:.4f}")
    print(f"[{cfg.project_name}] TEST (+ majority vote K={cfg.voting_window}): "
          f"acc={mjv_metrics['accuracy']:.4f}, f1_macro={mjv_metrics['f1_macro']:.4f}")
    print(f"[{cfg.project_name}] Mean inference latency/window: "
          f"{result[cfg.project_name]['mean_inference_latency_ms']:.2f} ms")

    return result
