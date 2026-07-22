"""
Multi-dataset train + three-cohort evaluation driver (clinical_wipthand.pdf
Section IV-E / Fig. 7).

Training
--------
Concatenates the 16 ``is_train`` sessions (each split 60/20/20 by repetition),
applies each project's feature_fn on the concatenated raw complex CSI, windows
with the fair 180/30/x3 drop-frame protocol (except ``wipt_hand``, which keeps
its speed-invariant DTW window_fn that already includes the same drop-frame
aug), trains per-link CNNs, and fits the validation-weighted ensemble.

Evaluation cohorts
------------------
1. **internal_val** – concatenated 20% test holdout of the 16 train sessions
2. **external_test** – each flag=0 volunteer session, evaluated fully (mean over sessions)
3. **clinical_test** – each T-Y patient session, evaluated fully (mean over sessions)

Accuracy uses batched predict; latency is measured on a capped number of
single-window end-to-end inferences (ensemble + majority vote warm path).
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from .cohorts import (CLINICAL_SESSIONS, EXTERNAL_SESSIONS, TRAIN_SESSIONS,
                       resolve_cohort, summarize_cohorts)
from .config import CLASS_NAMES, LABEL_TO_ID, LINK_NAMES, NUM_CLASSES
from .discord_notify import notify_discord
from .ensemble import ValidationWeightedEnsemble
from .fair_windowing import VOTING_WINDOW
from .metrics import classification_metrics, save_confusion_matrix_png, save_run_result
from .voting import sliding_majority_vote


@dataclass
class MultiExperimentConfig:
    data_root: str
    output_dir: str
    project_name: str
    links: Sequence[str] = field(default_factory=lambda: list(LINK_NAMES))
    epochs: int = 20
    batch_size: int = 64
    voting_window: int = VOTING_WINDOW
    latency_sample: int = 200   # #windows timed for latency (accuracy uses all)
    verbose: int = 2
    skip_external: bool = False
    skip_clinical: bool = False


def _encode(y) -> np.ndarray:
    return np.asarray([LABEL_TO_ID[label] for label in y], dtype=np.int64)


def _align(per_link_X: dict, per_link_y: dict):
    links = list(per_link_y.keys())
    n = min(len(per_link_y[link]) for link in links)
    if n == 0:
        return {link: per_link_X[link][:0] for link in links}, np.zeros(0, dtype=np.int64)
    y_ref = per_link_y[links[0]][:n]
    mask = np.ones(n, dtype=bool)
    for link in links[1:]:
        mask &= (per_link_y[link][:n] == y_ref)
    return {link: per_link_X[link][:n][mask] for link in links}, y_ref[mask]


def _batch_ensemble_predict(models, ensemble, X_by_link, links) -> np.ndarray:
    probs = {link: models[link].predict(X_by_link[link], verbose=0) for link in links}
    return ensemble.predict(probs, links)


def _timed_latency_ms(models, ensemble, X_by_link, links, n_sample: int) -> List[float]:
    n = len(next(iter(X_by_link.values())))
    n_sample = min(n_sample, n)
    lats = []
    for i in range(n_sample):
        t0 = time.perf_counter()
        window_probs = {
            link: models[link].predict(X_by_link[link][i:i + 1], verbose=0)
            for link in links
        }
        ensemble.predict(window_probs, links)
        lats.append((time.perf_counter() - t0) * 1000.0)
    return lats


def _eval_aligned(models, ensemble, X_by_link, y, links, voting_window, latency_sample, tag, out_dir,
                   save_per_link_cm: bool = False):
    if len(y) == 0:
        return {
            "accuracy": float("nan"), "f1_macro": float("nan"), "n_windows": 0,
            "mean_inference_latency_ms": float("nan"), "std_inference_latency_ms": float("nan"),
            "per_link": {},
        }
    fig_dir = Path(out_dir) / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    per_link_metrics = {}
    if save_per_link_cm:
        for link in links:
            preds = np.argmax(models[link].predict(X_by_link[link], verbose=0), axis=1)
            m = classification_metrics(y, preds, NUM_CLASSES)
            per_link_metrics[link] = m
            save_confusion_matrix_png(
                y, preds, CLASS_NAMES,
                fig_dir / f"confusion_{tag}_link_{link}.png",
                title=f"{tag} - Link '{link}'",
            )

    ens_preds = _batch_ensemble_predict(models, ensemble, X_by_link, links)
    mjv_preds = sliding_majority_vote(ens_preds, voting_window, NUM_CLASSES)
    ens_m = classification_metrics(y, ens_preds, NUM_CLASSES)
    mjv_m = classification_metrics(y, mjv_preds, NUM_CLASSES)
    lats = _timed_latency_ms(models, ensemble, X_by_link, links, latency_sample)

    save_confusion_matrix_png(
        y, ens_preds, CLASS_NAMES, fig_dir / f"confusion_{tag}_ensemble.png",
        title=f"{tag} - Ensemble (per-window)",
    )
    save_confusion_matrix_png(
        y, mjv_preds, CLASS_NAMES, fig_dir / f"confusion_{tag}_mjv.png",
        title=f"{tag} - Ensemble + Majority Vote",
    )
    return {
        "ensemble": ens_m,
        "majority_vote": mjv_m,
        "per_link": per_link_metrics,
        "n_windows": int(len(y)),
        "mean_inference_latency_ms": float(np.mean(lats)) if lats else float("nan"),
        "std_inference_latency_ms": float(np.std(lats)) if lats else float("nan"),
        "accuracy": mjv_m["accuracy"],
        "f1_macro": mjv_m["f1_macro"],
    }


def run_multi_experiment(
    cfg: MultiExperimentConfig,
    feature_fn_multi: Callable[[List[Path], str], dict],
    feature_fn_eval: Callable[[Path, str], dict],
    window_fn: Callable,
    build_model_fn: Callable,
) -> dict:
    """
    Parameters
    ----------
    feature_fn_multi(session_dirs, link) -> {train/val/test: (X, y)}
        Fit transforms on concatenated 16-session train split.
    feature_fn_eval(session_dir, link) -> {test: (X, y)}  (train/val may be empty)
        Apply *saved* transforms from training artifacts to one held-out session.
    window_fn(X, y_int, split, link) -> (X_win, y_win)
    build_model_fn(input_shape, n_classes) -> compiled keras Model
    """
    out_dir = Path(cfg.output_dir)
    (out_dir / "models").mkdir(parents=True, exist_ok=True)
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)

    data_root = Path(cfg.data_root)
    print(f"\n=== [{cfg.project_name}] Resolving TRAIN / INTERNAL sessions ===")
    train_res = resolve_cohort(data_root, TRAIN_SESSIONS, "train_internal")
    train_dirs = train_res.found
    if not train_dirs:
        raise RuntimeError(
            f"No training sessions found under {data_root}. "
            f"Need at least 1 of the {train_res.expected} listed train folders."
        )

    print(f"\n=== [{cfg.project_name}] Training on {train_res.n_present}/{train_res.expected} sessions ===")
    for d in train_dirs:
        print(f"  - {d.name}")

    notify_discord(
        f"Host train sessions {train_res.n_present}/{train_res.expected}. "
        f"epochs={cfg.epochs} batch={cfg.batch_size} links={','.join(cfg.links)}. "
        f"Starting feature extract + per-link fit.",
        title=f"{cfg.project_name} · start",
    )

    per_link_X = {s: {} for s in ("train", "val", "test")}
    per_link_y = {s: {} for s in ("train", "val", "test")}
    models = {}
    val_probs = {}
    input_shape = None

    for link in cfg.links:
        print(f"\n--- Link '{link}': multi-session features ---")
        raw = feature_fn_multi(train_dirs, link)
        for split in ("train", "val", "test"):
            X_raw, y_raw = raw[split]
            y_int = _encode(y_raw)
            Xw, yw = window_fn(X_raw, y_int, split, link)
            per_link_X[split][link] = Xw
            per_link_y[split][link] = yw
            print(f"  [{link}][{split}] windows={Xw.shape}")

        input_shape = per_link_X["train"][link].shape[1:]
        model = build_model_fn(input_shape, NUM_CLASSES)
        model.fit(
            per_link_X["train"][link], per_link_y["train"][link],
            validation_data=(per_link_X["val"][link], per_link_y["val"][link]),
            epochs=cfg.epochs, batch_size=cfg.batch_size, verbose=cfg.verbose,
        )
        model.save(str(out_dir / "models" / f"{link}_model.keras"))
        models[link] = model
        val_probs[link] = model.predict(per_link_X["val"][link], verbose=0)
        n_tr = len(per_link_y["train"][link])
        notify_discord(
            f"Link `{link}` done. train_windows={n_tr} shape={list(input_shape)}. "
            f"Model saved.",
            title=f"{cfg.project_name} · link {link}",
        )

    val_probs_aligned, y_val = _align(val_probs, per_link_y["val"])
    ensemble = ValidationWeightedEnsemble(NUM_CLASSES)
    ensemble.fit(val_probs_aligned, y_val, cfg.links)
    ensemble.save(out_dir / "models" / "ensemble.pkl")
    print(f"[{cfg.project_name}] ensemble weights: {ensemble.link_weights}")
    wts = {k: float(np.mean(v)) for k, v in ensemble.link_weights.items()}
    notify_discord(
        f"Ensemble fitted on val. mean link weights={wts}. "
        f"Next: internal / external / clinical eval.",
        title=f"{cfg.project_name} · ensemble",
    )

    # ----- Internal validation (concatenated 20% holdout of available train sessions) -----
    test_X, y_internal = _align(per_link_X["test"], per_link_y["test"])
    internal = _eval_aligned(
        models, ensemble, test_X, y_internal, cfg.links,
        cfg.voting_window, cfg.latency_sample, "internal_val", out_dir,
        save_per_link_cm=True,
    )
    print(f"[{cfg.project_name}] INTERNAL VAL  acc={internal['accuracy']:.4f}  "
          f"latency={internal['mean_inference_latency_ms']:.1f} ms  "
          f"(sessions {train_res.n_present}/{train_res.expected})")
    notify_discord(
        f"Internal val MJV acc={100 * internal['accuracy']:.2f}% "
        f"F1={internal.get('f1_macro', float('nan')):.3f} "
        f"lat={internal['mean_inference_latency_ms']:.1f}ms "
        f"n={internal.get('n_windows', '?')} "
        f"sessions {train_res.n_present}/{train_res.expected}.",
        title=f"{cfg.project_name} · internal_val",
    )

    cohorts = {
        "internal_val": {
            "aggregate": internal,
            "per_session": {},
            "availability": train_res.summary_dict(),
        }
    }
    availability = {"train_internal": train_res.summary_dict()}

    def _eval_session_list(sessions, tag, cohort_label):
        print(f"\n=== [{cfg.project_name}] Resolving {cohort_label} sessions ===")
        res = resolve_cohort(data_root, sessions, cohort_label)
        availability[cohort_label] = res.summary_dict()
        dirs = res.found
        per_session = {}
        accs, lats = [], []
        if not dirs:
            print(f"  [WARN] no {cohort_label} sessions available — skipping cohort eval")
            return {
                "aggregate": {
                    "mean_accuracy": float("nan"),
                    "std_accuracy": float("nan"),
                    "mean_inference_latency_ms": float("nan"),
                    "std_inference_latency_ms": float("nan"),
                    "n_sessions": 0,
                    "n_present": 0,
                    "n_expected": res.expected,
                },
                "per_session": {},
                "availability": res.summary_dict(),
            }

        for d in dirs:
            print(f"\n--- [{cfg.project_name}] {tag}: {d.name} ---")
            link_X, link_y = {}, {}
            for link in cfg.links:
                feats = feature_fn_eval(d, link)
                X_raw, y_raw = feats["test"]
                if len(y_raw) == 0:
                    print(f"  [{link}] empty test — skipping session")
                    link_X = None
                    break
                y_int = _encode(y_raw)
                Xw, yw = window_fn(X_raw, y_int, "test", link)
                link_X[link] = Xw
                link_y[link] = yw
            if link_X is None:
                per_session[d.name] = {"error": "empty"}
                continue
            X_al, y_al = _align(link_X, link_y)
            metrics = _eval_aligned(
                models, ensemble, X_al, y_al, cfg.links,
                cfg.voting_window, cfg.latency_sample, f"{tag}_{d.name}", out_dir,
            )
            per_session[d.name] = metrics
            if not np.isnan(metrics["accuracy"]):
                accs.append(metrics["accuracy"])
                lats.append(metrics["mean_inference_latency_ms"])
            print(f"  -> acc={metrics['accuracy']:.4f}  latency={metrics['mean_inference_latency_ms']:.1f} ms")

        aggregate = {
            "mean_accuracy": float(np.mean(accs)) if accs else float("nan"),
            "std_accuracy": float(np.std(accs)) if accs else float("nan"),
            "mean_inference_latency_ms": float(np.mean(lats)) if lats else float("nan"),
            "std_inference_latency_ms": float(np.std(lats)) if lats else float("nan"),
            "n_sessions": len(accs),
            "n_present": res.n_present,
            "n_expected": res.expected,
        }
        return {"aggregate": aggregate, "per_session": per_session, "availability": res.summary_dict()}

    if not cfg.skip_external:
        cohorts["external_test"] = _eval_session_list(EXTERNAL_SESSIONS, "external", "external_test")
        ext_agg = cohorts["external_test"]["aggregate"]
        print(f"[{cfg.project_name}] EXTERNAL mean acc="
              f"{ext_agg['mean_accuracy']:.4f}  "
              f"({ext_agg['n_present']}/{ext_agg['n_expected']} sessions)")
        notify_discord(
            f"External mean MJV={100 * ext_agg['mean_accuracy']:.2f}% "
            f"(±{100 * ext_agg['std_accuracy']:.2f}) "
            f"lat={ext_agg['mean_inference_latency_ms']:.1f}ms "
            f"sessions {ext_agg['n_present']}/{ext_agg['n_expected']}.",
            title=f"{cfg.project_name} · external_test",
        )
    if not cfg.skip_clinical:
        cohorts["clinical_test"] = _eval_session_list(CLINICAL_SESSIONS, "clinical", "clinical_test")
        clin_agg = cohorts["clinical_test"]["aggregate"]
        print(f"[{cfg.project_name}] CLINICAL mean acc="
              f"{clin_agg['mean_accuracy']:.4f}  "
              f"({clin_agg['n_present']}/{clin_agg['n_expected']} sessions)")
        notify_discord(
            f"Clinical mean MJV={100 * clin_agg['mean_accuracy']:.2f}% "
            f"(±{100 * clin_agg['std_accuracy']:.2f}) "
            f"lat={clin_agg['mean_inference_latency_ms']:.1f}ms "
            f"sessions {clin_agg['n_present']}/{clin_agg['n_expected']}.",
            title=f"{cfg.project_name} · clinical_test",
        )

    result = {
        cfg.project_name: {
            "cohorts": cohorts,
            "availability": availability,
            "input_shape": list(input_shape) if input_shape else None,
            "ensemble_link_weights": {k: v.tolist() for k, v in ensemble.link_weights.items()},
            "dataset_registry": summarize_cohorts(data_root),
            "fig7_percent": {
                "internal_val": 100.0 * internal["accuracy"],
                "external_test": 100.0 * cohorts.get("external_test", {}).get("aggregate", {}).get("mean_accuracy", float("nan")),
                "clinical_test": 100.0 * cohorts.get("clinical_test", {}).get("aggregate", {}).get("mean_accuracy", float("nan")),
                "internal_latency_ms": internal["mean_inference_latency_ms"],
                "external_latency_ms": cohorts.get("external_test", {}).get("aggregate", {}).get("mean_inference_latency_ms", float("nan")),
                "clinical_latency_ms": cohorts.get("clinical_test", {}).get("aggregate", {}).get("mean_inference_latency_ms", float("nan")),
            },
            "cohort_coverage": {
                "train_internal": f"{train_res.n_present}/{train_res.expected}",
                "external_test": (
                    f"{availability.get('external_test', {}).get('present', 0)}/"
                    f"{availability.get('external_test', {}).get('expected', len(EXTERNAL_SESSIONS))}"
                ),
                "clinical_test": (
                    f"{availability.get('clinical_test', {}).get('present', 0)}/"
                    f"{availability.get('clinical_test', {}).get('expected', len(CLINICAL_SESSIONS))}"
                ),
            },
        }
    }
    save_run_result(out_dir / "results.json", result)
    (out_dir / "cohort_summary.json").write_text(json.dumps(result, indent=2, default=float))

    cov = result[cfg.project_name]["cohort_coverage"]
    f7 = result[cfg.project_name]["fig7_percent"]
    print(f"\n[{cfg.project_name}] Dataset coverage:")
    for k, v in cov.items():
        print(f"  {k}: {v} present")
    notify_discord(
        f"Done. Fig7% Int={f7['internal_val']:.1f} Ext={f7['external_test']:.1f} "
        f"Clin={f7['clinical_test']:.1f}. Coverage train={cov['train_internal']} "
        f"ext={cov['external_test']} clin={cov['clinical_test']}. "
        f"Out={out_dir}",
        title=f"{cfg.project_name} · finished",
    )
    return result
