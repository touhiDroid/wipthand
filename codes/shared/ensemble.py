"""
Validation-F1-weighted multinomial logistic-regression ensemble fusing the
per-link (per WiFi Tx-Rx pair) CNN class-posteriors, as described in
clinical_wipthand.pdf Section III-D-5 (Eqs. 7-10). Shared by all four
projects, since the clinical paper's baseline comparison (Section IV-E)
fuses every candidate architecture (ours, WiFine, SignFi, Sakpoonsup et al.)
with this same validation-weighted ensemble.
"""
from __future__ import annotations

import pickle
from pathlib import Path
from typing import Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score


def per_class_f1_weights(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    """Per-class validation F1 scores, L1-normalized to sum to 1 (Eq. 8)."""
    f1 = f1_score(y_true, y_pred, labels=list(range(n_classes)), average=None, zero_division=0)
    total = f1.sum()
    if total <= 0:
        return np.ones(n_classes, dtype=np.float32) / n_classes
    return (f1 / total).astype(np.float32)


class ValidationWeightedEnsemble:
    """Fuses ``P`` base-link softmax posteriors ``p_j(x) in R^C`` into
    ``z(x) = [w_1 p_1(x), ..., w_P p_P(x)]`` (Eq. 9) and fits a multinomial
    logistic-regression meta-learner ``softmax(W z(x) + b)`` (Eq. 10) on the
    held-out validation set.
    """

    def __init__(self, n_classes: int):
        self.n_classes = n_classes
        self.link_weights: dict[str, np.ndarray] = {}
        self.meta_model = LogisticRegression(max_iter=1000)

    def compute_link_weights(self, link_val_probs: dict[str, np.ndarray], y_val: np.ndarray):
        """``link_val_probs``: {link_name: (n_samples, n_classes) softmax probs}."""
        for link, probs in link_val_probs.items():
            y_pred = np.argmax(probs, axis=1)
            self.link_weights[link] = per_class_f1_weights(y_val, y_pred, self.n_classes)
        return self.link_weights

    def _weighted_feature_vector(self, link_probs: dict[str, np.ndarray], links: Sequence[str]) -> np.ndarray:
        parts = []
        for link in links:
            w = self.link_weights.get(link, np.ones(self.n_classes, dtype=np.float32))
            parts.append(link_probs[link] * w[None, :])
        return np.hstack(parts)

    def fit(self, link_val_probs: dict[str, np.ndarray], y_val: np.ndarray, links: Sequence[str]):
        self.compute_link_weights(link_val_probs, y_val)
        z = self._weighted_feature_vector(link_val_probs, links)
        self.meta_model.fit(z, y_val)
        return self

    def predict_proba(self, link_probs: dict[str, np.ndarray], links: Sequence[str]) -> np.ndarray:
        z = self._weighted_feature_vector(link_probs, links)
        return self.meta_model.predict_proba(z)

    def predict(self, link_probs: dict[str, np.ndarray], links: Sequence[str]) -> np.ndarray:
        z = self._weighted_feature_vector(link_probs, links)
        return self.meta_model.predict(z)

    def save(self, path: str | Path):
        with open(path, "wb") as fh:
            pickle.dump({"link_weights": self.link_weights, "meta_model": self.meta_model,
                         "n_classes": self.n_classes}, fh)

    @classmethod
    def load(cls, path: str | Path) -> "ValidationWeightedEnsemble":
        with open(path, "rb") as fh:
            state = pickle.load(fh)
        obj = cls(state["n_classes"])
        obj.link_weights = state["link_weights"]
        obj.meta_model = state["meta_model"]
        return obj


class UnweightedEnsemble(ValidationWeightedEnsemble):
    """Ablation baseline: multinomial LR ensemble WITHOUT validation-F1
    weighting (all link weights = 1), matching the "Unwt. Ens." row of
    Table II in clinical_wipthand.pdf.
    """

    def compute_link_weights(self, link_val_probs: dict[str, np.ndarray], y_val: np.ndarray):
        for link in link_val_probs:
            self.link_weights[link] = np.ones(self.n_classes, dtype=np.float32)
        return self.link_weights
