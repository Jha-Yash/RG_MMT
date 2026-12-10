"""Metrics. Balanced accuracy and macro-F1 are reported because DEAP labels are imbalanced
(more 'high' than 'low' ratings), so plain accuracy can be inflated by predicting the
majority class. 'majority_acc' is that trivial baseline for the same test fold."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score


def compute_metrics(y: np.ndarray, prob: np.ndarray) -> dict:
    pred = prob.argmax(1)
    out = {
        "acc": accuracy_score(y, pred),
        "bal_acc": balanced_accuracy_score(y, pred),
        "f1_macro": f1_score(y, pred, average="macro", zero_division=0),
        "majority_acc": np.bincount(y).max() / len(y),
    }
    try:
        if prob.shape[1] == 2:
            out["auc"] = roc_auc_score(y, prob[:, 1])
        else:
            out["auc"] = roc_auc_score(y, prob, multi_class="ovr", average="macro")
    except ValueError:            # only one class present in this fold
        out["auc"] = float("nan")
    return {k: float(v) for k, v in out.items()}


def summarize(runs: list[dict]) -> dict:
    """Mean/std per condition over the folds that have it. Some conditions (e.g. '@video_trials')
    exist only in folds where some test trials lack a face, so folds can differ in their keys."""
    conds = []
    for r in runs:
        for k, v in r.items():
            if isinstance(v, dict) and k not in conds:
                conds.append(k)
    out = {}
    for c in conds:
        have = [r[c] for r in runs if isinstance(r.get(c), dict)]
        out[c] = {}
        for m in have[0]:
            vals = np.array([h[m] for h in have if m in h], dtype=float)
            out[c][m] = {"mean": float(np.nanmean(vals)), "std": float(np.nanstd(vals)), "n_folds": len(vals)}
    return out
