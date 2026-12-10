"""
Label definitions for both datasets. Invalid / missing trials get label -1 and are
dropped by every protocol.

DEAP  ratings columns: valence, arousal, dominance, liking (1..9)
      tasks: valence | arousal | dominance | liking  -> binary, high = rating > threshold (5)
             quadrant                                -> 4 classes HVHA, HVLA, LVHA, LVLA
AFFEC ratings columns: perceived_arousal, perceived_valence, felt_arousal, felt_valence (1..9)
      tasks: perceived_arousal | perceived_valence | felt_arousal | felt_valence -> 3 classes
             low (x <= lo), medium (lo < x <= hi), high (x > hi), using the per-target
             thresholds of the AFFEC authors' code (itubrainlab/AFFEC,
             scripts/run_full_analysis.py), so results are comparable to their baselines.
"""
from __future__ import annotations

import numpy as np

DEAP_COLS = ["valence", "arousal", "dominance", "liking"]
AFFEC_COLS = ["perceived_arousal", "perceived_valence", "felt_arousal", "felt_valence"]
AFFEC_THRESHOLDS = {
    "perceived_arousal": (4.8, 6.0),
    "perceived_valence": (3.8, 5.5),
    "felt_arousal": (4.6, 6.0),
    "felt_valence": (4.3, 5.2),
}
ALL_TASKS = DEAP_COLS + ["quadrant"] + AFFEC_COLS


def dataset_of_task(task: str) -> str:
    return "affec" if task in AFFEC_COLS else "deap"


def n_classes(task: str) -> int:
    if task == "quadrant":
        return 4
    if task in AFFEC_COLS:
        return 3
    return 2


def make_labels(ratings: np.ndarray, task: str, threshold: float = 5.0) -> np.ndarray:
    """ratings (..., 4) -> int labels, -1 where the rating is NaN."""
    r = np.asarray(ratings, dtype=np.float64)
    if task in AFFEC_COLS:
        x = r[..., AFFEC_COLS.index(task)]
        lo, hi = AFFEC_THRESHOLDS[task]
        y = np.where(x <= lo, 0, np.where(x <= hi, 1, 2))
        bad = np.isnan(x)
    elif task in DEAP_COLS:
        x = r[..., DEAP_COLS.index(task)]
        y = (x > threshold).astype(int)
        bad = np.isnan(x)
    elif task == "quadrant":
        v, a = r[..., 0], r[..., 1]
        hv, ha = v > threshold, a > threshold
        y = np.where(hv & ha, 0, np.where(hv & ~ha, 1, np.where(~hv & ha, 2, 3)))
        bad = np.isnan(v) | np.isnan(a)
    else:
        raise ValueError(f"unknown task {task}")
    y = y.astype(np.int64)
    y[bad] = -1
    return y
