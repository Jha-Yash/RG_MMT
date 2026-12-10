"""
DEAP dataset I/O.

Facts this module relies on (from the official DEAP readme,
https://www.eecs.qmul.ac.uk/mmv/datasets/deap/readme.html):

* data_preprocessed_python/sXX.dat is a pickled dict with
    data   : 40 x 40 x 8064   (trial x channel x sample), 128 Hz
    labels : 40 x 4           (valence, arousal, dominance, liking), 1..9
* Each trial = 3 s pre-trial baseline (384 samples) + 60 s stimulus (7680 samples).
* Channels 1-32 are EEG in the *Geneva* order (below); 33-40 are peripheral
  (hEOG, vEOG, zEMG, tEMG, GSR, Resp, Plethysmograph, Temp).
* Trials in the preprocessed files are ordered by **Experiment_id** (video id),
  NOT by presentation order.
* Face videos (participants 1-22 only) are face_video/sXX/sXX_trialYY.avi where
  YY is the **presentation order**. The mapping Trial -> Experiment_id is in
  participant_ratings.csv. Participants 3, 5, 11, 14 miss some of the last trials.

Getting this mapping wrong silently pairs every face video with the EEG of a
different video, which is the single most common bug in EEG+face DEAP code.
"""
from __future__ import annotations

import os
import pickle
from dataclasses import dataclass

import numpy as np

FS = 128
BASELINE_SAMPLES = 3 * FS          # 384
TRIAL_SAMPLES = 60 * FS            # 7680
N_TRIALS = 40
N_SUBJECTS = 32
FACE_SUBJECTS = list(range(1, 23))  # participants with frontal face video

# EEG channel order of the preprocessed files (Geneva order).
EEG_CHANNELS = [
    "Fp1", "AF3", "F3", "F7", "FC5", "FC1", "C3", "T7", "CP5", "CP1",
    "P3", "P7", "PO3", "O1", "Oz", "Pz", "Fp2", "AF4", "Fz", "F4",
    "F8", "FC6", "FC2", "Cz", "C4", "T8", "CP6", "CP2", "P4", "P8",
    "PO4", "O2",
]
PERIPHERAL_CHANNELS = ["hEOG", "vEOG", "zEMG", "tEMG", "GSR", "Resp", "Plet", "Temp"]
LABEL_NAMES = ["valence", "arousal", "dominance", "liking"]

# Frontal subset used for the "wearable headband" robustness scenario.
FRONTAL_CHANNELS = ["Fp1", "Fp2", "AF3", "AF4"]


@dataclass
class SubjectData:
    subject: int
    data: np.ndarray    # (40, 40, 8064) float32
    labels: np.ndarray  # (40, 4) float32


def load_subject(preproc_dir: str, subject: int) -> SubjectData:
    """Load one sXX.dat file. The files were written with Python-2 cPickle,
    so encoding='latin1' is required under Python 3."""
    path = os.path.join(preproc_dir, f"s{subject:02d}.dat")
    with open(path, "rb") as f:
        d = pickle.load(f, encoding="latin1")
    data = np.asarray(d["data"], dtype=np.float32)
    labels = np.asarray(d["labels"], dtype=np.float32)
    if data.shape != (N_TRIALS, 40, BASELINE_SAMPLES + TRIAL_SAMPLES):
        raise ValueError(f"{path}: unexpected data shape {data.shape}")
    if labels.shape != (N_TRIALS, 4):
        raise ValueError(f"{path}: unexpected labels shape {labels.shape}")
    return SubjectData(subject, data, labels)


def load_trial_to_experiment_map(ratings_csv: str) -> dict[int, dict[int, int]]:
    """Return {participant: {presentation_trial: experiment_id}} (all 1-based)."""
    import pandas as pd

    df = pd.read_csv(ratings_csv)
    df.columns = [c.strip() for c in df.columns]
    needed = {"Participant_id", "Trial", "Experiment_id"}
    if not needed.issubset(df.columns):
        raise ValueError(f"{ratings_csv} must contain columns {needed}, got {list(df.columns)}")
    out: dict[int, dict[int, int]] = {}
    for p, t, e in df[["Participant_id", "Trial", "Experiment_id"]].itertuples(index=False):
        out.setdefault(int(p), {})[int(t)] = int(e)
    return out


def face_video_path(face_dir: str, subject: int, trial: int) -> str:
    """Path of the face video for presentation-order trial `trial` (1-based)."""
    return os.path.join(face_dir, f"s{subject:02d}", f"s{subject:02d}_trial{trial:02d}.avi")


def experiment_index_to_video(face_dir: str, ratings_map: dict, subject: int) -> dict[int, str | None]:
    """Map 0-based index into the preprocessed `data` array (Experiment_id - 1)
    to the matching face-video path, or None if that video does not exist."""
    out: dict[int, str | None] = {i: None for i in range(N_TRIALS)}
    if subject not in ratings_map:
        return out
    for trial, exp_id in ratings_map[subject].items():
        p = face_video_path(face_dir, subject, trial)
        out[exp_id - 1] = p if os.path.exists(p) else None
    return out


def make_labels(ratings: np.ndarray, task: str, threshold: float = 5.0) -> np.ndarray:
    """ratings: (..., 4) raw 1..9 ratings -> integer class labels.

    valence / arousal / dominance / liking : binary, high = rating > threshold
    quadrant : 4-class HVHA=0, HVLA=1, LVHA=2, LVLA=3 (Russell circumplex)

    The '> 5' convention (5 counts as low) follows Khan et al. (2025). Report the
    class balance you get: it is skewed towards 'high' in DEAP, which is why
    balanced accuracy and macro-F1 are reported alongside accuracy.
    """
    if task in LABEL_NAMES:
        return (ratings[..., LABEL_NAMES.index(task)] > threshold).astype(np.int64)
    if task == "quadrant":
        hv = ratings[..., 0] > threshold
        ha = ratings[..., 1] > threshold
        return np.where(hv & ha, 0, np.where(hv & ~ha, 1, np.where(~hv & ha, 2, 3))).astype(np.int64)
    raise ValueError(f"unknown task {task}")


def n_classes(task: str) -> int:
    return 4 if task == "quadrant" else 2
