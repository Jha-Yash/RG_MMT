"""
Assemble model-ready arrays from the cached features (DEAP or AFFEC - same format).

Proposed model (trial level):
  de       (S, N, T, C, B)  float32       N = trials per subject (padded), T segments
  face     (S, N, T, F, D)  float16       frame features
  score    (S, N, T, F)     float32       face reliability per frame, 0 = no face
  ratings  (S, N, 4)                       NaN where padded
  valid    (S, N)           bool
  subject_keys, ch_names, dataset
Base-paper replica (DEAP only, 1-s segment level, face subjects only):
  eeg_raw (S, 40, 60, C, 128) float16, baseline-removed
  crops   (S, 40, 300, 64, 64, 3) uint8
"""
from __future__ import annotations

import os

import numpy as np

from deap_io import BASELINE_SAMPLES, EEG_CHANNELS, FS, load_subject


def _str(x):
    return x.item() if hasattr(x, "item") and np.ndim(x) == 0 else x


def load_proposed(eeg_npz: str, face_dir: str | None, frames_per_seg: int = 10,
                  subjects: list | None = None, use_probs: bool = True):
    z = np.load(eeg_npz, allow_pickle=False)
    de, ratings = z["de"], z["ratings"]
    keys = [str(k) for k in z["subject_keys"]] if "subject_keys" in z else [f"s{int(s):02d}" for s in z["subjects"]]
    dataset = str(_str(z["dataset"])) if "dataset" in z else "deap"
    ch_names = [str(c) for c in z["ch_names"]] if "ch_names" in z else EEG_CHANNELS[: de.shape[3]]
    valid = z["valid"] if "valid" in z else np.ones(de.shape[:2], bool)
    if subjects:
        want = [f"s{int(s):02d}" if str(s).isdigit() else str(s) for s in subjects]
        keep = [keys.index(k) for k in want if k in keys]
        de, ratings, valid, keys = de[keep], ratings[keep], valid[keep], [keys[i] for i in keep]
    S, NT, T = de.shape[:3]

    face, score, D = None, np.zeros((S, NT, T, frames_per_seg), np.float32), 0
    for i, k in enumerate(keys):
        p = os.path.join(face_dir, f"{k}.npz") if face_dir else None
        if not p or not os.path.exists(p):
            continue
        f = np.load(p)
        emb = f["emb"]
        if use_probs and "probs" in f:
            emb = np.concatenate([emb, f["probs"]], -1)
        if face is None:
            D = emb.shape[-1]
            face = np.zeros((S, NT, T, frames_per_seg, D), np.float16)
        n = emb.shape[1]
        per_seg = n // T
        step = max(1, per_seg // frames_per_seg)
        idx = (np.arange(T)[:, None] * per_seg + np.arange(frames_per_seg)[None, :] * step).clip(max=n - 1)
        m = min(NT, emb.shape[0])
        face[i, :m] = emb[:m][:, idx]
        score[i, :m] = f["score"][:m][:, idx]
    if face is None:  # no face features at all -> EEG-only run
        D = 775 if dataset == "deap" else 40
        face = np.zeros((S, NT, T, frames_per_seg, D), np.float16)
    score[~valid] = 0.0
    return dict(de=de.astype(np.float32), face=face, score=score, ratings=ratings, valid=valid,
                subjects=np.array(keys), face_dim=D, dataset=dataset, ch_names=ch_names)


def load_baseline(preproc_dir: str, face_dir: str, subjects: list[int], n_ch: int = 40):
    """1-s windows with the per-subject 3-s baseline mean subtracted (as in the base paper)."""
    eeg, crops, ratings, has_video = [], [], [], []
    for s in subjects:
        sd = load_subject(preproc_dir, s)
        x = sd.data[:, :n_ch]
        base = x[:, :, :BASELINE_SAMPLES].reshape(x.shape[0], n_ch, 3, FS).mean(2)      # (40,C,128)
        stim = x[:, :, BASELINE_SAMPLES:].reshape(x.shape[0], n_ch, 60, FS).transpose(0, 2, 1, 3)
        eeg.append((stim - base[:, None]).astype(np.float16))                            # (40,60,C,128)
        f = np.load(os.path.join(face_dir, f"s{s:02d}.npz"))
        if "crops64" not in f:
            raise ValueError("face features were extracted without --save_crops; re-run face_features.py")
        crops.append(f["crops64"])
        has_video.append(f["has_video"])
        ratings.append(sd.labels)
    return dict(eeg=np.stack(eeg), crops=np.stack(crops), ratings=np.stack(ratings),
                has_video=np.stack(has_video), subjects=np.array(subjects))
