"""
EEG feature extraction: band-wise Differential Entropy (DE) per segment,
with per-trial baseline correction.

Why DE: for a band-limited signal that is approximately Gaussian,
DE = 0.5 * log(2*pi*e*sigma^2). It is the most widely used hand-crafted EEG
emotion feature (Duan et al., 2013) and is cheap enough for free Colab.

Leakage note: baseline correction uses only the 3-second pre-trial baseline of
the *same* trial, so it carries no information across trials or subjects.
Feature standardisation (z-scoring) is NOT done here; it is fitted on the
training fold only, inside train.py.
"""
from __future__ import annotations

import argparse
import os

import numpy as np
from scipy.signal import butter, sosfiltfilt

from deap_io import BASELINE_SAMPLES, EEG_CHANNELS, FS, N_SUBJECTS, load_subject

# DEAP preprocessed data is already band-passed 4-45 Hz, so delta is absent.
BANDS = {"theta": (4, 8), "alpha": (8, 14), "beta": (14, 31), "gamma": (31, 45)}


def _band_filter(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    sos = butter(4, [lo, hi], btype="bandpass", fs=FS, output="sos")
    return sosfiltfilt(sos, x, axis=-1)


def differential_entropy(x: np.ndarray) -> np.ndarray:
    var = np.var(x, axis=-1)
    return 0.5 * np.log(2 * np.pi * np.e * (var + 1e-8))


def trial_de_features(trial: np.ndarray, seg_sec: float = 4.0, baseline_correct: bool = True) -> np.ndarray:
    """trial: (C, 8064) -> (T, C, n_bands) DE features, T = 60 / seg_sec."""
    seg = int(seg_sec * FS)
    stim = trial.shape[-1] - BASELINE_SAMPLES
    n_seg = stim // seg
    out = np.zeros((n_seg, trial.shape[0], len(BANDS)), dtype=np.float32)
    for b, (lo, hi) in enumerate(BANDS.values()):
        xf = _band_filter(trial, lo, hi)            # filter whole trial once (no edge effects per segment)
        base = xf[:, :BASELINE_SAMPLES]
        stim_x = xf[:, BASELINE_SAMPLES:BASELINE_SAMPLES + n_seg * seg]
        segs = stim_x.reshape(trial.shape[0], n_seg, seg).transpose(1, 0, 2)  # (T, C, seg)
        de = differential_entropy(segs)
        if baseline_correct:
            de = de - differential_entropy(base)[None, :]
        out[:, :, b] = de
    return out


def extract_all(preproc_dir: str, out_path: str, seg_sec: float = 4.0, n_eeg: int = 32,
                subjects: list[int] | None = None) -> None:
    subjects = subjects or list(range(1, N_SUBJECTS + 1))
    feats, ratings = [], []
    for s in subjects:
        sd = load_subject(preproc_dir, s)
        f = np.stack([trial_de_features(sd.data[t, :n_eeg], seg_sec) for t in range(sd.data.shape[0])])
        feats.append(f)
        ratings.append(sd.labels)
        print(f"  s{s:02d}: DE {f.shape}")
    de_arr = np.stack(feats)
    np.savez_compressed(out_path, de=de_arr, ratings=np.stack(ratings),
                        subjects=np.array(subjects), seg_sec=seg_sec,
                        subject_keys=np.array([f"s{s:02d}" for s in subjects]),
                        ch_names=np.array(EEG_CHANNELS[:n_eeg]), dataset="deap",
                        valid=np.ones(de_arr.shape[:2], bool), bands=np.array(list(BANDS)))
    print(f"saved {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Extract baseline-corrected DE features from DEAP")
    ap.add_argument("--preproc_dir", required=True, help="folder with s01.dat ... s32.dat")
    ap.add_argument("--out", default="features/eeg_de.npz")
    ap.add_argument("--seg_sec", type=float, default=4.0)
    ap.add_argument("--subjects", type=int, nargs="*")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    extract_all(a.preproc_dir, a.out, a.seg_sec, subjects=a.subjects)
