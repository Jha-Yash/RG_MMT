"""
Generate a small FAKE dataset with exactly the DEAP file layout, to test the whole
pipeline before (or without) the real data. Nothing here is real EEG.

  <out>/data_preprocessed_python/sXX.dat   pickled {'data': 40x40x8064, 'labels': 40x4}
  <out>/metadata/participant_ratings.csv   Participant_id, Trial, Experiment_id, ratings
  <out>/face_video/sXX/sXX_trialYY.avi     presentation order, like the real dataset

Built-in checks:
  * EEG alpha power in frontal channels encodes valence (weakly, subject-specific gain).
  * The face 'smile' encodes valence of the Experiment_id the video belongs to. If the
    trial -> Experiment_id mapping in the pipeline were wrong, face-only accuracy would
    drop to chance. That is the test.
  * The last 2 videos of subject 3 are deleted, like the real dataset's missing trials.
"""
import argparse
import os
import pickle

import cv2
import numpy as np

FS, N_T, N_SAMP = 128, 40, 8064


def eeg_trial(rng, val, aro, gain):
    t = np.arange(N_SAMP) / FS
    x = rng.standard_normal((40, N_SAMP)).astype(np.float32) * 2.0
    x = np.cumsum(x, axis=1) * 0.05 + x                      # a bit of 1/f flavour
    stim = t >= 3.0
    alpha = (val - 5) / 4 * gain                              # valence -> frontal alpha
    beta = (aro - 5) / 4 * gain                               # arousal -> central beta
    for ch in [0, 1, 2, 16, 17, 19]:
        x[ch] += stim * (2.0 + alpha) * np.sin(2 * np.pi * 10 * t + rng.uniform(0, 6.28))
    for ch in [6, 23, 24]:
        x[ch] += stim * (1.5 + beta) * np.sin(2 * np.pi * 20 * t + rng.uniform(0, 6.28))
    return x


def face_video(path, val, rng, seconds=59.05, fps=10, size=(160, 120)):
    w, h = size
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    smile = (val - 5) / 4                                     # -1..1
    for i in range(int(seconds * fps)):
        img = np.full((h, w, 3), 90, np.uint8)
        cx, cy = w // 2 + int(3 * np.sin(i / 7)), h // 2
        cv2.ellipse(img, (cx, cy), (35, 45), 0, 0, 360, (170, 190, 220), -1)
        cv2.circle(img, (cx - 12, cy - 10), 4, (40, 40, 40), -1)
        cv2.circle(img, (cx + 12, cy - 10), 4, (40, 40, 40), -1)
        curv = int(12 * (smile + 0.25 * rng.standard_normal()))
        cv2.ellipse(img, (cx, cy + 18), (14, max(1, abs(curv))), 0,
                    0 if curv >= 0 else 180, 180 if curv >= 0 else 360, (60, 40, 120), 2)
        vw.write(img)
    vw.release()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="synthetic_deap")
    ap.add_argument("--n_subjects", type=int, default=6)
    ap.add_argument("--n_face_subjects", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    pre = os.path.join(a.out, "data_preprocessed_python")
    os.makedirs(pre, exist_ok=True)
    os.makedirs(os.path.join(a.out, "metadata"), exist_ok=True)
    rows = []
    for s in range(1, a.n_subjects + 1):
        ratings = rng.uniform(1, 9, (N_T, 4)).astype(np.float32)
        gain = rng.uniform(0.6, 1.4)
        data = np.stack([eeg_trial(rng, r[0], r[1], gain) for r in ratings])
        with open(os.path.join(pre, f"s{s:02d}.dat"), "wb") as f:
            pickle.dump({"data": data, "labels": ratings}, f, protocol=2)
        order = rng.permutation(N_T) + 1                      # presentation trial k shows Experiment_id order[k-1]
        for trial, exp in enumerate(order, 1):
            r = ratings[exp - 1]
            rows.append((s, trial, exp, 0, *r, 3))
            if s <= a.n_face_subjects:
                d = os.path.join(a.out, "face_video", f"s{s:02d}")
                os.makedirs(d, exist_ok=True)
                if not (s == 3 and trial > 38):
                    face_video(os.path.join(d, f"s{s:02d}_trial{trial:02d}.avi"), r[0], rng)
        print(f"s{s:02d} done")
    import pandas as pd
    pd.DataFrame(rows, columns=["Participant_id", "Trial", "Experiment_id", "Start_time", "Valence",
                                "Arousal", "Dominance", "Liking", "Familiarity"]).to_csv(
        os.path.join(a.out, "metadata", "participant_ratings.csv"), index=False)


if __name__ == "__main__":
    main()
