"""Sanity-check a DEAP download before spending GPU time.

python check_dataset.py --root /content/deap
expects  <root>/data_preprocessed_python/s01.dat..s32.dat
         <root>/metadata/participant_ratings.csv   (from metadata_csv.zip)
         <root>/face_video/s01..s22/sXX_trialYY.avi
"""
import argparse
import os

import cv2
import numpy as np

from deap_io import FACE_SUBJECTS, N_SUBJECTS, experiment_index_to_video, load_subject, load_trial_to_experiment_map


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    a = ap.parse_args()
    pre = os.path.join(a.root, "data_preprocessed_python")
    csv = os.path.join(a.root, "metadata", "participant_ratings.csv")
    vid = os.path.join(a.root, "face_video")
    ok = True

    missing = [s for s in range(1, N_SUBJECTS + 1) if not os.path.exists(os.path.join(pre, f"s{s:02d}.dat"))]
    print(f"preprocessed files missing: {missing or 'none'}")
    ok &= not missing
    sd = load_subject(pre, 1)
    print(f"s01 data {sd.data.shape}, labels {sd.labels.shape}, label range {sd.labels.min():.2f}-{sd.labels.max():.2f}")

    rmap = load_trial_to_experiment_map(csv)
    print(f"ratings csv: {len(rmap)} participants")
    # the csv ratings for (participant, Experiment_id) must equal labels[Experiment_id-1] in the .dat
    import pandas as pd
    df = pd.read_csv(csv)
    r1 = df[df.Participant_id == 1].sort_values("Experiment_id")[["Valence", "Arousal", "Dominance", "Liking"]].values
    diff = np.abs(r1 - sd.labels).max()
    print(f"csv vs .dat label agreement for s01 (max abs diff, should be ~0): {diff:.4f}")
    ok &= diff < 1e-3

    total, dur = 0, []
    for s in FACE_SUBJECTS:
        m = experiment_index_to_video(vid, rmap, s)
        have = [p for p in m.values() if p]
        total += len(have)
        if not have:
            print(f"  s{s:02d}: no face videos found")
        elif len(have) < 40:
            print(f"  s{s:02d}: {len(have)}/40 videos (missing experiment ids: {[i + 1 for i, p in m.items() if not p]})")
        if have:
            cap = cv2.VideoCapture(have[0])
            n, fps = cap.get(cv2.CAP_PROP_FRAME_COUNT), cap.get(cv2.CAP_PROP_FPS)
            dur.append(n / fps if fps else 0)
            cap.release()
    print(f"face videos found: {total} (official: 22 participants, some last trials missing for s03,s05,s11,s14)")
    print(f"first-video duration per subject: {np.round(dur, 2)} s  (expected ~59 s at 50 fps)")
    print("\nALL CHECKS PASSED" if ok and total > 0 else "\nCHECK THE MESSAGES ABOVE")


if __name__ == "__main__":
    main()
