"""
Generate a small FAKE dataset in the AFFEC BIDS layout (as documented by the authors' devkit,
github.com/itubrainlab/AFFEC) to test affec_features.py + train.py without the 22 GB download.
Nothing here is real data.

  <out>/participants.tsv
  <out>/sub-xxx/sub-xxx_task-fer_run-R_events.tsv          onset, duration, flag (text|video), stim_file
  <out>/sub-xxx/beh/sub-xxx_task-fer_run-R_beh.tsv         stim_file, trial, trial_type, p/f_emotion_a/v
  <out>/sub-xxx/beh/..._recording-videostream_physio.tsv.gz + .json   (no header row, 'Columns' in JSON)
  <out>/sub-xxx/eeg/sub-xxx_task-fer_run-R_eeg.edf         63 EEG channels, 256 Hz

Built-in checks:
  * felt valence drives frontal alpha in EEG and AU12 in the face stream
  * one subject's sidecar JSON lists too few columns (the v1 release defect) -> template fallback
  * one run has no videostream file -> face reliability 0 for those trials
  * the face stream starts at an arbitrary clock value -> must be re-zeroed like the devkit does
"""
import argparse
import gzip
import json
from pathlib import Path

import mne
import numpy as np
import pandas as pd

CH = ["Fp1", "Fp2", "AF7", "AF3", "AFz", "AF4", "AF8", "F7", "F5", "F3", "F1", "Fz", "F2", "F4", "F6", "F8",
      "FT7", "FC5", "FC3", "FC1", "FCz", "FC2", "FC4", "FC6", "FT8", "T7", "C5", "C3", "C1", "Cz", "C2", "C4",
      "C6", "T8", "TP7", "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6", "TP8", "P7", "P5", "P3", "P1", "Pz",
      "P2", "P4", "P6", "P8", "PO7", "PO3", "POz", "PO4", "PO8", "O1", "Oz", "O2", "Iz", "FT9", "FT10"]
AUS = ["01", "02", "04", "05", "06", "07", "09", "10", "12", "14", "15", "17", "20", "23", "25", "26", "45"]
FS, FACE_HZ = 256, 40


def face_columns():
    cols = ["frame", " face_id", " timestamp", " confidence", " success"]
    cols += [f" gaze_angle_{a}" for a in "xy"] + [f" pose_R{a}" for a in "xyz"]
    cols += [f" x_{i}" for i in range(68)] + [f" y_{i}" for i in range(68)]
    cols += [f" AU{a}_r" for a in AUS] + [f" AU{a}_c" for a in AUS + ["28"]]
    return cols


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="synthetic_affec")
    ap.add_argument("--n_subjects", type=int, default=6)
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--trials_per_run", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    root = Path(a.out)
    root.mkdir(parents=True, exist_ok=True)
    subs = [f"sub-{''.join(rng.choice(list('abcdefghijklmnopqrstuvwxyz'), 3))}" for _ in range(a.n_subjects)]
    pd.DataFrame({"participant_id": subs, "age ": rng.integers(20, 40, len(subs)),
                  "gender": rng.choice(["m", "f"], len(subs))}).to_csv(root / "participants.tsv", sep="\t", index=False)
    cols = face_columns()
    for si, sub in enumerate(subs):
        (root / sub / "beh").mkdir(parents=True, exist_ok=True)
        (root / sub / "eeg").mkdir(parents=True, exist_ok=True)
        gain = rng.uniform(0.7, 1.3)
        for run in range(a.runs):
            n = a.trials_per_run
            stim = [f"{1000 + rng.integers(0, 91)}_{e}_{run}_{k}.flv" for k, e in
                    enumerate(rng.choice(["ANG", "DIS", "FEA", "HAP", "NEU", "SAD"], n))]
            fv = rng.uniform(1, 9, n)
            fa = rng.uniform(1, 9, n)
            pv = np.clip(fv + rng.normal(0, 1, n), 1, 9)
            pa = np.clip(fa + rng.normal(0, 1, n), 1, 9)
            # timeline: 4 s text, 3 s video, 6 s rating, per trial
            t_text = 5.0 + np.arange(n) * 13.0
            t_vid = t_text + 4.0
            dur = 5.0 + n * 13.0 + 5.0
            ev = pd.DataFrame({"onset": np.r_[t_text, t_vid], "duration": np.r_[np.full(n, 4.0), np.full(n, 3.0)],
                               "flag": ["text"] * n + ["video"] * n, "stim_file": stim + stim}).sort_values("onset")
            ev.to_csv(root / sub / f"{sub}_task-fer_run-{run}_events.tsv", sep="\t", index=False)
            pd.DataFrame({"stim_file": stim, "trial": np.arange(n) + run * n,
                          "trial_type": [s.split("_")[1] for s in stim],
                          "p_emotion_a": pa.round(2), "p_emotion_v": pv.round(2),
                          "f_emotion_a": fa.round(2), "f_emotion_v": fv.round(2)}).to_csv(
                root / sub / "beh" / f"{sub}_task-fer_run-{run}_beh.tsv", sep="\t", index=False)
            # EEG
            t = np.arange(int(dur * FS)) / FS
            x = rng.standard_normal((len(CH), len(t))) * 10e-6
            for k in range(n):
                m = (t >= t_vid[k]) & (t < t_vid[k] + 3)
                amp = (1.0 + gain * (fv[k] - 5) / 4) * 8e-6
                for ch in ["Fp1", "Fp2", "AF3", "AF4", "F3", "F4", "Fz"]:
                    x[CH.index(ch), m] += amp * np.sin(2 * np.pi * 10 * t[m] + rng.uniform(0, 6.3))
                ampb = (1.0 + gain * (fa[k] - 5) / 4) * 5e-6
                for ch in ["C3", "C4", "Cz"]:
                    x[CH.index(ch), m] += ampb * np.sin(2 * np.pi * 20 * t[m] + rng.uniform(0, 6.3))
            raw = mne.io.RawArray(x, mne.create_info(CH, FS, "eeg"), verbose="ERROR")
            mne.export.export_raw(str(root / sub / "eeg" / f"{sub}_task-fer_run-{run}_eeg.edf"), raw,
                                  fmt="edf", overwrite=True, verbose="ERROR")
            json.dump({"SamplingFrequency": FS, "EEGReference": "left earlobe", "TaskName": "fer"},
                      open(root / sub / "eeg" / f"{sub}_task-fer_run-{run}_eeg.json", "w"))
            # face stream (skip one run to test missing face)
            if si == 1 and run == 1:
                continue
            tf = np.arange(int(dur * FACE_HZ)) / FACE_HZ
            clock0 = 1.7e9 + rng.uniform(0, 1e5)          # arbitrary absolute clock, re-zeroed by the loader
            F = np.zeros((len(tf), len(cols)))
            F[:, 0] = np.arange(len(tf))
            F[:, 2] = clock0 + tf
            F[:, 3] = rng.uniform(0.85, 0.98, len(tf))
            F[:, 4] = (rng.random(len(tf)) > 0.05).astype(float)
            F[:, 5:10] = rng.normal(0, 0.1, (len(tf), 5))
            F[:, 10:146] = rng.normal(300, 20, (len(tf), 136))
            au0 = cols.index(" AU01_r")
            F[:, au0:au0 + len(AUS)] = np.abs(rng.normal(0.3, 0.2, (len(tf), len(AUS))))
            for k in range(n):
                m = (tf >= t_vid[k]) & (tf < t_vid[k] + 3)
                F[m, cols.index(" AU12_r")] += max(0, (fv[k] - 3) / 2) + rng.normal(0, 0.3)
                F[m, cols.index(" AU04_r")] += max(0, (5 - fv[k]) / 2) + rng.normal(0, 0.3)
            c0 = cols.index(" AU01_c")
            F[:, c0:] = (rng.random((len(tf), len(cols) - c0)) > 0.7).astype(float)
            base = root / sub / "beh" / f"{sub}_task-fer_run-{run}_recording-videostream_physio"
            with gzip.open(str(base) + ".tsv.gz", "wt") as f:
                np.savetxt(f, F, delimiter="\t", fmt="%.4f")
            cols_json = cols[:120] if si == 2 else cols        # v1 defect: Columns list shorter than the TSV
            json.dump({"SamplingFrequency": FACE_HZ, "StartTime": 0, "Columns": cols_json},
                      open(str(base) + ".json", "w"))
        print(f"{sub} done")


if __name__ == "__main__":
    main()
