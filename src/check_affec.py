"""Sanity-check an AFFEC download before extracting features.

python check_affec.py --root /content/affec          (folder containing sub-*/ and participants.tsv)

Prints evidence for the assumptions affec_features.py makes. Read it once:
  * every subject has events, beh and eeg files for its runs
  * video events match labelled stim_files
  * EEG: the last video onset + 3 s fits inside the EDF (onsets are seconds from EDF start)
  * EDF annotations (if any) - when they line up with the video events they are used instead
  * face stream: its re-zeroed duration covers the last video onset
  * videostream sidecars whose Columns list does not match the TSV (v1 defect; fixed in v2)
  * class balance of the 4 targets with the AFFEC authors' thresholds
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from affec_features import (NON_EEG, _json_columns, _n_fields, load_face_stream, load_trials, runs_of,
                            subjects)
from labels import AFFEC_COLS, make_labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--eeg_subjects", type=int, default=5, help="how many subjects to open EDFs for (slow)")
    a = ap.parse_args()
    root = Path(a.root)
    import mne

    subs = subjects(root)
    print(f"subjects: {len(subs)}   participants.tsv: {(root / 'participants.tsv').exists()}")
    rows, mism, ratings = [], 0, []
    for i, s in enumerate(subs):
        for r in runs_of(root, s):
            tr = load_trials(root, s, r)
            ratings.append(tr[["p_emotion_a", "p_emotion_v", "f_emotion_a", "f_emotion_v"]].values if len(tr) else
                           np.zeros((0, 4)))
            js = root / s / "beh" / f"{s}_task-fer_run-{r}_recording-videostream_physio.json"
            tsv = Path(str(js).replace(".json", ".tsv.gz"))
            if js.exists() and tsv.exists() and len(_json_columns(js)) != _n_fields(tsv):
                mism += 1
            row = dict(subject=s, run=r, video_trials=len(tr),
                       last_onset=round(tr["onset"].max(), 1) if len(tr) else np.nan)
            if i < a.eeg_subjects:
                p = root / s / "eeg" / f"{s}_task-fer_run-{r}_eeg.edf"
                if p.exists():
                    raw = mne.io.read_raw_edf(p, preload=False, verbose="ERROR")
                    row.update(eeg_sec=round(raw.times[-1], 1), eeg_fs=raw.info["sfreq"],
                               eeg_ch=sum(not NON_EEG.search(c) for c in raw.ch_names),
                               dropped=[c for c in raw.ch_names if NON_EEG.search(c)][:6],
                               n_annotations=len(raw.annotations),
                               annot_examples=list(dict.fromkeys(map(str, raw.annotations.description)))[:4])
                    row["eeg_fits"] = bool(len(tr) and tr["onset"].max() + 3 <= raw.times[-1])
                f = load_face_stream(root, s, r)
                row["face_sec"] = round(f["onset"].max(), 1) if f is not None else None
            rows.append(row)
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 220, "display.max_columns", 20, "display.max_colwidth", 60)
    print(df.head(4 * a.eeg_subjects).to_string(index=False))
    print(f"\nruns: {len(df)}   video trials total: {int(df.video_trials.sum())}   "
          f"runs with 0 trials: {(df.video_trials == 0).sum()}")
    print(f"videostream sidecars with a Columns/TSV mismatch: {mism} "
          f"({'download the v2 patch or rely on the template fallback' if mism else 'none'})")
    if "eeg_fits" in df:
        bad = df[df.eeg_fits == False]  # noqa: E712
        print(f"EEG runs where the last video onset does not fit the EDF: {len(bad)} of {df.eeg_fits.notna().sum()} checked")
        if len(bad):
            print("  -> onsets may not be relative to EDF start; look at n_annotations/annot_examples above")
    R = np.concatenate(ratings) if ratings else np.zeros((0, 4))
    for t in AFFEC_COLS:
        y = make_labels(R, t)
        y = y[y >= 0]
        print(f"{t:18s} low/medium/high = {np.bincount(y, minlength=3)}")


if __name__ == "__main__":
    main()
