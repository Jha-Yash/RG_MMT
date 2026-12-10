"""
AFFEC (Sekiavandi et al., arXiv:2504.18969, 2025; Zenodo 10.5281/zenodo.14794876)
-> the same feature files the DEAP pipeline produces, so train.py runs unchanged.

Layout (BIDS, as in the authors' devkit github.com/itubrainlab/AFFEC):
  <root>/participants.tsv
  <root>/sub-XXX/sub-XXX_task-fer_run-R_events.tsv          onset, duration, flag, stim_file
  <root>/sub-XXX/beh/sub-XXX_task-fer_run-R_beh.tsv         stim_file, trial, trial_type,
                                                            p_emotion_a, p_emotion_v, f_emotion_a, f_emotion_v
  <root>/sub-XXX/beh/sub-XXX_task-fer_run-R_recording-videostream_physio.tsv.gz (+ .json 'Columns')
                                                            OpenFace-style: confidence, success, AUxx_r, AUxx_c, ...
  <root>/sub-XXX/eeg/sub-XXX_task-fer_run-R_eeg.edf         63 EEG channels, 256 Hz

Alignment conventions (follow the devkit's loader, which is the authors' own code):
  * a trial = an events row with flag == 'video'; its stimulus window is [onset, onset + duration] (~3 s)
  * labels are matched to events by stim_file
  * the videostream 'onset' column is re-zeroed to its first sample, then sliced by event onset
  * EEG: event onset is taken as seconds from the start of the EDF (BIDS convention). If the EDF
    carries one annotation per video event, those are used instead and the log says so.
    check_affec.py prints the evidence; look at it before training.

Per trial we store T segments of `seg_sec` (default 3 x 1 s):
  EEG  : differential entropy in 5 bands per channel, minus the 1-s pre-stimulus baseline DE
  face : OpenFace AU intensities (_r), AU presence (_c), head pose, gaze angles, sampled at
         `frames_per_seg` frames per segment; reliability = confidence if success == 1 else 0
Outputs
  <out>/eeg_de.npz : de (S,N,T,C,5) ratings (S,N,4) valid (S,N) subject_keys ch_names stim (S,N) dataset
  <out>/face/<subject>.npz : emb (N, T*F, D) score (N, T*F) has_video (N,) feature_names
N = the largest number of usable trials of any subject; shorter subjects are padded, valid=False.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, iirnotch, sosfiltfilt, filtfilt

BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 14), "beta": (14, 31), "gamma": (31, 45)}
RATING_COLS = ["p_emotion_a", "p_emotion_v", "f_emotion_a", "f_emotion_v"]  # -> labels.AFFEC_COLS order
# Channels that are not scalp EEG. Matched as whole tokens so midline electrodes (Fz, Cz, AFz...) survive.
NON_EEG = re.compile(r"^(?:EEG\s*)?(?:[HV]?EOG.*|ECG.*|EKG.*|EMG.*|GSR.*|TRIG.*|STATUS|STI\d*|EVENT.*|MARK.*|"
                     r"ACC.*|ACCEL.*|ACC[_ ]?[XYZ]|ACCEL[_ ]?[XYZ]|PHOTO.*|RESP.*|TEMP.*)$", re.I)


# ----------------------------------------------------------------------------- discovery
def subjects(root: Path) -> list[str]:
    return sorted(p.name for p in root.glob("sub-*") if p.is_dir())


def runs_of(root: Path, sub: str) -> list[int]:
    rs = set()
    for p in list((root / sub).glob(f"{sub}_task-fer_run-*_events.tsv")) + \
             list((root / sub / "eeg").glob(f"{sub}_task-fer_run-*_events.tsv")):
        m = re.search(r"run-(\d+)", p.name)
        if m:
            rs.add(int(m.group(1)))
    return sorted(rs)


def events_path(root: Path, sub: str, run: int) -> Path | None:
    for p in [root / sub / f"{sub}_task-fer_run-{run}_events.tsv",
              root / sub / "eeg" / f"{sub}_task-fer_run-{run}_events.tsv"]:
        if p.exists():
            return p
    return None


# ----------------------------------------------------------------------------- tables
def load_trials(root: Path, sub: str, run: int) -> pd.DataFrame:
    """One row per video trial: stim_file, onset, duration, the 4 ratings, run."""
    ep = events_path(root, sub, run)
    bp = root / sub / "beh" / f"{sub}_task-fer_run-{run}_beh.tsv"
    if ep is None or not bp.exists():
        return pd.DataFrame()
    ev = pd.read_csv(ep, sep="\t")
    beh = pd.read_csv(bp, sep="\t")
    ev["onset"] = pd.to_numeric(ev["onset"], errors="coerce")
    ev = ev.dropna(subset=["onset"])
    if "flag" in ev.columns:
        vid = ev[ev["flag"].astype(str).str.lower() == "video"].copy()
    else:
        vid = ev.copy()
    if "duration" in vid.columns:
        vid["duration"] = pd.to_numeric(vid["duration"], errors="coerce").fillna(3.0)
    else:
        vid["duration"] = 3.0
    if "stim_file" not in vid.columns or "stim_file" not in beh.columns:
        return pd.DataFrame()
    vid = vid.drop_duplicates("stim_file", keep="first")
    keep = ["stim_file"] + [c for c in RATING_COLS if c in beh.columns] + \
           [c for c in ["trial", "trial_type"] if c in beh.columns]
    beh = beh[keep].drop_duplicates("stim_file", keep="first")
    df = vid[["stim_file", "onset", "duration"]].merge(beh, on="stim_file", how="inner")
    if "trial_type" in df.columns:  # drop practice trials if they are marked as such
        df = df[~df["trial_type"].astype(str).str.contains("practice", case=False)]
    for c in RATING_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce") if c in df.columns else np.nan
    df["run"] = run
    return df.sort_values("onset").reset_index(drop=True)


def _json_columns(p: Path) -> list[str]:
    try:
        cols = json.load(open(p)).get("Columns", [])
        return cols if isinstance(cols, list) else []
    except Exception:
        return []


def _n_fields(tsv_gz: Path) -> int:
    try:
        with gzip.open(tsv_gz, "rt", errors="ignore") as f:
            line = f.readline().rstrip("\n")
        return line.count("\t") + 1 if line else 0
    except Exception:
        return 0


_TEMPLATES: dict[int, list[str]] = {}


def _templates(root: Path) -> dict[int, list[str]]:
    if not _TEMPLATES:
        for jp in root.glob("sub-*/beh/*_recording-videostream_physio.json"):
            c = _json_columns(jp)
            if c:
                _TEMPLATES.setdefault(len(c), c)
    return _TEMPLATES


def load_face_stream(root: Path, sub: str, run: int) -> pd.DataFrame | None:
    """OpenFace-style stream with clean column names and onset re-zeroed (devkit convention).
    Handles the v1 sidecars whose 'Columns' list is shorter than the TSV (fixed in v2)."""
    base = root / sub / "beh" / f"{sub}_task-fer_run-{run}_recording-videostream_physio"
    tsv, js = Path(str(base) + ".tsv.gz"), Path(str(base) + ".json")
    if not tsv.exists() or not js.exists():
        return None
    n = _n_fields(tsv)
    cols = _json_columns(js)
    if len(cols) != n:
        cols = _templates(root).get(n) or (cols[:n] + [f"col_{i}" for i in range(len(cols), n)])
    if n <= 3:   # truncated run (listed in videostream_unresolved_runs.csv): no usable face data
        return None
    cols = [str(c).strip() for c in cols]
    want = lambda c: (c in ("onset", "timestamp", "confidence", "success") or re.fullmatch(r"AU\d+_[rc]", c)
                      or c in ("pose_Rx", "pose_Ry", "pose_Rz", "gaze_angle_x", "gaze_angle_y"))
    try:
        df = pd.read_csv(tsv, sep="\t", header=None, names=cols, usecols=lambda c: bool(want(c)),
                         compression="gzip", engine="c", on_bad_lines="skip", low_memory=False)
    except Exception:
        return None
    tcol = "onset" if "onset" in df.columns else "timestamp" if "timestamp" in df.columns else None
    if tcol is None:
        return None
    df = df.apply(pd.to_numeric, errors="coerce").rename(columns={tcol: "onset"}).dropna(subset=["onset"])
    if df.empty:
        return None
    df["onset"] -= df["onset"].iloc[0]
    return df.sort_values("onset").reset_index(drop=True)


def face_feature_columns(df: pd.DataFrame) -> list[str]:
    au_r = sorted(c for c in df.columns if re.fullmatch(r"AU\d+_r", c))
    au_c = sorted(c for c in df.columns if re.fullmatch(r"AU\d+_c", c))
    other = [c for c in ["pose_Rx", "pose_Ry", "pose_Rz", "gaze_angle_x", "gaze_angle_y"] if c in df.columns]
    return au_r + au_c + other


# ----------------------------------------------------------------------------- EEG
def load_eeg(root: Path, sub: str, run: int):
    import mne

    p = root / sub / "eeg" / f"{sub}_task-fer_run-{run}_eeg.edf"
    if not p.exists():
        return None
    raw = mne.io.read_raw_edf(p, preload=True, verbose="ERROR")
    picks = [c for c in raw.ch_names if not NON_EEG.search(c)]
    return raw, picks


def video_onsets_from_annotations(raw, n_expected: int):
    """Use EDF annotations as trial onsets when there is exactly one per video event."""
    ann = raw.annotations
    if len(ann) == 0:
        return None
    desc = np.array([str(d).lower() for d in ann.description])
    for key in ("video", "stim", "mp4", "flv"):
        m = np.array([key in d for d in desc])
        if m.sum() == n_expected:
            return np.asarray(ann.onset)[m]
    return None


def preprocess(x: np.ndarray, fs: float) -> np.ndarray:
    x = x - x.mean(0, keepdims=True)                      # common average reference
    b, a = iirnotch(50.0, 30.0, fs)                        # recorded in Denmark: 50 Hz mains
    x = filtfilt(b, a, x, axis=-1)
    return x


def band_de(x_run: np.ndarray, fs: float) -> dict[str, np.ndarray]:
    """Band-filter the whole run once per band (no per-window edge effects)."""
    out = {}
    for name, (lo, hi) in BANDS.items():
        sos = butter(4, [lo, hi], btype="bandpass", fs=fs, output="sos")
        out[name] = sosfiltfilt(sos, x_run, axis=-1).astype(np.float32)
    return out


def de(x: np.ndarray) -> np.ndarray:
    return 0.5 * np.log(2 * np.pi * np.e * (np.var(x, axis=-1) + 1e-12))


# ----------------------------------------------------------------------------- main
def _subject_features(root, s, common, face_names, n_seg, seg_sec, frames_per_seg, baseline_sec):
    """All trials of one participant -> dict of arrays (+ log rows). `common` = channel names to use
    (absent ones are zero-filled and reported); `face_names` = face columns (None: take from data)."""
    trials, de_rows, face_rows, score_rows, log = [], [], [], [], []
    missing_ch = set()
    for r in runs_of(root, s):
        tr = load_trials(root, s, r)
        if tr.empty:
            continue
        eeg = load_eeg(root, s, r)
        fdf = load_face_stream(root, s, r)
        onsets_eeg, src = tr["onset"].values, "events.tsv"
        if eeg is not None:
            raw, _ = eeg
            fs = raw.info["sfreq"]
            a = video_onsets_from_annotations(raw, len(tr))
            if a is not None:
                onsets_eeg, src = a, "edf-annotations"
            have = [c for c in common if c in raw.ch_names]
            missing_ch |= set(common) - set(have)
            xh = preprocess(raw.get_data(picks=have), fs)
            x = np.zeros((len(common), xh.shape[1]), np.float32)
            for j, c in enumerate(have):
                x[common.index(c)] = xh[j]
            bands = band_de(x, fs)
            n_samp = x.shape[1]
        if fdf is not None and face_names is None:
            face_names = face_feature_columns(fdf)
        for i, row in tr.iterrows():
            d = np.full((n_seg, len(common), len(BANDS)), np.nan, np.float32)
            if eeg is not None:
                t0 = int(round(onsets_eeg[i] * fs))
                seg = int(round(seg_sec * fs))
                b0 = t0 - int(round(baseline_sec * fs))
                if b0 >= 0 and t0 + n_seg * seg <= n_samp:
                    for bi, name in enumerate(BANDS):
                        y = bands[name]
                        base = de(y[:, b0:t0]) if baseline_sec > 0 else 0.0
                        for k in range(n_seg):
                            d[k, :, bi] = de(y[:, t0 + k * seg:t0 + (k + 1) * seg]) - base
            n_fr = n_seg * frames_per_seg
            f = np.zeros((n_fr, len(face_names) if face_names else 1), np.float32)
            sc = np.zeros(n_fr, np.float32)
            if fdf is not None and face_names:
                times = row["onset"] + (np.arange(n_fr) + 0.5) * (seg_sec / frames_per_seg)
                idx = np.searchsorted(fdf["onset"].values, times)
                ok = idx < len(fdf)
                idx = np.clip(idx, 0, len(fdf) - 1)
                ok &= np.abs(fdf["onset"].values[idx] - times) < 0.1          # a frame within 100 ms
                vals = np.zeros((n_fr, len(face_names)), np.float64)
                present = [j for j, c in enumerate(face_names) if c in fdf.columns]
                vals[:, present] = fdf[[face_names[j] for j in present]].values[idx]
                conf = fdf["confidence"].values[idx] if "confidence" in fdf else np.ones(n_fr)
                succ = fdf["success"].values[idx] if "success" in fdf else np.ones(n_fr)
                good = ok & (succ > 0.5) & np.isfinite(conf) & np.isfinite(vals).all(1) & (len(present) > 0)
                f[good] = vals[good]
                sc[good] = np.clip(conf[good], 0, 1)
            trials.append(dict(stim=f"run{r}:{row['stim_file']}", ratings=[row[c] for c in RATING_COLS],
                               eeg_ok=bool(np.isfinite(d).all())))
            de_rows.append(np.nan_to_num(d))
            face_rows.append(f)
            score_rows.append(sc)
        log.append(dict(subject=s, run=r, trials=len(tr), eeg=eeg is not None, face=fdf is not None,
                        onset_source=src if eeg is not None else "-", eeg_fs=fs if eeg is not None else None))
    n = len(trials)
    part = dict(
        de=np.stack(de_rows) if n else np.zeros((0, n_seg, len(common), len(BANDS)), np.float32),
        face=np.stack(face_rows).astype(np.float16) if n else np.zeros((0, n_seg * frames_per_seg, 1), np.float16),
        score=np.stack(score_rows) if n else np.zeros((0, n_seg * frames_per_seg), np.float32),
        ratings=np.array([t["ratings"] for t in trials], np.float32).reshape(n, 4),
        eeg_ok=np.array([t["eeg_ok"] for t in trials], bool),
        stim=np.array([t["stim"] for t in trials], dtype=str),
        log=json.dumps(log), missing_ch=json.dumps(sorted(missing_ch)))
    return part, face_names


def _first_channels(root: Path, subs: list[str]):
    import mne
    for s in subs:
        for r in runs_of(root, s):
            p = root / s / "eeg" / f"{s}_task-fer_run-{r}_eeg.edf"
            if p.exists():
                return [c for c in mne.io.read_raw_edf(p, preload=False, verbose="ERROR").ch_names
                        if not NON_EEG.search(c)]
    return None


def extract(root: Path, out: Path, seg_sec: float = 1.0, n_seg: int = 3, frames_per_seg: int = 10,
            baseline_sec: float = 1.0, subs: list[str] | None = None, max_subjects: int = 0,
            remote: bool = False):
    """Per-participant checkpoints in <out>/parts/<sub>.npz: a rerun skips finished participants.
    remote=True reads each participant straight from the Zenodo archives (affec_remote.py)."""
    out.mkdir(parents=True, exist_ok=True)
    (out / "parts").mkdir(exist_ok=True)
    (out / "face").mkdir(exist_ok=True)
    rz = None
    if remote:
        from affec_remote import RemoteAFFEC
        rz = RemoteAFFEC(root)
        all_subs = rz.subjects()
    else:
        all_subs = subjects(root)
    subs = subs or all_subs
    if max_subjects:
        subs = subs[:max_subjects]

    meta_p = out / "meta.json"
    meta = json.load(open(meta_p)) if meta_p.exists() else {}
    t_start = time.time()
    for k, s in enumerate(subs):
        part_p = out / "parts" / f"{s}.npz"
        if part_p.exists():
            continue
        t0 = time.time()
        nbytes = rz.fetch(s) if rz else 0
        if "channels" not in meta:
            ch = _first_channels(root, [s]) if rz else _first_channels(root, subs)
            if ch:
                meta["channels"] = ch
                json.dump(meta, open(meta_p, "w"))
        if "channels" not in meta:
            print(f"{s}: no EEG found, skipped for now")
            if rz:
                rz.clear(s)
            continue
        part, fn = _subject_features(root, s, meta["channels"], meta.get("face_names"), n_seg, seg_sec,
                                     frames_per_seg, baseline_sec)
        if fn and "face_names" not in meta:
            meta["face_names"] = fn
            json.dump(meta, open(meta_p, "w"))
        tmp = part_p.with_name(part_p.stem + ".tmp.npz")
        np.savez(tmp, **part)
        tmp.replace(part_p)                     # atomic: a half-written part never counts as done
        if rz:
            rz.clear(s)
        n, ok = len(part["eeg_ok"]), int(part["eeg_ok"].sum())
        face_pct = float((part["score"].max(1) > 0).mean()) if n else 0.0
        miss = json.loads(part["missing_ch"])
        done = sum((out / "parts" / f"{x}.npz").exists() for x in subs)
        print(f"{s}: {n} trials, EEG ok {ok}, face frames valid {face_pct:.0%}"
              f"{', missing channels ' + ','.join(miss) if miss else ''}"
              f"  [{done}/{len(subs)} done, {nbytes / 1e6:.0f} MB, {time.time() - t0:.0f}s]", flush=True)

    assemble(out, subs, seg_sec, n_seg, frames_per_seg)


def assemble(out: Path, subs: list[str], seg_sec: float, n_seg: int, frames_per_seg: int):
    """Combine the per-participant parts into the files train.py reads."""
    meta = json.load(open(out / "meta.json"))
    parts = [(s, np.load(out / "parts" / f"{s}.npz")) for s in subs if (out / "parts" / f"{s}.npz").exists()]
    missing = [s for s in subs if not (out / "parts" / f"{s}.npz").exists()]
    if missing:
        print(f"not finished yet: {len(missing)} participants ({', '.join(missing[:8])}...) - run again to continue")
        return
    common, face_names = meta["channels"], meta.get("face_names") or []
    N = max(len(p["eeg_ok"]) for _, p in parts)
    S, C, B, D = len(parts), len(common), len(BANDS), max(1, len(face_names))
    de_all = np.zeros((S, N, n_seg, C, B), np.float32)
    ratings = np.full((S, N, 4), np.nan, np.float32)
    valid = np.zeros((S, N), bool)
    stim = np.full((S, N), "", dtype=object)
    log = []
    for i, (s, p) in enumerate(parts):
        n = len(p["eeg_ok"])
        emb = np.zeros((N, n_seg * frames_per_seg, D), np.float16)
        score = np.zeros((N, n_seg * frames_per_seg), np.float32)
        if n:
            de_all[i, :n] = p["de"]
            ratings[i, :n] = p["ratings"]
            valid[i, :n] = p["eeg_ok"] | (p["score"].max(1) > 0)
            stim[i, :n] = p["stim"]
            emb[:n, :, :p["face"].shape[2]] = p["face"]
            score[:n] = p["score"]
        np.savez(out / "face" / f"{s}.npz", emb=emb, score=score, has_video=score.max(1) > 0,
                 feature_names=np.array(face_names), fps=frames_per_seg / seg_sec)
        log += json.loads(str(p["log"]))
    np.savez_compressed(out / "eeg_de.npz", de=de_all, ratings=ratings, valid=valid,
                        subjects=np.arange(S), subject_keys=np.array([s for s, _ in parts]),
                        ch_names=np.array(common), stim=stim.astype(str), seg_sec=seg_sec,
                        dataset="affec", bands=np.array(list(BANDS)))
    pd.DataFrame(log).to_csv(out / "extraction_log.csv", index=False)
    print(f"saved {out / 'eeg_de.npz'}  de{de_all.shape}  valid trials {valid.sum()}  "
          f"face dim {D}  log -> {out / 'extraction_log.csv'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="AFFEC -> RG-MMT feature files")
    ap.add_argument("--root", required=True, help="AFFEC BIDS root containing sub-*/")
    ap.add_argument("--out", default="features/affec")
    ap.add_argument("--seg_sec", type=float, default=1.0)
    ap.add_argument("--n_seg", type=int, default=3)
    ap.add_argument("--frames_per_seg", type=int, default=10)
    ap.add_argument("--baseline_sec", type=float, default=1.0, help="0 disables baseline correction")
    ap.add_argument("--subjects", nargs="*")
    ap.add_argument("--max_subjects", type=int, default=0)
    ap.add_argument("--remote", action="store_true",
                    help="read each participant straight from Zenodo (no full download; --root is a scratch folder)")
    a = ap.parse_args()
    extract(Path(a.root), Path(a.out), a.seg_sec, a.n_seg, a.frames_per_seg, a.baseline_sec,
            a.subjects, a.max_subjects, a.remote)
