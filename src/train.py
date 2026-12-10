"""
Train + evaluate RG-MMT (proposed) or the Safavi et al. (2025) replica under a chosen protocol.

Examples
  # proposed, subject-dependent, leak-free trial-wise 10-fold, all 32 subjects
  python train.py --model rgmmt --protocol trialwise --task valence
  # proposed, subject-independent leave-one-subject-out
  python train.py --model rgmmt --protocol loso --task arousal
  # base paper replica exactly as published (LEAKY random 1-s segment split)
  python train.py --model safavi --protocol segment_random --task valence
  # same replica, leak-free
  python train.py --model safavi --protocol trialwise --task valence
  # AFFEC (3-class), proposed model, subject-independent, and the GBDT feature baseline
  python train.py --model rgmmt --protocol loso --task felt_valence --eeg_npz features/affec/eeg_de.npz --face_dir features/affec/face
  python train.py --model gbdt  --protocol pooled --task felt_valence --eeg_npz features/affec/eeg_de.npz --face_dir features/affec/face

Every run writes results/<name>.json with per-fold metrics, a summary, the
trial-level predictions (for paired statistical tests) and the config.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from deap_io import FACE_SUBJECTS, FRONTAL_CHANNELS
from labels import ALL_TASKS, dataset_of_task, make_labels, n_classes
from metrics import compute_metrics, summarize
from protocols import (check_no_subject_leak, check_no_trial_leak, inner_val_split, pooled_folds,
                       segment_random_folds, subject_folds, trialwise_folds)


def set_seed(s: int):
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


# ============================================================================ proposed model
class Normalizer:
    """Fitted on the training fold only."""

    def __init__(self, de, face, score, pairs):
        s, t = pairs[:, 0], pairs[:, 1]
        x = de[s, t]                                            # (n,T,C,B)
        self.de_mu = x.mean((0, 1), keepdims=True)[0]
        self.de_sd = x.std((0, 1), keepdims=True)[0] + 1e-6
        v = score[s, t] > 0
        fv = face[s, t][v].astype(np.float32)
        if len(fv):
            self.f_mu, self.f_sd = fv.mean(0), fv.std(0) + 1e-6
        else:
            self.f_mu, self.f_sd = np.zeros(face.shape[-1], np.float32), np.ones(face.shape[-1], np.float32)

    def apply(self, de, face, score):
        de = (de - self.de_mu) / self.de_sd
        face = ((face.astype(np.float32) - self.f_mu) / self.f_sd) * (score[..., None] > 0)
        return de.astype(np.float32), face.astype(np.float16)


def augment(batch, args, n_ch):
    eeg, eavail, face, score = batch
    B, T = eavail.shape
    dev = eeg.device
    has_face = (score > 0).flatten(1).any(1)
    # modality dropout (whole trial)
    drop_face = (torch.rand(B, device=dev) < args.p_drop_face)
    score = score * (~drop_face).view(B, 1, 1).float()
    # segment-level face dropout (simulates occlusion / looking away)
    seg_drop = torch.rand(B, T, device=dev) < args.p_drop_face_seg
    score = score * (~seg_drop).unsqueeze(-1).float()
    # EEG dropout only where face is still present, so every sample keeps one modality
    still_face = (score > 0).flatten(1).any(1)
    drop_eeg = (torch.rand(B, device=dev) < args.p_drop_eeg) & still_face & has_face
    eavail = eavail & (~drop_eeg).view(B, 1)
    # electrode dropout (montage robustness); per-sample mask, keep >= 2 electrodes
    chan = torch.rand(B, T, n_ch, device=dev) >= args.p_drop_chan
    chan[..., :2] |= ~chan.any(-1, keepdim=True)
    eeg = eeg + args.noise * torch.randn_like(eeg)
    return eeg, eavail, face, score, chan


def run_proposed_fold(D, y, tr, va, te, args, fold, device):
    from models.rgmmt import RGMMT

    norm = Normalizer(D["de"], D["face"], D["score"], tr)
    de_n, face_n = norm.apply(D["de"], D["face"], D["score"])
    S, NT, T, C, Bd = de_n.shape
    g = lambda a: torch.as_tensor(a, device=device)
    de_t, face_t, score_t, y_t = g(de_n), g(face_n), g(D["score"]), g(y)
    eavail_full = torch.ones(S, NT, T, dtype=torch.bool, device=device)

    subj_map = {s: i for i, s in enumerate(np.unique(tr[:, 0]))}
    model = RGMMT(n_classes(args.task), n_ch=C, n_bands=Bd, face_dim=D["face_dim"], n_seg=T,
                  d=args.d_model, dropout=args.dropout, use_cross=not args.no_cross,
                  use_gate=not args.no_gate, use_mil=not args.no_mil, use_temporal=not args.no_temporal,
                  use_eeg=not args.face_only, use_face=not args.eeg_only,
                  n_subjects_adv=len(subj_map) if args.adv_subject else 0).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    counts = np.bincount(y[tr[:, 0], tr[:, 1]], minlength=n_classes(args.task)).astype(np.float32)
    w = torch.tensor(counts.sum() / (len(counts) * np.maximum(counts, 1)), device=device)

    def batch_of(pairs):
        s, t = g(pairs[:, 0]), g(pairs[:, 1])
        return de_t[s, t], eavail_full[s, t], face_t[s, t].float(), score_t[s, t], y_t[s, t], s

    def predict(pairs, chan_mask=None, drop_face=False, drop_eeg=False, face_seg_drop=0.0):
        model.eval()
        probs = []
        gen = torch.Generator(device="cpu").manual_seed(fold)
        with torch.no_grad():
            for i in range(0, len(pairs), 256):
                eeg, ea, fa, sc, _, _ = batch_of(pairs[i:i + 256])
                if drop_face:
                    sc = torch.zeros_like(sc)
                if face_seg_drop > 0:
                    m = (torch.rand(sc.shape[:2], generator=gen) >= face_seg_drop).to(device)
                    sc = sc * m.unsqueeze(-1)
                if drop_eeg:
                    ea = torch.zeros_like(ea)
                    # a trial with neither modality cannot be predicted -> fall back to EEG
                    ea = ea | ~(sc > 0).flatten(1).any(1).view(-1, 1)
                out = model(eeg, ea, fa, sc, chan_mask=chan_mask)
                probs.append(out["logits"].softmax(-1).cpu().numpy())
        return np.concatenate(probs)

    best, best_state, patience = -1, None, 0
    for ep in range(args.epochs):
        model.train()
        perm = np.random.permutation(len(tr))
        for i in range(0, len(perm), args.batch):
            eeg, ea, fa, sc, yb, sb = batch_of(tr[perm[i:i + args.batch]])
            eeg, ea, fa, sc, chan = augment((eeg, ea, fa, sc), args, C)
            lam = args.adv_weight * min(1.0, ep / max(1, args.epochs // 3)) if args.adv_subject else 0.0
            out = model(eeg, ea, fa, sc, chan_mask=chan, adv_lambda=lam)
            loss = F.cross_entropy(out["logits"], yb, weight=w, label_smoothing=args.label_smoothing)
            if args.aux_weight > 0:
                he, hf = out["has_eeg"], out["has_face"]
                if he.any():
                    loss = loss + args.aux_weight * F.cross_entropy(out["logits_eeg"][he], yb[he], weight=w)
                if hf.any():
                    loss = loss + args.aux_weight * F.cross_entropy(out["logits_face"][hf], yb[hf], weight=w)
            if "logits_subject" in out:
                ys = torch.tensor([subj_map[int(s)] for s in sb.cpu()], device=device)
                loss = loss + F.cross_entropy(out["logits_subject"], ys)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        pv = predict(va)
        score_va = compute_metrics(y[va[:, 0], va[:, 1]], pv)["bal_acc"]
        if score_va > best:
            best, patience = score_va, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            patience += 1
            if patience >= args.patience:
                break
    model.load_state_dict(best_state)

    yt = y[te[:, 0], te[:, 1]]
    front = {c.lower() for c in FRONTAL_CHANNELS}
    frontal = torch.tensor([c.strip().lower() in front for c in D["ch_names"][:C]], device=device)
    if frontal.sum() < 2:
        print("warning: frontal electrodes not found by name; frontal-only condition uses the first 4 channels")
        frontal = torch.zeros(C, dtype=torch.bool, device=device)
        frontal[:4] = True
    conditions = {
        "full": dict(),
        "face_missing": dict(drop_face=True),
        "face_50pct_segments_missing": dict(face_seg_drop=0.5),
        "eeg_frontal_4ch": dict(chan_mask=frontal),
        "eeg_missing_face_only": dict(drop_eeg=True),
    }
    res, preds = {}, {}
    vid = (D["score"][te[:, 0], te[:, 1]] > 0).reshape(len(te), -1).any(1)
    for name, kw in conditions.items():
        p = predict(te, **kw)
        res[name] = compute_metrics(yt, p)
        preds[name] = p
        # same condition restricted to test trials that HAVE a face video (fair for face-related rows)
        if vid.any() and not vid.all() and name in ("full", "face_missing", "eeg_missing_face_only"):
            res[name + "@video_trials"] = compute_metrics(yt[vid], p[vid])
    res["epochs_run"] = ep + 1
    res["val_bal_acc"] = best
    return res, preds


# ============================================================================ feature-concat GBDT baseline
def gbdt_features(D, pairs, drop_face=False, drop_eeg=False, eeg_only=False, face_only=False):
    """Trial vector = mean DE over segments (C*B) + mean and std of each face feature over valid
    frames (2*D) + face coverage. Missing face -> NaN, which HistGradientBoosting handles natively.
    This mirrors the AFFEC paper's tabular baselines (LightGBM / tree models on summary features)."""
    s, t = pairs[:, 0], pairs[:, 1]
    de = D["de"][s, t].mean(1).reshape(len(pairs), -1)                       # (n, C*B)
    sc = D["score"][s, t].reshape(len(pairs), -1)                             # (n, T*F)
    fa = D["face"][s, t].astype(np.float32).reshape(len(pairs), sc.shape[1], -1)
    m = (sc > 0)[..., None]
    cnt = m.sum(1)
    mu = np.where(cnt > 0, (fa * m).sum(1) / np.maximum(cnt, 1), np.nan)
    sd = np.where(cnt > 0, np.sqrt(((fa - np.nan_to_num(mu)[:, None]) ** 2 * m).sum(1) / np.maximum(cnt, 1)), np.nan)
    cov = (sc > 0).mean(1, keepdims=True)
    face = np.concatenate([mu, sd, cov], 1)
    if drop_face:
        face = np.full_like(face, np.nan)
    if drop_eeg:
        de = np.full_like(de, np.nan)
    parts = ([] if face_only else [de]) + ([] if eeg_only else [face])
    return np.concatenate(parts, 1)


def run_gbdt_fold(D, y, tr, te, args, seed):
    from sklearn.ensemble import HistGradientBoostingClassifier

    clf = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                         l2_regularization=1.0, class_weight="balanced",
                                         early_stopping=True, validation_fraction=0.1, random_state=seed)
    kw = dict(eeg_only=args.eeg_only, face_only=args.face_only)
    clf.fit(gbdt_features(D, tr, **kw), y[tr[:, 0], tr[:, 1]])
    yt = y[te[:, 0], te[:, 1]]
    res, preds = {}, {}
    conds = {"full": {}, "face_missing": {"drop_face": True}}
    if not args.face_only:
        conds["eeg_missing_face_only"] = {"drop_eeg": True}
    for name, c in conds.items():
        if args.eeg_only and name != "full":
            continue
        p = clf.predict_proba(gbdt_features(D, te, **kw, **c))
        full_p = np.zeros((len(te), n_classes(args.task)))
        full_p[:, clf.classes_] = p
        res[name] = compute_metrics(yt, full_p)
        preds[name] = full_p
    return res, preds


# ============================================================================ base paper replica
def run_safavi_fold(B, y_seg, tr_idx, te_idx, items, args, device):
    """items: (n, 3) array of (s, trial, second). y_seg: label per item."""
    from models.safavi_baseline import SafaviFusion

    model = SafaviFusion(n_classes(args.task), n_ch=B["eeg"].shape[3],
                         use_eeg=not args.face_only, use_face=not args.eeg_only).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    eeg_np, crops_np = B["eeg"], B["crops"]
    tr_eeg = eeg_np[items[tr_idx, 0], items[tr_idx, 1], items[tr_idx, 2]].astype(np.float32)
    mu, sd = tr_eeg.mean((0, 2), keepdims=True), tr_eeg.std((0, 2), keepdims=True) + 1e-6
    del tr_eeg

    def batch_of(idx, blank_face=False):
        it = items[idx]
        e = (eeg_np[it[:, 0], it[:, 1], it[:, 2]].astype(np.float32) - mu) / sd
        fr = it[:, 2:3] * 5 + np.arange(5)[None]
        f = crops_np[it[:, 0][:, None], it[:, 1][:, None], fr]          # (b,5,64,64,3)
        f = torch.as_tensor(f, device=device).permute(0, 1, 4, 2, 3).float() / 255.0
        if blank_face:
            f = torch.zeros_like(f)
        return torch.as_tensor(e, device=device), f

    yt = torch.as_tensor(y_seg, device=device)
    for ep in range(args.epochs):                           # paper: 10 epochs, no early stopping
        model.train()
        perm = np.random.permutation(tr_idx)
        for i in range(0, len(perm), 64):
            idx = perm[i:i + 64]
            e, f = batch_of(idx)
            loss = F.cross_entropy(model(e, f), yt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()

    def predict(idx, blank_face=False):
        model.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(idx), 512):
                e, f = batch_of(idx[i:i + 512], blank_face)
                out.append(model(e, f).softmax(-1).cpu().numpy())
        return np.concatenate(out)

    res, preds = {}, {}
    for name, kw in {"full": {}, "face_missing": {"blank_face": True}}.items():
        p = predict(te_idx, **kw)
        res[name + "_segment"] = compute_metrics(y_seg[te_idx], p)
        # trial-level score: average the 1-s probabilities of each test trial
        key = items[te_idx, 0] * 100 + items[te_idx, 1]
        uk, inv = np.unique(key, return_inverse=True)
        pt = np.zeros((len(uk), p.shape[1]))
        np.add.at(pt, inv, p)
        pt /= np.bincount(inv)[:, None]
        yt_trial = np.zeros(len(uk), int)
        yt_trial[inv] = y_seg[te_idx]
        res[name + "_trial"] = compute_metrics(yt_trial, pt)
        preds[name] = (uk, pt)
    return res, preds


# ============================================================================ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["rgmmt", "safavi", "gbdt"], default="rgmmt")
    ap.add_argument("--protocol", choices=["trialwise", "loso", "pooled", "segment_random"], default="trialwise")
    ap.add_argument("--task", choices=ALL_TASKS, default="valence")
    ap.add_argument("--threshold", type=float, default=5.0)
    ap.add_argument("--eeg_npz", default="features/eeg_de.npz")
    ap.add_argument("--face_dir", default="features/face")
    ap.add_argument("--preproc_dir", default="data/data_preprocessed_python")
    ap.add_argument("--subjects", nargs="*", help="DEAP: numbers (default all 32 / 1-22 for safavi); AFFEC: sub-xxx ids")
    ap.add_argument("--require_video", action="store_true", help="drop trials without face video (for head-to-head with the replica)")
    ap.add_argument("--folds", type=int, default=10)
    ap.add_argument("--group_k", type=int, default=0, help="LOSO if 0, else grouped K-fold over subjects")
    ap.add_argument("--max_folds", type=int, default=0, help="run only the first N folds (quick tests)")
    ap.add_argument("--seeds", type=int, nargs="*", default=[0])
    ap.add_argument("--epochs", type=int, default=0, help="default 80 (rgmmt) / 10 (safavi, as in paper)")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--d_model", type=int, default=64)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--frames_per_seg", type=int, default=10)
    ap.add_argument("--label_smoothing", type=float, default=0.05)
    ap.add_argument("--aux_weight", type=float, default=0.3)
    ap.add_argument("--p_drop_face", type=float, default=0.3)
    ap.add_argument("--p_drop_face_seg", type=float, default=0.15)
    ap.add_argument("--p_drop_eeg", type=float, default=0.1)
    ap.add_argument("--p_drop_chan", type=float, default=0.1)
    ap.add_argument("--noise", type=float, default=0.05)
    ap.add_argument("--adv_subject", action="store_true", help="subject-adversarial training (GRL), for LOSO")
    ap.add_argument("--adv_weight", type=float, default=0.1)
    # ablations
    for flag in ["no_cross", "no_gate", "no_mil", "no_temporal", "eeg_only", "face_only"]:
        ap.add_argument(f"--{flag}", action="store_true")
    ap.add_argument("--n_eeg_ch", type=int, default=40, help="safavi: 40 = EEG+peripheral as in paper, 32 = EEG only")
    ap.add_argument("--name", default="")
    ap.add_argument("--out_dir", default="results")
    args = ap.parse_args()
    if args.model == "safavi" and dataset_of_task(args.task) != "deap":
        raise SystemExit("the Safavi et al. replica needs DEAP raw 1-s windows and face crops")
    if args.protocol == "segment_random" and args.model != "safavi":
        raise SystemExit("segment_random is only meaningful for the 1-s replica (and it leaks).")
    if args.model in ("rgmmt", "gbdt"):
        args.epochs = args.epochs or 80
    else:
        args.epochs = args.epochs or 10
    if args.eeg_only:
        args.p_drop_face = args.p_drop_face_seg = args.p_drop_eeg = 0.0
    if args.face_only:
        args.p_drop_eeg = 0.0

    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out_dir, exist_ok=True)
    name = args.name or f"{args.model}_{args.protocol}_{args.task}"
    t0 = time.time()
    all_runs = []

    if args.model in ("rgmmt", "gbdt"):
        D = load_proposed_cached(args)
        if D["dataset"] != dataset_of_task(args.task):
            raise SystemExit(f"task {args.task} does not belong to dataset {D['dataset']} ({args.eeg_npz})")
        y = make_labels(D["ratings"], args.task, args.threshold)
        y[~D["valid"]] = -1
        S, NT = y.shape
        has_video = (D["score"] > 0).reshape(S, NT, -1).any(-1)
        if args.require_video:
            y[~has_video] = -1
        ok = y >= 0
        print(f"{D['dataset']}: subjects={S}  usable trials={ok.sum()}  with face={(has_video & ok).sum()}  "
              f"class counts={np.bincount(y[ok], minlength=n_classes(args.task))}  device={device}")
        dump_preds = []
        for seed in args.seeds:
            set_seed(seed)
            if args.protocol == "trialwise":
                folds = trialwise_folds(y, args.folds, seed)
            elif args.protocol == "pooled":
                folds = pooled_folds(y, args.folds, seed)
            else:
                folds = subject_folds(y, args.group_k, seed)
            if args.max_folds:
                folds = folds[: args.max_folds]
            for k, (tr, te) in enumerate(folds):
                if len(te) == 0:
                    continue
                check_no_trial_leak(tr, te)
                if args.protocol == "loso":
                    check_no_subject_leak(tr, te)
                if args.model == "gbdt":
                    res, preds = run_gbdt_fold(D, y, tr, te, args, seed)
                else:
                    tr_fit, va = inner_val_split(tr, y, args.protocol, 0.1, seed + k)
                    res, preds = run_proposed_fold(D, y, tr_fit, va, te, args, k, device)
                res.update(fold=k, seed=seed, n_test=len(te))
                all_runs.append(res)
                for i, (s, t) in enumerate(te):
                    dump_preds.append(dict(subject=str(D["subjects"][s]), trial=int(t), seed=seed, y=int(y[s, t]),
                                           **{c: preds[c][i].round(4).tolist() for c in preds}))
                print(f"[seed {seed} fold {k + 1}/{len(folds)}] " +
                      "  ".join(f"{c}: acc={res[c]['acc']:.3f} bacc={res[c]['bal_acc']:.3f}"
                                for c in ["full", "face_missing", "eeg_frontal_4ch"] if c in res) +
                      f"  ({time.time() - t0:.0f}s)")
    else:
        B = load_baseline_cached(args)
        S = len(B["subjects"])
        y_trial = make_labels(B["ratings"], args.task, args.threshold)
        if args.protocol == "pooled":
            raise SystemExit("use trialwise, loso or segment_random for the replica")
        # items = every 1-s segment of every trial that has a video
        items = np.array([(s, t, sec) for s in range(S) for t in range(40) if B["has_video"][s, t]
                          for sec in range(60)])
        y_seg = y_trial[items[:, 0], items[:, 1]]
        print(f"replica: subjects={S} segments={len(items)} class counts={np.bincount(y_seg)} device={device}")
        dump_preds = []
        for seed in args.seeds:
            set_seed(seed)
            if args.protocol == "segment_random":
                folds = segment_random_folds(len(items), args.folds, seed)
            else:
                tf = trialwise_folds(y_trial, args.folds, seed) if args.protocol == "trialwise" \
                    else subject_folds(y_trial, args.group_k, seed)
                key = items[:, 0] * 100 + items[:, 1]
                folds = [(np.where(np.isin(key, tr[:, 0] * 100 + tr[:, 1]))[0],
                          np.where(np.isin(key, te[:, 0] * 100 + te[:, 1]))[0]) for tr, te in tf]
            if args.max_folds:
                folds = folds[: args.max_folds]
            for k, (tr_idx, te_idx) in enumerate(folds):
                shared = len({tuple(x) for x in items[tr_idx, :2].tolist()} &
                             {tuple(x) for x in items[te_idx, :2].tolist()})
                res, preds = run_safavi_fold(B, y_seg, tr_idx, te_idx, items, args, device)
                res.update(fold=k, seed=seed, n_test=len(te_idx), trials_shared_train_test=shared)
                all_runs.append(res)
                uk, pt = preds["full"]
                for key_, p in zip(uk, pt):
                    s, t = divmod(int(key_), 100)
                    dump_preds.append(dict(subject=f"s{int(B['subjects'][s]):02d}", trial=t, seed=seed, y=int(y_trial[s, t]),
                                           full=p.round(4).tolist()))
                print(f"[seed {seed} fold {k + 1}/{len(folds)}] segment acc={res['full_segment']['acc']:.3f} "
                      f"trial acc={res['full_trial']['acc']:.3f}  shared trials train/test={shared}  "
                      f"({time.time() - t0:.0f}s)")

    summary = summarize(all_runs)
    out = dict(name=name, config=vars(args), summary=summary, folds=all_runs, predictions=dump_preds,
               runtime_sec=round(time.time() - t0, 1))
    path = os.path.join(args.out_dir, f"{name}.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1, default=float)
    print("\n=== summary (mean ± std over folds) ===")
    for cond, m in summary.items():
        print(f"{cond:32s} " + "  ".join(f"{k}={v['mean']:.4f}±{v['std']:.4f}" for k, v in m.items()))
    print(f"saved {path}")


def load_proposed_cached(args):
    from data import load_proposed

    subs = args.subjects or None
    return load_proposed(args.eeg_npz, args.face_dir, args.frames_per_seg, subs)


def load_baseline_cached(args):
    from data import load_baseline

    subs = [int(s) for s in args.subjects] if args.subjects else FACE_SUBJECTS
    return load_baseline(args.preproc_dir, args.face_dir, subs, args.n_eeg_ch)


if __name__ == "__main__":
    main()
