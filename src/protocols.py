"""
Evaluation protocols. Every sample is identified by (subject, trial[, segment]).
Labels are (S, N) ints; -1 marks a padded / unusable trial, which no split ever uses.

  segment_random : random K-fold over 1-s segments            -> LEAKY. Segments of the
                   same 60-s trial land in train and test. Implemented ONLY to reproduce
                   the DEAP base paper's setting and measure how much it inflates accuracy.
  trialwise      : K-fold over trials, stratified per subject. All segments of a trial
                   stay together. One pooled model per fold (subject-dependent setting).
  pooled         : stratified K-fold over all trials pooled across subjects (the AFFEC
                   paper's 5-fold protocol). No within-trial leak, but the same people are
                   in train and test.
  loso           : leave-one-subject-out (subject-independent). `group_k` > 0 gives
                   grouped K-fold over subjects instead (cheaper, same principle).

Validation sets for early stopping are carved from the training part only, using the
same grouping rule as the outer split. The test fold is never used for model selection.
"""
from __future__ import annotations

import numpy as np
from sklearn.model_selection import KFold, StratifiedKFold


def _split(y: np.ndarray, k: int, seed: int):
    k = min(k, len(y))
    counts = np.bincount(y)
    if len(y) >= 2 and (counts[counts > 0] >= k).all() and (counts > 0).sum() > 1:
        return list(StratifiedKFold(k, shuffle=True, random_state=seed).split(np.zeros(len(y)), y))
    return list(KFold(k, shuffle=True, random_state=seed).split(np.zeros(len(y))))


def trialwise_folds(labels: np.ndarray, k: int = 10, seed: int = 0):
    """labels: (S, N) -> list of (train_pairs, test_pairs); pairs are int arrays (n, 2) of (s_idx, trial)."""
    S = labels.shape[0]
    per_subject = []
    for s in range(S):
        t_ok = np.where(labels[s] >= 0)[0]
        if len(t_ok) < 2:
            per_subject.append(None)
            continue
        per_subject.append((t_ok, _split(labels[s, t_ok], k, seed + s)))
    folds = []
    for f in range(k):
        tr, te = [], []
        for s in range(S):
            if per_subject[s] is None:
                continue
            t_ok, sp = per_subject[s]
            if f >= len(sp):
                tr += [(s, t) for t in t_ok]
                continue
            a, b = sp[f]
            tr += [(s, t) for t in t_ok[a]]
            te += [(s, t) for t in t_ok[b]]
        folds.append((np.array(tr), np.array(te)))
    return folds


def pooled_folds(labels: np.ndarray, k: int = 5, seed: int = 0):
    pairs = np.argwhere(labels >= 0)
    y = labels[pairs[:, 0], pairs[:, 1]]
    return [(pairs[a], pairs[b]) for a, b in _split(y, k, seed)]


def subject_folds(labels: np.ndarray, group_k: int = 0, seed: int = 0):
    """LOSO (group_k=0) or grouped K-fold over subjects. labels: (S, N)."""
    S = labels.shape[0]
    subj = np.array([s for s in range(S) if (labels[s] >= 0).any()])
    if group_k and group_k < len(subj):
        groups = [subj[b] for _, b in KFold(group_k, shuffle=True, random_state=seed).split(subj)]
    else:
        groups = [np.array([s]) for s in subj]
    ok = np.argwhere(labels >= 0)
    folds = []
    for g in groups:
        m = np.isin(ok[:, 0], g)
        folds.append((ok[~m], ok[m]))
    return folds


def inner_val_split(train_pairs: np.ndarray, labels: np.ndarray, protocol: str,
                    val_frac: float = 0.1, seed: int = 0):
    """Split training pairs into (fit, val) with the same grouping as the outer protocol."""
    rng = np.random.default_rng(seed)
    if protocol == "loso":
        subs = np.unique(train_pairs[:, 0])
        n_val = max(1, int(round(len(subs) * val_frac)))
        val_s = rng.choice(subs, n_val, replace=False)
        m = np.isin(train_pairs[:, 0], val_s)
    else:  # trial-level, stratified by label within each subject
        m = np.zeros(len(train_pairs), bool)
        for s in np.unique(train_pairs[:, 0]):
            idx = np.where(train_pairs[:, 0] == s)[0]
            y = labels[train_pairs[idx, 0], train_pairs[idx, 1]]
            for c in np.unique(y):
                ic = idx[y == c]
                n_val = int(round(len(ic) * val_frac))
                if n_val and len(ic) > 1:
                    m[rng.choice(ic, n_val, replace=False)] = True
    return train_pairs[~m], train_pairs[m]


def segment_random_folds(n_items: int, k: int = 10, seed: int = 0):
    """Random K-fold over individual segments (LEAKY - for base-paper reproduction only)."""
    return list(KFold(k, shuffle=True, random_state=seed).split(np.zeros(n_items)))


def check_no_trial_leak(train_pairs: np.ndarray, test_pairs: np.ndarray) -> None:
    a = {tuple(p) for p in train_pairs.tolist()}
    b = {tuple(p) for p in test_pairs.tolist()}
    assert not (a & b), f"{len(a & b)} trials appear in both train and test"


def check_no_subject_leak(train_pairs: np.ndarray, test_pairs: np.ndarray) -> None:
    shared = set(train_pairs[:, 0].tolist()) & set(test_pairs[:, 0].tolist())
    assert not shared, f"subjects {sorted(shared)} appear in both train and test"
