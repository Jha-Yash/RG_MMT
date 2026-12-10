"""
Turn results/*.json into report-ready tables, statistics and figures.

  python analyze.py --results_dir results --out_dir report_assets

Produces
  summary_table.csv / .md     one row per run x condition (mean ± std over folds)
  paired_tests.csv            Wilcoxon signed-rank tests between runs, on per-subject
                              trial-level accuracy (only subjects present in both runs)
  fig_robustness.png          proposed model under missing / degraded modalities
  fig_leakage.png             replica: leaky vs leak-free protocol (if both runs exist)
"""
from __future__ import annotations

import argparse
import glob
import itertools
import json
import os

import numpy as np
import pandas as pd


def load_runs(d):
    runs = {}
    for p in sorted(glob.glob(os.path.join(d, "*.json"))):
        with open(p) as f:
            r = json.load(f)
        runs[r["name"]] = r
    return runs


def summary_table(runs):
    rows = []
    for name, r in runs.items():
        for cond, m in r["summary"].items():
            rows.append(dict(run=name, model=r["config"]["model"], protocol=r["config"]["protocol"],
                             task=r["config"]["task"], condition=cond,
                             **{f"{k}": f"{v['mean'] * 100:.2f} ± {v['std'] * 100:.2f}" for k, v in m.items()},
                             n_folds=next(iter(m.values())).get('n_folds', '')))
    return pd.DataFrame(rows)


def per_subject_acc(r, cond="full"):
    df = pd.DataFrame(r["predictions"])
    if cond not in df:
        return None
    df["pred"] = df[cond].apply(lambda p: int(np.argmax(p)))
    df["ok"] = (df["pred"] == df["y"]).astype(float)
    return df.groupby("subject")["ok"].mean()


def paired_tests(runs):
    from scipy.stats import wilcoxon

    rows = []
    for (a, ra), (b, rb) in itertools.combinations(runs.items(), 2):
        if ra["config"]["task"] != rb["config"]["task"] or ra["config"]["protocol"] != rb["config"]["protocol"]:
            continue  # only compare runs evaluated on the same task AND the same split
        sa, sb = per_subject_acc(ra), per_subject_acc(rb)
        if sa is None or sb is None:
            continue
        common = sa.index.intersection(sb.index)
        if len(common) < 5:
            continue
        x, y = sa[common].values, sb[common].values
        try:
            stat, p = wilcoxon(x, y)
        except ValueError:
            stat, p = np.nan, 1.0
        rows.append(dict(run_a=a, run_b=b, task=ra["config"]["task"], n_subjects=len(common),
                         mean_a=x.mean() * 100, mean_b=y.mean() * 100, diff=(x - y).mean() * 100,
                         wilcoxon_p=p))
    return pd.DataFrame(rows)


def fig_robustness(runs, out):
    import matplotlib.pyplot as plt

    conds = ["full", "face_50pct_segments_missing", "face_missing", "eeg_frontal_4ch", "eeg_missing_face_only"]
    labels = ["EEG+face", "50% face\nsegments lost", "No face", "4 frontal\nelectrodes", "No EEG\n(face only)"]
    sel = {n: r for n, r in runs.items() if r["config"]["model"] == "rgmmt" and "full" in r["summary"]
           and all(c in r["summary"] for c in conds)}
    if not sel:
        return
    fig, ax = plt.subplots(figsize=(8, 4))
    w = 0.8 / len(sel)
    for i, (n, r) in enumerate(sel.items()):
        m = [r["summary"][c]["bal_acc"]["mean"] * 100 for c in conds]
        s = [r["summary"][c]["bal_acc"]["std"] * 100 for c in conds]
        ax.bar(np.arange(len(conds)) + i * w, m, w, yerr=s, capsize=3, label=n)
    ax.axhline(50, ls="--", c="grey", lw=1)
    ax.set_xticks(np.arange(len(conds)) + w * (len(sel) - 1) / 2, labels)
    ax.set_ylabel("Balanced accuracy (%)")
    ax.set_title("Robustness to missing / degraded modalities")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out, dpi=200)


def fig_leakage(runs, out):
    import matplotlib.pyplot as plt

    rep = {r["config"]["protocol"]: r for r in runs.values() if r["config"]["model"] == "safavi"}
    if len(rep) < 2:
        return
    order = [p for p in ["segment_random", "trialwise", "loso"] if p in rep]
    m = [rep[p]["summary"]["full_segment"]["acc"]["mean"] * 100 for p in order]
    s = [rep[p]["summary"]["full_segment"]["acc"]["std"] * 100 for p in order]
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.bar(order, m, yerr=s, capsize=4, color=["#c0504d"] + ["#4f81bd"] * (len(order) - 1))
    ax.axhline(50, ls="--", c="grey", lw=1)
    ax.set_ylabel("1-s segment accuracy (%)")
    ax.set_title("Base-paper replica: effect of the split")
    fig.tight_layout()
    fig.savefig(out, dpi=200)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", default="results")
    ap.add_argument("--out_dir", default="report_assets")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    runs = load_runs(a.results_dir)
    t = summary_table(runs)
    t.to_csv(os.path.join(a.out_dir, "summary_table.csv"), index=False)
    with open(os.path.join(a.out_dir, "summary_table.md"), "w") as f:
        f.write(t.to_markdown(index=False))
    pt = paired_tests(runs)
    pt.to_csv(os.path.join(a.out_dir, "paired_tests.csv"), index=False)
    fig_robustness(runs, os.path.join(a.out_dir, "fig_robustness.png"))
    fig_leakage(runs, os.path.join(a.out_dir, "fig_leakage.png"))
    print(t.to_string(index=False))
    if len(pt):
        print("\npaired tests:\n", pt.to_string(index=False))


if __name__ == "__main__":
    main()
