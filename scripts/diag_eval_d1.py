"""Experiment 5 D1: depth vs size (see notes/preregistration.md). Evaluation only.

Pair accuracy of existing checkpoints on fresh shallow twins (k = 2..4), the same twins 1-sum padded to
n ~ 30/36/42/48 with three padding families, and fresh deep twins (k = 6..12, v2 sizes). Size attribution uses
the drop ratio (shallow - padded@n) / (shallow - deep@same n). A per-record logistic regression of correctness on
standardized [log n, log block size, distance of the decisive edge] (seed-and-pair bootstrap CI) separates graph
size, block size and composition distance.

Usage: python scripts/diag_eval_d1.py
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.diag_common import EXISTING, checkpoints, fit_logistic, ms, pair_acc, predict, records  # noqa: E402

MATCH = {30: 6, 36: 8, 42: 10, 48: 12}
FAMS = ("laman", "circuit", "tree")


def vif(X):
    out = []
    for j in range(X.shape[1]):
        o = np.delete(X, j, axis=1)
        A = np.c_[o, np.ones(len(o))]
        coef, *_ = np.linalg.lstsq(A, X[:, j], rcond=None)
        r2 = 1 - ((X[:, j] - A @ coef) ** 2).sum() / ((X[:, j] - X[:, j].mean()) ** 2).sum()
        out.append(1 / max(1 - r2, 1e-9))
    return out


def regression(recs, correct, cols, B=300, seed=0):
    """correct: [seeds, records] 0/1. Standardized features; bootstrap seeds and pairs."""
    X = np.array([[c(r) for c in cols.values()] for r in recs], float)
    X = (X - X.mean(0)) / (X.std(0) + 1e-9)
    pid = np.array([r["pair_id"] for r in recs])
    uniq = np.unique(pid)
    idx_of = {p: np.where(pid == p)[0] for p in uniq}
    S = correct.shape[0]
    w0, _ = fit_logistic(np.tile(X, (S, 1)), correct.reshape(-1))
    rng = np.random.default_rng(seed)
    ws = []
    for _ in range(B):
        ss = rng.integers(0, S, S)
        pp = np.concatenate([idx_of[p] for p in rng.choice(uniq, len(uniq))])
        w, _ = fit_logistic(np.tile(X[pp], (S, 1)), correct[ss][:, pp].reshape(-1))
        ws.append(w)
    ws = np.array(ws)
    return w0, np.percentile(ws, 2.5, 0), np.percentile(ws, 97.5, 0), vif(X)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", default=list(EXISTING))
    p.add_argument("--out", type=Path, default=ROOT / "results/diag_d1.md")
    args = p.parse_args()
    torch.set_num_threads(32)
    recs = records("diag_size_depth.json")

    def grp(cond, fam=None, t=None, k=None):
        return [i for i, r in enumerate(recs) if r["condition"] == cond
                and (fam is None or r["padding"] == fam) and (t is None or r["pad_target"] == t)
                and (k is None or r["n_components"] == k)]

    groups = {"shallow": grp("shallow"), **{f"deep k={k}": grp("deep", k=k) for k in MATCH.values()},
              **{f"{f}@{t}": grp("padded", f, t) for f in FAMS for t in MATCH}}
    preds = {}
    res = collections.defaultdict(lambda: collections.defaultdict(list))
    for run in args.runs:
        P = []
        for _, m in checkpoints(run):
            pr = predict(m, recs)
            P.append(pr)
            for g, idx in groups.items():
                sub = [recs[i] for i in idx]
                sp = [pr[i] for i in idx]
                res[run][g].append(pair_acc(sub, sp))
                res[run][g + " neg"].append(np.mean([a == r["label"] for a, r in zip(sp, sub) if r["label"] == 0]))
                res[run][g + " pos"].append(np.mean([a == r["label"] for a, r in zip(sp, sub) if r["label"] == 1]))
        preds[run] = np.array(P)
    mean_n = {g: np.mean([recs[i]["num_nodes"] for i in idx]) for g, idx in groups.items()}
    mean_b = {g: np.mean([recs[i]["block_size"] for i in idx]) for g, idx in groups.items()}

    L = ["# Experiment 5 D1: depth vs size (pair accuracy, mean ± std over 5 seeds)\n",
         f"Records {len(recs)}. Padding = 1-sum attachments (label provably unchanged), identical in both pair "
         "members; it grows n but not the candidate's block. Mean n / mean block size per condition in header.\n",
         "| run | shallow k=2-4 | " + " | ".join(f"deep k={k}" for k in MATCH.values()) + " |",
         "|---|---|" + "---|" * len(MATCH),
         "| (n / block) | " + " | ".join(f"{mean_n[g]:.0f} / {mean_b[g]:.0f}" for g in
                                         ["shallow"] + [f"deep k={k}" for k in MATCH.values()]) + " |"]
    for run in args.runs:
        L.append(f"| {run} | {ms(res[run]['shallow'])} | " + " | ".join(
            ms(res[run][f"deep k={k}"]) for k in MATCH.values()) + " |")
    L += ["\n## Padded shallow twins at matched n (pair accuracy)\n",
          "| run | family | " + " | ".join(f"n~{t} (deep k={k})" for t, k in MATCH.items()) +
          " | drop ratio (shallow-padded)/(shallow-deep), mean over n |", "|---|---|" + "---|" * (len(MATCH) + 1)]
    attrib = {}
    for run in args.runs:
        S = np.mean(res[run]["shallow"])
        fam_ratio = {}
        for f in FAMS:
            ratios = []
            for t, k in MATCH.items():
                Dk = np.mean(res[run][f"deep k={k}"])
                Pt = np.mean(res[run][f"{f}@{t}"])
                ratios.append((S - Pt) / (S - Dk) if S - Dk > 0.05 else float("nan"))
            fam_ratio[f] = np.nanmean(ratios)
            L.append(f"| {run} | {f} | " + " | ".join(ms(res[run][f"{f}@{t}"]) for t in MATCH) +
                     f" | {fam_ratio[f]:.2f} |")
        within = [abs(S - np.mean([np.mean(res[run][f"{f}@{t}"]) for t in MATCH])) <= 0.10 for f in FAMS]
        attrib[run] = (sum(r >= 0.5 for r in fam_ratio.values()) >= 2, sum(within) >= 2, fam_ratio)
    L += ["\n## Where the errors are: accuracy on independent (neg) / redundant (pos) members\n",
          "| run | shallow | padded (all, n~48) | deep k=12 |", "|---|---|---|---|"]
    for run in args.runs:
        pad48 = [np.mean([np.mean(res[run][f"{f}@48 {c}"]) for f in FAMS]) for c in ("neg", "pos")]
        L.append(f"| {run} | {ms(res[run]['shallow neg'])} / {ms(res[run]['shallow pos'])} | "
                 f"{pad48[0]:.2f} / {pad48[1]:.2f} | {ms(res[run]['deep k=12 neg'])} / {ms(res[run]['deep k=12 pos'])} |")

    L += ["\n## Per-record logistic regression of correctness (standardized coefficients, 95% bootstrap CI)\n",
          "A: independent records (the decisive circuit edge f has a composition distance). "
          "B: all records, graph distance of the decisive edge from the candidate. Negative = hurts accuracy.\n",
          "| run | regression | log n | log block size | distance | VIF (n, block, dist) |", "|---|---|---|---|---|---|"]
    colsA = {"log n": lambda r: np.log(r["num_nodes"]), "log block": lambda r: np.log(r["block_size"]),
             "f comp dist": lambda r: r["f_comp_dist"]}
    colsB = {"log n": lambda r: np.log(r["num_nodes"]), "log block": lambda r: np.log(r["block_size"]),
             "graph dist": lambda r: r["decisive_graph_dist"]}
    reg = {}
    for run in args.runs:
        corr = (preds[run] == np.array([r["label"] for r in recs])[None]).astype(float)
        neg = [i for i, r in enumerate(recs) if r["label"] == 0]
        for name, cols, idx in (("A", colsA, neg), ("B", colsB, list(range(len(recs))))):
            w, lo, hi, v = regression([recs[i] for i in idx], corr[:, idx], cols)
            reg[(run, name)] = (w, lo, hi)
            L.append(f"| {run} | {name} | " + " | ".join(f"{w[j]:+.2f} [{lo[j]:+.2f}, {hi[j]:+.2f}]" for j in range(3))
                     + " | " + ", ".join(f"{x:.1f}" for x in v) + " |")
    L += ["\n## Pre-registered attribution\n", "| run | size (ratio>=0.5 in >=2 families) | size falsified "
          "(padded within 0.10 of shallow in >=2 families) | block size (CI<0, reg A) | composition distance (CI<0, reg A) |",
          "|---|---|---|---|---|"]
    summary = {}
    for run in args.runs:
        size, fals, _ = attrib[run]
        w, lo, hi = reg[(run, "A")]
        blk, dist = hi[1] < 0, hi[2] < 0
        summary[run] = {"size": bool(size), "size_falsified": bool(fals), "block": bool(blk), "distance": bool(dist)}
        L.append(f"| {run} | {size} | {fals} | {blk} | {dist} |")
    text = "\n".join(L) + "\n"
    args.out.write_text(text, encoding="utf-8")
    (ROOT / "results/diag_d1_summary.json").write_text(json.dumps(
        {"attribution": summary, "res": {r: {g: v for g, v in d.items()} for r, d in res.items()}}, indent=1))
    print(text)


if __name__ == "__main__":
    main()
