"""Experiment 6: explanation invariance under 1-sum attachments (see notes/preregistration.md).

Edge-occlusion attribution: score(e) = p(predicted class | G) - p(predicted class | G - e). For 100 shallow D1
records and copies padded with ~20 vertices (original vertex ids preserved, so edges correspond exactly), compare the
top-6 positive-score edges: Jaccard overlap (attached edges count as mismatches), fraction of the padded top-6 on
attached edges, and the share of absolute attribution mass on attached edges.
For localized arms the attached edges are not in the network's input, so their score is exactly 0 by design; this is
reported as design, not as evidence. Faithfulness and validity of the explanations are not measured here.

Usage: python scripts/eval_e6_explanations.py
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.diag_common import checkpoints, logits, ms, records  # noqa: E402
from src.localize import pad_record  # noqa: E402

RUNS = {"A exp3C": "exp3C_mpnn", "B +padding aug": "e6B_mpnn", "C +localization": "e6C_mpnn",
        "D +resistance gate": "e6D_mpnn", "A' pairstate": "pairstate_circ", "E +localization": "e6E_pairstate",
        "F +padding aug": "e6F_pairstate"}
K = 6


def occlusion(model, r):
    edges = [tuple(e) for e in r["edges"]]
    variants = [r] + [dict(r, edges=[list(e) for j, e in enumerate(edges) if j != i]) for i in range(len(edges))]
    pr = torch.softmax(logits(model, variants), -1)
    pr = torch.nan_to_num(pr, nan=0.0)
    c = int(pr[0].argmax())
    return edges, (pr[0, c] - pr[1:, c]).numpy()


def top(edges, sc):
    order = [i for i in np.argsort(-sc, kind="stable") if sc[i] > 1e-9][:K]
    return {edges[i] for i in order}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--out", type=Path, default=ROOT / "results/eval_e6_explanations.md")
    args = p.parse_args()
    torch.set_num_threads(32)
    shallow = [r for r in records("diag_size_depth.json") if r["condition"] == "shallow"]
    recs = random.Random(0).sample(shallow, args.n)
    rng = random.Random(1)
    padded = [pad_record(r, rng, 20) for r in recs]
    res = collections.defaultdict(lambda: collections.defaultdict(list))
    # E/F: the per-seed validation-chosen rounds from eval_experiment6.py (A' uses its Experiment 4 choice)
    summ = ROOT / "results/eval_experiment6_summary.json"
    chosen = json.loads(summ.read_text())["rounds"] if summ.exists() else {}
    for arm, run in RUNS.items():
        for i, m in checkpoints(run):
            if run.startswith("e6") and hasattr(m, "rounds"):
                m.rounds = chosen.get(arm, [10] * 5)[i]
            jac, frac, mass = [], [], []
            for r, q in zip(recs, padded):
                e0, s0 = occlusion(m, r)
                e1, s1 = occlusion(m, q)
                t0, t1 = top(e0, s0), top(e1, s1)
                n0 = r["num_nodes"]
                att = {e for e in e1 if max(e) >= n0}
                jac.append(len(t0 & t1) / max(len(t0 | t1), 1))
                frac.append(len(t1 & att) / max(len(t1), 1))
                a = np.abs(s1)
                mass.append(float(a[[i for i, e in enumerate(e1) if e in att]].sum() / max(a.sum(), 1e-12)))
            res[arm]["jaccard"].append(np.mean(jac))
            res[arm]["frac"].append(np.mean(frac))
            res[arm]["mass"].append(np.mean(mass))
    L = ["# Experiment 6: explanation invariance under 1-sum attachments (edge occlusion, top-6)\n",
         f"{args.n} shallow D1 records, each padded with ~20 vertices (ids preserved). Mean ± std over 5 seeds. "
         "Localized arms (C, E): zero attribution to attached edges by design.\n",
         "| arm | top-6 Jaccard (source vs padded) | top-6 share on attached edges | |attribution| mass on attached edges |",
         "|---|---|---|---|"]
    for arm in RUNS:
        L.append(f"| {arm} | {ms(res[arm]['jaccard'])} | {ms(res[arm]['frac'])} | {ms(res[arm]['mass'])} |")
    text = "\n".join(L) + "\n"
    args.out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
