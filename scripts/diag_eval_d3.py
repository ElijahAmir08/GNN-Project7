"""Experiment 5 D3: one-step composition (see notes/preregistration.md).

Zero-shot: existing checkpoints (exp3C_mpnn, exp3D_gin, pairstate_circ). Trained: d3_{mpnn,gin,pairstate}_s*
(trained on diag_onestep train, best validation epoch, final label only). All evaluated once on test_id
(A, B in K4/W4/W5), test_type (unseen circuits with 6-8 vertices, K_{3,4}) and test_size (W7..W10, random
circuits with 9-12 vertices). Pair accuracy, mean ± std over seeds, and by B type.

Usage: python scripts/diag_eval_d3.py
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
from scripts.diag_common import EXISTING, checkpoints, ms, pair_acc, predict, records  # noqa: E402

TRAINED = ["d3_mpnn", "d3_gin", "d3_pairstate", "d3_pairstate_ft"]  # _ft: supplementary, initialized from pairstate_circ


def btype(name):
    if name == "K34":
        return "K3,4"
    if name.startswith("rand"):
        n = int(name[4:])
        return "random 6-8" if n <= 8 else "random 9-12"
    if name.startswith("W") and int(name[1:]) >= 7:
        return "W7-W10"
    return "K4/W4/W5"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=ROOT / "results/diag_d3.md")
    args = p.parse_args()
    torch.set_num_threads(32)
    sets = {"test_id": records("diag_onestep.json", "test"),
            "test_type": records("diag_onestep_transfer.json", "test_type"),
            "test_size": records("diag_onestep_transfer.json", "test_size")}
    types = sorted({btype(r["B"]) for rs in sets.values() for r in rs})
    res = collections.defaultdict(lambda: collections.defaultdict(list))
    for run in list(EXISTING) + TRAINED:
        for _, m in checkpoints(run):
            allrecs, allpred = [], []
            for name, rs in sets.items():
                pr = predict(m, rs)
                res[run][name].append(pair_acc(rs, pr))
                res[run][name + " neg"].append(np.mean([a == r["label"] for a, r in zip(pr, rs) if r["label"] == 0]))
                res[run][name + " pos"].append(np.mean([a == r["label"] for a, r in zip(pr, rs) if r["label"] == 1]))
                allrecs += rs
                allpred += pr
            for t in types:
                idx = [i for i, r in enumerate(allrecs) if btype(r["B"]) == t]
                res[run][t].append(pair_acc([allrecs[i] for i in idx], [allpred[i] for i in idx]))
        if run in TRAINED:
            for mp in sorted((ROOT / "results").glob(f"{run}_s*/seed*/metrics.json")):
                res[run]["val"].append(json.loads(mp.read_text())["val"]["acc"])

    L = ["# Experiment 5 D3: one-step composition (pair accuracy, mean ± std over seeds)\n",
         "Independent: an edge of B (2-sum boundary, dependency crosses) is deleted; redundant: the matching edge of "
         "B' (hung at one joint) is deleted. Block-count rule 1.00 and degree-profile classifier 0.50 on all sets.\n",
         "| run | seeds | val acc | test_id | test_type | test_size | operation learned | not reusable |",
         "|---|---|---|---|---|---|---|---|"]
    summary = {}
    for run in list(EXISTING) + TRAINED:
        d = res[run]
        tid, tty, tsz = (np.mean(d[k]) for k in ("test_id", "test_type", "test_size"))
        learned = tid >= 0.90 and tty >= tid - 0.10 and tsz >= tid - 0.10
        notre = tty < tid - 0.20 or tsz < tid - 0.20
        summary[run] = {"test_id": tid, "test_type": tty, "test_size": tsz, "learned": bool(learned),
                        "not_reusable": bool(notre)}
        kind = "trained" if run in TRAINED else "zero-shot"
        L.append(f"| {run} ({kind}) | {len(d['test_id'])} | {ms(d['val']) if d.get('val') else '–'} | "
                 f"{ms(d['test_id'])} | {ms(d['test_type'])} | {ms(d['test_size'])} | {learned} | {notre} |")
    L += ["\n## By type of the composed component B (pair accuracy)\n",
          "| run | " + " | ".join(types) + " |", "|---|" + "---|" * len(types)]
    for run in list(EXISTING) + TRAINED:
        L.append(f"| {run} | " + " | ".join(ms(res[run][t]) for t in types) + " |")
    L += ["\n## Where the errors are: independent / redundant member accuracy\n",
          "| run | test_id | test_type | test_size |", "|---|---|---|---|"]
    for run in list(EXISTING) + TRAINED:
        L.append(f"| {run} | " + " | ".join(f"{ms(res[run][k + ' neg'])} / {ms(res[run][k + ' pos'])}"
                                         for k in sets) + " |")
    text = "\n".join(L) + "\n"
    args.out.write_text(text, encoding="utf-8")
    (ROOT / "results/diag_d3_summary.json").write_text(json.dumps(summary, indent=1))
    print(text)



if __name__ == "__main__":
    main()
