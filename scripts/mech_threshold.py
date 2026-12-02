"""Experiment 7 post-hoc (descriptive, not pre-registered): is the collapse under in-block growth (blk10/20/40) and
1-sum padding (ctx40) a threshold shift or a loss of ranking? For each model, the AUROC of its own logit margin
(logit_red - logit_ind) on D4 records and their grown / padded copies, next to accuracy and pair accuracy.

Usage: python scripts/mech_threshold.py
"""
from __future__ import annotations

import collections
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.diag_common import auroc, checkpoints, logits, ms, pair_acc  # noqa: E402
from scripts.mech_probe import F_ROUNDS, MODELS, records  # noqa: E402


def main() -> None:
    torch.set_num_threads(8)
    allr = records("mech_sets.json")
    fam = ("cx_body", "cx_twin", "cx_bodybar", "cx_ear")
    sets = {k: [r for r in allr if r["mech_family"] in fam and r["intervention"] == k]
            for k in ("none", "blk10", "blk20", "blk40", "ctx40")}
    res = collections.defaultdict(lambda: collections.defaultdict(list))
    for run, label in MODELS.items():
        for seed, m in checkpoints(run):
            if run.startswith("e6F"):
                m.rounds = F_ROUNDS[seed]
            m.localize = False  # as in mech_causal.py: whole graphs, ids preserved
            for k, rs in sets.items():
                L = logits(m, rs)
                margin = (L[:, 1] - L[:, 0]).clamp(-1e4, 1e4).numpy()
                y = np.array([r["label"] for r in rs])
                pred = (margin > 0).astype(int)
                res[(label, k)]["n"].append(len(rs))
                res[(label, k)]["margin AUROC"].append(auroc(margin, y))
                res[(label, k)]["accuracy"].append(float((pred == y).mean()))
                res[(label, k)]["pred redundant"].append(float(pred.mean()))
                res[(label, k)]["pair acc"].append(pair_acc(rs, pred.tolist()))
            print(label, seed, flush=True)
    cols = ["margin AUROC", "accuracy", "pred redundant", "pair acc"]
    out = ["# Experiment 7 post-hoc: threshold shift vs loss of ranking (descriptive; mean ± std over seeds)", "",
           "D4 families; blk = in-block Henneberg-I growth (label and old rigid links unchanged); ctx40 = 1-sum padding.",
           "margin AUROC = ranking quality of the model's own logit margin; a high AUROC with low accuracy means the",
           "decision threshold moved with size while the ordering of redundant vs independent survived.", "",
           "| model | set | n | " + " | ".join(cols) + " |", "|---|---|---|" + "---|" * len(cols)]
    for (label, k), d in res.items():
        out.append(f"| {label} | {k} | {int(np.mean(d['n']))} | " + " | ".join(ms(d[c]) for c in cols) + " |")
    (ROOT / "results/mech_threshold.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
