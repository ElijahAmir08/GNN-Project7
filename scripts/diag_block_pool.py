"""Experiment 5, post-hoc upper-bound intervention (diagnostic only; the oracle block is NEVER a model input).
For the sum-readout models, replace the whole-graph pool by the pool over the candidate's 2-connected block
(computed exactly) at evaluation time. If deep and padded accuracy recover, the failure is "pooling over the
wrong set": the label is a count over the block, the model counts over the whole graph.

Usage: python scripts/diag_block_pool.py
"""

from __future__ import annotations

import collections
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.diag_common import checkpoints, ms, pair_acc, records  # noqa: E402
from scripts.diag_mechanism import mpnn_logits  # noqa: E402
from src.data import record_to_data  # noqa: E402
from src.diagnostic_generator import block_stats  # noqa: E402


def main() -> None:
    torch.set_num_threads(32)
    recs = records("diag_size_depth.json")
    groups = {"shallow": [r for r in recs if r["condition"] == "shallow"],
              **{f"deep k={k}": [r for r in recs if r["condition"] == "deep" and r["n_components"] == k]
                 for k in (6, 8, 10, 12)},
              "padded n~48": [r for r in recs if r["condition"] == "padded" and r["pad_target"] == 48]}
    res = collections.defaultdict(lambda: collections.defaultdict(list))
    for run in ("exp3C_mpnn", "exp3D_gin"):
        for _, m in checkpoints(run):
            for g, rs in groups.items():
                full, blk = [], []
                for r in rs:
                    d = record_to_data(r)
                    _, _, _, b = block_stats(r["num_nodes"], [tuple(e) for e in r["edges"]], tuple(r["candidate_edge"]))
                    mask = torch.zeros(r["num_nodes"], dtype=torch.bool)
                    mask[sorted(b)] = True
                    full.append(mpnn_logits(m, d))
                    blk.append(mpnn_logits(m, d, mask))
                res[(run, "whole-graph pool (as trained)")][g].append(pair_acc(rs, full))
                res[(run, "pool over candidate's block (oracle, diagnostic)")][g].append(pair_acc(rs, blk))
    L = ["# Upper-bound intervention: pool over the candidate's 2-connected block (diagnostic only)\n",
         "Pair accuracy, mean ± std over 5 seeds. Node states are computed on the full graph in both rows.\n",
         "| run | pool | " + " | ".join(groups) + " |", "|---|---|" + "---|" * len(groups)]
    for (run, c), d in res.items():
        L.append(f"| {run} | {c} | " + " | ".join(ms(d[g]) for g in groups) + " |")
    text = "\n".join(L) + "\n"
    (ROOT / "results/diag_block_pool.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
