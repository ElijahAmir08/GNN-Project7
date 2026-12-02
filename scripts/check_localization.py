"""Experiment 6 implementation test (pre-registered): graphs that differ only by 1-sum attachments must give
identical localized inputs (isomorphic, candidate marks preserved) and identical outputs from any localized model.
Uses every D1 padded record and its unpadded source. With --runs, checks trained checkpoints too.

Usage: python scripts/check_localization.py [--runs e6E_pairstate e6C_mpnn]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import networkx as nx
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.diag_common import checkpoints, logits, records  # noqa: E402
from src.data import NUM_NODE_FEATURES  # noqa: E402
from src.localize import localize_record  # noqa: E402
from src.models import build_model  # noqa: E402


def marked(r):
    g = nx.Graph()
    g.add_nodes_from(range(r["num_nodes"]))
    g.add_edges_from(map(tuple, r["edges"]))
    for w in g:
        g.nodes[w]["c"] = int(w in r["candidate_edge"])
    return g


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="*", default=[])
    p.add_argument("--out", type=Path, default=ROOT / "results/check_localization.md")
    args = p.parse_args()
    torch.set_num_threads(16)
    recs = records("diag_size_depth.json")
    by_gid = {r["graph_id"]: r for r in recs}
    sk = lambda r: f"{r['source_pair']}_{'pos' if r['intended_label'] else 'neg'}"  # noqa: E731
    pad = [r for r in recs if r["condition"] == "padded" and sk(r) in by_gid]
    src = [by_gid[sk(r)] for r in pad]
    iso = none_both = 0
    for a, b in zip(pad, src):
        la, lb = localize_record(a), localize_record(b)
        if la is None and lb is None:  # no common block in either: both "independent" by the lemma
            none_both += 1
            continue
        iso += la is not None and lb is not None and nx.is_isomorphic(
            marked(la), marked(lb), node_match=lambda x, y: x["c"] == y["c"])
    lines = ["# Localization implementation test\n",
             f"Padded/source pairs: {len(pad)}. No common block in both (identical by definition): {none_both}. "
             f"Localized inputs isomorphic (candidate marks preserved): {iso}/{len(pad) - none_both}.\n",
             "| model | max |logit difference| padded vs source | prediction agreement |", "|---|---|---|"]
    models = []
    torch.manual_seed(0)
    for name, kw in (("pairstate", dict(hidden=32, num_layers=8, dropout=0.0)),
                     ("mpnn", dict(hidden=64, num_layers=4, dropout=0.1))):
        m = build_model(name, NUM_NODE_FEATURES, kw["hidden"], kw["num_layers"], kw["dropout"], "sum").eval()
        m.localize = True
        models.append((f"{name} (random init, localized)", m))
    for run in args.runs:
        for i, m in checkpoints(run):
            models.append((f"{run} seed {i}", m))
    for name, m in models:
        la, lb = logits(m, pad), logits(m, src)
        fin = torch.isfinite(la) & torch.isfinite(lb)
        diff = (la[fin] - lb[fin]).abs().max().item()
        agree = (la.argmax(-1) == lb.argmax(-1)).float().mean().item()
        lines.append(f"| {name} | {diff:.2e} | {agree:.4f} |")
    text = "\n".join(lines) + "\n"
    args.out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
