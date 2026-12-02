"""Block-count counterexamples (D4): do existing models learn rigidity or the v2 block-count shortcut?

Pairs are one base graph with two candidates in the same 2-connected block (identical n, m, block, block slack,
shortcut features and degree profiles); one is rigidly linked (redundant), one crosses a flexible join
(independent). Block-count rule: 0.50 individual / 0.00 pair. Also: the canonical K4 + ear graph, and unmatched
slack-0 ear cases (independent candidates only; individual accuracy, may contain degree shortcuts).

Usage: python scripts/diag_eval_d4.py [--runs ...]
"""

from __future__ import annotations

import argparse
import collections
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import networkx as nx  # noqa: E402

from scripts.diag_common import checkpoints, ms, pair_acc, predict, records  # noqa: E402
from scripts.wl_diagnostic import wl_signature  # noqa: E402
from src.counterexample_generator import base_graph  # noqa: E402
from src.oracle import is_redundant  # noqa: E402

DEFAULT = ["exp3C_mpnn", "exp3D_gin", "pairstate_circ", "circ_mpnn", "circ_gin", "maskaug_mpnn"]


def ear_cases(k=200, seed=11):
    rng, out = random.Random(seed), []
    while len(out) < k:
        n, E = base_graph("ear", rng)
        E = sorted({tuple(sorted(e)) for e in E})
        a = n - 2  # an ear inner vertex
        cands = [(min(a, w), max(a, w)) for w in range(n - 2) if (min(a, w), max(a, w)) not in set(E)]
        c = rng.choice(cands)
        if not is_redundant(n, E, c):
            out.append({"num_nodes": n, "edges": [list(e) for e in E], "candidate_edge": list(c), "label": 0, "graph_id": f"ear{len(out)}",
                        "pair_id": f"ear{len(out)}"})

    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", default=DEFAULT)
    p.add_argument("--out", type=Path, default=ROOT / "results/diag_d4.md")
    args = p.parse_args()
    torch.set_num_threads(32)
    recs = records("diag_counterexamples.json")
    fams = sorted({r["family"] for r in recs})
    k4ear = {"num_nodes": 6, "edges": [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3], [2, 4], [3, 5], [4, 5]],
             "candidate_edge": [3, 4], "label": 0, "pair_id": "k4ear", "graph_id": "k4ear"}
    ears = ear_cases()
    # structural references: 1-WL distinguishability of the two candidate-marked graphs in a pair, and the
    # "edge across a <= 2-edge cut is independent" rule (u-v local edge connectivity <= 2 -> independent)
    pairs = collections.defaultdict(list)
    for r in recs:
        pairs[r["pair_id"]].append(r)
    wl_diff = {pid: wl_signature(a["num_nodes"], a["edges"], a["candidate_edge"]) !=
               wl_signature(b["num_nodes"], b["edges"], b["candidate_edge"]) for pid, (a, b) in pairs.items()}
    cut_pred = []
    for r in recs:
        g = nx.Graph([tuple(e) for e in r["edges"]])
        u, v = r["candidate_edge"]
        cut_pred.append(int(nx.edge_connectivity(g, u, v) > 2))
    res = collections.defaultdict(lambda: collections.defaultdict(list))
    for run in args.runs:
        for _, m in checkpoints(run):
            pr = predict(m, recs)
            for f in fams + ["all"]:
                idx = [i for i, r in enumerate(recs) if f in ("all", r["family"])]
                sub, sp = [recs[i] for i in idx], [pr[i] for i in idx]
                res[run][f + " pair"].append(pair_acc(sub, sp))
                res[run][f + " acc"].append(np.mean([a == r["label"] for a, r in zip(sp, sub)]))
            res[run]["neg acc"].append(np.mean([a == r["label"] for a, r in zip(pr, recs) if r["label"] == 0]))
            res[run]["pos acc"].append(np.mean([a == r["label"] for a, r in zip(pr, recs) if r["label"] == 1]))
            res[run]["k4ear"].append(predict(m, [k4ear])[0] == 0)
            res[run]["ear"].append(np.mean([a == 0 for a in predict(m, ears)]))
    ref = []
    for f in fams + ["all"]:
        idx = [i for i, r in enumerate(recs) if f in ("all", r["family"])]
        pids = {recs[i]["pair_id"] for i in idx}
        ref.append(f"| {f} | {len(pids)} | {np.mean([wl_diff[p] for p in pids]):.2f} | "
                   f"{pair_acc([recs[i] for i in idx], [cut_pred[i] for i in idx]):.2f} |")
    L0 = ["\n## Structural references per family\n", "| family | pairs | 1-WL distinguishable pairs | "
          "2-edge-cut rule pair acc |", "|---|---|---|---|"] + ref
    L = ["# Block-count counterexamples (D4): pair accuracy (individual accuracy), mean ± std over seeds\n",
         f"{len(recs) // 2} pairs. Block-count rule: 0.50 individual, 0.00 pair. cx_body: slack 0; cx_twin: slack +1 "
         "(more edges than Laman, still flexible); cx_ear: 6 pairs only (anecdotal).\n",
         "| run | " + " | ".join(fams) + " | all | indep. / redundant member acc | K4+ear correct (seeds) | "
         "unmatched ear cases acc (200, indep.) |", "|---|" + "---|" * (len(fams) + 4)]
    for run in args.runs:
        d = res[run]
        L.append(f"| {run} | " + " | ".join(f"{ms(d[f + ' pair'])} ({np.mean(d[f + ' acc']):.2f})" for f in fams + ["all"])
                 + f" | {ms(d['neg acc'])} / {ms(d['pos acc'])} | {int(sum(d['k4ear']))}/{len(d['k4ear'])} | {ms(d['ear'])} |")
    text = "\n".join(L + L0) + "\n"
    args.out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
