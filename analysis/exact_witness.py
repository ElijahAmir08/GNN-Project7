"""Exact minimum witness for small blocks, to measure the bias of the greedy estimate.

If uv is redundant in G, the smallest witness lies in a circuit through uv; a circuit on s vertices has 2s - 2 edges,
so the minimum witness has 2 s* - 3 edges where s* = the smallest vertex set S containing u, v with uv redundant in
G[S]. s* is found by searching vertex subsets of the candidate's block in increasing size (exact; exponential, so
only for blocks up to --max-block vertices). Output: results/discovery/exact_witness.md (greedy vs exact).
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import sys  # noqa: E402
from itertools import combinations  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.localize import candidate_block  # noqa: E402
from src.oracle import is_redundant  # noqa: E402


def exact_min_witness(n, E, cand, max_checks=400_000):
    B = candidate_block(n, E, cand)
    if B is None:
        return None
    u, v = cand
    rest = sorted(B - {u, v})
    Es = [tuple(e) for e in E]
    checks = 0
    for s in range(4, len(B) + 1):
        for extra in combinations(rest, s - 2):
            S = set(extra) | {u, v}
            sub = [e for e in Es if e[0] in S and e[1] in S]
            if len(sub) < 2 * s - 3:  # a witness on s vertices needs 2s - 3 edges
                continue
            checks += 1
            if checks > max_checks:
                return None
            idx = {w: i for i, w in enumerate(sorted(S))}
            if is_redundant(s, [(idx[a], idx[b]) for a, b in sub], (idx[u], idx[v])):
                return 2 * s - 3
    return None


def _task(args):
    r, greedy = args
    return r["graph_id"], greedy, exact_min_witness(r["num_nodes"], [tuple(e) for e in r["edges"]], tuple(r["candidate_edge"]))


def main() -> None:
    from analysis.sets import load_set
    p = argparse.ArgumentParser()
    p.add_argument("--sets", nargs="+", default=["d4", "hard_eval", "d1_shallow", "a6_discovery"])
    p.add_argument("--max-block", type=int, default=18)
    p.add_argument("--per-set", type=int, default=150)
    args = p.parse_args()
    D = ROOT / "results/discovery"
    tasks = []
    for s in args.sets:
        fp = D / "oracle_features" / f"{s}.json"
        if not fp.exists():
            continue
        feats = {f["graph_id"]: f for f in json.loads(fp.read_text())}
        recs = [r for r in load_set(s) if r["label"] == 1 and feats[r["graph_id"]]["block"] <= args.max_block]
        for r in random.Random(0).sample(recs, min(args.per_set, len(recs))):
            tasks.append((r, feats[r["graph_id"]]["witness"]))
    with Pool(32) as pool:
        res = [x for x in pool.map(_task, tasks, chunksize=1) if x[2] is not None]
    g = np.array([x[1] for x in res], float)
    e = np.array([x[2] for x in res], float)
    rk = lambda a: np.argsort(np.argsort(a))  # noqa: E731
    L = ["# Exact minimum witness vs greedy estimate (blocks <= %d vertices)\n" % args.max_block,
         f"Records solved exactly: {len(res)} of {len(tasks)} attempted.",
         f"Greedy = exact: {np.mean(g == e):.2%}; mean overestimate {np.mean(g - e):.2f} edges "
         f"(max {np.max(g - e) if len(g) else 0:.0f}); relative overestimate {np.mean((g - e) / e):.1%}.",
         f"Rank correlation greedy vs exact: {np.corrcoef(rk(g), rk(e))[0, 1]:.3f}.",
         "Use: if the rank correlation is high, analyses using the greedy estimate as a predictor are little affected; "
         "absolute witness sizes are upper bounds."]
    (D / "exact_witness.md").write_text("\n".join(L) + "\n")
    (D / "exact_witness.json").write_text(json.dumps(res))
    print("\n".join(L))


if __name__ == "__main__":
    main()
