"""Experiment 8 arm C: oracle-labelled rank-increment pool (see notes/preregistration.md).

For each training record (train split only), up to 2 examples per class (dr = 0 / 1) from up to 24 draws: A = random subset of the graph's edges (keep fraction
uniform in [0.2, 1.0], all n vertices kept); e = an edge of the graph not in A, or the candidate, or a random
non-adjacent pair (half from the graph's edges / candidate, half random pairs); dr = r(A + e) - r(A) by the exact
oracle. Output: data_new/generated/rank_pool_train.json.

Usage: python scripts/build_rank_pool.py
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import collections  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import sys  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.diag_common import records  # noqa: E402
from src.oracle import rigidity_rank  # noqa: E402

OUT = ROOT / "data_new/generated/rank_pool_train.json"


def task(args):
    r, i = args
    rng = random.Random(8_000_011 + i)
    n, E, c = r["num_nodes"], [tuple(e) for e in r["edges"]], tuple(r["candidate_edge"])
    out, got = [], {0: 0, 1: 0}
    for j in range(24):  # up to 24 draws; keep at most 2 examples of each class (class-balanced pool)
        if got[0] >= 2 and got[1] >= 2:
            break
        keep = rng.uniform(0.2, 1.0)
        A = [e for e in E if rng.random() < keep]
        As = set(A)
        if rng.random() < 0.5:
            pool = [e for e in E if e not in As] + [c]
            e = rng.choice(pool)
        else:
            non = [(a, b) for a in range(n) for b in range(a + 1, n) if (a, b) not in set(E) and (a, b) != c]
            e = rng.choice(non) if non else c
        dr = rigidity_rank(n, A + [e]) - rigidity_rank(n, A)
        if got[dr] >= 2:
            continue
        got[dr] += 1
        out.append({"graph_id": f"rp_{r['graph_id']}_{j}", "num_nodes": n, "edges": [list(x) for x in sorted(A)],
                    "candidate_edge": list(e), "label": 1 - dr, "dr": dr, "circuit_edges": None, "certificates": None,
                    "split": "train"})
    return out


def main() -> None:
    train = records("mixed_masked_circ_train.json", "train")
    with Pool(64) as pool:
        recs = [x for g in pool.map(task, [(r, i) for i, r in enumerate(train)], chunksize=16) for x in g]
    OUT.write_text(json.dumps({"meta": {"purpose": "Experiment 8 arm C rank-increment pool"}, "records": recs}) + "\n")
    c = collections.Counter(r["dr"] for r in recs)
    print(len(recs), "examples; dr counts", dict(c))


if __name__ == "__main__":
    main()
