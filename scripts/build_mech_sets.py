"""Experiment 7 Task 1: matched intervention sets with probe targets (see notes/preregistration.md).

Sources: D4 counterexample records (rigidity dependence flips within a pair: I_dep), D4L (size bins), D1 shallow.
  ctx20 / ctx40   1-sum padding (original ids preserved)                        label unchanged (1-sum law)
  blk10/20/40     Henneberg-I vertices joined to two distinct block vertices   label and old rigid links unchanged
Every modified label is re-checked by the oracle. Probe targets per graph (exact oracle):
  pairs      up to 24 non-edge pairs of block vertices (old vertices only) with R_ij = rigidly linked
  cert       for redundant records, one minimal certificate (greedy pruning), for certificate-membership probes
Output: data_new/generated/mech_sets.json

Usage: python scripts/build_mech_sets.py
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import json  # noqa: E402
import random  # noqa: E402
import sys  # noqa: E402
from itertools import combinations  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.build_cert_targets import greedy_certificate  # noqa: E402
from scripts.diag_common import records  # noqa: E402
from src.localize import candidate_block, pad_record  # noqa: E402
from src.oracle import is_redundant, rigidity_rank  # noqa: E402


def grow_block(r, rng, t):
    """t Henneberg-I vertices, each joined to two distinct vertices of the candidate's (growing) block."""
    n = r["num_nodes"]
    edges = {tuple(e) for e in r["edges"]}
    block = sorted(candidate_block(n, r["edges"], r["candidate_edge"]))
    for _ in range(t):
        a, b = rng.sample(block, 2)
        edges |= {(a, n), (b, n)}
        block.append(n)
        n += 1
    return dict(r, num_nodes=n, edges=[list(e) for e in sorted(edges)])


def targets(r, seed):
    n, E, c = r["num_nodes"], [tuple(e) for e in r["edges"]], tuple(r["candidate_edge"])
    B = candidate_block(n, r["edges"], c) or set(c)
    present = set(E)
    non = [p for p in combinations(sorted(B), 2) if p not in present and p != c]
    ps = random.Random(seed).sample(non, min(24, len(non)))
    base = rigidity_rank(n, E)
    pairs = [[i, j, int(rigidity_rank(n, E + [(i, j)]) == base)] for i, j in ps]
    cert = [list(e) for e in greedy_certificate(n, E, c)] if r["label"] == 1 else None
    return pairs, cert


def build(args):
    idx, r, src = args
    rng = random.Random(1000 + idx)
    out = []
    base = dict(r, mech_source=r["graph_id"], intervention="none", mech_family=src, n_old=r["num_nodes"])
    variants = [base]
    for k in (20, 40):
        variants.append(dict(pad_record(r, rng, k), intervention=f"ctx{k}"))
    if candidate_block(r["num_nodes"], r["edges"], r["candidate_edge"]) is not None:  # no common block: no growth
        for t in (10, 20, 40):
            variants.append(dict(grow_block(r, rng, t), intervention=f"blk{t}"))
    pairs, cert = targets(r, idx)
    for v in variants:
        v = dict(v, graph_id=f"{r['graph_id']}__{v['intervention']}", mech_source=r["graph_id"], mech_family=src,
                 n_old=r["num_nodes"])
        lab = int(is_redundant(v["num_nodes"], [tuple(e) for e in v["edges"]], tuple(v["candidate_edge"])))
        assert lab == r["label"], (v["graph_id"], lab, r["label"])
        v["probe_pairs"] = pairs  # old-vertex pairs: rigid links unchanged by both interventions (verified on a sample)
        v["probe_cert"] = cert
        v.pop("res", None)
        out.append(v)
    # verify the "old rigid links unchanged" claim on the largest block growth and padding
    for v in (out[2], out[-1]) if len(out) > 3 else ():
        n, E = v["num_nodes"], [tuple(e) for e in v["edges"]]
        base_rank = rigidity_rank(n, E)
        for i, j, y in pairs[:6]:
            assert int(rigidity_rank(n, E + [(i, j)]) == base_rank) == y, v["graph_id"]
    return out


def build_simple(args):
    idx, r, src = args
    pairs, cert = targets(r, idx)
    return [dict(r, graph_id=r["graph_id"], mech_source=r["graph_id"], intervention="none", mech_family=src,
                 n_old=r["num_nodes"], probe_pairs=pairs, probe_cert=cert)]


def main() -> None:
    d4 = records("diag_counterexamples.json")
    d1 = [r for r in records("diag_size_depth.json") if r["condition"] == "shallow"]
    d4l = records("diag_counterexamples_large.json")
    tasks = [(i, r, r["family"]) for i, r in enumerate(d4)] + [(10_000 + i, r, "v2type") for i, r in enumerate(d1)]
    with Pool(64) as pool:
        out = [v for grp in pool.map(build, tasks, chunksize=2) for v in grp]
        out += [v for grp in pool.map(build_simple, [(20_000 + i, r, f"D4L {r['size_bin']}") for i, r in enumerate(d4l)],
                                      chunksize=2) for v in grp]
    path = ROOT / "data_new/generated/mech_sets.json"
    path.write_text(json.dumps({"meta": {"purpose": "Experiment 7 Task 1 intervention sets"}, "records": out}) + "\n")
    print(f"saved {len(out)} records to {path}")


if __name__ == "__main__":
    main()
