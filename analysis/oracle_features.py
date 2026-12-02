"""Shared, cached oracle and graph features for the discovery analyses (A1, A3, A4, A6). Computed once per record.

Size / counting      n, m, density, block size b, block edges, block slack (m_B - 2b + 3)
Rigidity (exact)     rank, nullity (m - rank), dof (2n - 3 - rank) of G and of the candidate's block; rigid components
                     of the block (PyRigi)
Witness              for redundant candidates: witness size = smallest of K greedy minimal certificates (an UPPER BOUND
                     on the minimum certificate, which is expensive to compute exactly), its vertex count, and its radius
                     (largest graph distance from the candidate's endpoints to a witness vertex)
Topology             candidate distance, local vertex / edge connectivity of u, v inside the block, articulation points,
                     block diameter, triangles at the endpoints, mean / max degree
Algorithm            pebble-game search work to decide the candidate (mean over K edge orders) and total work
Novelty              fraction of nodes whose depth-2 WL colour (candidate marked) never occurs in a training reference
                     sample (a local-structure distribution shift, cf. Yehudai et al. 2021)
Usage: python -m analysis.oracle_features --sets d4 d4l ... (writes results/discovery/oracle_features/<set>.json)
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import sys  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import networkx as nx  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.pebble import candidate_work  # noqa: E402
from scripts.build_cert_targets import greedy_certificate  # noqa: E402
from src.localize import candidate_block  # noqa: E402
from src.oracle import is_redundant, rigidity_rank  # noqa: E402

OUT = ROOT / "results/discovery/oracle_features"
K = 5


def wl2(n, edges, cand):
    g = nx.Graph()
    g.add_nodes_from(range(n))
    g.add_edges_from(map(tuple, edges))
    for w in g:
        g.nodes[w]["c"] = str(int(w in cand))
    h = nx.weisfeiler_lehman_subgraph_hashes(g, node_attr="c", iterations=2)
    return [h[w][-1] for w in range(n)]


def rigid_components(nb, eb):
    try:
        from src.rigidity_labels import make_graph
        return len(make_graph(nb, eb).rigid_components(dim=2))
    except Exception:  # noqa: BLE001
        return None


def features(r, ref=None):
    n, E, c = r["num_nodes"], [tuple(e) for e in r["edges"]], tuple(r["candidate_edge"])
    m = len(E)
    g = nx.Graph()
    g.add_nodes_from(range(n))
    g.add_edges_from(E)
    B = candidate_block(n, E, c)
    f = {"graph_id": r["graph_id"], "label": r["label"], "n": n, "m": m, "density": m / n,
         "articulation_points": len(list(nx.articulation_points(g))),
         "deg_mean": 2 * m / n, "deg_max": max(dict(g.degree).values()) if m else 0,
         "tri_endpoints": sum(nx.triangles(g, w) for w in c)}
    rank = rigidity_rank(n, E)
    f.update(rank=rank, nullity=m - rank, dof=2 * n - 3 - rank)
    try:
        f["cand_dist"] = nx.shortest_path_length(g, *c)
    except nx.NetworkXNoPath:
        f["cand_dist"] = -1
    if B is None:  # no common block: independent by the localization lemma
        f.update(block=0, block_edges=0, block_slack=None, block_rank=None, block_nullity=None, block_dof=None,
                 rigid_comps=None, kappa=0, lam=0, block_diam=None)
    else:
        idx = {w: i for i, w in enumerate(sorted(B))}
        EB = [(idx[a], idx[b]) for a, b in E if a in idx and b in idx]
        nb = len(B)
        rb = rigidity_rank(nb, EB)
        gb = g.subgraph(B)
        f.update(block=nb, block_edges=len(EB), block_slack=len(EB) - (2 * nb - 3), block_rank=rb,
                 block_nullity=len(EB) - rb, block_dof=2 * nb - 3 - rb, rigid_comps=rigid_components(nb, EB),
                 kappa=nx.node_connectivity(gb, *c) if not gb.has_edge(*c) else None,
                 lam=nx.edge_connectivity(gb, *c), block_diam=nx.diameter(gb))
    cw, tw, indep = candidate_work(n, E, c, orders=K)
    f.update(pebble_cand_work=cw, pebble_total_work=tw)
    assert indep == (not is_redundant(n, E, c)) == (r["label"] == 0), r["graph_id"]
    if r["label"] == 1:
        certs = [greedy_certificate(n, E, c, seed=s) for s in range(K)]
        best = min(certs, key=len)
        verts = {w for e in best for w in e}
        du = nx.single_source_shortest_path_length(g, c[0])
        dv = nx.single_source_shortest_path_length(g, c[1])
        f.update(witness=len(best), witness_vertices=len(verts),
                 witness_radius=max(min(du.get(w, 99), dv.get(w, 99)) for w in verts),
                 witness_spread=max(len(x) for x in certs) - len(best))
    else:
        f.update(witness=None, witness_vertices=None, witness_radius=None, witness_spread=None)
    if ref is not None:
        hs = wl2(n, E, c)
        f["wl_novel_frac"] = sum(h not in ref for h in hs) / n
    return f


_REF = None


def _init(ref_path):
    global _REF
    _REF = set(json.loads(Path(ref_path).read_text())) if ref_path else None


def _task(r):
    return features(r, _REF)


def training_reference(sample=6000, seed=0):
    path = OUT / "wl2_training_reference.json"
    if path.exists():
        return path
    from scripts.diag_common import records
    tr = random.Random(seed).sample(records("mixed_masked_circ_train.json", "train"), sample)
    hs = set()
    for r in tr:
        hs.update(wl2(r["num_nodes"], r["edges"], r["candidate_edge"]))
    OUT.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(sorted(hs)))
    return path


def compute(name, recs, workers=32):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}.json"
    if path.exists():
        return json.loads(path.read_text())
    ref = training_reference()
    with Pool(workers, initializer=_init, initargs=(str(ref),)) as pool:
        feats = pool.map(_task, recs, chunksize=4)
    path.write_text(json.dumps(feats))
    return feats


def main() -> None:
    from analysis.sets import load_set, SETS
    p = argparse.ArgumentParser()
    p.add_argument("--sets", nargs="+", default=list(SETS))
    p.add_argument("--workers", type=int, default=32)
    args = p.parse_args()
    for s in args.sets:
        feats = compute(s, load_set(s), args.workers)
        print(s, len(feats), "records", flush=True)


if __name__ == "__main__":
    main()
