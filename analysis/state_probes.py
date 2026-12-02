"""Mathematical-state probing beyond Experiment 7 (see notes/preregistration.md, "Discovery pipeline additions").

Experiment 7 already probes rigid-component co-membership (R_ij), certificate membership and size, and ablates the R_ij
direction causally. This adds only the two matroid quantities it lacks:
  edge independence   for an existing bar e: is e independent of the other bars (in no circuit: rank drops when e is
                      removed)? Edge features from the endpoints' states (MPNN/GIN) or z_ab (pair-state).
  (block degrees of freedom was planned but dropped before any result: every counterexample block has exactly one
  degree of freedom by construction, so the target is constant on these sets; rank / nullity enter A6 as features.)
Probes fit on the D4 training split; tested on held-out D4 graphs, D4L (larger) and D1-shallow (v2-type) graphs.
Controls: untrained networks, shuffled labels, structural baseline (endpoint degrees, triangles on the edge, both
endpoints in the candidate's block, local edge surplus of the endpoints' neighbourhood).
Cannot conclude: decodability is not use; no causal test is added here.
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import collections  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import sys  # noqa: E402
import zlib  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.diag_common import checkpoints, ms, records  # noqa: E402
from scripts.mech_probe import F_ROUNDS, MODELS, pair_vec, probe_auc, states, untrained_like  # noqa: E402
from src.localize import candidate_block  # noqa: E402
from src.oracle import rigidity_rank  # noqa: E402

D = ROOT / "results/discovery"


def targets(r):
    n, E = r["num_nodes"], [tuple(e) for e in r["edges"]]
    base = rigidity_rank(n, E)
    es = random.Random(zlib.crc32(r["graph_id"].encode())).sample(E, min(16, len(E)))
    g = nx.Graph()
    g.add_nodes_from(range(n))
    g.add_edges_from(E)
    B = candidate_block(n, E, r["candidate_edge"]) or set(r["candidate_edge"])
    out = []
    for a, b in es:
        indep = int(rigidity_rank(n, [e for e in E if e != (a, b)]) == base - 1)
        nb = set(g[a]) | set(g[b]) | {a, b}
        surplus = g.subgraph(nb).number_of_edges() - (2 * len(nb) - 3)
        out.append([a, b, indep, g.degree[a], g.degree[b], len(set(g[a]) & set(g[b])), int(a in B and b in B), surplus])
    idx = {w: i for i, w in enumerate(sorted(B))}
    EB = [(idx[x], idx[y]) for x, y in E if x in idx and y in idx]
    dof = 2 * len(B) - 3 - rigidity_rank(len(B), EB) if len(B) > 2 else 0
    return out, dof


def main() -> None:
    import matplotlib
    matplotlib.use("Agg")
    torch.set_num_threads(4)
    allr = records("mech_sets.json")
    split_tr = lambda r: zlib.crc32(r["pair_id"].encode()) % 10 < 7  # noqa: E731
    sets = {"d4": [r for r in allr if r["intervention"] == "none" and r["mech_family"].startswith("cx_")],
            "v2type": [r for r in allr if r["mech_family"] == "v2type" and r["intervention"] == "none"],
            "D4L": [r for r in allr if r["mech_family"].startswith("D4L")]}
    cache = D / "state_probe_targets.json"
    if cache.exists():
        T = json.loads(cache.read_text())
    else:
        with Pool(32) as pool:
            T = {k: pool.map(targets, v, chunksize=4) for k, v in sets.items()}
        cache.write_text(json.dumps(T))
    tr_g = np.array([split_tr(r) for r in sets["d4"]])

    def edge_items(name):
        return [(gi, row) for gi, (rows, _) in enumerate(T[name]) for row in rows]

    res = collections.defaultdict(lambda: collections.defaultdict(list))
    items = {k: edge_items(k) for k in sets}
    ytr_mask = np.array([tr_g[gi] for gi, _ in items["d4"]])
    S = {k: np.array([row[3:] for _, row in items[k]], float) for k in sets}
    Y = {k: np.array([row[2] for _, row in items[k]]) for k in sets}
    base = {"held-out D4": probe_auc(S["d4"][ytr_mask], Y["d4"][ytr_mask], S["d4"][~ytr_mask], Y["d4"][~ytr_mask]),
            "D4L": probe_auc(S["d4"][ytr_mask], Y["d4"][ytr_mask], S["D4L"], Y["D4L"]),
            "v2type": probe_auc(S["d4"][ytr_mask], Y["d4"][ytr_mask], S["v2type"], Y["v2type"])}
    for run, label in MODELS.items():
        for trained in (True, False):
            for seed, m in checkpoints(run):
                if run.startswith("e6F"):
                    m.rounds = F_ROUNDS[seed]
                if not trained:
                    rounds = getattr(m, "rounds", None)
                    m = untrained_like(run, seed)
                    if rounds:
                        m.rounds = rounds
                st = {k: states(m, v) for k, v in sets.items()}
                for key in [k for k in st["d4"][0] if k != "_cand"]:
                    X = {k: np.array([pair_vec(st[k][gi], key, row[0], row[1]) for gi, row in items[k]]) for k in sets}
                    row = res[(label, "trained" if trained else "untrained", str(key))]
                    row["indep held-out D4"].append(probe_auc(X["d4"][ytr_mask], Y["d4"][ytr_mask], X["d4"][~ytr_mask], Y["d4"][~ytr_mask]))
                    if trained:
                        row["indep shuffled"].append(probe_auc(X["d4"][ytr_mask], Y["d4"][ytr_mask], X["d4"][~ytr_mask],
                                                               Y["d4"][~ytr_mask], shuffle=True, seed=seed))
                    for k in ("D4L", "v2type"):
                        row[f"indep {k}"].append(probe_auc(X["d4"][ytr_mask], Y["d4"][ytr_mask], X[k], Y[k]))
                print(label, trained, seed, "done", flush=True)
    keys = ["indep held-out D4", "indep shuffled", "indep D4L", "indep v2type"]
    L = ["# Mathematical state probes beyond Experiment 7: edge independence\n",
         f"Edge independence positive rate: D4 {Y['d4'].mean():.2f}, D4L {Y['D4L'].mean():.2f}, v2-type {Y['v2type'].mean():.2f}. "
         "AUROC for independence (probe fit on the D4 training split).\n",
         f"Structural baseline AUROC: held-out D4 {base['held-out D4']:.2f}, D4L {base['D4L']:.2f}, v2-type {base['v2type']:.2f}.\n",
         "| model | state | layer | " + " | ".join(keys) + " |", "|---|---|---|" + "---|" * len(keys)]
    for (lab, tr, key), d in res.items():
        L.append(f"| {lab} | {tr} | {key} | " + " | ".join(ms(d[k]) if d.get(k) else "–" for k in keys) + " |")
    (D / "state_probes.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
