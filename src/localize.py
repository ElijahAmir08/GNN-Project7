"""Experiment 6: exact candidate-block localization and 1-sum padding (see notes/preregistration.md).

Block localization lemma (notes/preregistration.md, verified on 4652/4652 records): for a non-edge uv of a simple
graph G, uv is independent if u, v share no 2-connected block, and otherwise uv is redundant in G iff it is
redundant in G[B] for the block B containing both. So localization discards provably irrelevant context (anything
attached through cut vertices) but does NOT decide rigidity inside B; the network still has to.
This injects a graph decomposition into the model. It is reported as such.
"""

from __future__ import annotations

import random

import networkx as nx
import numpy as np

from src.circuit_generator import k4, wheel_circuit
from src.laman import random_laman_graph


def candidate_block(n, edges, cand):
    g = nx.Graph()
    g.add_nodes_from(range(n))
    g.add_edges_from(map(tuple, edges))
    u, v = cand
    for b in nx.biconnected_components(g):
        if u in b and v in b:
            return b
    return None


def localize_record(r):
    """Record restricted to the candidate's block, vertices relabelled in increasing order (so the result depends
    only on G[B] and the order of its vertex ids). Returns None if u, v share no block (label provably 0)."""
    B = candidate_block(r["num_nodes"], r["edges"], r["candidate_edge"])
    if B is None:
        return None
    idx = {w: i for i, w in enumerate(sorted(B))}
    E = sorted((idx[a], idx[b]) for a, b in map(tuple, r["edges"]) if a in idx and b in idx)
    u, v = r["candidate_edge"]
    out = dict(r, num_nodes=len(B), edges=[list(e) for e in E], candidate_edge=sorted([idx[u], idx[v]]),
               localized=True)
    if r.get("circuit_edges"):
        out["circuit_edges"] = [sorted([idx[a], idx[b]]) for a, b in r["circuit_edges"] if a in idx and b in idx]
    if r.get("certificates"):
        out["certificates"] = [[sorted([idx[a], idx[b]]) for a, b in c if a in idx and b in idx]
                               for c in r["certificates"]]
    if "aux_pairs" in r:  # rigid linkage of i, j inside B is the same in G and G[B] (direct sum over blocks)
        keep = [(i, j, y) for (i, j), y in zip(r["aux_pairs"], r["aux_labels"]) if i in idx and j in idx]
        out["aux_pairs"] = [[idx[i], idx[j]] for i, j, _ in keep]
        out["aux_labels"] = [y for _, _, y in keep]
    for k in ("res", "pad_vertices"):
        out.pop(k, None)
    return out


def _module(rng, remaining):
    kind = rng.randrange(3)
    if kind == 0:
        s = max(3, min(rng.randint(4, 8), remaining + 1))
        return s, random_laman_graph(s, rng)
    if kind == 1:
        return [k4, lambda: wheel_circuit(4), lambda: wheel_circuit(5)][rng.randrange(3)]()
    s = max(2, min(rng.randint(3, 8), remaining + 1))
    return s, [(rng.randrange(w), w) for w in range(1, s)]


def pad_record(r, rng: random.Random, extra: int):
    """Attach random modules (Laman / circuit / tree) at single vertices until about `extra` vertices are added.
    New vertices get ids n, n+1, ... (original ids preserved, so explanations can be compared edge by edge).
    The label, every rigid-linkage pair and every certificate are unchanged (1-sum law)."""
    n = r["num_nodes"]
    edges = {tuple(e) for e in r["edges"]}
    n0 = n
    while n - n0 < extra:
        mn, me = _module(rng, extra - (n - n0))
        anchor, pivot = rng.randrange(n), rng.randrange(mn)
        mp = {pivot: anchor}
        for w in range(mn):
            if w != pivot:
                mp[w] = n
                n += 1
        edges |= {tuple(sorted((mp[a], mp[b]))) for a, b in me}
    out = dict(r, num_nodes=n, edges=[list(e) for e in sorted(edges)], pad_vertices=list(range(n0, n)))
    out.pop("res", None)
    return out


def resistance_features(r, cap=50.0):
    """Node features [log1p R(w,u), log1p R(w,v), log1p R(u,v)] from effective resistance (Laplacian pseudo-
    inverse per connected component; across components R = cap). A graph quantity, not a rigidity quantity."""
    n = r["num_nodes"]
    g = nx.Graph()
    g.add_nodes_from(range(n))
    g.add_edges_from(map(tuple, r["edges"]))
    R = np.full((n, n), cap)
    for comp in nx.connected_components(g):
        c = sorted(comp)
        if len(c) == 1:
            R[c[0], c[0]] = 0.0
            continue
        pos = {w: i for i, w in enumerate(c)}
        L = np.zeros((len(c), len(c)))
        for a, b in g.subgraph(c).edges():
            i, j = pos[a], pos[b]
            L[i, j] = L[j, i] = -1.0
        L[np.diag_indices(len(c))] = -L.sum(1)
        P = np.linalg.pinv(L)
        d = np.diag(P)
        R[np.ix_(c, c)] = d[:, None] + d[None, :] - 2 * P
    u, v = r["candidate_edge"]
    f = np.log1p(np.clip(np.stack([R[:, u], R[:, v], np.full(n, R[u, v])], 1), 0, cap))
    return f.astype(np.float32).tolist()
