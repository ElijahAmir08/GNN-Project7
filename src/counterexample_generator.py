"""Experiment 6 prerequisite: counterexamples to the v2 block-count shortcut (see notes/preregistration.md).

Every base graph has a 2-connected main block that is NOT Laman-tight in the usual way, so the edge count of the
candidate's block says nothing about the label:
  body  composed circuit C + random Laman body R joined by two disjoint bars.
        m_B = 2|V_B| - 3 (slack 0) but one degree of freedom remains: C is overbraced, the join is flexible.
  twin  two composed circuits joined by two disjoint bars: slack +1 (more edges than a Laman graph), still flexible.
  ear   composed circuit + an ear with two inner vertices (the K4 + ear example, generalized): slack 0, flexible.
  bodybar  four rigid Laman bodies joined by 8 bars (one short of the 3k - 3 = 9 a body-bar framework needs),
        accepted only if the block is 3-edge-connected: no flexible join is a 2-edge cut, so the simple
        "an edge across a 2-edge cut is independent" theorem cannot decide these candidates.
Optional circuit decoys hang at single joints (1-sums: labels unchanged, outside the block).
A pair is ONE base graph with two candidates inside the main block: a rigidly linked non-edge (redundant) and a
non-edge across the flexible join (independent), with identical 7 shortcut features and degree profiles. So n, m,
block, block slack and the whole-graph degree histogram are identical within each pair.
"""

from __future__ import annotations

from itertools import combinations

import networkx as nx

from src.circuit_generator import degree_profile
from src.diagnostic_generator import TRAIN_TYPES, _attach, block_stats, compose_meta
from src.hard_generator import _features
from src.laman import random_laman_graph
from src.oracle import is_redundant

TYPES = list(TRAIN_TYPES.values())


def _circuit(rng, kmax=3, kmin=1):
    comps = [TYPES[rng.randrange(3)]() for _ in range(rng.randint(kmin, kmax))]
    comp, _, _ = compose_meta(comps, rng.choice(["chain", "tree"]), rng)
    return comp.n, sorted(comp.edges)


def _join_two_bars(rng, n1, e1, n2, e2):
    """Disjoint union, then two bars (a1, b1), (a2, b2) with a1 != a2 in part 1 and b1 != b2 in part 2."""
    edges = set(e1) | {(a + n1, b + n1) for a, b in e2}
    a1, a2 = rng.sample(range(n1), 2)
    b1, b2 = (x + n1 for x in rng.sample(range(n2), 2))
    edges |= {(a1, b1), (a2, b2)}
    return n1 + n2, edges


def _laman_body(lo, hi):
    def make(rng):
        s = rng.randint(lo, hi)
        return s, random_laman_graph(s, rng)
    return make


def _circuit_body(kmax):
    return lambda rng: _circuit(rng, kmax)


def _bodybar(rng, tries=200, n_bodies=4, body=None, extra=2, quotient_check=False):
    """n_bodies rigid bodies; bars on every pair of bodies plus `extra` random pairs. With 4 bodies and extra = 2
    (8 bars) or 5 bodies and extra = 1 (11 bars) this is one bar short of 3k - 3, so the framework flexes.
    quotient_check: require every cut between bodies to cross >= 3 bars (body multigraph 3-edge-connected).
    A rigid body has no 2-edge cut with >= 2 vertices on each side, so then no 2-edge cut with both sides >= 2
    vertices exists at all. Without it (D4 bodybar) the whole graph must be 3-edge-connected."""
    body = body or _laman_body(4, 7)
    for _ in range(tries):
        parts = [body(rng) for _ in range(n_bodies)]
        sizes = [p[0] for p in parts]
        offs = [sum(sizes[:i]) for i in range(n_bodies)]
        edges = set()
        for o, (_, e) in zip(offs, parts):
            edges |= {(a + o, b + o) for a, b in e}
        n_internal = len(edges)
        pairs = list(combinations(range(n_bodies), 2)) + [tuple(rng.sample(range(n_bodies), 2)) for _ in range(extra)]
        quot_ok = all(sum(1 for i, j in pairs if (i in S) != (j in S)) >= 3
                      for r in range(1, n_bodies) for S in map(set, combinations(range(n_bodies), r)))
        for i, j in pairs:
            a = offs[i] + rng.randrange(sizes[i])
            b = offs[j] + rng.randrange(sizes[j])
            edges.add(tuple(sorted((a, b))))
        n = sum(sizes)
        g = nx.Graph(sorted(edges))
        cut_ok = quot_ok if quotient_check else nx.edge_connectivity(g) >= 3
        if len(edges) == n_internal + len(pairs) and g.number_of_nodes() == n and cut_ok:
            return n, edges
    raise RuntimeError("no 3-edge-connected body-bar graph")


def base_graph(family, rng):
    if family == "bodybar":
        return _bodybar(rng)
    # D4L (larger; Experiment 6 held-out test only)
    if family == "body_L":
        n1, e1 = _circuit(rng, 10, 4)
        n2 = rng.randint(10, 40)
        return _join_two_bars(rng, n1, e1, n2, random_laman_graph(n2, rng))
    if family == "twin_L":
        n1, e1 = _circuit(rng, 10, 4)
        n2, e2 = _circuit(rng, 10, 4)
        return _join_two_bars(rng, n1, e1, n2, e2)
    if family == "bodybar_L":
        return _bodybar(rng, body=_laman_body(6, 20), quotient_check=True)
    if family == "bodybar5":   # new family: five bodies, 11 bars
        return _bodybar(rng, n_bodies=5, body=_laman_body(4, 14), extra=1, quotient_check=True)
    if family == "circbar":    # new family: overbraced (composed-circuit) bodies, 8 bars
        return _bodybar(rng, body=_circuit_body(4), quotient_check=True)
    if family == "body":
        n1, e1 = _circuit(rng)
        n2 = rng.randint(4, 9)
        return _join_two_bars(rng, n1, e1, n2, random_laman_graph(n2, rng))
    if family == "twin":
        n1, e1 = _circuit(rng, 2)
        n2, e2 = _circuit(rng, 2)
        return _join_two_bars(rng, n1, e1, n2, e2)
    n, e = _circuit(rng)
    x, y = rng.sample(range(n), 2)
    return n + 2, set(e) | {(x, n), (n, n + 1), (y, n + 1)}


def make_cx_pair(family, rng, tries=30):
    for _ in range(tries):
        n, edges = base_graph(family, rng)
        edges = {tuple(sorted(e)) for e in edges}
        main = set(range(n))
        for _ in range(rng.randint(0, 2)):  # decoys at single joints
            cn, ce = TYPES[rng.randrange(3)]()
            n, edges, _, _ = _attach(n, edges, cn, ce, rng.randrange(n), rng.randrange(cn))
        E = sorted(edges)
        g = nx.Graph(E)
        if not nx.is_biconnected(g.subgraph(main)):
            continue
        non = [p for p in combinations(sorted(main), 2) if p not in edges]
        rng.shuffle(non)
        by_key = {}
        for p in non[:400]:
            key = _features(n, set(E), p) + degree_profile(n, E, p)
            by_key.setdefault(key, []).append(p)
        cands = [ps for ps in by_key.values() if len(ps) >= 2]
        rng.shuffle(cands)
        for ps in cands:
            lab = {p: int(is_redundant(n, E, p)) for p in ps}
            pos = [p for p in ps if lab[p] == 1]
            neg = [p for p in ps if lab[p] == 0]
            if pos and neg:
                return n, E, rng.choice(neg), rng.choice(pos)
    return None


def to_cx_records(n, E, neg, pos, base_id, family, rng):
    out = []
    for label, cand in ((0, neg), (1, pos)):
        perm = list(range(n))
        rng.shuffle(perm)
        rel = lambda e, perm=perm: tuple(sorted((perm[e[0]], perm[e[1]])))  # noqa: E731
        Ep = sorted(rel(e) for e in E)
        c = rel(cand)
        nb, slack, _, _ = block_stats(n, Ep, c)
        out.append({"graph_id": f"{base_id}_{'pos' if label else 'neg'}", "base_id": base_id, "pair_id": base_id,
                    "num_nodes": n, "edges": [list(e) for e in Ep], "candidate_edge": list(c),
                    "label": int(is_redundant(n, Ep, c)), "intended_label": label, "circuit_edges": None,
                    "certificates": None, "family": f"cx_{family}", "block_size": nb, "block_slack": slack,
                    "split": "test"})
    return out
