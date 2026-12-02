"""Experiment 5 diagnostic sets (see notes/preregistration.md). v2 code and files are untouched.

Same construction as the v2 composed-circuit benchmark (src/circuit_generator.py), but every pair also
remembers WHERE the decisive deleted edge is, so failures can be attributed:
  independent  a circuit edge f is deleted   -> record its component's composition-tree distance from the
               candidate's (root) component, and its graph distance from the candidate
  redundant    a decoy edge g is deleted (decoys hang at one joint: 1-sum, label unchanged)
Extras:
  pad_pair     1-sum padding (identical in both pair members) to grow n without growing the candidate's block
  circuit pools for the one-step diagnostic (D3), including unseen circuit types
All labels are re-checked by the exact oracle when records are built.
"""

from __future__ import annotations

import random
from itertools import combinations

import networkx as nx

from src.circuit_generator import degree_profile, k4, wheel_circuit
from src.hard_generator import _features
from src.laman import random_laman_graph
from src.oracle import is_redundant, rigidity_rank

TRAIN_TYPES = {"K4": k4, "W4": lambda: wheel_circuit(4), "W5": lambda: wheel_circuit(5)}


def k34():
    return 7, [(a, b) for a in range(3) for b in range(3, 7)]


def is_circuit(n, edges) -> bool:
    """Every vertex used, rank = m - 1, and deleting any edge leaves an independent set."""
    m = len(edges)
    if {v for e in edges for v in e} != set(range(n)) or rigidity_rank(n, edges) != m - 1:
        return False
    return all(rigidity_rank(n, [e for e in edges if e != d]) == m - 1 for d in edges)


def _known_shapes():
    out = [nx.Graph(k4()[1])]
    for m in range(4, 16):
        out.append(nx.Graph(wheel_circuit(m)[1]))
    return out


_KNOWN = None


def random_circuit(n_target: int, rng: random.Random, tries: int = 400):
    """A circuit on exactly n_target vertices that is not K4 or a wheel: the unique circuit of a random
    Laman graph plus one edge (extracted with the exact oracle). Vertices relabelled 0..n-1."""
    global _KNOWN
    if _KNOWN is None:
        _KNOWN = _known_shapes()
    for _ in range(tries):
        n = rng.randint(n_target, n_target + 4)
        lam = random_laman_graph(n, rng)
        non = [e for e in combinations(range(n), 2) if e not in set(lam)]
        full = lam + [rng.choice(non)]
        r = rigidity_rank(n, full)
        circ = [e for e in full if rigidity_rank(n, [x for x in full if x != e]) == r]
        verts = sorted({v for e in circ for v in e})
        if len(verts) != n_target:
            continue
        rel = {v: i for i, v in enumerate(verts)}
        edges = sorted(tuple(sorted((rel[a], rel[b]))) for a, b in circ)
        g = nx.Graph(edges)
        if any(nx.is_isomorphic(g, h) for h in _KNOWN):
            continue
        if is_circuit(n_target, edges):
            return n_target, edges
    raise RuntimeError(f"no random circuit with {n_target} vertices")


class _Comp:
    def __init__(self, n, edges):
        self.n = n
        self.edges = {tuple(sorted(e)): 0 for e in edges}
        self.parent = {0: None}
        self.n_comp = 1

    def two_sum(self, host_edge, cn, ce, rng):
        a, b = host_edge
        c, d = rng.choice(ce)
        if rng.random() < 0.5:
            c, d = d, c
        mapping = {c: a, d: b}
        for w in range(cn):
            if w not in mapping:
                mapping[w] = self.n
                self.n += 1
        host_cid = self.edges.pop(host_edge)
        cid = self.n_comp
        self.n_comp += 1
        self.parent[cid] = host_cid
        for p, q in ce:
            e = tuple(sorted((mapping[p], mapping[q])))
            if e != host_edge:
                self.edges[e] = cid
        return cid

    def tree_dist(self, a, b):
        anc = {}
        x, d = a, 0
        while x is not None:
            anc[x] = d
            x, d = self.parent[x], d + 1
        x, d = b, 0
        while x not in anc:
            x, d = self.parent[x], d + 1
        return d + anc[x]


def compose_meta(comps, shape, rng):
    """comps: list of (n, edges) circuits, root first. Returns (_Comp, depth, candidate in root)."""
    comp = _Comp(*comps[0])
    cand = rng.choice(sorted(comp.edges))
    children, level, order = {0: 0}, {0: 0}, [0]
    for cn, ce in comps[1:]:
        host = comp.n_comp - 1 if shape == "chain" else next(c for c in order if children[c] < 2)
        hosts = [e for e, c in comp.edges.items() if c == host and e != cand]
        cid = comp.two_sum(rng.choice(hosts), cn, ce, rng)
        children[host] += 1
        children[cid] = 0
        level[cid] = level[host] + 1
        order.append(cid)
    return comp, max(level.values()), cand


def _attach(n, edges_set, mod_n, mod_edges, anchor, pivot=0):
    mapping = {pivot: anchor}
    for w in range(mod_n):
        if w != pivot:
            mapping[w] = n
            n += 1
    new = {tuple(sorted((mapping[p], mapping[q]))) for p, q in mod_edges}
    return n, edges_set | new, new, {mapping[w] for w in range(mod_n) if w != pivot}


def make_pair_meta(rng, comps, shape, decoys, tries=60, f_min_comp_dist=0):
    """Matched (independent, redundant) pair, v2 matching rules, unpermuted, with location metadata.
    decoys: list of (n, edges) circuits hung at one joint each (anchor uniform over current vertices).
    f_min_comp_dist: only delete circuit edges at least this far (composition tree) from the root component
    (D3 uses 1: the decisive edge is across the boundary)."""
    for _ in range(tries):
        comp, depth, cand = compose_meta(comps, shape, rng)
        circuit = dict(comp.edges)
        n, edges = comp.n, set(circuit)
        decoy_edges, decoy_anchor = set(), {}
        for cn, ce in decoys:
            anchor = rng.randrange(n)
            n, edges, new, _ = _attach(n, edges, cn, ce, anchor, rng.randrange(cn))
            decoy_edges |= new
            for e in new:
                decoy_anchor[e] = anchor
        base_full = edges - {cand}

        def key(drop, n=n, base_full=base_full, cand=cand):
            b = sorted(base_full - {drop})
            return _features(n, set(b), cand) + degree_profile(n, b, cand)

        by_feat = {}
        for g in decoy_edges:
            by_feat.setdefault(key(g), []).append(g)
        matches = [(f, by_feat[ft]) for f in circuit if f != cand
                   and comp.tree_dist(circuit[f], 0) >= f_min_comp_dist if (ft := key(f)) in by_feat]
        if not matches:
            continue
        f, gs = rng.choice(matches)
        g = rng.choice(gs)
        vcomps = {}
        for e, c in circuit.items():
            for v in e:
                vcomps.setdefault(v, set()).add(c)
        return {"n": n, "base_full": base_full, "cand": cand, "f": f, "g": g, "circuit": circuit,
                "comp": comp, "depth": depth, "vcomps": vcomps, "g_anchor": decoy_anchor[g],
                "f_comp_dist": comp.tree_dist(circuit[f], 0), "shape": shape, "n_components": len(comps)}
    return None


PAD_FAMILIES = ("laman", "circuit", "tree")


def _pad_module(family, rng, remaining):
    if family == "laman":
        size = max(3, min(rng.randint(5, 8), remaining + 1))
        return size, random_laman_graph(size, rng)
    if family == "circuit":
        return list(TRAIN_TYPES.values())[rng.randrange(3)]()
    size = max(2, min(rng.randint(4, 8), remaining + 1))
    return size, [(rng.randrange(w), w) for w in range(1, size)]  # random recursive tree


def pad_pair(pm, family, target_n, rng, tries=50):
    """Identical 1-sum padding for both members until n >= target_n - 2. Returns a new pair dict or None
    if the matched features/degree profiles cannot be preserved."""
    for _ in range(tries):
        n, extra = pm["n"], set()
        while n < target_n - 2:
            mn, me = _pad_module(family, rng, target_n - n)
            n, extra, _, _ = _attach(n, extra, mn, me, rng.randrange(n), rng.randrange(mn))
        base = pm["base_full"] | extra
        keys = []
        for drop in (pm["f"], pm["g"]):
            b = sorted(base - {drop})
            keys.append(_features(n, set(b), pm["cand"]) + degree_profile(n, b, pm["cand"]))
        if keys[0] == keys[1]:
            return dict(pm, n=n, base_full=base, padding=family, pad_target=target_n, n_unpadded=pm["n"])
    return None


def block_stats(n, edges, cand):
    g = nx.Graph()
    g.add_nodes_from(range(n))
    g.add_edges_from(edges)
    u, v = cand
    blocks = [b for b in nx.biconnected_components(g) if u in b and v in b]
    b = blocks[0] if blocks else {u, v}
    return len(b), g.subgraph(b).number_of_edges() - (2 * len(b) - 3), g, b


def to_records(pm, base_id, family, rng, extra=None):
    """Permute vertex ids (one permutation per record, as in v2) and attach diagnostic metadata."""
    out = []
    for label, drop in ((0, pm["f"]), (1, pm["g"])):
        n = pm["n"]
        perm = list(range(n))
        rng.shuffle(perm)
        rel = lambda e, perm=perm: tuple(sorted((perm[e[0]], perm[e[1]])))  # noqa: E731
        E = sorted(rel(e) for e in pm["base_full"] - {drop})
        c = rel(pm["cand"])
        nb, slack, g, _ = block_stats(n, E, c)
        du = nx.single_source_shortest_path_length(g, c[0])
        dv = nx.single_source_shortest_path_length(g, c[1])
        d = rel(drop)
        dist_drop = min(du.get(d[0], 99), du.get(d[1], 99), dv.get(d[0], 99), dv.get(d[1], 99))
        rec = {
            "graph_id": f"{base_id}_{'pos' if label else 'neg'}", "base_id": base_id, "pair_id": base_id,
            "num_nodes": n, "edges": [list(e) for e in E], "candidate_edge": list(c),
            "label": int(is_redundant(n, E, c)), "intended_label": label,
            "circuit_edges": None, "certificates": None,
            "family": family, "shape": pm["shape"], "n_components": pm["n_components"],
            "composition_depth": pm["depth"], "padding": pm.get("padding", "none"),
            "pad_target": pm.get("pad_target"), "block_size": nb, "block_slack": slack,
            "decisive_edge": list(d), "decisive_graph_dist": dist_drop,
            "f_comp_dist": pm["f_comp_dist"] if label == 0 else None,
            # vertex -> circuit components (permuted ids), and the composition tree, for D2 distances
            "vertex_components": {str(perm[v]): sorted(cs) for v, cs in pm["vcomps"].items()},
            "comp_parent": [pm["comp"].parent[i] for i in range(pm["comp"].n_comp)],
            "pad_vertices": sorted(perm[v] for v in range(pm.get("n_unpadded", n), n)),
            "split": "test",
        }
        if extra:
            rec.update(extra)
        out.append(rec)
    return out
