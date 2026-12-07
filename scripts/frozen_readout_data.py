"""Matched graph construction and label audits for Experiment 9."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
import json
import random

import networkx as nx

from analysis.pebble import PebbleGame
from scripts.build_cert_targets import greedy_certificate
from src.circuit_generator import k4, wheel_circuit
from src.laman import random_laman_graph
from src.oracle import is_redundant
from src.rigidity_labels import make_graph


@dataclass(frozen=True)
class Extension:
    base_nodes: int
    copies: int
    circuit: tuple[int, list[tuple[int, int]]]
    outgoing: tuple[int, int]
    seed: int
    quota: int


SPECS = {
    "fit": Extension(16, 8, k4(), (2, 3), 908101, 96),
    "validation": Extension(14, 6, wheel_circuit(4), (3, 4), 908102, 64),
    "test": Extension(14, 3, (8, [(a, b) for a in range(4) for b in range(4, 8)
                                if (a, b) not in {(0, 7), (1, 6)}]), (2, 5), 908103, 128),
}
PLACEMENTS = ("long", "short")


def bare_hash(n, edges):
    graph = nx.Graph()
    graph.add_nodes_from(range(n))
    graph.add_edges_from(edges)
    return nx.weisfeiler_lehman_graph_hash(graph)


def archive_records(blob):
    if isinstance(blob, dict):
        if isinstance(blob.get("num_nodes"), int) and "edges" in blob:
            yield blob
        else:
            for value in blob.values():
                yield from archive_records(value)
    elif isinstance(blob, list):
        for value in blob:
            if isinstance(value, (dict, list)):
                yield from archive_records(value)


def archive_index(root, existing_splits):
    paths = sorted((root / "data/generated").rglob("*.json")) + sorted((root / "data_new/generated").glob("*.json"))
    seen, counts = set(), {}
    for path in paths:
        count = 0
        for record in archive_records(json.loads(path.read_text())):
            if record["num_nodes"] in {14, 16, 32}:
                seen.add(bare_hash(record["num_nodes"], record["edges"]))
                count += 1
        counts[str(path.relative_to(root))] = count
    for name, n in (("placed", 16), ("wheel", 14)):
        path = Path(f"/tmp/gnn-rigidity-{name}-extension.json")
        if not path.exists():
            counts[f"{name} pilot (unavailable)"] = 0
            continue
        rows = json.loads(path.read_text())["records"]
        counts[f"{name} pilot"] = len(rows)
        for offset in range(0, len(rows), 4):
            quartet = rows[offset:offset + 4]
            parent = {tuple(e) for row in quartet for e in row["edges"] if max(e) < n}
            assert len(parent) == 2 * n - 3, "Pilot parent reconstruction failed"
            seen.add(bare_hash(n, parent))
            for record in quartet:
                seen.add(bare_hash(record["num_nodes"], record["edges"]))
    for split in existing_splits:
        for base in split["bases"]:
            seen.add(base["parent_hash"])
            seen.update(bare_hash(r["num_nodes"], r["edges"]) for r in base["records"])
    return seen, counts


def extend(spec, edges, edge):
    """Chain 2-sums by replacing a host bar with a circuit minus its first bar."""
    size, circuit = spec.circuit
    terminals = circuit[0]
    augmented = set(edges)
    added = set()
    next_vertex = spec.base_nodes
    for _ in range(spec.copies):
        vertex_map = dict(zip(terminals, edge, strict=True))
        for vertex in range(size):
            if vertex not in vertex_map:
                vertex_map[vertex] = next_vertex
                next_vertex += 1
        module = {tuple(sorted((vertex_map[u], vertex_map[v]))) for u, v in circuit if (u, v) != terminals}
        augmented.remove(edge)
        augmented.update(module)
        added.discard(edge)
        added.update(module)
        edge = tuple(sorted(vertex_map[w] for w in spec.outgoing))
    return augmented, added


def graph_features(graph, candidate):
    return (graph.number_of_edges(), tuple(sorted(dict(graph.degree()).values())),
            tuple(sorted(graph.degree[v] for v in candidate)),
            nx.shortest_path_length(graph, *candidate), len(list(nx.common_neighbors(graph, *candidate))))


def eligible_base(spec, rng, base_id, seen):
    n0 = spec.base_nodes
    edges = set(random_laman_graph(n0, rng))
    parent_hash = bare_hash(n0, edges)
    if parent_hash in seen:
        return None
    graph = nx.Graph(sorted(edges))
    candidate = rng.choice([e for e in combinations(range(n0), 2) if e not in edges])
    witness = set(greedy_certificate(n0, sorted(edges), candidate))
    if not 7 <= len(witness) <= 19:
        return None
    distances = [nx.single_source_shortest_path_length(graph, v) for v in candidate]

    def profile(edge):
        return tuple(sorted((graph.degree[v], min(d[v] for d in distances)) for v in edge))

    in_witness = [e for e in sorted(witness) if not set(e).intersection(candidate)]
    outside = [e for e in sorted(edges - witness) if not set(e).intersection(candidate)]
    sites = [(a, b) for a in in_witness for b in outside if profile(a) == profile(b)]
    rng.shuffle(sites)
    for inside_site, outside_site in sites:
        forbidden = set(inside_site + outside_site)
        deletions = [(a, b) for a in in_witness for b in outside
                     if not forbidden.intersection(a + b) and profile(a) == profile(b)]
        if not deletions:
            continue
        rng.shuffle(deletions)
        long_edges, extension_edges = extend(spec, edges, inside_site)
        short_edges, _ = extend(spec, edges, outside_site)
        long_witness = (witness - {inside_site}) | extension_edges
        for pivotal, neutral in deletions:
            variants = [(long_edges - {neutral}, long_witness), (long_edges - {pivotal}, None),
                        (short_edges - {neutral}, witness), (short_edges - {pivotal}, None)]
            graphs = [nx.Graph(e) for e, _ in variants]
            if not all(len(g) == 32 and nx.is_biconnected(g) for g in graphs):
                continue
            if len({graph_features(g, candidate) for g in graphs}) != 1:
                continue
            hashes = {bare_hash(32, variant) for variant, _ in variants}
            if len(hashes) != 4 or hashes & seen:
                continue
            permutation = rng.sample(range(32), 32)

            def relabel(e):
                return tuple(sorted(permutation[v] for v in e))

            records = []
            for i, (variant_edges, proof) in enumerate(variants):
                label = int(proof is not None)
                records.append({"graph_id": f"{base_id}-{i}", "placement": PLACEMENTS[i // 2],
                                "num_nodes": 32, "edges": sorted(map(relabel, variant_edges)),
                                "candidate_edge": relabel(candidate), "label": label,
                                "witness": sorted(map(relabel, proof)) if label else None})
            return {"base_id": base_id, "parent_hash": parent_hash, "records": records}, hashes
    return None


def checked_label(n, edges, candidate):
    game = PebbleGame(n)
    assert all(game.insert(*e) for e in edges), "Expected an independent base"
    return int(not game.insert(*candidate))


def audit_base(base, spec):
    records = base["records"]
    assert len(records) == 4 and len({tuple(r["candidate_edge"]) for r in records}) == 1
    expected = [(placement, label) for placement in PLACEMENTS for label in (1, 0)]
    assert [(r["placement"], r["label"]) for r in records] == expected
    assert all(r["num_nodes"] == 32 and len(r["edges"]) == 60 for r in records)
    assert len({graph_features(nx.Graph(r["edges"]), r["candidate_edge"]) for r in records}) == 1
    for r in records:
        n, label = r["num_nodes"], r["label"]
        edges, candidate = list(map(tuple, r["edges"])), tuple(r["candidate_edge"])
        assert candidate not in edges and nx.is_biconnected(nx.Graph(edges))
        assert make_graph(n, edges).is_Rd_independent(dim=2), "PyRigi base disagrees"
        truth = int(not make_graph(n, edges + [candidate]).is_Rd_independent(dim=2))
        assert truth == label == int(is_redundant(n, edges, candidate)) == checked_label(n, edges, candidate), (
            f"Oracle disagreement on {r['graph_id']}")
        if label:
            witness = list(map(tuple, r["witness"]))
            assert set(witness) <= set(edges)
            assert make_graph(n, edges).number_of_edges() == 60
            proof = make_graph(n, witness + [candidate])
            proof.delete_vertices([v for v in range(n) if v not in {w for e in witness for w in e}])
            assert proof.is_Rd_circuit(dim=2), f"Invalid witness for {r['graph_id']}"
        else:
            assert r["witness"] is None
    assert len(records[0]["witness"]) - len(records[2]["witness"]) == spec.copies * (len(spec.circuit[1]) - 2)


def build_split(name, seen, archive_counts):
    spec = SPECS[name]
    n_module, module = spec.circuit
    assert make_graph(n_module, module).is_Rd_circuit(dim=2)
    assert module[0] != spec.outgoing and spec.outgoing in module
    rng = random.Random(spec.seed)
    bases = []
    for i in range(20000):
        result = eligible_base(spec, rng, f"{name}-{i}", seen)
        if result is None:
            continue
        base, hashes = result
        audit_base(base, spec)
        seen.add(base["parent_hash"])
        seen.update(hashes)
        bases.append(base)
        if len(bases) == spec.quota:
            return {"split": name, "bases": bases, "attempts": i + 1, "seed": spec.seed,
                    "indexed_prior_records": archive_counts}
    raise RuntimeError(f"{name}: {len(bases)} eligible bases out of the required {spec.quota}")
