"""Reproducible damaged trusses and feature-matched candidate pairs."""

from collections import defaultdict
from itertools import combinations
import random

import networkx as nx

from src.hard_generator import _certificates
from src.laman_diagnostics import candidate_features
from src.oracle import is_redundant, rigidity_rank
from src.truss_generator import panel_truss


def damaged_truss(style, panels, rng, max_damage=3):
    """Keep source vertex IDs so damage and graph metadata use the same IDs."""
    if panels < 1 or style not in ("pratt", "howe", "warren"):
        raise ValueError("Use a positive panel count and a supported truss style")
    n, members, potential = panel_truss(panels, style)
    if not 1 <= max_damage <= len(members):
        raise ValueError("max_damage must be between one and the member count")
    damaged = sorted(rng.sample(members, rng.randint(1, max_damage)))
    return {"num_nodes": n, "edges": [edge for edge in members if edge not in damaged],
            "source_members": members, "damaged": damaged, "potential": potential,
            "truss_style": style, "panels": panels}


def candidate_pool(base, pool="panel"):
    existing = set(base["edges"])
    if pool == "panel":
        return [edge for edge in base["potential"] if edge not in existing]
    if pool != "cross_panel":
        raise ValueError("Candidate pool must be panel or cross_panel")
    columns = base["panels"] + 1
    return [(u, v) for u, v in combinations(range(base["num_nodes"]), 2)
            if (u, v) not in existing and abs(u % columns - v % columns) >= 2]


def label_candidates(base, pool="panel"):
    return [{"candidate": edge,
             "label": int(is_redundant(base["num_nodes"], base["edges"], edge)),
             "features": candidate_features(base["num_nodes"], base["edges"], edge)}
            for edge in candidate_pool(base, pool)]


def certificate_sort_key(certificate):
    return len(certificate), certificate


def make_record(base, candidate, source_id, seed, pool, variant):
    """Reuse the existing certificate search without per-record relabeling."""
    n, edges = base["num_nodes"], base["edges"]
    candidate = tuple(candidate)
    label = int(is_redundant(n, edges, candidate))
    certificates = None
    if label:
        rng = random.Random(f"{seed}:{source_id}:{pool}:{candidate}")
        bodies = _certificates(n, edges, candidate, [], rng, tries=3)
        certificates = [sorted(body + [candidate]) for body in bodies]
        certificates.sort(key=certificate_sort_key)
    u, v = candidate
    return {
        "graph_id": f"{source_id}_{variant}_c{u}-{v}", "base_id": source_id,
        "source_id": source_id, "num_nodes": n, "edges": [list(edge) for edge in edges],
        "candidate_edge": list(candidate), "label": label,
        "circuit_edges": [list(edge) for edge in certificates[0]] if certificates else None,
        "certificates": [[[u, v] for u, v in cert] for cert in certificates] if certificates else None,
        "certificates_exhaustive": False, "base_dependent": rigidity_rank(n, edges) < len(edges),
        "family": f"truss_{base['truss_style']}", "truss_style": base["truss_style"],
        "panels": base["panels"], "candidate_pool": pool, "benchmark_variant": variant,
        "damaged": [list(edge) for edge in base["damaged"]],
        "source_members": [list(edge) for edge in base["source_members"]],
        "source_to_record": list(range(n)), "seed": seed, "split": "test",
    }


def balanced_candidates(table, per_class, rng):
    by_label = {label: [row for row in table if row["label"] == label] for label in (0, 1)}
    k = min(per_class, len(by_label[0]), len(by_label[1]))
    return [row for label in (0, 1) for row in rng.sample(by_label[label], k)]


def matched_pair(base, table, source_id, seed, pool="panel", min_circuit_size=6):
    """Choose one exact-feature pair on this same base; prefer a larger circuit."""
    groups = defaultdict(dict)
    for row in table:
        groups[row["features"]].setdefault(row["label"], []).append(row["candidate"])
    best = None
    for features in sorted(groups):
        group = groups[features]
        if 0 not in group or 1 not in group:
            continue
        for candidate in sorted(group[1]):
            redundant = make_record(base, candidate, source_id, seed, pool, "matched")
            circuit = set(map(tuple, redundant["circuit_edges"]))
            if len(circuit) < min_circuit_size or not set(base["edges"]) - circuit:
                continue
            key = (-len(circuit), -features[-1], tuple(candidate), tuple(sorted(group[0])[0]))
            if best is None or key < best[0]:
                best = key, features, sorted(group[0])[0], redundant
    if best is None:
        return None
    _, features, independent_candidate, redundant = best
    independent = make_record(base, independent_candidate, source_id, seed, pool, "matched")
    for record in (independent, redundant):
        record["pair_id"] = f"{source_id}_matched_{pool}"
        record["feature_matched"] = True
        record["matched_features"] = list(features)
    return [independent, redundant]


def colored_candidate_graph(record):
    graph = nx.Graph()
    graph.add_nodes_from(range(record["num_nodes"]))
    graph.add_edges_from(record["edges"])
    for vertex in graph:
        graph.nodes[vertex]["endpoint"] = int(vertex in record["candidate_edge"])
    return graph


def keep_unique_pair(pair, seen):
    """Drop both records if either duplicates a retained candidate-colored graph."""
    graphs = [colored_candidate_graph(record) for record in pair]
    hashes = [nx.weisfeiler_lehman_graph_hash(graph, node_attr="endpoint") for graph in graphs]
    node_match = nx.algorithms.isomorphism.categorical_node_match("endpoint", 0)
    for graph, signature in zip(graphs, hashes):
        if any(nx.is_isomorphic(graph, old, node_match=node_match) for old in seen.get(signature, [])):
            return False
    for graph, signature in zip(graphs, hashes):
        seen.setdefault(signature, []).append(graph)
    return True
