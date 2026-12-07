"""Fresh, count- and degree-matched rigidity proof recognition. No model fitting.

Run `python -m scripts.proof_recognition build` before `... score`.
"""

from __future__ import annotations

import os

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import random

import networkx as nx
import numpy as np
import torch

from analysis.pebble import PebbleGame
from scripts.diag_common import checkpoints, logits
from scripts.frozen_readout_data import archive_records, bare_hash, graph_features
from src.circuit_generator import compose, k4
from src.oracle import rigidity_rank
from src.rigidity_labels import make_graph


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/proof_recognition"
SIZES = (16, 32, 48)
FAMILIES = ("one_extension", "two_sum")
REGIMES = ("spanning_witness", "equal_rank", "equal_rank_min_degree")
QUOTAS = {"spanning_witness": 24, "equal_rank": 24, "equal_rank_min_degree": 12}
RUNS = {"F+rank": "e8C_rank", "F": "e6F_pairstate", "MPNN": "exp3C_mpnn"}
ROLES = ("original", "neutral_swap", "breaking_swap", "deletion")


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, allow_nan=False)
        stream.write("\n")


def index_prior_graphs():
    paths = sorted((ROOT / "data/generated").glob("*.json"))
    paths += sorted((ROOT / "data_new/generated").glob("*.json"))
    paths += sorted((ROOT / "results/frozen_readout").glob("*.json"))
    paths += [Path(f"/tmp/gnn-rigidity-{name}-extension.json") for name in ("placed", "wheel")]
    seen, counts = set(), {}
    for path in paths:
        if path.exists():
            keys = [bare_hash(r["num_nodes"], r["edges"])
                    for r in archive_records(read(path)) if r["num_nodes"] in SIZES]
            seen.update(keys)
            counts[str(path)] = len(keys)
    return seen, counts


def circuit(n, family, rng):
    if family == "two_sum":
        sizes, remaining = [0], n - 4  # K4 adds two joints, W5 adds four.
        while remaining:
            add = rng.choice([k for k in (2, 4) if k <= remaining])
            sizes.append(0 if add == 2 else 2)
            remaining -= add
        graph, _, candidate = compose(sizes, "chain", rng)
        assert graph.n == n
        return set(graph.edges) - {candidate}, candidate
    edges = set(k4()[1])
    candidate = rng.choice(sorted(edges))
    for w in range(4, n):
        a, b = rng.choice(sorted(edges - {candidate}))
        c = rng.choice([v for v in range(w) if v not in {a, b}])
        edges.remove((a, b))
        edges.update([(a, w), (b, w), (c, w)])
    return edges - {candidate}, candidate


def candidate_truth(n, edges, candidate):
    game = PebbleGame(n)
    for e in sorted(edges):
        game.insert(*e)
    basis = tuple(game.accepted)
    if game.insert(*candidate):
        return 0, basis, ()
    reached = set(candidate)
    queue = list(candidate)
    for v in queue:
        new = game.out[v] - reached
        queue.extend(new)
        reached.update(new)
    return 1, basis, tuple(e for e in basis if e[0] in reached and e[1] in reached)


def swaps(edges, candidate, rng):
    eligible = [e for e in sorted(edges) if not set(e).intersection(candidate)]
    pairs = list(combinations(eligible, 2))
    rng.shuffle(pairs)
    for (a, b), (c, d) in pairs[:400]:
        if len({a, b, c, d}) < 4:
            continue
        alternatives = [[(a, c), (b, d)], [(a, d), (b, c)]]
        rng.shuffle(alternatives)
        for alternative in alternatives:
            added = {tuple(sorted(e)) for e in alternative}
            if not added.intersection(edges):
                yield {(a, b), (c, d)}, added


def source(n, family, regime, rng):
    core = n - {"spanning_witness": 0, "equal_rank": 4, "equal_rank_min_degree": 6}[regime]
    edges, candidate = circuit(core, family, rng)
    if regime == "equal_rank":
        anchors = rng.sample([v for v in range(core) if v not in candidate], 4)
        for i in (0, 2):
            a, b = anchors[i:i + 2]
            x, y = core + i, core + i + 1
            edges.update(((a, x), (x, y), (b, y)))
    elif regime == "equal_rank_min_degree":
        ring = range(core, n)
        edges.update(tuple(sorted((v, core + (v - core + 1) % 6))) for v in ring)
        edges.add((core, core + 3))
        anchors = rng.sample([v for v in range(core) if v not in candidate], 4)
        edges.update(zip(anchors, (core + i for i in (1, 2, 4, 5)), strict=True))
    return edges, candidate, 2 * core - 3


def matches(n, edges, candidate, target, seen):
    graph = nx.Graph(sorted(edges))
    graph.add_nodes_from(range(n))
    if not nx.is_biconnected(graph) or graph_features(graph, candidate) != target:
        return None
    key = bare_hash(n, edges)
    return key if key not in seen else None


def find_group(n, family, regime, rng, seen):
    edges, candidate, witness_length = source(n, family, regime, rng)
    original_hash = bare_hash(n, edges)
    if original_hash in seen:
        return None
    label, basis, proof = candidate_truth(n, edges, candidate)
    assert label == 1 and len(basis) == len(edges) and len(proof) == witness_length
    target = graph_features(nx.Graph(sorted(edges)), candidate)
    neutral = breaking = None
    for removed, added in swaps(edges, candidate, rng):
        edited = (edges - removed) | added
        y, edited_basis, edited_proof = candidate_truth(n, edited, candidate)
        if y == 1:
            if neutral is not None or len(edited_basis) != len(basis) or len(edited_proof) != witness_length:
                continue
        else:
            rank_loss = int(regime == "spanning_witness")
            if breaking is not None or len(edited_basis) != len(basis) - rank_loss:
                continue
        used = {original_hash}
        if neutral:
            used.add(neutral[1])
        if breaking:
            used.update((breaking[1], breaking[5]))
        key = matches(n, edited, candidate, target, seen | used)
        if key is None:
            continue
        if y:
            neutral = (edited, key, removed, added)
        else:
            deletion = edges - removed
            assert candidate_truth(n, deletion, candidate)[0] == 0  # Matroid monotonicity.
            deletion_key = bare_hash(n, deletion)
            if deletion_key in seen or deletion_key in used:
                continue
            breaking = (edited, key, removed, added, deletion, deletion_key)
        if neutral and breaking:
            return edges, candidate, original_hash, neutral, breaking
    return None


def audited_record(n, graph_id, role, edges, candidate, expected):
    label, basis, proof = candidate_truth(n, edges, candidate)
    assert label == expected and candidate not in edges
    assert len(basis) == rigidity_rank(n, sorted(edges))
    assert make_graph(n, list(basis)).is_Rd_independent(dim=2)
    for edge in edges - set(basis):
        assert not make_graph(n, [*basis, edge]).is_Rd_independent(dim=2)
    oracle = not make_graph(n, [*basis, candidate]).is_Rd_independent(dim=2)
    numerical = rigidity_rank(n, sorted(edges) + [candidate]) == len(basis)
    assert label == oracle == numerical, f"Oracle disagreement: {graph_id}"
    if label:
        vertices = sorted({v for e in proof + (candidate,) for v in e})
        idx = {v: i for i, v in enumerate(vertices)}
        circuit_edges = [(idx[u], idx[v]) for u, v in proof + (candidate,)]
        assert make_graph(len(vertices), circuit_edges).is_Rd_circuit(dim=2)
    return {"graph_id": graph_id, "num_nodes": n, "edges": sorted(edges), "candidate_edge": candidate,
            "label": label, "role": role, "base_rank": len(basis), "witness": sorted(proof)}


def finalize(n, base_id, family, regime, group, rng):
    edges, candidate, original_hash, neutral, breaking = group
    variants = (edges, neutral[0], breaking[0], breaking[4])
    keys = {original_hash, neutral[1], breaking[1], breaking[5]}
    assert len(keys) == 4
    permutation = rng.sample(range(n), n)

    def relabel(edge):
        return tuple(sorted(permutation[v] for v in edge))

    recs = [audited_record(n, f"{base_id}_{role}", role, set(map(relabel, variant)), relabel(candidate), label)
            for role, variant, label in zip(ROLES, variants, (1, 1, 0, 0), strict=True)]
    graphs = [nx.Graph(r["edges"]) for r in recs[:3]]
    assert len({graph_features(g, recs[0]["candidate_edge"]) for g in graphs}) == 1
    assert all(dict(g.degree) == dict(graphs[0].degree) and nx.is_biconnected(g) for g in graphs)
    for v in recs[0]["candidate_edge"]:
        assert all(set(g[v]) == set(graphs[0][v]) for g in graphs)
    if regime == "equal_rank_min_degree":
        assert all(all(degree >= 3 for v, degree in g.degree if v not in recs[0]["candidate_edge"])
                   for g in graphs)
    assert all(len(variant ^ edges) == 4 for variant in variants[1:3])
    assert len(recs[0]["witness"]) == len(recs[1]["witness"])
    assert recs[0]["base_rank"] == recs[1]["base_rank"] == recs[2]["base_rank"] + int(regime == "spanning_witness")
    return {"id": base_id, "family": family, "regime": regime, "size": n, "records": recs}, keys


def build_size(n, seen):
    groups, attempts = [], {}
    for regime in REGIMES:
        quota = QUOTAS[regime]
        for family in FAMILIES:
            key = f"{regime}-{family}-{n}"
            rng = random.Random(f"10102026-{key}")
            count = 0
            for i in range(1500):
                result = find_group(n, family, regime, rng, seen)
                if result is None:
                    continue
                base, hashes = finalize(n, f"{key}-{i}", family, regime, result, rng)
                assert not seen.intersection(hashes)
                seen.update(hashes)
                groups.append(base)
                count += 1
                if count == quota:
                    break
            if count < quota:
                raise RuntimeError(f"{key}: accepted {count} of {quota} after 1500 attempts")
            attempts[key] = i + 1
            print(f"{key}: {count} bases from {i+1} attempts", flush=True)
    return groups, attempts


def build():
    assert not (OUT / "dataset.json").exists()
    seen, counts = index_prior_graphs()
    print(f"Archive: {len(seen)} unique graph signatures", flush=True)
    groups, attempts = [], {}
    with ProcessPoolExecutor(max_workers=len(SIZES)) as pool:
        for new_groups, new_attempts in pool.map(build_size, SIZES, [seen] * len(SIZES)):
            groups.extend(new_groups)
            attempts.update(new_attempts)
    hashes = [bare_hash(r["num_nodes"], r["edges"]) for b in groups for r in b["records"]]
    assert len(set(hashes)) == len(hashes) and not seen.intersection(hashes)
    write(OUT / "dataset.json", {"archive_index_counts": counts, "attempts": attempts, "groups": groups})
    write(OUT / "manifest.json", {"data_sha256": sha256((OUT / "dataset.json").read_bytes()).hexdigest(),
                                  "protocol_sha256": sha256((OUT / "protocol.txt").read_bytes()).hexdigest(),
                                  "script_sha256": sha256(Path(__file__).read_bytes()).hexdigest()})


def ordering(a, b):
    return (a > b) + 0.5 * (a == b)


def metrics(scores):
    original, neutral, breaking, deletion = np.moveaxis(scores, -1, 0)
    return {"matched_order": ordering(neutral, breaking), "matched_correct": (neutral > 0) & (breaking <= 0),
            "same_base_order": ordering(original, breaking), "deletion_order": ordering(original, deletion),
            "redundant_correct": neutral > 0, "independent_correct": breaking <= 0}


def bootstrap(values, strata):
    rng = np.random.default_rng(10102027)
    seeds = rng.integers(0, values.shape[0], (4000, values.shape[0]))
    bases = np.concatenate([rng.choice(s, (4000, len(s))) for s in strata], axis=1)
    draws = values[seeds[:, :, None], bases[:, None, :]].mean((1, 2))
    return np.quantile(draws, [0.025, 0.975]).tolist()


def score():
    assert not (OUT / "scores.json").exists()
    manifest = read(OUT / "manifest.json")
    assert manifest["data_sha256"] == sha256((OUT / "dataset.json").read_bytes()).hexdigest()
    assert manifest["protocol_sha256"] == sha256((OUT / "protocol.txt").read_bytes()).hexdigest()
    assert manifest["script_sha256"] == sha256(Path(__file__).read_bytes()).hexdigest()
    data = read(OUT / "dataset.json")["groups"]
    rows = [r for base in data for r in base["records"]]
    model_scores = {}
    results = {}
    for name, run in RUNS.items():
        seed_scores = []
        for seed, model in checkpoints(run):
            if hasattr(model, "pair_states"):
                model.rounds = 10
            model.localize = False
            pred = logits(model, rows, bs=24)
            seed_scores.append((pred[:, 1] - pred[:, 0]).numpy().reshape(-1, 4))
            print(f"{name} seed {seed} scored", flush=True)
        assert len(seed_scores) == 5
        model_scores[name] = np.asarray(seed_scores).tolist()
        results[name] = {}
        for regime in REGIMES:
            results[name][regime] = {}
            for n in (*SIZES, "pooled"):
                keep = [i for i, b in enumerate(data) if b["regime"] == regime and (n == "pooled" or b["size"] == n)]
                values = metrics(np.asarray(seed_scores)[:, keep])
                local = {k: float(v.mean()) for k, v in values.items()}
                strata = [ids for f in FAMILIES for size in SIZES if
                          (ids := [i for i, j in enumerate(keep) if data[j]["family"] == f and data[j]["size"] == size])]
                local["matched_order_ci"] = bootstrap(values["matched_order"], strata)
                local["matched_minus_deleted_ci"] = bootstrap(values["matched_order"] - values["deletion_order"], strata)
                local["family_matched_order"] = {f: float(values["matched_order"][:, [i for i, j in enumerate(keep)
                                                                                    if data[j]["family"] == f]].mean())
                                                 for f in FAMILIES}
                results[name][regime][n] = local
            print(name, regime, results[name][regime]["pooled"], flush=True)
    write(OUT / "scores.json", model_scores)
    write(OUT / "report.json", results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("build", "score"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.stage == "build":
        build()
    else:
        score()


if __name__ == "__main__":
    main()
