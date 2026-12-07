"""Frozen-checkpoint pilot of EdgeGrad as a priority rule for exact proof extraction.

Run with python -m scripts.edgegrad_proof_pilot. Use the first three maskaug_mpnn
checkpoints from the historical explainer comparison. Score every held-out
multi/symmetric query and the neutral/breaking swaps from all 48-joint strict
groups. Compare fixed edge orders: lexicographic, three independently seeded
shuffles, and EdgeGrad. No fitting, filtering by a model score, or oracle-sized
selection. The fixed 75% prefix is a probe of the ranking at the same budget
for all orders. Final evidence always uses the full graph.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from math import ceil
from pathlib import Path
import random

import numpy as np
import torch

from analysis.pebble import PebbleGame
from scripts.diag_common import ROOT, records
from scripts.explain_prelim import edgegrad_scores, load_model, prob_of
from src.data import record_to_data
from src.rigidity_labels import make_graph


def graph_evidence(n, edges, candidate):
    game = PebbleGame(n)
    for edge in edges:
        game.insert(*edge)
    if game.insert(*candidate):
        return 0, frozenset(game.accepted)
    reached = set(candidate)
    pending = list(candidate)
    for vertex in pending:
        extra = game.out[vertex] - reached
        reached.update(extra)
        pending.extend(extra)
    return 1, frozenset(e for e in game.accepted if set(e) <= reached)


def audit(n, edges, candidate, truth, evidence):
    assert evidence <= set(edges) | {candidate}
    if truth:
        assert candidate not in evidence
        proof = sorted(evidence | {candidate})
        remap = {v: i for i, v in enumerate(sorted({v for e in proof for v in e}))}
        compact = [(remap[u], remap[v]) for u, v in proof]
        assert make_graph(len(remap), compact).is_Rd_circuit(dim=2)
    else:
        assert candidate in evidence
        basis = sorted(evidence - {candidate})
        assert make_graph(n, [*basis, candidate]).is_Rd_independent(dim=2)
        assert all(
            not make_graph(n, [*basis, edge]).is_Rd_independent(dim=2)
            for edge in set(edges) - set(basis)
        )


def first_valid_prefix(n, order, candidate):
    lo, hi = 1, len(order)
    while lo < hi:
        mid = (lo + hi) // 2
        if graph_evidence(n, order[:mid], candidate)[0]:
            hi = mid
        else:
            lo = mid + 1
    return lo


def pilot(cohorts, models):
    audit_cache = set()
    output = {}
    for name, cohort in cohorts.items():
        totals = Counter()
        stats = {order: Counter() for order in ("lexicographic", "random", "EdgeGrad")}
        for r in cohort:
            # Expose only graph inputs. The converter expects a label, so give
            # it a constant placeholder and pass only input tensors to the model.
            graph = {k: r[k] for k in ("num_nodes", "edges", "candidate_edge")}
            d = record_to_data(dict(graph, graph_id="pilot", label=0))
            n = graph["num_nodes"]
            edges = list(map(tuple, graph["edges"]))
            candidate = tuple(graph["candidate_edge"])
            k = ceil(0.75 * len(edges))
            rng = random.Random(repr((n, candidate, edges)))
            shuffled = [rng.sample(edges, len(edges)) for _ in range(3)]
            for model in models:
                scores = edgegrad_scores(model, d)
                assert len(scores) == len(edges) and np.isfinite(scores).all()
                ranked = [edges[i] for i in np.argsort(-scores, kind="stable")]
                p_full = prob_of(model, d, 1)
                pred = int(p_full > 0.5)
                totals["queries"] += 1
                totals["correct_gnn"] += pred == r["label"]
                totals["true_redundant"] += r["label"]
                totals["true_redundant_pred_redundant"] += r["label"] and pred
                for method, orders in (("lexicographic", [edges]), ("random", shuffled), ("EdgeGrad", [ranked])):
                    for order in orders:
                        exact, evidence = graph_evidence(n, order, candidate)
                        assert exact == r["label"]
                        key = (r["graph_id"], evidence)
                        if key not in audit_cache:
                            audit(n, edges, candidate, exact, evidence)
                            audit_cache.add(key)
                        stats[method]["audited_decisions"] += 1
                        if exact:
                            prefix = first_valid_prefix(n, order, candidate)
                            stats[method]["valid_at_75pct"] += prefix <= k
                            stats[method]["prefix_bars"] += prefix
                            stats[method]["prefix_fraction"] += prefix / len(edges)
                            score = prob_of(model, d, 1, np.array([e in evidence for e in edges]))
                            stats[method]["proof_bars"] += len(evidence)
                            if pred:
                                stats[method]["retains_redundant"] += score > 0.5
                                stats[method]["proof_probability"] += score
        m = totals["true_redundant"]
        correct_positive = totals["true_redundant_pred_redundant"]
        summary = {}
        for method, s in stats.items():
            repeats = s["audited_decisions"] // totals["queries"]
            positives = m * repeats
            faithful_cohort = correct_positive * repeats
            summary[method] = {
                "audited_decisions": s["audited_decisions"],
                "valid_at_75pct": s["valid_at_75pct"] / positives,
                "mean_first_valid_prefix_bars": s["prefix_bars"] / positives,
                "mean_first_valid_prefix_fraction": s["prefix_fraction"] / positives,
                "mean_proof_bars": s["proof_bars"] / positives,
                "retains_redundant": s["retains_redundant"] / faithful_cohort if faithful_cohort else None,
                "mean_proof_probability": s["proof_probability"] / faithful_cohort if faithful_cohort else None,
            }
        output[name] = {
            "graphs": len(cohort),
            "edge_counts": sorted({len(r["edges"]) for r in cohort}),
            "graph_seed_counts": dict(totals),
            "orders": summary,
        }
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    hard = records("hard_eval.json", "test")
    strict = json.loads((ROOT / "results/proof_recognition/dataset.json").read_text())["groups"]
    cohorts = {
        "multi": [r for r in hard if r["family"] == "multi"],
        "symmetric": [r for r in hard if r["family"] == "symmetric"],
        "strict_48": [
            r for group in strict if group["size"] == 48 and group["regime"] == "equal_rank_min_degree"
            for r in group["records"] if r["role"] in {"neutral_swap", "breaking_swap"}
        ],
    }
    seeds = [0, 1, 2]
    models = [load_model(ROOT / "results/maskaug_mpnn", seed) for seed in seeds]
    result = {"checkpoint": "maskaug_mpnn", "seeds": seeds, "cohorts": pilot(cohorts, models)}
    content = json.dumps(result, indent=2) + "\n"
    if args.out:
        args.out.write_text(content)
    print(content, end="")


if __name__ == "__main__":
    main()
