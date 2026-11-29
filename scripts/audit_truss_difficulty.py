"""Inspect truss candidate features, certificates, and local shortcuts."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
from itertools import combinations
import json
from pathlib import Path
import statistics
import sys

import networkx as nx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.laman_diagnostics import candidate_features
from src.oracle import certificate_valid, is_redundant, rigidity_rank
from src.orbits import candidate_stabilizer_orbits

FEATURE_NAMES = ("num_nodes", "num_edges", "edge_count_deficit", "degree_min",
                 "degree_max", "common_neighbors", "candidate_distance")


def local_k4_prediction(num_nodes, edges, candidate):
    """Predict redundancy when the candidate completes a K4."""
    graph = nx.Graph()
    graph.add_nodes_from(range(num_nodes))
    graph.add_edges_from(edges)
    common = list(nx.common_neighbors(graph, *candidate))
    return int(any(graph.has_edge(a, b) for a, b in combinations(common, 2)))


def inspect_record(record, source_file, skip_orbits=False, rank_cache=None):
    n = record["num_nodes"]
    edges = [tuple(edge) for edge in record["edges"]]
    candidate = tuple(record["candidate_edge"])
    features = candidate_features(n, edges, candidate)
    rank_cache = {} if rank_cache is None else rank_cache
    key = (n, tuple(edges))
    if key not in rank_cache:
        rank_cache[key] = rigidity_rank(n, edges)
    certificates = record.get("certificates") or []
    certificate = record.get("circuit_edges") or (certificates[0] if certificates else [])
    if certificate and not certificates:
        certificates = [certificate]
    certificate_set = set(map(tuple, certificate))
    selected = [i for i, edge in enumerate(edges) if edge in certificate_set]
    orbits = None if skip_orbits else candidate_stabilizer_orbits(n, edges, candidate)
    row = {
        "source_file": source_file, "graph_id": record["graph_id"],
        "base_id": record.get("base_id", record["graph_id"]),
        "pair_id": record.get("pair_id"), "family": record.get("family", "unknown"),
        "candidate_edge": list(candidate),
        "truss_style": record.get("truss_style", record.get("style", record.get("family", "unknown"))),
        "panels": record.get("panels"), "label": record["label"],
        "numerical_rank": rank_cache[key], "base_dependent_numerical": rank_cache[key] < len(edges),
        "oracle_label": int(is_redundant(n, edges, candidate)),
        "feature_vector": list(features),
        "certificate_size_including_candidate": len(certificate) if certificate else None,
        "available_certificate_count": len({tuple(sorted(map(tuple, cert))) for cert in certificates}),
        "certificate_contains_candidate": candidate in certificate_set if certificate else None,
        "certificate_base_fraction": len(selected) / len(edges) if certificate and edges else None,
        "certificate_valid_numerical": certificate_valid(n, edges, candidate, selected) if certificate else None,
        "orbit_count": len(orbits) if orbits is not None else None,
        "orbit_sizes": sorted(map(len, orbits)) if orbits is not None else None,
        "has_nontrivial_edge_orbit": any(len(orbit) > 1 for orbit in orbits) if orbits is not None else None,
        "common_neighbor_prediction": int(features[5] >= 2),
        "k4_prediction": local_k4_prediction(n, edges, candidate),
    }
    row.update(zip(FEATURE_NAMES, features))
    row["label_agrees_numerical"] = row["label"] == row["oracle_label"]
    return row


def summarize(rows):
    labels = Counter(row["label"] for row in rows)
    vectors = defaultdict(Counter)
    for row in rows:
        vectors[tuple(row["feature_vector"])][row["label"]] += 1
    circuit_sizes = [row["certificate_size_including_candidate"] for row in rows
                     if row["label"] == 1 and row["certificate_size_including_candidate"] is not None]
    symmetry = [row["has_nontrivial_edge_orbit"] for row in rows if row["has_nontrivial_edge_orbit"] is not None]
    return {
        "examples": len(rows), "independent": labels[0], "redundant": labels[1],
        "common_neighbor_accuracy": sum(row["label"] == row["common_neighbor_prediction"] for row in rows) / len(rows) if rows else None,
        "k4_accuracy": sum(row["label"] == row["k4_prediction"] for row in rows) / len(rows) if rows else None,
        "seven_feature_lookup_ceiling": sum(max(counts.values()) for counts in vectors.values()) / len(rows) if rows else None,
        "feature_vector_groups": len(vectors),
        "mixed_label_feature_groups": sum(len(counts) > 1 for counts in vectors.values()),
        "mean_certificate_size": statistics.mean(circuit_sizes) if circuit_sizes else None,
        "certificate_size_distribution": dict(sorted(Counter(circuit_sizes).items())),
        "size_distribution": dict(sorted(Counter(f"n={row['num_nodes']},m={row['num_edges']}" for row in rows).items())),
        "available_certificate_counts_redundant": dict(sorted(Counter(row["available_certificate_count"] for row in rows if row["label"] == 1).items())),
        "orbits_evaluated": len(symmetry), "nontrivial_edge_orbit_examples": sum(symmetry),
        "nontrivial_edge_orbit_fraction": sum(symmetry) / len(symmetry) if symmetry else None,
        "numerical_label_disagreements": sum(not row["label_agrees_numerical"] for row in rows),
        "invalid_representative_certificates_numerical": sum(row["certificate_valid_numerical"] is False for row in rows),
    }


def feature_counts(rows):
    tables = {}
    for name in FEATURE_NAMES:
        counts = defaultdict(Counter)
        for row in rows:
            counts[row[name]][row["label"]] += 1
        tables[name] = {value: {"independent": counts[value][0], "redundant": counts[value][1]}
                        for value in sorted(counts)}
    return tables


def percent(value):
    return "n/a" if value is None else f"{100 * value:.1f}%"


def write_markdown(path, summaries, tables):
    lines = ["# Truss difficulty audit", "",
             "Labels and certificates are rechecked with the existing numerical rigidity oracle. "
             "These checks are not independent exact proofs; use the validation tests for PyRigi cross-checks.", "",
             "## Summary", "",
             "| Dataset / style | n | Independent | Redundant | CN >= 2 accuracy | K4 accuracy | Seven-feature ceiling | Nontrivial edge orbits |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, summary in summaries.items():
        lines.append(f"| {name} | {summary['examples']} | {summary['independent']} | {summary['redundant']} | "
                     f"{percent(summary['common_neighbor_accuracy'])} | {percent(summary['k4_accuracy'])} | "
                     f"{percent(summary['seven_feature_lookup_ceiling'])} | {percent(summary['nontrivial_edge_orbit_fraction'])} |")
    lines += ["", "The seven-feature ceiling is an in-sample lookup upper bound: choose the majority label "
              "for each observed feature vector. It is not a trained or held-out baseline result. "
              "Balanced exact-matched pairs force this ceiling to 50%.", "",
              "The K4 rule predicts redundant only when two candidate common neighbors are connected. "
              "This detects a local five-bar redundancy certificate. A matched seven-feature subset can "
              "still admit this richer structural shortcut.", "",
              "Orbit percentages use only evaluated examples. Skipped orbit computations remain unknown.", ""]
    for name, summary in summaries.items():
        lines += [f"## {name}", "",
                  f"Graph sizes: `{json.dumps(summary['size_distribution'], sort_keys=True)}`.", "",
                  f"Certificate sizes, including candidate: `{json.dumps(summary['certificate_size_distribution'], sort_keys=True)}`.", "",
                  f"Available certificate counts for redundant records: `{json.dumps(summary['available_certificate_counts_redundant'], sort_keys=True)}`. "
                  "The stored certificate list is not assumed exhaustive.", "",
                  f"Numerical label disagreements: {summary['numerical_label_disagreements']}. "
                  f"Invalid representative certificates under the numerical oracle: {summary['invalid_representative_certificates_numerical']}.", "",
                  "| Feature | Value | Independent | Redundant |", "|---|---:|---:|---:|"]
        for feature, counts in tables[name].items():
            for value, labels in counts.items():
                lines.append(f"| {feature} | {value} | {labels['independent']} | {labels['redundant']} |")
        lines.append("")
    lines += ["## Interpretation", "",
              "Graph size alone is not difficulty. Compare endpoint features, local motif rules, "
              "certificate sizes, and candidate-preserving symmetry. High local-rule accuracy indicates "
              "a shortcut even when the seven controlled features are matched.", "",
              "This report does not establish GNN accuracy, physical truss safety, or load capacity. "
              "Related bases and isomorphic structures need grouped evaluation splits.", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, nargs="+", required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("local_outputs/truss_audit"))
    parser.add_argument("--skip-orbits", action="store_true")
    args = parser.parse_args()
    if len({path.name for path in args.data}) != len(args.data):
        parser.error("Input files must have distinct filenames")
    rows, sources, grouped = [], [], {}
    rank_cache = {}
    for path in args.data:
        blob = json.loads(path.read_text(encoding="utf-8"))
        records = blob["records"] if isinstance(blob, dict) else blob
        if not isinstance(records, list):
            raise ValueError(f"Expected a record list in {path.name}")
        dataset_rows = [inspect_record(record, path.name, args.skip_orbits, rank_cache) for record in records]
        rows.extend(dataset_rows)
        grouped[path.name] = dataset_rows
        for style in sorted({row["truss_style"] for row in dataset_rows}):
            grouped[f"{path.name}:{style}"] = [row for row in dataset_rows if row["truss_style"] == style]
        sources.append({"file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "examples": len(records)})
        print(f"Audited {path.name}: {len(records)} records", flush=True)
    summaries = {name: summarize(group) for name, group in grouped.items()}
    tables = {name: feature_counts(group) for name, group in grouped.items()}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "truss_difficulty.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if rows else ["graph_id"])
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value) if isinstance(value, (list, dict)) else value for key, value in row.items()})
    report = {"meta": {"sources": sources, "rank_method": "random realizations and NumPy matrix rank; numerical",
                       "orbits_skipped": args.skip_orbits, "certificate_lists_exhaustive": False},
              "summaries": summaries, "feature_label_counts": tables}
    (args.out_dir / "truss_difficulty.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    write_markdown(args.out_dir / "truss_difficulty.md", summaries, tables)
    print("Wrote truss_difficulty.csv, truss_difficulty.json, and truss_difficulty.md")


if __name__ == "__main__":
    main()
