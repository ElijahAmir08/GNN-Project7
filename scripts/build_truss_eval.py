"""Export verified panel-repair controls and an exact-feature-matched subset."""

import argparse
from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.laman_diagnostics import isomorphic_base_groups
from src.truss_benchmark import damaged_truss, label_candidates, balanced_candidates, make_record, matched_pair, keep_unique_pair
from src.truss_validation import validate_truss_record


def summary(records):
    counts = Counter((record["truss_style"], record["panels"], record["num_nodes"], record["label"]) for record in records)
    return [{"style": style, "panels": panels, "num_nodes": n, "label": label, "count": count}
            for (style, panels, n, label), count in sorted(counts.items())]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panels", type=int, nargs="+", default=[4, 6, 8])
    parser.add_argument("--styles", nargs="+", choices=["pratt", "howe", "warren"], default=["pratt", "howe", "warren"])
    parser.add_argument("--bases-per-config", type=int, default=6)
    parser.add_argument("--per-class", type=int, default=2)
    parser.add_argument("--max-damage", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--candidate-pool", choices=["panel", "cross_panel"], default="panel")
    parser.add_argument("--min-circuit-size", type=int)
    parser.add_argument("--pyrigi", choices=["auto", "required", "off"], default="auto")
    parser.add_argument("--out", type=Path, default=Path("local_outputs/truss_eval/panel_eval.json"))
    args = parser.parse_args()
    if min(args.panels) < 1 or min(args.bases_per_config, args.per_class, args.max_damage) < 1:
        parser.error("Panel counts, sample counts, and damage limit must be positive")
    min_circuit = args.min_circuit_size if args.min_circuit_size is not None else (6 if args.candidate_pool == "panel" else 10)
    if min_circuit < 6:
        parser.error("Circuit size must be at least six")
    available = importlib.util.find_spec("pyrigi") is not None
    if args.pyrigi == "required" and not available:
        parser.error("PyRigi is unavailable; choose another existing environment or use --pyrigi off")
    cross_check = available and args.pyrigi != "off"
    control, matched, attempts, seen = [], [], [], {}
    for style in args.styles:
        for panels in sorted(set(args.panels)):
            for index in range(args.bases_per_config):
                source_id = f"truss_{style}_p{panels}_s{args.seed}_b{index}"
                rng = random.Random(f"{args.seed}:{style}:{panels}:{index}")
                base = damaged_truss(style, panels, rng, args.max_damage)
                table = label_candidates(base, args.candidate_pool)
                selected = balanced_candidates(table, args.per_class, random.Random(f"control:{source_id}"))
                for row in selected:
                    record = make_record(base, row["candidate"], source_id, args.seed, args.candidate_pool, "control")
                    record["validation"] = validate_truss_record(record, use_pyrigi=cross_check)
                    control.append(record)
                pair = matched_pair(base, table, source_id, args.seed, args.candidate_pool, min_circuit)
                found = pair is not None
                retained = found and keep_unique_pair(pair, seen)
                if retained:
                    for record in pair:
                        record["validation"] = validate_truss_record(record, use_pyrigi=cross_check)
                    matched.extend(pair)
                attempts.append({"source_id": source_id, "style": style, "panels": panels,
                                 "candidate_counts": dict(Counter(row["label"] for row in table)),
                                 "control_records": len(selected), "matched_found": found,
                                 "matched_retained": bool(retained)})
            print(f"Finished {style}, panels={panels}", flush=True)
    provenance = {}
    for name in ("src/truss_generator.py", "src/oracle.py", "src/hard_generator.py",
                 "src/laman_diagnostics.py", "src/truss_benchmark.py",
                 "src/truss_validation.py", "scripts/build_truss_eval.py"):
        provenance[name] = hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
    meta = {"purpose": "evaluation_only", "seed": args.seed, "candidate_pool": args.candidate_pool,
            "min_matched_circuit_size": min_circuit, "per_class": args.per_class,
            "max_damage": args.max_damage, "bases_per_config": args.bases_per_config,
            "styles": args.styles, "panels": sorted(set(args.panels)),
            "oracle": "numerical random-realization rank; PyRigi cross-check when recorded",
            "pyrigi_cross_checked": cross_check, "source_sha256": provenance,
            "geometry": "generic topology only; no fixed geometry, support, or structural-safety claim",
            "pool_note": "Original panel-repair members" if args.candidate_pool == "panel" else
                         "Separate long-range bracing stress test; both candidate labels span at least two source columns",
            "split_note": "All records routed to test; related source parents and isomorphic bases must stay grouped"}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for records, path, variant in (
        (control, args.out, "control"),
        (matched, args.out.with_name(args.out.stem+"_matched.json"), "matched"),
    ):
        payload = {"meta": dict(meta, variant=variant), "summary": summary(records),
                   "isomorphic_base_groups": isomorphic_base_groups(records), "records": records}
        path.write_text(json.dumps(payload, indent=2)+"\n", encoding="utf-8")
    generation = {"attempted_bases": len(attempts), "control_records": len(control),
                  "matched_before_dedup": sum(attempt["matched_found"] for attempt in attempts),
                  "matched_pairs": len(matched)//2, "attempts": attempts}
    args.out.with_name(args.out.stem+"_generation.json").write_text(json.dumps(generation, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in generation.items() if key != "attempts"}, indent=2))
    print(f"PyRigi cross-check: {cross_check}; wrote {args.out.name} and its matched subset")


if __name__ == "__main__":
    main()
