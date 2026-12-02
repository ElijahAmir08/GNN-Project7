"""Experiment 6 leakage check for localized arms: a test graph can be new while its candidate BLOCK duplicates a
training block (localization maps graphs differing by 1-sum attachments to the same input). Reports, per test set,
the fraction of records whose localized input (WL hash with candidate marks; an upper bound on true isomorphism)
occurs among localized training records. Writes the overlapping graph ids for an excluded-overlap re-analysis.

Usage: python scripts/check_block_overlap.py
"""

from __future__ import annotations

import json
import sys
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.build_hard_dataset import signature  # noqa: E402
from scripts.diag_common import records  # noqa: E402
from src.localize import localize_record  # noqa: E402

SETS = {"D1 shallow": ("diag_size_depth.json", lambda r: r["condition"] == "shallow"),
        "D1 padded": ("diag_size_depth.json", lambda r: r["condition"] == "padded"),
        "D1 deep": ("diag_size_depth.json", lambda r: r["condition"] == "deep"),
        "v2 deep": ("circuit_bench_v2.json", lambda r: r["n_components"] >= 6),
        "D4": ("diag_counterexamples.json", lambda r: True),
        "D4L": ("diag_counterexamples_large.json", lambda r: True),
        "medium": ("../../data/generated/edge_medium.json", lambda r: r.get("split") == "test"),
        "chains": ("chain_matched_eval.json", lambda r: True),
        "ood_suite": ("ood_suite.json", lambda r: True)}


def loc_sig(r):
    x = localize_record(r)
    return None if x is None else signature(x)


def main() -> None:
    train = records("mixed_masked_circ_train.json", "train")
    with Pool(48) as pool:
        tr = {s for s in pool.map(loc_sig, train, chunksize=64) if s is not None}
        out, overlap_ids = ["# Block-level overlap of test sets with localized training inputs\n",
                            f"Localized training inputs: {len(tr)} distinct.\n", "| set | records | with a block | "
                            "block seen in training |", "|---|---|---|---|"], {}
        for name, (f, keep) in SETS.items():
            path = ROOT / "data_new/generated" / f
            if not path.exists():
                continue
            rs = [r for r in records(f) if keep(r)]
            sig = pool.map(loc_sig, rs, chunksize=32)
            has = [s for s in sig if s is not None]
            ov = [r["graph_id"] for r, s in zip(rs, sig) if s is not None and s in tr]
            overlap_ids[name] = ov
            out.append(f"| {name} | {len(rs)} | {len(has)} | {len(ov)} ({len(ov) / max(len(has), 1):.1%}) |")
    text = "\n".join(out) + "\n"
    (ROOT / "results/check_block_overlap.md").write_text(text, encoding="utf-8")
    (ROOT / "results/block_overlap_ids.json").write_text(json.dumps(overlap_ids))
    print(text)


if __name__ == "__main__":
    main()
