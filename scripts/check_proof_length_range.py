"""How errors split by class as proofs get longer at fixed graph size, and how test proofs compare with training.

Post-hoc and descriptive (Dec 6-7): the pattern was first seen in a6_confirm, then checked on a6_discovery and on the
two Experiment 8 grids (G-in, G-out). Model cells: accuracy on redundant / accuracy on independent / P(the redundant
member of the pair is scored higher), mean over 5 seeds; 40 pairs per cell. Certificates are greedy minimal ones.

Usage: python scripts/check_proof_length_range.py   (writes results/proof_length_range.{md,json})
"""

from __future__ import annotations

import collections
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.build_cert_targets import greedy_certificate  # noqa: E402
from scripts.diag_common import checkpoints, logits, records  # noqa: E402

SETS = {"held-back split": "discovery_a6_confirm.json", "discovery split": "discovery_a6_discovery.json",
        "Experiment 8 G-in": "e8_grid_in.json", "Experiment 8 G-out": "e8_grid_out.json"}
RUNS = {"pair-state + padding (F)": "e6F_pairstate", "pair-state (A')": "pairstate_circ", "MPNN (exp3C)": "exp3C_mpnn"}


def proof_bars(r):
    return len(greedy_certificate(r["num_nodes"], [tuple(e) for e in r["edges"]], tuple(r["candidate_edge"])))


def main() -> None:
    torch.set_num_threads(16)
    train = records("mixed_masked_circ_train_cert.json", "train")
    n = np.array([r["num_nodes"] for r in train])
    c = np.array([len(r["cert_edges"]) for r in train if r.get("cert_edges")])
    lines = ["# Errors by class as proofs get longer (post-hoc, descriptive)", "",
             f"Training: {len(train)} graphs, median {np.median(n):.0f} joints, 95% at most {np.percentile(n, 95):.0f}, "
             f"largest {n.max()}. Proofs ({len(c)} redundant graphs): median {np.median(c):.0f} bars, 95% at most "
             f"{np.percentile(c, 95):.0f}, longest {c.max()}; {np.mean(c >= 20):.1%} have 20 bars or more.", "",
             "Model cells: redundant right / independent right / redundant member ranked higher.", ""]
    out = {}
    models = {lab: [m for _, m in checkpoints(run)] for lab, run in RUNS.items()}
    for m in models["pair-state + padding (F)"]:
        m.rounds = 10
    for name, file in SETS.items():
        recs = records(file)
        y = np.array([r["label"] for r in recs])
        with Pool(32) as pool:
            bars = dict(zip(np.flatnonzero(y == 1), pool.map(proof_bars, [r for r in recs if r["label"] == 1])))
        s = {}
        for lab, ms in models.items():
            z = [logits(m, recs) for m in ms]
            s[lab] = np.array([(q[:, 1] - q[:, 0]).clamp(-1e4, 1e4).numpy() for q in z])
        lines += [f"## {name}", "", "| joints | proof | median bars [range] | " + " | ".join(RUNS) + " |",
                  "|---|---|---|" + "---|" * len(RUNS)]
        cells = collections.defaultdict(lambda: collections.defaultdict(dict))
        for i, r in enumerate(recs):
            cells[(r["block_target"], r["size_tag"])][r["pair_id"]][r["label"]] = i
        for (b, tag), pairs in cells.items():
            pos, neg = (np.array([d[k] for d in pairs.values()]) for k in (1, 0))
            w = [bars[i] for i in pos]
            row = {"bars": float(np.median(w))}
            for lab, v in s.items():
                row[lab] = [float((v[:, pos] > 0).mean()), float((v[:, neg] <= 0).mean()),
                            float((v[:, pos] > v[:, neg]).mean())]
            out[f"{name}|{b}|{tag}"] = row
            lines.append(f"| {b} | {tag} | {np.median(w):.0f} [{min(w)}-{max(w)}] | "
                         + " | ".join(" / ".join(f"{x:.2f}" for x in row[lab]) for lab in RUNS) + " |")
        lines.append("")
        print(name, "done", flush=True)
    (ROOT / "results/proof_length_range.md").write_text("\n".join(lines))
    (ROOT / "results/proof_length_range.json").write_text(json.dumps(out, indent=1) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
