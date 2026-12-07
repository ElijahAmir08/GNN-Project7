"""Frozen checkpoints on Elijah's feature-matched truss pairs (pre-registered Dec 7; see notes/preregistration.md).

Data: elijah/truss-benchmark @ 5b3a83e, data/benchmarks/{cross_panel,panel}_eval_matched.json, copied to
data_new/generated/truss_{cross_panel,panel}_matched.json. Evaluation only.

Usage: python scripts/eval_truss_matched.py
"""

from __future__ import annotations

import collections
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.build_hard_dataset import signature  # noqa: E402
from scripts.diag_common import checkpoints, logits, records  # noqa: E402
from src.oracle import is_redundant  # noqa: E402

RUNS = {"MPNN, masked training": "maskaug_mpnn", "GIN, masked training": "maskaug_gin", "MPNN (exp3C)": "exp3C_mpnn",
        "GIN (exp3D)": "exp3D_gin", "MPNN + localization (C)": "e6C_mpnn", "pair-state (A')": "pairstate_circ",
        "pair-state + padding (F)": "e6F_pairstate"}
SETS = {"cross-panel (primary)": "truss_cross_panel_matched.json", "panel (K4 rule scores 100%)": "truss_panel_matched.json"}


def main() -> None:
    torch.set_num_threads(16)
    train = {signature(r) for f in ("mixed_masked_circ_train.json", "mixed_masked_train.json") for r in records(f)}
    lines = ["# Matched truss test (frozen checkpoints, 5 seeds; pre-registered Dec 7)", ""]
    for name, file in SETS.items():
        recs = records(file)
        y = np.array([r["label"] for r in recs])
        wrong = sum(int(is_redundant(r["num_nodes"], [tuple(e) for e in r["edges"]], tuple(r["candidate_edge"])))
                    != r["label"] for r in recs)
        seen = sum(signature(r) in train for r in recs)
        ix = collections.defaultdict(dict)
        for i, r in enumerate(recs):
            ix[r["pair_id"]][r["label"]] = i
        assert all(len(d) == 2 for d in ix.values())
        pos, neg = (np.array([d[lab] for d in ix.values()]) for lab in (1, 0))
        n = [r["num_nodes"] for r in recs]
        lines += [f"## {name}: {len(pos)} pairs, {min(n)}-{max(n)} joints", "",
                  f"Oracle label disagreements: {wrong}. Records whose graph occurs in training (WL hash): {seen}.", "",
                  "| model | pair accuracy [95% CI] | redundant right | independent right | redundant ranked higher |",
                  "|---|---|---|---|---|"]
        for label, run in RUNS.items():
            margin = []
            for _seed, m in checkpoints(run):
                if run == "e6F_pairstate":
                    m.rounds = 10
                z = logits(m, recs)
                margin.append((z[:, 1] - z[:, 0]).clamp(-1e4, 1e4).numpy())
            s = np.array(margin)
            assert s.shape == (5, len(recs))
            both = (s[:, pos] > 0) & (s[:, neg] <= 0)
            rng = np.random.default_rng(0)
            boot = [both[rng.integers(0, 5, 5)][:, rng.integers(0, len(pos), len(pos))].mean() for _ in range(4000)]
            lo, hi = np.percentile(boot, [2.5, 97.5])
            order = ((s[:, pos] > s[:, neg]) + 0.5 * (s[:, pos] == s[:, neg])).mean()
            lines.append(f"| {label} | {both.mean():.2f} [{lo:.2f}, {hi:.2f}] | {(s[:, y == 1] > 0).mean():.2f} | "
                         f"{(s[:, y == 0] <= 0).mean():.2f} | {order:.2f} |")
        lines.append("")
    (ROOT / "results/eval_truss_matched.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
