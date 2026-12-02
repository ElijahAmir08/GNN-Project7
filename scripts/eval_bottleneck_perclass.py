"""Experiment 7 supplement: per-class accuracy of the bottleneck runs (the pre-registered 'independent predictions:
accuracy reported separately' item, omitted by eval_bottleneck.py). For a truth-independent candidate no subgraph S
can certify redundancy, so oracle(S) = 0 and reasoning-from-evidence on independents equals independent accuracy.

Usage: python scripts/eval_bottleneck_perclass.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from diag_common import checkpoints  # noqa: E402
from eval_bottleneck import bn_run, records  # noqa: E402


def main() -> None:
    torch.set_num_threads(8)
    sets = {"hard_eval": records("hard_eval.json", "test"),
            "D1 shallow": [r for r in records("diag_size_depth.json") if r["condition"] == "shallow"],
            "v2 deep": [r for r in records("circuit_bench_v2.json") if r["n_components"] >= 6],
            "D4": records("diag_counterexamples.json"),
            "D4L": records("diag_counterexamples_large.json")}
    runs = {"BN-C": "e7bnC", "BN-L (0.05)": "e7bnL", "BN-L sweep (0.002)": "e7bnLs0002"}
    out = ["# Experiment 7 supplement: per-class accuracy of the bottleneck (mean ± std over 3 seeds)", "",
           "acc|red = accuracy on truth-redundant records; acc|ind = accuracy on truth-independent records (equals "
           "reasoning-from-evidence on independents, since oracle(S) = 0 for every S); |S| ind = mean selection size "
           "on independents.", "",
           "| model | set | n red / ind | acc|red | acc|ind | |S| ind |", "|---|---|---|---|---|---|"]
    for name, run in runs.items():
        acc = {s: ([], [], []) for s in sets}
        for _seed, m in checkpoints(run):
            for s, rs in sets.items():
                pr, S = bn_run(m, rs)
                red = [p == 1 for p, r in zip(pr, rs) if r["label"] == 1]
                ind = [p == 0 for p, r in zip(pr, rs) if r["label"] == 0]
                acc[s][0].append(np.mean(red))
                acc[s][1].append(np.mean(ind))
                acc[s][2].append(np.mean([len(x) for x, r in zip(S, rs) if r["label"] == 0]))
        for s, rs in sets.items():
            nr = sum(r["label"] for r in rs)
            a, b, c = (np.array(v) for v in acc[s])
            out.append(f"| {name} | {s} | {nr} / {len(rs) - nr} | {a.mean():.2f}±{a.std():.2f} | "
                       f"{b.mean():.2f}±{b.std():.2f} | {c.mean():.1f} |")
        print(name, "done", flush=True)
    (ROOT / "results/eval_bottleneck_perclass.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
