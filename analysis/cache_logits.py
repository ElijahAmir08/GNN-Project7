"""Cache every model's P(redundant) on every discovery set: results/discovery/logits/<set>.json
{model: [[p per record] per seed]}. Rounds: pair-state A' uses its Experiment 4 validation choice, F its Experiment 6
choice, recurrent MPNN its Experiment 4 choice, the bottleneck its training default; localized models localize.

Usage: python -m analysis.cache_logits --sets d4 d4l ...
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.sets import SETS, load_set  # noqa: E402
from scripts.diag_common import checkpoints, logits  # noqa: E402

MODELS = {"MPNN (exp3C)": ("exp3C_mpnn", None), "GIN (exp3D)": ("exp3D_gin", None),
          "recurrent MPNN": ("recmpnn_circ", [8, 10, 10, 10, 8]), "pair-state (A')": ("pairstate_circ", None),
          "pair-state + padding (F)": ("e6F_pairstate", [10] * 5), "MPNN + localization (C)": ("e6C_mpnn", None),
          "certificate bottleneck (BN-C)": ("e7bnC", None)}
OUT = ROOT / "results/discovery/logits"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--sets", nargs="+", default=list(SETS))
    p.add_argument("--threads", type=int, default=8)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    OUT.mkdir(parents=True, exist_ok=True)
    for s in args.sets:
        path = OUT / f"{s}.json"
        cache = json.loads(path.read_text()) if path.exists() else {}
        recs = load_set(s)
        for name, (run, rounds) in MODELS.items():
            if name in cache:
                continue
            per_seed = []
            for i, m in checkpoints(run):
                if rounds is not None:
                    m.rounds = rounds[i]
                per_seed.append(torch.softmax(logits(m, recs), -1)[:, 1].tolist())
            if per_seed:
                cache[name] = per_seed
                path.write_text(json.dumps(cache))
            print(s, name, len(per_seed), "seeds", flush=True)


if __name__ == "__main__":
    main()
