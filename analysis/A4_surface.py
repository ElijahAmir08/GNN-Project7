"""A4: the generalization surface (see notes/preregistration.md, discovery pipeline).

On the A4 sets (matched counterexample pairs; block size b x attachment size a x attachment topology): pair accuracy
per cell, and context sensitivity I_context = mean |p(G with attachment) - p(G without)| over records (a confidence
change can occur without a label change). Writes results/discovery/A4_surface.md and figures/A4_surface.png.
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.sets import load_set  # noqa: E402

D = ROOT / "results/discovery"
BS = (12, 16, 24, 32, 48, 64)
AS = (0, 8, 16, 32, 64)
KINDS = ("path", "tree", "cycle", "dense")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--set", default="a4_discovery")
    args = p.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    recs = load_set(args.set)
    lg = json.loads((D / "logits" / f"{args.set}.json").read_text())
    base_idx = {}
    for i, r in enumerate(recs):
        if r["attach_kind"] == "none":
            base_idx[(r["a4_base"], r["label"])] = i
    L = [f"# A4: generalization surface ({args.set})\n",
         "Pair accuracy by block size (rows) and attachment size (columns), mean over topologies and seeds; then "
         "I_context = mean |p(with attachment) - p(without)|.\n"]
    fig, axes = plt.subplots(2, len(lg), figsize=(3.2 * len(lg), 6.2), squeeze=False)
    for col, (m, ps) in enumerate(lg.items()):
        acc = np.full((len(BS), len(AS)), np.nan)
        ic = np.full((len(BS), len(AS)), np.nan)
        for bi, b in enumerate(BS):
            for ai, a in enumerate(AS):
                kinds = ("none",) if a == 0 else KINDS
                idx = [i for i, r in enumerate(recs) if r["block_target"] == b and r["attach_size"] == a and r["attach_kind"] in kinds]
                if not idx:
                    continue
                pairs = collections.defaultdict(list)
                for i in idx:
                    pairs[(recs[i]["pair_id"])].append(i)
                acc[bi, ai] = np.mean([np.mean([all((ps[s][i] > 0.5) == (recs[i]["label"] == 1) for i in v)
                                                for v in pairs.values()]) for s in range(len(ps))])
                ic[bi, ai] = np.mean([abs(ps[s][i] - ps[s][base_idx[(recs[i]["a4_base"], recs[i]["label"])]])
                                      for s in range(len(ps)) for i in idx])
        L += [f"\n## {m}\n", "| block \\ attachment | " + " | ".join(str(a) for a in AS) + " |", "|---|" + "---|" * len(AS)]
        L += [f"| {b} | " + " | ".join(f"{acc[bi, ai]:.2f} ({ic[bi, ai]:.2f})" for ai in range(len(AS))) + " |"
              for bi, b in enumerate(BS)]
        for row, (Z, title, cmap) in enumerate(((acc, "pair accuracy", "viridis"), (ic, "I_context", "magma"))):
            ax = axes[row, col]
            im = ax.imshow(Z, origin="lower", aspect="auto", cmap=cmap, vmin=0, vmax=1 if row == 0 else np.nanmax(ic) or 1)
            ax.set_xticks(range(len(AS)))
            ax.set_xticklabels(AS)
            ax.set_yticks(range(len(BS)))
            ax.set_yticklabels(BS)
            ax.set_title(f"{m}\n{title}", fontsize=8)
            if col == 0:
                ax.set_ylabel("relevant block size")
            if row == 1:
                ax.set_xlabel("irrelevant attachment size")
            fig.colorbar(im, ax=ax, fraction=0.046)
    L += ["\n## By attachment topology (pair accuracy at attachment size 64, mean over block sizes)\n",
          "| model | " + " | ".join(KINDS) + " |", "|---|" + "---|" * len(KINDS)]
    for m, ps in lg.items():
        cells = []
        for k in KINDS:
            idx = [i for i, r in enumerate(recs) if r["attach_kind"] == k and r["attach_size"] == 64]
            pairs = collections.defaultdict(list)
            for i in idx:
                pairs[recs[i]["pair_id"]].append(i)
            cells.append(np.mean([np.mean([all((ps[s][i] > 0.5) == (recs[i]["label"] == 1) for i in v)
                                           for v in pairs.values()]) for s in range(len(ps))]) if pairs else np.nan)
        L.append(f"| {m} | " + " | ".join(f"{c:.2f}" for c in cells) + " |")
    fig.tight_layout()
    (D / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(D / f"figures/A4_surface_{args.set}.png", dpi=150)
    (D / f"A4_surface_{args.set}.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
