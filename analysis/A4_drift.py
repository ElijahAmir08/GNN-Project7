"""A4 mechanistic localization: where do irrelevant attachments enter the computation? (see notes/preregistration.md,
"Discovery pipeline additions"). A4 records keep the original vertex ids, so states of the original ("core")
vertices can be compared with and without an attachment.

MPNN / GIN (per layer l): relative drift of core node states ||H'_l[core] - H_l|| / ||H_l||, of the candidate pair
  features [h_u + h_v, h_u * h_v], and of the global sum pool at the head.
pair-state A' / F (per round t): relative drift of the core block of z and of z_uv.
Then: AUROC with which the final-stage drift of each component predicts a FLIP of the prediction (attached vs base).
  Encoding failure = the candidate's own representation drifts before the head; readout / aggregation failure = the
  candidate representation is stable but the pooled term (MPNN) moves and the prediction flips.
C (localized) is invariant by construction (identical inputs; Experiment 6 implementation test) and is not measured.
The bottleneck's selection invariance is Experiment 7 Task 2. Causal confirmation of the entry point is Experiment 7's
interchange patching (mech_causal.py); drift alone is descriptive.
"""

from __future__ import annotations

import argparse
import collections
import sys
from pathlib import Path

import numpy as np
import torch
from torch_geometric.nn import global_add_pool

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.sets import load_set  # noqa: E402
from analysis.simple_models import auroc  # noqa: E402
from scripts.diag_common import checkpoints  # noqa: E402
from scripts.mech_causal import mp_run, ps_run  # noqa: E402

D = ROOT / "results/discovery"
RUNS = {"MPNN (exp3C)": ("exp3C_mpnn", None), "GIN (exp3D)": ("exp3D_gin", None),
        "pair-state (A')": ("pairstate_circ", None), "pair-state + padding (F)": ("e6F_pairstate", [10] * 5)}


def rel(a, b):
    return float((a - b).norm() / (b.norm() + 1e-9))


@torch.no_grad()
def mp_layers(m, r):
    layers = {}
    H = mp_run(m, r, patch=lambda li, h: (layers.__setitem__(li, h.clone()), h)[1])
    pool = global_add_pool(H, torch.zeros(H.size(0), dtype=torch.long))[0]
    u, v = r["candidate_edge"]
    return layers, H, pool, torch.cat([H[u] + H[v], H[u] * H[v]])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--set", default="a4_discovery")
    p.add_argument("--max-bases", type=int, default=60)
    p.add_argument("--threads", type=int, default=8)
    args = p.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    torch.set_num_threads(args.threads)
    recs = load_set(args.set)
    base = {(r["a4_base"], r["label"]): r for r in recs if r["attach_kind"] == "none"}
    keep_bases = sorted({b for b, _ in base})[:args.max_bases]
    att = [r for r in recs if r["attach_kind"] != "none" and r["a4_base"] in set(keep_bases)]
    L = [f"# A4 mechanistic localization: representation drift under irrelevant attachments ({args.set})\n",
         f"{len(att)} attached records from {len(keep_bases)} base pairs. Relative drift = ||state(attached) - state(base)|| / "
         "||state(base)|| on the original vertices; mean over records and seeds, by attachment size. 'flip AUROC' = how well "
         "the final-stage drift of a component predicts that the prediction flips.\n"]
    fig, axes = plt.subplots(1, len(RUNS), figsize=(4.2 * len(RUNS), 3.4))
    for ax, (name, (run, rounds)) in zip(axes, RUNS.items()):
        drift = collections.defaultdict(list)  # (component, stage, a) -> values
        flip_feats = collections.defaultdict(list)
        flips = []
        for i, m in checkpoints(run):
            if rounds is not None:
                m.rounds = rounds[i]
            ps = not hasattr(m, "convs")
            for r in att:
                b = base[(r["a4_base"], r["label"])]
                n0 = r["n_old"]
                u, v = r["candidate_edge"]
                a = r["attach_size"]
                if ps:
                    zs_b, lb = ps_run(m, b)
                    zs_r, lr = ps_run(m, r)
                    for t, (zb, zr) in enumerate(zip(zs_b, zs_r), 1):
                        drift[("core block", t, a)].append(rel(zr[:n0, :n0], zb))
                        drift[("z_uv", t, a)].append(rel(zr[u, v], zb[u, v]))
                    flip_feats["z_uv"].append(drift[("z_uv", len(zs_b), a)][-1])
                    flip_feats["core block"].append(drift[("core block", len(zs_b), a)][-1])
                    flips.append(int(lb.argmax() != lr.argmax()))
                else:
                    Lb, Hb, pb, cb = mp_layers(m, b)
                    Lr, Hr, pr, cr = mp_layers(m, r)
                    for li in Lb:
                        drift[("core nodes", li, a)].append(rel(Lr[li][:n0], Lb[li]))
                    drift[("candidate pair", "head", a)].append(rel(cr, cb))
                    drift[("pool", "head", a)].append(rel(pr, pb))
                    flip_feats["candidate pair"].append(drift[("candidate pair", "head", a)][-1])
                    flip_feats["pool"].append(drift[("pool", "head", a)][-1])
                    hb = m.head(torch.cat([cb, pb])[None]).argmax()
                    hr = m.head(torch.cat([cr, pr])[None]).argmax()
                    flips.append(int(hb != hr))
        sizes = sorted({k[2] for k in drift})
        comps = sorted({(k[0], k[1]) for k in drift}, key=lambda x: (x[0], x[1] if isinstance(x[1], int) else 99))
        L += [f"\n## {name}\n", "| component | stage | " + " | ".join(f"a={s}" for s in sizes) + " |", "|---|---|" + "---|" * len(sizes)]
        for c, st in comps:
            L.append(f"| {c} | {st} | " + " | ".join(f"{np.mean(drift[(c, st, s)]):.3f}" for s in sizes) + " |")
        L.append(f"\nprediction flip rate {np.mean(flips):.3f}; flip AUROC: " +
                 ", ".join(f"{k} {auroc(np.array(v), np.array(flips)):.2f}" for k, v in flip_feats.items()))
        stages = sorted({k[1] for k in drift if k[0] in ("z_uv", "core nodes")})
        key = "z_uv" if any(k[0] == "z_uv" for k in drift) else "core nodes"
        for s in sizes:
            ax.plot(stages, [np.mean(drift[(key, t, s)]) for t in stages], marker="o", label=f"a={s}")
        ax.set_title(f"{name}: {key} drift", fontsize=9)
        ax.set_xlabel("layer / round")
        ax.legend(fontsize=6)
    axes[0].set_ylabel("relative drift")
    fig.tight_layout()
    (D / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(D / f"figures/A4_drift_{args.set}.png", dpi=150)
    (D / f"A4_drift_{args.set}.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
