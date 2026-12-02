"""Experiment 5, post-hoc mechanism checks (labelled as such in notes/preregistration.md). Evaluation only.

D1 showed padding by 1-sum attachments (label provably unchanged) reproduces the deep failure. Hypothesis:
irrelevant structure enters through a GLOBAL aggregation over all vertices.
  MPNN/GIN (readout 'sum'): head input [h_u + h_v, h_u * h_v, sum_w h_w].
    I1 pool over non-padding vertices only (states still computed on the padded graph)
    I2 candidate terms from the unpadded source graph, pool from the padded graph (pool alone)
  pair-state: m_uv = (1/n) sum_w A(z_uw) B(z_wv) over ALL vertices.
    I3 normalize by the unpadded n (padding still inside the sum: contamination only)
    I4 padding excluded from the sum, normalization by the padded n (dilution only)
Also: D3 transfer accuracy by graph size, to separate the component-type effect from size.

Usage: python scripts/diag_mechanism.py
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
from scripts.diag_common import EXISTING, checkpoints, ms, pair_acc, predict, records  # noqa: E402
from src.data import record_to_data  # noqa: E402

FAMS = ("laman", "circuit", "tree")
TARGETS = (30, 36, 42, 48)


@torch.no_grad()
def mpnn_logits(model, d, pool_mask=None, cand_from=None):
    batch = torch.zeros(d.x.size(0), dtype=torch.long)
    h = model.node_embeddings(d.x, d.edge_index, batch)
    hp = h if pool_mask is None else h[pool_mask]
    pool = global_add_pool(hp, torch.zeros(hp.size(0), dtype=torch.long))
    if cand_from is not None:
        hc = model.node_embeddings(cand_from.x, cand_from.edge_index, torch.zeros(cand_from.x.size(0), dtype=torch.long))
        u, v = cand_from.candidate[0]
    else:
        hc, (u, v) = h, d.candidate[0]
    return model.head(torch.cat([hc[u] + hc[v], hc[u] * hc[v], pool[0]])[None]).argmax().item()


@torch.no_grad()
def pairstate_logits(model, d, keep=None, n_norm=None):
    """keep: bool mask of vertices that take part in the w-sum; n_norm: normalization constant."""
    x, ei = d.x, d.edge_index
    N = x.size(0)
    adj = torch.zeros(N, N)
    adj[ei[0], ei[1]] = 1.0
    u, v = d.candidate[0].tolist()
    cpair = torch.zeros(N, N)
    cpair[u, v] = cpair[v, u] = 1.0
    marks = x[:, 1]
    feats = torch.stack([adj, torch.eye(N), cpair, marks[:, None] + marks[None, :], torch.ones(N, N)], -1)
    z0 = model.init(feats)
    z = z0
    wmask = torch.ones(N) if keep is None else keep.float()
    nn_ = float(N if n_norm is None else n_norm)
    dd = model.hidden
    for _ in range(model.rounds):
        a = (model.A(z) * wmask[None, :, None]).permute(2, 0, 1)   # zero the w column (u-w)
        b = model.B(z).permute(2, 0, 1)
        m = torch.matmul(a, b).permute(1, 2, 0) / nn_
        m = 0.5 * (m + m.transpose(0, 1))
        z = model.gru(torch.cat([m, z0], -1).reshape(-1, 2 * dd), z.reshape(-1, dd)).reshape(N, N, dd)
        z = 0.5 * (z + z.transpose(0, 1))
    return model.head(z[u, v][None]).argmax().item()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=ROOT / "results/diag_mechanism.md")
    args = p.parse_args()
    torch.set_num_threads(32)
    recs = records("diag_size_depth.json")
    by_gid = {r["graph_id"]: r for r in recs}
    sk = lambda r: f"{r['source_pair']}_{'pos' if r['intended_label'] else 'neg'}"  # noqa: E731
    # padded pairs whose unpadded source survived deduplication (same subset for every condition)
    padded = [r for r in recs if r["condition"] == "padded" and sk(r) in by_gid]
    src = [by_gid[sk(r)] for r in padded]
    groups = {f"{f}@{t}": [i for i, r in enumerate(padded) if r["padding"] == f and r["pad_target"] == t]
              for f in FAMS for t in TARGETS}
    res = collections.defaultdict(lambda: collections.defaultdict(list))
    for run in EXISTING:
        ps = run.startswith("pairstate")
        for _, m in checkpoints(run):
            conds = {"as is": predict(m, padded)}
            datas = [record_to_data(r) for r in padded]
            masks = []
            for r in padded:
                k = torch.ones(r["num_nodes"], dtype=torch.bool)
                k[r["pad_vertices"]] = False
                masks.append(k)
            if ps:
                conds["I3 norm by unpadded n"] = [pairstate_logits(m, d, None, int(k.sum())) for d, k in zip(datas, masks)]
                conds["I4 padding out of sum"] = [pairstate_logits(m, d, k, None) for d, k in zip(datas, masks)]
            else:
                sdat = [record_to_data(r) for r in src]
                conds["I1 pool without padding"] = [mpnn_logits(m, d, k) for d, k in zip(datas, masks)]
                conds["I2 clean candidate, padded pool"] = [mpnn_logits(m, d, None, s) for d, s in zip(datas, sdat)]
            for c, pr in conds.items():
                for g, idx in groups.items():
                    res[(run, c)][g].append(pair_acc([padded[i] for i in idx], [pr[i] for i in idx]))
                res[(run, c)]["all"].append(pair_acc(padded, pr))
            res[(run, "unpadded source (reference)")]["all"].append(pair_acc(src, predict(m, src)))

    L = ["# Experiment 5 post-hoc mechanism check: where does irrelevant (1-sum) structure enter?\n",
         "Padded shallow twins (D1). Pair accuracy, mean ± std over 5 seeds. Evaluation-time interventions only.\n",
         "| run | condition | all padded | " + " | ".join(f"n~{t} (mean of families)" for t in TARGETS) + " |",
         "|---|---|---|" + "---|" * len(TARGETS)]
    for (run, c), d in res.items():
        cells = []
        for t in TARGETS:
            vals = [np.mean(d[f"{f}@{t}"]) for f in FAMS] if d.get(f"laman@{t}") else []
            cells.append(f"{np.mean(vals):.2f}" if vals else "–")
        L.append(f"| {run} | {c} | {ms(d['all'])} | " + " | ".join(cells) + " |")

    # D3 transfer: size vs component type
    trans = records("diag_onestep_transfer.json") + records("diag_onestep.json", "test")
    tbin = lambda r: "n<=16" if r["num_nodes"] <= 16 else ("n 17-22" if r["num_nodes"] <= 22 else "n>=23")  # noqa: E731
    kind = lambda r: ("seen types" if r["B"] in ("K4", "W4", "W5") else  # noqa: E731
                      "K3,4" if r["B"] == "K34" else "wheel W7-10" if r["B"].startswith("W") else "random circuit")
    cells = sorted({(kind(r), tbin(r)) for r in trans})
    d3 = collections.defaultdict(lambda: collections.defaultdict(list))
    for run in list(EXISTING) + ["d3_mpnn", "d3_gin", "d3_pairstate_ft"]:
        for _, m in checkpoints(run):
            pr = predict(m, trans)
            for c in cells:
                idx = [i for i, r in enumerate(trans) if (kind(r), tbin(r)) == c]
                d3[run][c].append(pair_acc([trans[i] for i in idx], [pr[i] for i in idx]))
    counts = collections.Counter((kind(r), tbin(r)) for r in trans[::2])
    L += ["\n## D3: pair accuracy by component type and graph size (test_id + transfer sets)\n",
          "| run | " + " | ".join(f"{a}, {b} ({counts[(a, b)]})" for a, b in cells) + " |", "|---|" + "---|" * len(cells)]
    for run, d in d3.items():
        L.append(f"| {run} | " + " | ".join(ms(d[c]) for c in cells) + " |")
    text = "\n".join(L) + "\n"
    args.out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
