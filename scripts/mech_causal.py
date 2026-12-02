"""Experiment 7 Task 1 (causal): does the prediction depend on the information the probes find?
(see notes/preregistration.md). Trained checkpoints only, 5 seeds each.

(a) Directional (mean) ablation at the head input, D4 pair accuracy. Directions are fit in the head's own pair space
    (MPNN/GIN: [h_u + h_v, h_u * h_v] over all layers; pair-state: z_uv at the chosen round), standardized:
      R direction      logistic probe of rigid linkage on D4 block pairs (same feature space)
      log-n direction  ridge probe of log n on candidate vectors of D4 + blk40 + ctx40 graphs
    compared with 10 random unit directions. Also evaluated on blk40 (does removing the size direction help?).
(b) Interchange patching (ids preserved; old vertices 0..n_old-1). Pair-state: after round t, the old-vertex block of
    z (or only z_uv) is copied from the unmodified source run into the ctx40 / blk40 run, which then continues.
    MPNN/GIN: after layer l the old-vertex node states are copied from the source; at the head, the pool or the
    candidate terms are taken from the source.

Usage: python scripts/mech_causal.py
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
from scripts.diag_common import checkpoints, fit_logistic, ms, pair_acc, records  # noqa: E402
from scripts.mech_probe import F_ROUNDS, MODELS  # noqa: E402
from src.data import record_to_data  # noqa: E402


# ------------------------------------------------------------------ forward passes with hooks
@torch.no_grad()
def ps_run(m, r, patch=None, rounds=None):
    """Pair-state forward; returns (list of z after each round, logits). patch(t, z) -> z after round t."""
    d = record_to_data(r)
    x, ei = d.x, d.edge_index
    N = x.size(0)
    adj = torch.zeros(N, N)
    adj[ei[0], ei[1]] = 1.0
    u, v = r["candidate_edge"]
    cp = torch.zeros(N, N)
    cp[u, v] = cp[v, u] = 1.0
    mk = x[:, 1]
    z0 = m.init(torch.stack([adj, torch.eye(N), cp, mk[:, None] + mk[None, :], torch.ones(N, N)], -1))
    z, zs, dd = z0, [], m.hidden
    for t in range(1, (rounds or m.rounds) + 1):
        a = m.A(z).permute(2, 0, 1)
        b = m.B(z).permute(2, 0, 1)
        msg = torch.matmul(a, b).permute(1, 2, 0) / N
        msg = 0.5 * (msg + msg.transpose(0, 1))
        z = m.gru(torch.cat([msg, z0], -1).reshape(-1, 2 * dd), z.reshape(-1, dd)).reshape(N, N, dd)
        z = 0.5 * (z + z.transpose(0, 1))
        if patch is not None:
            z = patch(t, z)
        zs.append(z)
    return zs, m.head(z[u, v][None])[0]


@torch.no_grad()
def mp_run(m, r, patch=None):
    """MPNN/GIN node embeddings with an optional patch(l, h) after layer l; returns (concat h, per-layer list)."""
    d = record_to_data(r)
    x, ei = d.x, d.edge_index
    hs = [x]
    if hasattr(m, "gru"):
        h = torch.relu(m.encode(x))
        for li, conv in enumerate(m.convs, 1):
            h = m.gru(conv(h, ei), h)
            if patch is not None:
                h = patch(li, h)
            hs.append(h)
    else:
        h = x
        for li, conv in enumerate(m.convs, 1):
            h = torch.relu(conv(h, ei))
            if patch is not None:
                h = patch(li, h)
            hs.append(h)
    return torch.cat(hs, -1)


def mp_head(m, H, r, pool_from=None, cand_from=None):
    u, v = r["candidate_edge"]
    Hc = H if cand_from is None else cand_from
    pool = global_add_pool(H if pool_from is None else pool_from, torch.zeros(
        (H if pool_from is None else pool_from).size(0), dtype=torch.long))[0]
    return m.head(torch.cat([Hc[u] + Hc[v], Hc[u] * Hc[v], pool])[None])[0]


def head_pair(m, r, is_ps):
    """Head-space candidate vector and a function giving the same-space vector for any pair (i, j)."""
    if is_ps:
        zs, _ = ps_run(m, r)
        z = zs[-1]
        return z, (lambda i, j: z[i, j])
    H = mp_run(m, r)
    return H, (lambda i, j: torch.cat([H[i] + H[j], H[i] * H[j]]))


# ------------------------------------------------------------------ helpers
def std_dir(X, w):
    w = np.asarray(w, float)
    return w / (np.linalg.norm(w) + 1e-12)


def ridge_dir(X, y, lam=1.0):
    mu, sd = X.mean(0), X.std(0) + 1e-6
    A = (X - mu) / sd
    w = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ (y - y.mean()))
    return mu, sd, std_dir(A, w)


def ablate(x, mu, sd, wd, c):
    """Mean-ablate unit direction wd (in standardized space) from x: set its projection to c."""
    z = (x - mu) / sd
    z = z - (z @ wd - c)[..., None] * wd
    return mu + sd * z


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=ROOT / "results/mech_causal.md")
    args = p.parse_args()
    torch.set_num_threads(4)  # many small ops; more threads thrash on a loaded machine
    allr = records("mech_sets.json")
    fam = ("cx_body", "cx_twin", "cx_bodybar", "cx_ear")
    d4 = [r for r in allr if r["mech_family"] in fam and r["intervention"] == "none"]
    var = {k: [r for r in allr if r["mech_family"] in fam and r["intervention"] == k] for k in ("ctx40", "blk40")}
    src_of = {r["mech_source"]: r for r in d4}
    res = collections.defaultdict(lambda: collections.defaultdict(list))
    rng = np.random.default_rng(0)
    for run, label in MODELS.items():
        is_ps = run.endswith("pairstate") or run.startswith("pairstate")
        for seed, m in checkpoints(run):
            if run.startswith("e6F"):
                m.rounds = F_ROUNDS[seed]
            m.localize = False
            # ---------- (a) directional ablation
            cand_vecs, pair_X, pair_y = [], [], []
            for r in d4:
                _, f = head_pair(m, r, is_ps)
                u, v = r["candidate_edge"]
                cand_vecs.append(f(u, v).numpy())
                for i, j, y in r["probe_pairs"]:
                    pair_X.append(f(i, j).numpy())
                    pair_y.append(y)
            pair_X, pair_y, C = np.array(pair_X), np.array(pair_y), np.array(cand_vecs)
            mu, sd = pair_X.mean(0), pair_X.std(0) + 1e-6
            wR, _ = fit_logistic((pair_X - mu) / sd, pair_y, l2=1e-2)
            wR = std_dir(None, wR)
            size_recs = d4 + var["ctx40"] + var["blk40"]
            Cs = np.array([head_pair(m, r, is_ps)[1](*r["candidate_edge"]).numpy() for r in size_recs])
            muN, sdN, wN = ridge_dir(Cs, np.array([np.log(r["num_nodes"]) for r in size_recs]))

            def head_from(vecs, recs, m=m, is_ps=is_ps):
                out = []
                for vec, r in zip(vecs, recs):
                    t = torch.tensor(vec, dtype=torch.float)
                    if is_ps:
                        out.append(int(m.head(t[None])[0].argmax()))
                    else:
                        H = mp_run(m, r)
                        pool = global_add_pool(H, torch.zeros(H.size(0), dtype=torch.long))[0]
                        out.append(int(m.head(torch.cat([t, pool])[None])[0].argmax()))
                return out

            conds = {"none": C,
                     "R direction": ablate(C, mu, sd, wR, ((C - mu) / sd @ wR).mean()),
                     "log-n direction": ablate(C, muN, sdN, wN, ((C - muN) / sdN @ wN).mean())}
            for k in range(10):
                wr = std_dir(None, rng.standard_normal(C.shape[1]))
                conds[f"random {k}"] = ablate(C, mu, sd, wr, ((C - mu) / sd @ wr).mean())
            for name, vecs in conds.items():
                acc = pair_acc(d4, head_from(vecs, d4))
                if name.startswith("random"):
                    res[(label, "ablation D4")].setdefault("_rand", []).append(acc)
                else:
                    res[(label, "ablation D4")][name].append(acc)
            # size direction on blk40: does removing it restore accuracy?
            B40 = var["blk40"]
            Cb = np.array([head_pair(m, r, is_ps)[1](*r["candidate_edge"]).numpy() for r in B40])
            res[(label, "ablation blk40")]["none"].append(pair_acc(B40, head_from(Cb, B40)))
            res[(label, "ablation blk40")]["log-n direction"].append(
                pair_acc(B40, head_from(ablate(Cb, muN, sdN, wN, ((C - muN) / sdN @ wN).mean()), B40)))
            # ---------- (b) interchange patching
            for vname, V in var.items():
                srcs = [src_of[r["mech_source"]] for r in V]
                if is_ps:
                    T = m.rounds
                    ts = sorted({1, 2, 4, 6, 8, T - 1} & set(range(1, T)))
                    src_z = [ps_run(m, s)[0] for s in srcs]
                    base_pred = [int(ps_run(m, r)[1].argmax()) for r in V]
                    res[(label, f"patch {vname}")]["no patch"].append(pair_acc(V, base_pred))
                    res[(label, f"patch {vname}")]["source graph"].append(
                        pair_acc(srcs, [int(ps_run(m, s)[1].argmax()) for s in srcs]))
                    for t in ts:
                        for mode in ("old block", "z_uv only"):
                            preds = []
                            for r, zsrc in zip(V, src_z):
                                n0 = r["n_old"]
                                u, v = r["candidate_edge"]

                                def patch(tt, z, t=t, zsrc=zsrc, n0=n0, u=u, v=v, mode=mode):
                                    if tt != t:
                                        return z
                                    z = z.clone()
                                    if mode == "old block":
                                        z[:n0, :n0] = zsrc[tt - 1][:n0, :n0]
                                    else:
                                        z[u, v] = z[v, u] = zsrc[tt - 1][u, v]
                                    return z
                                preds.append(int(ps_run(m, r, patch)[1].argmax()))
                            res[(label, f"patch {vname}")][f"{mode} @ round {t}"].append(pair_acc(V, preds))
                else:
                    src_h = []
                    for s in srcs:
                        layers = {}
                        mp_run(m, s, patch=lambda li, h, layers=layers: (layers.__setitem__(li, h.clone()), h)[1])
                        src_h.append((layers, mp_run(m, s)))
                    base = [int(mp_head(m, mp_run(m, r), r).argmax()) for r in V]
                    res[(label, f"patch {vname}")]["no patch"].append(pair_acc(V, base))
                    res[(label, f"patch {vname}")]["source graph"].append(
                        pair_acc(srcs, [int(mp_head(m, H, s).argmax()) for s, (_, H) in zip(srcs, src_h)]))
                    for li in (1, 2, 3):
                        preds = []
                        for r, (layers, _) in zip(V, src_h):
                            n0 = r["n_old"]

                            def patch(l2, h, li=li, layers=layers, n0=n0):
                                if l2 != li:
                                    return h
                                h = h.clone()
                                h[:n0] = layers[l2][:n0]
                                return h
                            H = mp_run(m, r, patch)
                            preds.append(int(mp_head(m, H, r).argmax()))
                        res[(label, f"patch {vname}")][f"old nodes @ layer {li}"].append(pair_acc(V, preds))
                    preds_pool, preds_cand = [], []
                    for r, (_, Hs) in zip(V, src_h):
                        H = mp_run(m, r)
                        preds_pool.append(int(mp_head(m, H, r, pool_from=Hs).argmax()))
                        preds_cand.append(int(mp_head(m, H, r, cand_from=Hs).argmax()))
                    res[(label, f"patch {vname}")]["pool from source"].append(pair_acc(V, preds_pool))
                    res[(label, f"patch {vname}")]["candidate terms from source"].append(pair_acc(V, preds_cand))
            print(label, seed, "done", flush=True)
    for d in res.values():
        if "_rand" in d:
            r_ = np.array(d.pop("_rand")).reshape(-1, 10)
            d["random (mean of 10)"] = list(r_.mean(1))
            d["random (min of 10)"] = list(r_.min(1))
    L = ["# Experiment 7 Task 1: causal tests (pair accuracy, mean ± std over 5 seeds)\n",
         "(a) mean-ablation of one direction at the head input; (b) interchange patching from the unmodified source graph "
         "(old vertices keep their ids). 'Uses' (pre-registered) = ablation drops D4 pair accuracy >= 0.20 more than the "
         "random-direction mean.\n"]
    for (lab, kind), d in sorted(res.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        L.append(f"\n**{lab}: {kind}**\n\n| condition | pair acc |\n|---|---|")
        for k, v in d.items():
            L.append(f"| {k} | {ms(v)} |")
    text = "\n".join(L) + "\n"
    args.out.write_text(text, encoding="utf-8")
    print(text)



if __name__ == "__main__":
    main()
