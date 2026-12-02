"""Experiment 7 Task 1 (descriptive): what do intermediate states encode? (see notes/preregistration.md)

Models: exp3C_mpnn, exp3D_gin, pairstate_circ (A'), e6F_pairstate (F), plus UNTRAINED networks of the same
architectures (random init, seeds 0-4). States: MPNN/GIN per layer (and all layers concatenated, = the head's pair
space); pair-state per round (1, 2, 4, 8, chosen).
Targets and splits (AUROC for binary, held-out R^2 for continuous):
  R_ij       rigid linkage of block pairs. in-dist: D4 70/30 by pair; LOFO over D4 families; D4 -> blk40 (same pairs,
             block grown), D4 -> ctx40, D4 -> D4L size bins, D4 -> D1 shallow (v2-type family)
  cert       certificate membership of edges (redundant records): D4 70/30; D4 -> blk40; D4 -> D1 shallow
  log n, log |block|, density   ridge from the pooled state and from the head-space candidate features
Controls: shuffled labels (in-dist), structural baseline [graph distance, common neighbours, deg_i, deg_j, n, block size,
block slack, local edge connectivity (cap 4)].

Usage: python scripts/mech_probe.py
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
import zlib
from pathlib import Path

import networkx as nx
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.diag_common import auroc, checkpoints, fit_logistic, ms, records  # noqa: E402
from src.data import NUM_NODE_FEATURES, record_to_data  # noqa: E402
from src.localize import candidate_block  # noqa: E402
from src.models import model_from_config  # noqa: E402

MODELS = {"exp3C_mpnn": "MPNN (exp3C)", "exp3D_gin": "GIN (exp3D)", "pairstate_circ": "pair-state (A')",
          "e6F_pairstate": "pair-state (F)"}
F_ROUNDS = [10, 10, 10, 10, 10]  # validation-chosen in Experiment 6 (results/eval_experiment6.md)


def untrained_like(run, seed):
    ck = next((ROOT / "results").glob(f"{run}*/seed*/model.pt")) if not (ROOT / "results" / run).exists() else \
        next((ROOT / "results" / run).glob("seed*/model.pt"))
    cfg = torch.load(ck, weights_only=False)["config"]
    torch.manual_seed(1000 + seed)
    m = model_from_config(cfg, NUM_NODE_FEATURES).eval()
    m.localize = False
    return m


@torch.no_grad()
def pair_state_rounds(model, d, rounds):
    """z after each round in `rounds` (single graph), via the model's own update."""
    c = model
    x, ei = d.x, d.edge_index
    N = x.size(0)
    adj = torch.zeros(N, N)
    adj[ei[0], ei[1]] = 1.0
    u, v = d.candidate[0].tolist()
    cp = torch.zeros(N, N)
    cp[u, v] = cp[v, u] = 1.0
    mk = x[:, 1]
    z0 = c.init(torch.stack([adj, torch.eye(N), cp, mk[:, None] + mk[None, :], torch.ones(N, N)], -1))
    z, out, dd = z0, {}, c.hidden
    for t in range(1, max(rounds) + 1):
        a = c.A(z).permute(2, 0, 1)
        b = c.B(z).permute(2, 0, 1)
        m = torch.matmul(a, b).permute(1, 2, 0) / N
        m = 0.5 * (m + m.transpose(0, 1))
        z = c.gru(torch.cat([m, z0], -1).reshape(-1, 2 * dd), z.reshape(-1, dd)).reshape(N, N, dd)
        z = 0.5 * (z + z.transpose(0, 1))
        if t in rounds:
            out[t] = z
    return out


@torch.no_grad()
def states(model, recs):
    """Per record: dict layer -> (pair_fn(i, j) -> vector, pooled vector, head-space candidate vector)."""
    is_ps = hasattr(model, "pair_states")
    out = []
    for r in recs:
        d = record_to_data(r)
        u, v = r["candidate_edge"]
        if is_ps:
            chosen = model.rounds
            spec = sorted({1, 2, 4, 8, chosen})
            zs = pair_state_rounds(model, d, spec)
            layers = {("chosen" if t == chosen else t): zs[t] for t in spec}
            out.append({k: ("z", z) for k, z in layers.items()})
        else:
            h = model.node_embeddings(d.x, d.edge_index, torch.zeros(d.x.size(0), dtype=torch.long))
            F0 = d.x.size(1)
            hid = (h.size(1) - F0) // 4
            lay = {t: h[:, F0 + hid * (t - 1): F0 + hid * t] for t in (1, 2, 3, 4)}
            lay["all"] = h
            out.append({k: ("h", hh) for k, hh in lay.items()})
        out[-1]["_cand"] = (u, v)
    return out


def pair_vec(st, key, i, j):
    kind, t = st[key]
    if kind == "z":
        return t[i, j].numpy()
    return torch.cat([t[i] + t[j], t[i] * t[j]]).numpy()


def pooled(st, key):
    kind, t = st[key]
    return (t.mean((0, 1)) if kind == "z" else t.mean(0)).numpy()


def head_vec(st, key):
    u, v = st["_cand"]
    return pair_vec(st, key, u, v)


def struct_pair(r, i, j, g, B):
    try:
        dist = nx.shortest_path_length(g, i, j)
    except nx.NetworkXNoPath:
        dist = 99
    slack = g.subgraph(B).number_of_edges() - (2 * len(B) - 3)
    return [dist, len(set(g[i]) & set(g[j])), g.degree[i], g.degree[j], r["num_nodes"], len(B), slack,
            min(nx.edge_connectivity(g, i, j), 4)]


def probe_auc(Xtr, ytr, Xte, yte, shuffle=False, seed=0):
    if len(set(ytr)) < 2 or len(set(yte)) < 2:
        return float("nan")
    if shuffle:
        ytr = np.random.default_rng(seed).permutation(ytr)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    w, b = fit_logistic((Xtr - mu) / sd, ytr, l2=1e-2)
    return auroc(((Xte - mu) / sd) @ w + b, yte)


def ridge_r2(Xtr, ytr, Xte, yte, lam=1.0):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    A = (Xtr - mu) / sd
    w = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ (ytr - ytr.mean()))
    pred = ((Xte - mu) / sd) @ w + ytr.mean()
    return float(1 - ((yte - pred) ** 2).sum() / ((yte - yte.mean()) ** 2).sum())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=ROOT / "results/mech_probe.md")
    args = p.parse_args()
    torch.set_num_threads(4)  # many small ops; more threads thrash on a loaded machine
    allr = records("mech_sets.json")
    by = collections.defaultdict(list)
    for r in allr:
        by[(r["mech_family"], r["intervention"])].append(r)
    d4fams = ["cx_body", "cx_twin", "cx_bodybar"]
    split_tr = lambda r: zlib.crc32(r["pair_id"].encode()) % 10 < 7  # noqa: E731
    sets = {"d4": [r for f in d4fams + ["cx_ear"] for r in by[(f, "none")]],
            "blk40": [r for f in d4fams + ["cx_ear"] for r in by[(f, "blk40")]],
            "ctx40": [r for f in d4fams + ["cx_ear"] for r in by[(f, "ctx40")]],
            "v2type": by[("v2type", "none")],
            **{f"D4L {b}": by[(f"D4L {b}", "none")] for b in ("<=34", "35-50", "51+")}}
    # pair / edge items and structural features
    items = {}
    for name, rs in sets.items():
        P, E = [], []
        for gi, r in enumerate(rs):
            g = nx.Graph()
            g.add_nodes_from(range(r["num_nodes"]))
            g.add_edges_from(map(tuple, r["edges"]))
            B = candidate_block(r["num_nodes"], r["edges"], r["candidate_edge"]) or set(r["candidate_edge"])
            for i, j, y in r["probe_pairs"]:
                P.append((gi, i, j, y, struct_pair(r, i, j, g, B)))
            if r.get("probe_cert"):
                cert = {tuple(e) for e in r["probe_cert"]}
                old = r["n_old"]
                for a, b in map(tuple, r["edges"]):
                    if a < old and b < old:
                        E.append((gi, a, b, int((a, b) in cert)))
        items[name] = (P, E)
    print({k: (len(v[0]), len(v[1])) for k, v in items.items()})

    def Xy(name, st, key, kind="pair"):
        P, E = items[name]
        S = st[name]
        if kind == "pair":
            return np.array([pair_vec(S[g], key, i, j) for g, i, j, _, _ in P]), np.array([y for *_, y, _ in P])
        return np.array([pair_vec(S[g], key, a, b) for g, a, b, _ in E]), np.array([y for *_, y in E])

    res = collections.defaultdict(lambda: collections.defaultdict(list))
    tr_mask = {n: np.array([split_tr(sets[n][g]) for g, *_ in items[n][0]]) for n in ("d4",)}
    fam_of = np.array([sets["d4"][g]["family"] for g, *_ in items["d4"][0]])
    cert_tr = np.array([split_tr(sets["d4"][g]) for g, *_ in items["d4"][1]])
    # structural baseline
    Sd4 = np.array([s for *_, s in items["d4"][0]], float)
    yd4 = np.array([y for *_, y, _ in items["d4"][0]])
    base = {"in-dist": probe_auc(Sd4[tr_mask["d4"]], yd4[tr_mask["d4"]], Sd4[~tr_mask["d4"]], yd4[~tr_mask["d4"]]),
            "LOFO": np.nanmean([probe_auc(Sd4[fam_of != f], yd4[fam_of != f], Sd4[fam_of == f], yd4[fam_of == f])
                                for f in d4fams])}
    held = {n: np.array([not split_tr(sets[n][g]) for g, *_ in items[n][0]]) for n in ("blk40", "ctx40")}
    held_e = {n: np.array([not split_tr(sets[n][g]) for g, *_ in items[n][1]]) for n in ("blk40",)}
    for name in ("blk40", "ctx40", "v2type", "D4L <=34", "D4L 35-50", "D4L 51+"):
        S2 = np.array([s for *_, s in items[name][0]], float)
        y2 = np.array([y for *_, y, _ in items[name][0]])
        if name in held:  # same graphs as D4: fit on the training split, test on held-out graphs' copies only
            base[name] = probe_auc(Sd4[tr_mask["d4"]], yd4[tr_mask["d4"]], S2[held[name]], y2[held[name]])
        else:
            base[name] = probe_auc(Sd4, yd4, S2, y2)

    for run, label in MODELS.items():
        for trained in (True, False):
            for seed, m in checkpoints(run):
                if run.startswith("e6F"):
                    m.rounds = F_ROUNDS[seed]
                if not trained:
                    rounds = getattr(m, "rounds", None)
                    m = untrained_like(run, seed)
                    if rounds:
                        m.rounds = rounds
                tag = (label, "trained" if trained else "untrained")
                st = {name: states(m, rs) for name, rs in sets.items()}
                for key in [k for k in st["d4"][0] if k != "_cand"]:
                    X, y = Xy("d4", st, key)
                    tm = tr_mask["d4"]
                    row = res[tag + (str(key),)]
                    row["R in-dist"].append(probe_auc(X[tm], y[tm], X[~tm], y[~tm]))
                    if trained:
                        row["R shuffled"].append(probe_auc(X[tm], y[tm], X[~tm], y[~tm], shuffle=True, seed=seed))
                    row["R LOFO"].append(np.nanmean([probe_auc(X[fam_of != f], y[fam_of != f], X[fam_of == f],
                                                               y[fam_of == f]) for f in d4fams]))
                    for name in ("blk40", "ctx40", "v2type", "D4L <=34", "D4L 35-50", "D4L 51+"):
                        X2, y2 = Xy(name, st, key)
                        if name in held:  # no pair seen in fitting is tested (leakage fix, Dec 2)
                            row[f"R {name}"].append(probe_auc(X[tm], y[tm], X2[held[name]], y2[held[name]]))
                        else:
                            row[f"R {name}"].append(probe_auc(X, y, X2, y2))
                    Xc, yc = Xy("d4", st, key, "edge")
                    row["cert in-dist"].append(probe_auc(Xc[cert_tr], yc[cert_tr], Xc[~cert_tr], yc[~cert_tr]))
                    for name in ("blk40", "v2type"):
                        X2, y2 = Xy(name, st, key, "edge")
                        if name in held_e:
                            row[f"cert {name}"].append(probe_auc(Xc[cert_tr], yc[cert_tr], X2[held_e[name]], y2[held_e[name]]))
                        else:
                            row[f"cert {name}"].append(probe_auc(Xc, yc, X2, y2))
                    # size / density from pooled state and from the head-space candidate vector
                    pool_rs = sets["d4"] + sets["blk40"] + sets["ctx40"]
                    pool_st = st["d4"] + st["blk40"] + st["ctx40"]
                    trp = np.array([split_tr(r) for r in pool_rs])
                    for src_name, fn in (("pool", pooled), ("head", head_vec)):
                        Xp = np.array([fn(s, key) for s in pool_st])
                        for tname, tf in (("log n", lambda r: np.log(r["num_nodes"])),
                                          ("log block", lambda r: np.log(len(candidate_block(
                                              r["num_nodes"], r["edges"], r["candidate_edge"]) or [0, 0]))),
                                          ("density", lambda r: len(r["edges"]) / r["num_nodes"])):
                            yt = np.array([tf(r) for r in pool_rs])
                            row[f"{tname} ({src_name})"].append(ridge_r2(Xp[trp], yt[trp], Xp[~trp], yt[~trp]))
                print(tag, "done", flush=True)

    keysR = ["R in-dist", "R shuffled", "R LOFO", "R blk40", "R ctx40", "R v2type", "R D4L <=34", "R D4L 35-50", "R D4L 51+"]
    keysC = ["cert in-dist", "cert blk40", "cert v2type"]
    keysS = [f"{t} ({s})" for s in ("pool", "head") for t in ("log n", "log block", "density")]
    L = ["# Experiment 7 Task 1: descriptive probes (mean ± std over 5 seeds)\n",
         "R = rigid linkage of block pairs (AUROC); cert = certificate membership of edges (AUROC); size/density = "
         "held-out ridge R^2. Probes fit on D4 (sizes 10-34) unless noted; blk40 = same pairs after growing the block by "
         "40 vertices; ctx40 = after 40 vertices of 1-sum padding (blk40 / ctx40: probe fit on the D4 training split, tested only on copies of held-out graphs); LOFO = leave one D4 family out.\n",
         "## Rigid linkage R_ij\n", "| model | state | layer | " + " | ".join(keysR) + " |", "|---|---|---|" + "---|" * len(keysR),
         "| structural baseline | – | – | " + " | ".join(f"{base[k]:.2f}" if k in base else "–" for k in
                                                  ["in-dist", "", "LOFO", "blk40", "ctx40", "v2type", "D4L <=34", "D4L 35-50", "D4L 51+"]) + " |"]
    for (lab, tr, key), d in res.items():
        L.append(f"| {lab} | {tr} | {key} | " + " | ".join(ms(d[k]) if d.get(k) else "–" for k in keysR) + " |")
    L += ["\n## Certificate membership\n", "| model | state | layer | " + " | ".join(keysC) + " |", "|---|---|---|" + "---|" * len(keysC)]
    for (lab, tr, key), d in res.items():
        L.append(f"| {lab} | {tr} | {key} | " + " | ".join(ms(d[k]) for k in keysC) + " |")
    L += ["\n## Size and density (held-out R^2)\n", "| model | state | layer | " + " | ".join(keysS) + " |", "|---|---|---|" + "---|" * len(keysS)]
    for (lab, tr, key), d in res.items():
        L.append(f"| {lab} | {tr} | {key} | " + " | ".join(ms(d[k]) for k in keysS) + " |")
    text = "\n".join(L) + "\n"
    args.out.write_text(text, encoding="utf-8")
    (ROOT / "results/mech_probe_summary.json").write_text(json.dumps(
        {"baseline": base, "res": {" | ".join(k): {kk: list(map(float, vv)) for kk, vv in d.items()} for k, d in res.items()}}))
    print(text)


if __name__ == "__main__":
    main()
