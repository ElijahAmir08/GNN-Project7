"""Experiment 5 D2: is intermediate rigidity information present in frozen states? (notes/preregistration.md)

Targets: R_ij = 1 iff i, j are rigidly linked in the base graph (exact oracle), for non-edge pairs of circuit
vertices (the candidate's block) other than the candidate. Features per layer (MPNN/GIN: [h_i + h_j, h_i * h_j]
from each layer and from all layers; pair-state: z_ij after 1, 2, 4, 8 rounds and the chosen count). Logistic
probes are fit ONLY on 70% of the fresh shallow twins (by pair) and evaluated on the held-out 30% and on deep
twins (k = 6..12) by AUROC, split by graph distance and composition distance, on all graphs and on independent
graphs only (in redundant graphs every circuit pair is linked). Structural baseline: same probe on
[graph distance, common neighbours, deg_i, deg_j, n, block size, block slack].
Label probe: head input (pair-state: z_uv at the chosen count), shallow-fit -> deep pair accuracy, and deep
5-fold CV by pair (presence), compared with the model's own deep pair accuracy.

Usage: python scripts/diag_probes_d2.py
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import collections  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import sys  # noqa: E402
import zlib  # noqa: E402
from itertools import combinations  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.diag_common import EXISTING, GEN, auroc, checkpoints, fit_logistic, ms, pair_acc, predict, records  # noqa: E402
from scripts.separation_by_depth import readout_vector  # noqa: E402
from src.data import record_to_data  # noqa: E402
from src.oracle import rigidity_rank  # noqa: E402

PAIRS_PER_GRAPH = 24
CACHE = GEN / "diag_d2_pairs.json"


def _tree_dist(parent, a, b):
    anc, x, d = {}, a, 0
    while x is not None:
        anc[x] = d
        x, d = parent[x], d + 1
    x, d = b, 0
    while x not in anc:
        x, d = parent[x], d + 1
    return d + anc[x]


def label_pairs(args):
    idx, r = args
    rng = random.Random(1_000_003 + idx)
    n, E = r["num_nodes"], [tuple(e) for e in r["edges"]]
    present, cand = set(E), tuple(r["candidate_edge"])
    vc = {int(k): v for k, v in r["vertex_components"].items()}
    cv = sorted(vc)
    non = [p for p in combinations(cv, 2) if p not in present and p != cand]
    ps = rng.sample(non, min(PAIRS_PER_GRAPH, len(non)))
    g = nx.Graph()
    g.add_nodes_from(range(n))
    g.add_edges_from(E)
    base = rigidity_rank(n, E)
    out = []
    for i, j in ps:
        R = int(rigidity_rank(n, E + [(i, j)]) == base)
        gd = nx.shortest_path_length(g, i, j)
        cd = min(_tree_dist(r["comp_parent"], a, b) for a in vc[i] for b in vc[j])
        cn = len(set(g[i]) & set(g[j]))
        out.append([i, j, R, gd, cd, cn, g.degree[i], g.degree[j]])
    return out


@torch.no_grad()
def features(model, recs, pairs, layer_spec):
    """Returns dict layer -> [P, F] pair features, and head-input label features [records, F]."""
    feats = collections.defaultdict(list)
    lab = []
    is_ps = hasattr(model, "pair_states")
    for r, ps in zip(recs, pairs):
        d = record_to_data(r)
        idx = torch.tensor([[p[0], p[1]] for p in ps]).t() if ps else torch.zeros(2, 0, dtype=torch.long)
        if is_ps:
            chosen = model.rounds
            for t in layer_spec:
                model.rounds = chosen if t == "chosen" else t
                z, _, _ = model.pair_states(d.x, d.edge_index, None, d.candidate)
                feats[t].append(z[0, idx[0], idx[1]])
                if t == "chosen":
                    u, v = r["candidate_edge"]
                    lab.append(z[0, u, v])
            model.rounds = chosen
        else:
            lab.append(readout_vector(model, d))
            h = model._last_h
            F0 = d.x.size(1)
            hid = (h.size(1) - F0) // 4
            for t in layer_spec:
                hh = h if t == "all" else h[:, F0 + hid * (t - 1): F0 + hid * t]
                feats[t].append(torch.cat([hh[idx[0]] + hh[idx[1]], hh[idx[0]] * hh[idx[1]]], -1))
    return {t: torch.cat(v).numpy() for t, v in feats.items()}, torch.stack(lab).numpy()


def probe_eval(Xtr, ytr, Xte, l2=1e-2):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    w, b = fit_logistic((Xtr - mu) / sd, ytr, l2=l2)
    return ((Xte - mu) / sd) @ w + b


def cv_pair_acc(X, recs, folds=5):
    y = np.array([r["label"] for r in recs], float)
    pid = [r["pair_id"] for r in recs]
    uniq = sorted(set(pid))
    order = [uniq[i] for i in np.random.default_rng(0).permutation(len(uniq))]
    pred = np.zeros(len(recs), int)
    for f in range(folds):
        te_p = set(order[f::folds])
        te = np.array([p in te_p for p in pid])
        pred[te] = (probe_eval(X[~te], y[~te], X[te]) > 0).astype(int)
    return pair_acc(recs, pred.tolist())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", default=list(EXISTING))
    p.add_argument("--out", type=Path, default=ROOT / "results/diag_d2.md")
    args = p.parse_args()
    torch.set_num_threads(32)
    allr = records("diag_size_depth.json")
    shallow = [r for r in allr if r["condition"] == "shallow"]
    deep = [r for r in allr if r["condition"] == "deep"]
    in_train = lambda r: zlib.crc32(r["pair_id"].encode()) % 10 < 7  # noqa: E731
    sets = {"train": [r for r in shallow if in_train(r)], "shallow_ho": [r for r in shallow if not in_train(r)],
            "deep": deep}
    if CACHE.exists():
        cache = json.loads(CACHE.read_text())
    else:
        cache = {}
        for name, rs in sets.items():
            with Pool(64) as pool:
                cache[name] = pool.map(label_pairs, list(enumerate(rs)), chunksize=4)
        CACHE.write_text(json.dumps(cache))
    meta = {name: np.array([row for rows in cache[name] for row in rows]) for name in sets}
    graph_of = {name: np.array([gi for gi, rows in enumerate(cache[name]) for _ in rows]) for name in sets}
    lab_of = {name: np.array([sets[name][g]["label"] for g in graph_of[name]]) for name in sets}
    print({k: (len(v), float(v[:, 2].mean())) for k, v in meta.items()})

    def struct(name):
        m = meta[name]
        rs = sets[name]
        G = graph_of[name]
        return np.c_[m[:, 3], m[:, 5], m[:, 6], m[:, 7], [rs[g]["num_nodes"] for g in G],
                     [rs[g]["block_size"] for g in G], [rs[g]["block_slack"] for g in G]].astype(float)

    def report(scores, name):
        m, y = meta[name], meta[name][:, 2]
        neg = lab_of[name] == 0
        out = {"all": auroc(scores, y), "indep": auroc(scores[neg], y[neg])}
        for c in (0, 1, 2, 3):
            s = (np.minimum(m[:, 4], 3) == c) & neg
            out[f"cd{c}"] = auroc(scores[s], y[s])
        for gdist in (2, 3, 4, 5):
            s = (np.minimum(m[:, 3], 5) == gdist) & neg
            out[f"gd{gdist}"] = auroc(scores[s], y[s])
        return out

    rows = collections.defaultdict(lambda: collections.defaultdict(list))
    base_sh = report(probe_eval(struct("train"), meta["train"][:, 2], struct("shallow_ho")), "shallow_ho")
    base_dp = report(probe_eval(struct("train"), meta["train"][:, 2], struct("deep")), "deep")
    label = collections.defaultdict(lambda: collections.defaultdict(list))
    for run in args.runs:
        for _, model in checkpoints(run):
            spec = [1, 2, 4, 8, "chosen"] if hasattr(model, "pair_states") else [1, 2, 3, 4, "all"]
            F = {}
            for name in sets:
                F[name] = features(model, sets[name], [[(int(a), int(b)) for a, b, *_ in ps] for ps in cache[name]], spec)
            for t in spec:
                ytr = meta["train"][:, 2]
                sh = report(probe_eval(F["train"][0][t], ytr, F["shallow_ho"][0][t]), "shallow_ho")
                dp = report(probe_eval(F["train"][0][t], ytr, F["deep"][0][t]), "deep")
                rows[(run, str(t))]["shallow all"].append(sh["all"])
                rows[(run, str(t))]["shallow indep"].append(sh["indep"])
                for k, v in dp.items():
                    rows[(run, str(t))][f"deep {k}"].append(v)
            # label probe
            Xtr = F["train"][1]
            ytr = np.array([r["label"] for r in sets["train"]], float)
            pr = (probe_eval(Xtr, ytr, F["deep"][1]) > 0).astype(int).tolist()
            label[run]["shallow-fit probe"].append(pair_acc(deep, pr))
            label[run]["deep CV probe"].append(cv_pair_acc(F["deep"][1], deep))
            label[run]["model"].append(pair_acc(deep, predict(model, deep)))

    L = ["# Experiment 5 D2: intermediate rigid-linkage information in frozen states\n",
         f"Pairs: probe-train {len(meta['train'])}, shallow held-out {len(meta['shallow_ho'])}, deep "
         f"{len(meta['deep'])}; positive (rigidly linked) rate on deep {meta['deep'][:, 2].mean():.2f}, on deep "
         f"independent graphs {meta['deep'][lab_of['deep'] == 0, 2].mean():.2f}. Probes fit on shallow only. AUROC, "
         "mean ± std over seeds. cd = composition distance, gd = graph distance (independent graphs).\n",
         "| run | layer | shallow all | shallow indep | deep all | deep indep | cd0 | cd1 | cd2 | cd3+ | gd2 | gd3 | gd4 | gd5+ |",
         "|---|---|" + "---|" * 12]
    keys = ["deep all", "deep indep", "deep cd0", "deep cd1", "deep cd2", "deep cd3", "deep gd2", "deep gd3",
            "deep gd4", "deep gd5"]
    L.append("| structural baseline | – | " + f"{base_sh['all']:.2f} | {base_sh['indep']:.2f} | " +
             " | ".join(f"{base_dp[k.replace('deep ', '')]:.2f}" for k in keys) + " |")
    for (run, t), d in rows.items():
        L.append(f"| {run} | {t} | {ms(d['shallow all'])} | {ms(d['shallow indep'])} | " +
                 " | ".join(ms(d[k]) for k in keys) + " |")
    L += ["\n## Label information at the head input (deep twins, pair accuracy)\n",
          "| run | model's own | shallow-fit probe | deep 5-fold CV probe |", "|---|---|---|---|"]
    for run in args.runs:
        L.append(f"| {run} | {ms(label[run]['model'])} | {ms(label[run]['shallow-fit probe'])} | "
                 f"{ms(label[run]['deep CV probe'])} |")
    L += ["\n## Pre-registered attribution\n",
          "| run | best-layer deep AUROC (all / indep) | baseline (all / indep) | information lost | "
          "misuse (CV >= model+0.10) | re-encoded with depth (shallow-fit < model+0.05) |", "|---|---|---|---|---|---|"]
    summary = {}
    for run in args.runs:
        best_all = max(np.mean(d["deep all"]) for (r, _), d in rows.items() if r == run)
        best_ind = max(np.mean(d["deep indep"]) for (r, _), d in rows.items() if r == run)
        mdl, cv, sf = (np.mean(label[run][k]) for k in ("model", "deep CV probe", "shallow-fit probe"))
        lost = [(b < 0.60 or b - base <= 0.03) and abs(cv - mdl) <= 0.05
                for b, base in ((best_all, base_dp["all"]), (best_ind, base_dp["indep"]))]
        misuse = cv >= mdl + 0.10
        reenc = misuse and sf < mdl + 0.05
        summary[run] = {"lost_all": bool(lost[0]), "lost_indep": bool(lost[1]), "misuse": bool(misuse),
                        "reencoded": bool(reenc), "best_all": best_all, "best_indep": best_ind,
                        "model": mdl, "cv": cv, "shallow_fit": sf}
        L.append(f"| {run} | {best_all:.2f} / {best_ind:.2f} | {base_dp['all']:.2f} / {base_dp['indep']:.2f} | "
                 f"{lost[0]} / {lost[1]} | {misuse} | {reenc} |")
    text = "\n".join(L) + "\n"
    args.out.write_text(text, encoding="utf-8")
    (ROOT / "results/diag_d2_summary.json").write_text(json.dumps(summary, indent=1))
    print(text)


if __name__ == "__main__":
    main()
