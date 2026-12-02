"""Experiment 7 Task 2: evaluate the certificate bottleneck and explainer baselines (see notes/preregistration.md).

Bottleneck runs: e7bnC (certificate-supervised), e7bnL (label only, pre-registered sparsity 0.05) and the BN-L sweep
(label only, sparsity chosen on validation accuracy among 0.05 / 0.01 / 0.002). Evaluation rounds = training default.
Per test set (hard_eval test, D1 shallow, v2 deep, D4, D4L): accuracy and pair accuracy on all records; on up to
--n-expl truth-redundant records (fixed sample) the explanation metrics, all graded by the exact oracle:
  valid         predicted redundant AND the candidate is redundant in S alone (uncorrected)
  minimality    |minimal certificate inside S| / |S| (valid S only); exact-minimal rate
  sel. recall   S contains a certificate (truth-redundant; independent of the prediction)
  reasoning     classifier(S) == oracle(S) (all records)
  faithful      the pipeline run on G restricted to S gives the same prediction
  necessity     model: prediction flips when S is deleted (predicted redundant); oracle: label flips
  invariance    1-sum padding (+20, ids preserved): Jaccard of S on original edges, share of S on attached edges;
                random relabeling: Jaccard of S after mapping back
Baselines: maskaug_mpnn (masked-trained, seeds 0-2) + EdgeGrad / GNNExplainer / PGExplainer, top-k at
k = |greedy minimal certificate| (inclusion-minimal, found by oracle pruning; not necessarily the smallest) and k = |S| of BN-C on the same record; same oracle grading.
Independent predictions are never treated as proven: their S is not graded for validity.

Usage: python scripts/eval_bottleneck.py
"""

from __future__ import annotations

import argparse
import collections
import copy
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch_geometric.loader import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.build_cert_targets import greedy_certificate  # noqa: E402
from scripts.diag_common import checkpoints, ms, pair_acc, records  # noqa: E402
from scripts.explain_prelim import edgegrad_scores, gnnexplainer_scores, model_target, train_pgexplainer  # noqa: E402
from src.data import record_to_data  # noqa: E402
from src.localize import pad_record  # noqa: E402
from src.oracle import is_redundant  # noqa: E402


@torch.no_grad()
def bn_run(m, recs, bs=32):
    """Returns predictions and selected edge lists (record edge order)."""
    datas = [record_to_data(r) for r in recs]
    preds, sels = [], []
    for b in DataLoader(datas, batch_size=bs):
        out = m(b.x, b.edge_index, b.batch, b.candidate)
        preds += out.argmax(-1).tolist()
        mask = m.last_mask.bool().tolist()
        counts = torch.bincount(b.batch[b.edge_index[0, ::2]], minlength=b.num_graphs).tolist()
        k = 0
        for c in counts:
            sels.append(mask[k:k + c])
            k += c
    out_sel = [[tuple(e) for e, s in zip(r["edges"], sel) if s] for r, sel in zip(recs, sels)]
    return preds, out_sel


def with_edges(r, E):
    return dict(r, edges=[list(e) for e in sorted(E)], circuit_edges=None, certificates=None)


def minimal_ratio(n, S, cand):
    if not S:
        return float("nan")
    C = greedy_certificate(n, list(S), cand)
    return len(C) / len(S)


def jac(a, b):
    a, b = set(a), set(b)
    return len(a & b) / max(len(a | b), 1)


def relabel(r, rng):
    n = r["num_nodes"]
    perm = list(range(n))
    rng.shuffle(perm)
    E = sorted(tuple(sorted((perm[a], perm[b]))) for a, b in r["edges"])
    return dict(r, edges=[list(e) for e in E], candidate_edge=sorted(perm[c] for c in r["candidate_edge"]),
                circuit_edges=None, certificates=None), perm


def grade(n, cand, S, pred, label):
    o_S = int(is_redundant(n, list(S), cand)) if S else 0
    g = {"reasoning": float(pred == o_S), "sel recall": float(o_S) if label == 1 else float("nan")}
    if pred == 1:
        g["valid"] = float(o_S == 1)
        if o_S:
            mr = minimal_ratio(n, S, cand)
            g["minimality"], g["exact minimal"] = mr, float(mr == 1.0)
    return g


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n-expl", type=int, default=120)
    p.add_argument("--out", type=Path, default=ROOT / "results/eval_bottleneck.md")
    args = p.parse_args()
    torch.set_num_threads(8)
    sets = {"hard_eval": records("hard_eval.json", "test"),
            "D1 shallow": [r for r in records("diag_size_depth.json") if r["condition"] == "shallow"],
            "v2 deep": [r for r in records("circuit_bench_v2.json") if r["n_components"] >= 6],
            "D4": records("diag_counterexamples.json"),
            "D4L": records("diag_counterexamples_large.json")}
    expl = {k: random.Random(7).sample([r for r in v if r["label"] == 1], min(args.n_expl, sum(r["label"] for r in v)))
            for k, v in sets.items()}
    cert_size = {(k, r["graph_id"]): len(greedy_certificate(r["num_nodes"], [tuple(e) for e in r["edges"]],
                                                          tuple(r["candidate_edge"]))) for k, v in expl.items() for r in v}
    # BN-L sweep: choose the label-only sparsity on validation accuracy
    val_acc = {}
    for name in ("e7bnL", "e7bnLs001", "e7bnLs0002"):
        accs = [json.loads(mp.read_text())["val"]["acc"] for mp in (ROOT / "results").glob(f"{name}_s*/seed*/metrics.json")]
        if accs:
            val_acc[name] = float(np.mean(accs))
    best_L = max(val_acc, key=val_acc.get) if val_acc else "e7bnL"
    runs = {"BN-C (certificate-supervised)": "e7bnC", "BN-L (label only, sparsity 0.05)": "e7bnL"}
    if best_L != "e7bnL":
        runs[f"BN-L sweep ({best_L}, val-selected)"] = best_L

    res = collections.defaultdict(lambda: collections.defaultdict(list))
    bnc_size = collections.defaultdict(list)
    for label, run in runs.items():
        for seed, m in checkpoints(run):
            rng = random.Random(seed)
            for sname, rs in sets.items():
                pr, _ = bn_run(m, rs)
                res[(label, sname)]["accuracy"].append(np.mean([a == r["label"] for a, r in zip(pr, rs)]))
                res[(label, sname)]["pair accuracy"].append(pair_acc(rs, pr))
                ex = expl[sname]
                pe, se = bn_run(m, ex)
                sub = [with_edges(r, S) for r, S in zip(ex, se)]
                pf, _ = bn_run(m, sub)
                comp = [with_edges(r, set(map(tuple, r["edges"])) - set(S)) for r, S in zip(ex, se)]
                pc, _ = bn_run(m, comp)
                padded = [pad_record(r, rng, 20) for r in ex]
                _, sp = bn_run(m, padded)
                rel = [relabel(r, rng) for r in ex]
                _, sr = bn_run(m, [x for x, _ in rel])
                G = collections.defaultdict(list)
                for i, r in enumerate(ex):
                    n, cand, S = r["num_nodes"], tuple(r["candidate_edge"]), se[i]
                    for k_, v_ in grade(n, cand, S, pe[i], r["label"]).items():
                        G[k_].append(v_)
                    G["|S|"].append(len(S))
                    G["|S| / |greedy cert|"].append(len(S) / cert_size[(sname, r["graph_id"])])
                    G["faithful"].append(float(pf[i] == pe[i]))
                    if pe[i] == 1:
                        G["necessity (model)"].append(float(pc[i] != 1))
                        rest = sorted(set(map(tuple, r["edges"])) - set(S))
                        G["necessity (oracle)"].append(float(not is_redundant(n, rest, cand)))
                    n0 = r["num_nodes"]
                    orig = [e for e in sp[i] if max(e) < n0]
                    G["pad Jaccard"].append(jac(S, orig))
                    G["pad share attached"].append((len(sp[i]) - len(orig)) / max(len(sp[i]), 1))
                    x, perm = rel[i]
                    inv = {perm[v]: v for v in range(n)}
                    back = [tuple(sorted((inv[a], inv[b]))) for a, b in sr[i]]
                    G["relabel Jaccard"].append(jac(S, back))
                    if run == "e7bnC":
                        bnc_size[(sname, r["graph_id"])].append(len(S))
                for k_, v_ in G.items():
                    res[(label, sname)][k_].append(float(np.nanmean(v_)) if len(v_) else float("nan"))
            print(label, seed, "done", flush=True)

    # baselines: masked-trained MPNN + post-hoc explainers
    train_recs = random.Random(0).sample(records("mixed_masked_circ_train.json", "train"), 300)
    for seed, m0 in list(checkpoints("maskaug_mpnn"))[:3]:
        # Each explainer gets its own copy of the model, made before any explainer runs: after GNNExplainer has run on
        # a model, PyG edge masks no longer reach it (EdgeGrad then gets no gradient), even though the visible flags
        # are reset (found Dec 2; verified that separate copies give identical EdgeGrad scores).
        mods = {k: copy.deepcopy(m0) for k in ("pred", "EdgeGrad", "GNNExplainer", "PGExplainer")}
        m = mods["pred"]
        pg = train_pgexplainer(mods["PGExplainer"], train_recs, epochs=30, seed=seed)
        rng = random.Random(seed)
        for sname in sets:
            ex = expl[sname]
            for meth in ("EdgeGrad", "GNNExplainer", "PGExplainer"):
                G = collections.defaultdict(list)
                for r in ex:
                    d = record_to_data(r)
                    pred = int(model_target(m, d))

                    def scores(rec, d_=None, meth=meth, m=m, seed=seed, pg=pg, mods=mods):
                        dd = d_ or record_to_data(rec)
                        if meth == "EdgeGrad":
                            return edgegrad_scores(mods["EdgeGrad"], dd)
                        if meth == "GNNExplainer":
                            return gnnexplainer_scores(mods["GNNExplainer"], dd, seed)
                        e = pg(dd.x, dd.edge_index, target=model_target(m, dd), batch=None, candidate=dd.candidate)
                        return e.edge_mask.detach().view(-1, 2).mean(1).numpy()
                    sc = scores(r, d)
                    E = [tuple(e) for e in r["edges"]]
                    n, cand = r["num_nodes"], tuple(r["candidate_edge"])
                    for kname, k in (("k=|greedy cert|", cert_size[(sname, r["graph_id"])]),
                                     ("k=|S| of BN-C", int(round(np.mean(bnc_size.get((sname, r["graph_id"]), [0]))) or 1))):
                        S = [E[i] for i in np.argsort(-sc, kind="stable")[:k]]
                        for k_, v_ in grade(n, cand, S, pred, 1).items():
                            G[f"{k_} ({kname})"].append(v_)
                        with torch.no_grad():
                            keep = np.isin(np.arange(len(E)), np.argsort(-sc, kind="stable")[:k])
                            ei = d.edge_index[:, torch.from_numpy(np.repeat(keep, 2))]
                            G[f"faithful ({kname})"].append(float(int(m(d.x, ei, None, d.candidate).argmax()) == pred))
                            ei = d.edge_index[:, torch.from_numpy(np.repeat(~keep, 2))]
                            if pred == 1:
                                G[f"necessity (model) ({kname})"].append(float(int(m(d.x, ei, None, d.candidate).argmax()) != 1))
                    if meth != "GNNExplainer":  # invariance (GNNExplainer is stochastic and slow; reported as n/a)
                        k = cert_size[(sname, r["graph_id"])]
                        S = {E[i] for i in np.argsort(-sc, kind="stable")[:k]}
                        q = pad_record(r, rng, 20)
                        sq = scores(q)
                        Eq = [tuple(e) for e in q["edges"]]
                        Sq = [Eq[i] for i in np.argsort(-sq, kind="stable")[:k]]
                        orig = [e for e in Sq if max(e) < n]
                        G["pad Jaccard (k=|greedy cert|)"].append(jac(S, orig))
                        G["pad share attached (k=|greedy cert|)"].append((len(Sq) - len(orig)) / max(len(Sq), 1))
                for k_, v_ in G.items():
                    res[(f"maskaug_mpnn + {meth}", sname)][k_].append(float(np.nanmean(v_)) if len(v_) else float("nan"))
        print("baselines", seed, "done", flush=True)

    L = ["# Experiment 7 Task 2: certificate bottleneck vs post-hoc explainers (mean ± std over seeds)\n",
         f"BN-L sweep validation accuracy: {json.dumps({k: round(v, 3) for k, v in val_acc.items()})}. Explanation metrics on "
         f"up to {args.n_expl} truth-redundant records per set (same records for every method); validity/minimality are "
         "over records PREDICTED redundant, uncorrected.\n"]
    for sname in sets:
        keys = sorted({k for (lab, s), d in res.items() if s == sname for k in d})
        L += [f"\n## {sname}\n", "| method | " + " | ".join(keys) + " |", "|---|" + "---|" * len(keys)]
        for (lab, s), d in res.items():
            if s == sname:
                L.append(f"| {lab} | " + " | ".join(ms(d[k]) if d.get(k) else "–" for k in keys) + " |")
    text = "\n".join(L) + "\n"
    args.out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
