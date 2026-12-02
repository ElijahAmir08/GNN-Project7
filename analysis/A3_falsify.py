"""A3 falsification: does a cheap surrogate rule predict the network's behaviour where the rule and the mathematics
DISAGREE? (see notes/preregistration.md, "Discovery pipeline additions").

For each model: a depth-3 tree on CHEAP graph statistics (no rigidity computation) is fit to the model's decisions on
the FIT pool (benchmark families with n <= 34). It is then applied to a disjoint TEST pool (n > 34 benchmark records, the
A4 surface and the matroid sequences). On test records where surrogate != truth, we measure how often the network
agrees with the surrogate (vs with the truth). Transfer of fidelity across size and family is reported too.
Interpretation limits: agreement on disagreement cases is behavioural evidence that the rule tracks the network's
decisions where it is mathematically wrong; it is NOT evidence that the network computes that rule internally.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import networkx as nx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.simple_models import Tree  # noqa: E402
from analysis.stats import cluster_boot  # noqa: E402
from src.localize import candidate_block  # noqa: E402

D = ROOT / "results/discovery"
CHEAP = ["n", "m", "density", "block", "block_edges", "block_slack", "articulation_points", "deg_mean", "deg_max",
         "tri_endpoints", "cand_dist", "kappa", "lam", "block_diam"]
POOL = ["d4", "d4l", "d1_shallow", "d1_deep", "v2_deep", "hard_eval", "ood_suite", "a6_discovery", "a4_discovery",
        "matroid_sequences"]


def cheap(r):
    n, E, c = r["num_nodes"], [tuple(e) for e in r["edges"]], tuple(r["candidate_edge"])
    g = nx.Graph()
    g.add_nodes_from(range(n))
    g.add_edges_from(E)
    B = candidate_block(n, E, c)
    try:
        dist = nx.shortest_path_length(g, *c)
    except nx.NetworkXNoPath:
        dist = -1
    f = {"n": n, "m": len(E), "density": len(E) / n, "articulation_points": len(list(nx.articulation_points(g))),
         "deg_mean": 2 * len(E) / n, "deg_max": max(dict(g.degree).values()) if E else 0,
         "tri_endpoints": sum(nx.triangles(g, w) for w in c), "cand_dist": dist}
    if B is None:
        f.update(block=0, block_edges=0, block_slack=np.nan, kappa=0, lam=0, block_diam=np.nan)
    else:
        gb = g.subgraph(B)
        f.update(block=len(B), block_edges=gb.number_of_edges(), block_slack=gb.number_of_edges() - (2 * len(B) - 3),
                 kappa=nx.node_connectivity(gb, *c), lam=nx.edge_connectivity(gb, *c), block_diam=nx.diameter(gb))
    return [f[k] for k in CHEAP]


def load_pool():
    from analysis.sets import load_set
    rows = []
    for s in POOL:
        lp = D / "logits" / f"{s}.json"
        if not lp.exists():
            continue
        from analysis.matroid_sequences import DATA as MS_DATA
        recs = json.loads(MS_DATA.read_text())["records"] if s == "matroid_sequences" else load_set(s)
        lg = json.loads(lp.read_text())
        if any(len(ps) != len(recs) for v in lg.values() for ps in v):
            print(f"skipping {s}: cached outputs do not match its records", flush=True)
            continue
        cache = D / "cheap_features" / f"{s}.json"
        if cache.exists():
            X = json.loads(cache.read_text())
        else:
            X = [cheap(r) for r in recs]
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(X))
        for i, r in enumerate(recs):
            rows.append({"set": s, "x": X[i], "y": r["label"], "n": r["num_nodes"],
                         "cluster": f"{s}:{r.get('pair_id', r['graph_id'])}",
                         "p": {m: [ps[i] for ps in v] for m, v in lg.items()}})
    return rows


def main() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = load_pool()
    bench = {"d4", "d4l", "d1_shallow", "d1_deep", "v2_deep", "hard_eval", "ood_suite"}
    fit = [r for r in rows if r["set"] in bench and r["n"] <= 34]
    test = [r for r in rows if not (r["set"] in bench and r["n"] <= 34)]
    models = sorted({m for r in rows for m in r["p"]})
    Xf = np.array([r["x"] for r in fit], float)
    Xt = np.array([r["x"] for r in test], float)
    yt = np.array([r["y"] for r in test])
    L = ["# A3 falsification: surrogate rule vs mathematics on cases where they disagree\n",
         f"Fit pool: benchmark records with n <= 34 ({len(fit)}); test pool: everything else ({len(test)}: larger benchmark "
         "graphs, A4 surface, matroid sequences). Surrogate = depth-3 tree on cheap statistics fit to the MODEL's decisions. "
         "On test records where surrogate != truth: 'follows rule' = network agrees with the surrogate. 95% CI: bootstrap "
         "over base structures and seeds. Behavioural evidence only, not an internal mechanism.\n",
         "| model | fidelity on fit pool | fidelity on test pool | disagreement cases | follows rule | follows truth |",
         "|---|---|---|---|---|---|"]
    res = {}
    for m in models:
        if not all(m in r["p"] and r["p"][m] for r in fit + test):
            continue
        yf_model = np.array([np.mean(r["p"][m]) > 0.5 for r in fit]).astype(int)
        tree = Tree(3, 30).fit(Xf, yf_model, CHEAP)
        sf = tree.predict_proba(Xf) > 0.5
        st = tree.predict_proba(Xt) > 0.5
        pmean = np.array([np.mean(r["p"][m]) for r in test])
        fid_fit = float(np.mean(sf == yf_model))
        fid_test = float(np.mean(st == (pmean > 0.5)))
        dis = np.where(st != (yt == 1))[0]
        clusters = np.array([test[i]["cluster"] for i in dis])
        # per record: fraction of seeds whose prediction equals the surrogate's (seed counts may differ across sets)
        follows = np.array([np.mean([(p > 0.5) == st[i] for p in test[i]["p"][m]]) for i in dis])
        mu, lo, hi = cluster_boot(follows, clusters, B=1000) if len(dis) else (np.nan,) * 3
        res[m] = (mu, lo, hi)
        L.append(f"| {m} | {fid_fit:.2f} | {fid_test:.2f} | {len(dis)} | {mu:.2f} [{lo:.2f}, {hi:.2f}] | {1 - mu:.2f} |")
        L += [f"\n<details><summary>{m}: surrogate rule</summary>\n", "```"] + tree.rules() + ["```", "</details>\n"]
    fig, ax = plt.subplots(figsize=(8, 3.5))
    names = list(res)
    ax.bar(range(len(names)), [res[n][0] for n in names],
           yerr=[[res[n][0] - res[n][1] for n in names], [res[n][2] - res[n][0] for n in names]], capsize=3)
    ax.axhline(0.5, color="gray", lw=0.8)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=25, ha="right", fontsize=8)
    ax.set_ylabel("follows the cheap rule\n(where rule != truth)")
    fig.tight_layout()
    (D / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(D / "figures/A3_falsification.png", dpi=150)
    (D / "A3_falsification.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
