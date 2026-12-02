"""Matroid consistency: do networks respect closure monotonicity and find the redundancy transition?
(see notes/preregistration.md, "Discovery pipeline additions").

Nested edge sets E_0 c E_1 c ... c E_m (one edge added per step, candidate fixed). In the rigidity matroid the
candidate's redundancy is monotone: once redundant (in the closure of E_k) it stays redundant. The exact transition
step k* is known from the oracle. Families:
  laman       Henneberg-I construction order (each new vertex brings its two edges; every completed step is rigid),
              n = 12, 20, 32; the candidate becomes redundant exactly when its later endpoint is attached, so the
              transition falls inside the sequence
  laman_random  the same kind of graph with edges in random order (n = 20): transition at or near the end
  circuit     prefixes of C - e for a composed circuit C: redundant ONLY at the last step
  overbraced  construction order (n = 16) with 3 extra dependent edges inserted at random positions
Per model: monotonicity violations (any redundant -> independent flip), premature (redundant before k*) and late
(independent at or after k*) rates, transition offset, and whether the logit jump is largest at k* (transition
recognition). Clusters = sequences; seeds resampled. Writes results/discovery/matroid_sequences.md and a figure.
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
from itertools import combinations  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.build_sets import circuit_of_size  # noqa: E402
from analysis.stats import cluster_boot  # noqa: E402
from src.laman import random_laman_graph  # noqa: E402
from src.oracle import is_redundant  # noqa: E402

D = ROOT / "results/discovery"
DATA = ROOT / "data_new/generated/discovery_matroid_sequences.json"


def make_sequence(args):
    fam, size, idx, seed = args
    rng = random.Random(seed)
    if fam == "circuit":
        n, EC, e = circuit_of_size(rng, size)
        order = [x for x in EC if x != e]
        cand = e
    elif fam == "laman_random":
        n = size
        L = random_laman_graph(n, rng)
        cand = rng.choice([p for p in combinations(range(n), 2) if p not in set(L)])
        order = list(L)
        rng.shuffle(order)
    else:  # constructive Henneberg-I order, optionally with dependent extras
        n = size
        order = [(0, 1), (0, 2), (1, 2)]
        for w in range(3, n):
            a, b = rng.sample(range(w), 2)
            order += [(a, w), (b, w)]
        present = set(order)
        if fam == "overbraced":
            for x in rng.sample([p for p in combinations(range(n), 2) if p not in present], 3):
                order.insert(rng.randrange(len(order) + 1), x)
                present.add(x)
        cand = rng.choice([p for p in combinations(range(n), 2) if p not in present])
    labels = [int(is_redundant(n, order[:k], cand)) for k in range(len(order) + 1)]
    assert all(labels[i] <= labels[i + 1] for i in range(len(labels) - 1)), "closure is monotone"
    kstar = labels.index(1) if 1 in labels else None
    sid = f"ms_{fam}{size}_{idx}"
    recs = [{"graph_id": f"{sid}_k{k}", "pair_id": sid, "num_nodes": n, "edges": [list(x) for x in sorted(order[:k])],
             "candidate_edge": list(cand), "label": labels[k], "circuit_edges": None, "certificates": None,
             "seq": sid, "family": fam, "size": size, "k": k, "kstar": kstar, "m": len(order), "split": "test"}
            for k in range(len(order) + 1)]
    return recs


def build(per=40):
    tasks = [(f, s, i, 7_000_003 * (j + 1) + i) for j, (f, s) in enumerate(
        [("laman", 12), ("laman", 20), ("laman", 32), ("laman_random", 20), ("circuit", 10), ("circuit", 20),
         ("overbraced", 16)])
        for i in range(per)]
    with Pool(32) as pool:
        recs = [r for g in pool.map(make_sequence, tasks, chunksize=1) for r in g]
    DATA.write_text(json.dumps({"meta": {"purpose": "matroid consistency sequences"}, "records": recs}) + "\n")
    return recs


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--threads", type=int, default=8)
    args = p.parse_args()
    import matplotlib
    import torch
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from analysis.cache_logits import MODELS
    from scripts.diag_common import checkpoints, logits
    torch.set_num_threads(args.threads)
    recs = json.loads(DATA.read_text())["records"] if DATA.exists() else build()
    seqs = collections.defaultdict(list)
    for i, r in enumerate(recs):
        seqs[r["seq"]].append(i)
    cache = D / "logits" / "matroid_sequences.json"
    probs = json.loads(cache.read_text()) if cache.exists() else {}
    for name, (run, rounds) in MODELS.items():
        if name in probs:
            continue
        per = []
        for i, m in checkpoints(run):
            if rounds is not None:
                m.rounds = rounds[i]
            lg = logits(m, recs)
            per.append(torch.softmax(lg, -1)[:, 1].tolist())
        if per:
            probs[name] = per
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(probs))
        print(name, "done", flush=True)
    fams = sorted({r["family"] for r in recs})
    L = ["# Matroid consistency on nested edge sequences\n",
         "Truth is monotone (closure). Per sequence and seed: violation = the prediction goes redundant -> independent at "
         "least once; premature = predicts redundant at some k < k*; late = predicts independent at some k >= k*; "
         "offset = (first k predicted redundant) - k*, divided by sequence length; jump@k* = the largest increase of "
         "P(redundant) along the sequence happens exactly at k*. 95% CI: bootstrap over sequences and seeds.\n"]
    summary = {}
    fig, axes = plt.subplots(1, len(fams), figsize=(4.2 * len(fams), 3.6), sharey=True)
    for fi, fam in enumerate(fams):
        S = [s for s, idx in seqs.items() if recs[idx[0]]["family"] == fam]
        L += [f"\n## {fam} ({len(S)} sequences)\n",
              "| model | accuracy | violation | premature | late | offset | jump at k* |", "|---|---|---|---|---|---|---|"]
        for name, ps in probs.items():
            shape = (len(ps), len(S))
            met = collections.defaultdict(lambda shape=shape: np.full(shape, np.nan))
            curve = collections.defaultdict(list)
            for si, s in enumerate(S):
                idx = seqs[s]
                ks = recs[idx[0]]["kstar"]
                y = np.array([recs[i]["label"] for i in idx])
                for sd in range(len(ps)):
                    pr = np.array([ps[sd][i] for i in idx])
                    yhat = (pr > 0.5).astype(int)
                    met["accuracy"][sd, si] = np.mean(yhat == y)
                    met["violation"][sd, si] = float(np.any((yhat[:-1] == 1) & (yhat[1:] == 0)))
                    met["premature"][sd, si] = float(np.any(yhat[:ks] == 1)) if ks else np.nan
                    met["late"][sd, si] = float(np.any(yhat[ks:] == 0)) if ks is not None else np.nan
                    first = int(np.argmax(yhat)) if yhat.any() else len(yhat)
                    met["offset"][sd, si] = (first - ks) / len(yhat) if ks is not None else np.nan
                    met["jump at k*"][sd, si] = float(ks is not None and ks > 0 and int(np.argmax(np.diff(pr))) + 1 == ks)
                    for k, pv in enumerate(pr):
                        if ks is not None:
                            curve[k - ks].append(pv)
            cl = np.arange(len(S))
            cells = []
            for key in ("accuracy", "violation", "premature", "late", "offset", "jump at k*"):
                mval, lo, hi = cluster_boot(met[key], cl, B=1000)
                cells.append(f"{mval:.2f} [{lo:.2f}, {hi:.2f}]")
                summary[(fam, name, key)] = mval
            L.append(f"| {name} | " + " | ".join(cells) + " |")
            xs = sorted(k for k in curve if -15 <= k <= 15)
            axes[fi].plot(xs, [np.mean(curve[k]) for k in xs], label=name)
        axes[fi].axvline(0, color="gray", lw=0.8)
        axes[fi].set_title(fam)
        axes[fi].set_xlabel("steps relative to the true transition k*")
    axes[0].set_ylabel("mean P(redundant)")
    axes[-1].legend(fontsize=6)
    fig.tight_layout()
    (D / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(D / "figures/matroid_transition.png", dpi=150)
    (D / "matroid_sequences.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
