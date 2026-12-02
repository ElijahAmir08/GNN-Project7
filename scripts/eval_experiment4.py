"""Experiment 4 evaluation (see notes/preregistration.md).

All runs were trained on mixed_masked_circ_train. For recurrent models (pairstate,
recmpnn) the evaluation round count is chosen on that file's VALIDATION split from
--rounds; test sets are then evaluated once at the chosen count. A curve of deep-v2
accuracy over rounds is reported separately as an H2 diagnostic, never used for selection.

Reported per run (mean ± std over seeds, plus per-seed values for the key metric):
  v2 benchmark per shape and k in {6, 8, 10, 12}: individual and pair accuracy
  wheel/hinge pairs (k = 3..15, never trained on): pair accuracy, held-out k >= 7 separately
  stress sets: medium test, chains, ood_chain, ood_large, lattice
  training seconds per seed
  hierarchical bootstrap 95% CI (seeds and pairs resampled) for deep-chain and deep-tree
  pair accuracy difference vs --reference

Usage: python scripts/eval_experiment4.py --runs pairstate_circ recmpnn_circ exp3C_mpnn ... --reference exp3C_mpnn
"""

from __future__ import annotations

import argparse
import collections
import json
import statistics as st
import sys
from pathlib import Path

import numpy as np
import torch
from torch_geometric.loader import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import NUM_NODE_FEATURES, record_to_data  # noqa: E402
from src.models import model_from_config  # noqa: E402
from src.wl_family import pair_records  # noqa: E402

GEN = ROOT / "data_new/generated"


def recs_of(name, split=None, fam=None):
    rs = json.loads((GEN / name).read_text())["records"]
    return [r for r in rs if (split is None or r.get("split") == split) and (fam is None or r.get("family") == fam)]


@torch.no_grad()
def predict(model, datas, bs=64):
    out = []
    for b in DataLoader(datas, batch_size=bs):
        out += model(b.x, b.edge_index, b.batch, b.candidate).argmax(-1).tolist()
    return out


def load_model(ck_path):
    ck = torch.load(ck_path, weights_only=False)
    m = model_from_config(ck["config"], NUM_NODE_FEATURES)
    m.load_state_dict(ck["state_dict"])
    return m.eval()


def pair_correct(recs, pred):
    pairs = collections.defaultdict(dict)
    for i, r in enumerate(recs):
        pairs[r["pair_id"]][r["label"]] = i
    keys = sorted(pairs)
    return keys, np.array([pred[pairs[k][0]] == 0 and pred[pairs[k][1]] == 1 for k in keys], dtype=float)


def boot_diff(a, b, B=4000, seed=0):
    """a, b: arrays [seeds, pairs] of 0/1 pair correctness (same pair order). Resample seeds and pairs."""
    rng = np.random.default_rng(seed)
    n = a.shape[1]
    d = []
    for _ in range(B):
        sa = a[rng.integers(0, a.shape[0], a.shape[0])]
        sb = b[rng.integers(0, b.shape[0], b.shape[0])]
        idx = rng.integers(0, n, n)
        d.append(sa[:, idx].mean() - sb[:, idx].mean())
    return float(a.mean() - b.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--reference", default="exp3C_mpnn")
    p.add_argument("--rounds", type=int, nargs="+", default=[4, 6, 8, 10, 12, 16])
    p.add_argument("--out", type=Path, default=ROOT / "results/eval_experiment4.md")
    args = p.parse_args()
    torch.set_num_threads(32)

    val = recs_of("mixed_masked_circ_train.json", "val")
    bench = recs_of("circuit_bench_v2.json")
    wl = [r for k in range(3, 16) for r in pair_records(k)]
    stress = {"medium": recs_of("../../data/generated/edge_medium.json", "test"),
              "chains": recs_of("chain_matched_eval.json"),
              "ood_chain": recs_of("ood_suite.json", fam="ood_chain"),
              "ood_large": recs_of("ood_suite.json", fam="ood_large"),
              "lattice": recs_of("ood_suite.json", fam="lattice")}
    D = {"val": [record_to_data(r) for r in val], "bench": [record_to_data(r) for r in bench],
         "wl": [record_to_data(r) for r in wl], **{k: [record_to_data(r) for r in v] for k, v in stress.items()}}

    res = collections.defaultdict(lambda: collections.defaultdict(list))
    pairmat = collections.defaultdict(dict)  # run -> group -> list over seeds of pair-correct arrays
    chosen = collections.defaultdict(list)
    curves = collections.defaultdict(lambda: collections.defaultdict(list))
    for run in args.runs:
        for ck_path in sorted((ROOT / "results" / run).glob("seed*/model.pt")):
            m = load_model(ck_path)
            mt = json.loads((ck_path.parent / "metrics.json").read_text())
            res[run]["seconds"].append(mt.get("seconds", float("nan")))
            if hasattr(m, "rounds"):
                vacc = {}
                for rr in args.rounds:
                    m.rounds = rr
                    pv = predict(m, D["val"])
                    vacc[rr] = st.mean(int(a == r["label"]) for a, r in zip(pv, val))
                    # H2 diagnostic only: deep-chain pair accuracy at every round count
                    pb = predict(m, D["bench"])
                    deep = [i for i, r in enumerate(bench) if r["n_components"] >= 6 and "chain" in r["family"]]
                    _, pc = pair_correct([bench[i] for i in deep], [pb[i] for i in deep])
                    curves[run][rr].append(float(pc.mean()))
                m.rounds = max(vacc, key=lambda k: (vacc[k], -k))  # ties -> fewer rounds
                chosen[run].append(m.rounds)
            pb = predict(m, D["bench"])
            for shape in ("chain", "tree"):
                for k in (6, 8, 10, 12):
                    idx = [i for i, r in enumerate(bench) if r["n_components"] == k and shape in r["family"]]
                    sub = [bench[i] for i in idx]
                    pr = [pb[i] for i in idx]
                    res[run][(shape, k, "acc")].append(st.mean(int(a == r["label"]) for a, r in zip(pr, sub)))
                    _, pc = pair_correct(sub, pr)
                    res[run][(shape, k, "pair")].append(float(pc.mean()))
                idx = [i for i, r in enumerate(bench) if r["n_components"] >= 6 and shape in r["family"]]
                _, pc = pair_correct([bench[i] for i in idx], [pb[i] for i in idx])
                res[run][(shape, "deep", "pair")].append(float(pc.mean()))
                pairmat[run].setdefault(shape, []).append(pc)
            pw = predict(m, D["wl"])
            keys, pc = pair_correct(wl, pw)  # keys are sorted as strings ('wlfam10' < 'wlfam3'): map k by key
            k_of = {r["pair_id"]: r["k"] for r in wl}
            kk = [k_of[key] for key in keys]
            res[run]["wl all"].append(float(pc.mean()))
            res[run]["wl heldout"].append(float(np.mean([c for c, k in zip(pc, kk) if k >= 7])))
            res[run]["wl seed detail"].append("".join("Y" if c else "n" for _, c in sorted(zip(kk, pc))))
            for name, rs in stress.items():
                ps = predict(m, D[name])
                res[run][name].append(st.mean(int(a == r["label"]) for a, r in zip(ps, rs)))

    def c(run, key, digits=2):
        v = res[run].get(key, [])
        return f"{st.mean(v):.{digits}f}±{st.pstdev(v):.{digits}f}" if v else "–"

    L = ["# Experiment 4: recurrent pair-state reasoner vs same-data baselines\n",
         "All runs trained on mixed_masked_circ_train. Recurrent models evaluated at the round count chosen on "
         "validation (per seed). Mean ± std over seeds; test sets evaluated once.\n",
         "## Summary across graph families\n",
         "| run | rounds (val-chosen) | deep chain pair | deep tree pair | wheel/hinge held-out pair | medium | chains | ood_chain | ood_large | lattice | train s/seed |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for run in args.runs:
        rn = ",".join(map(str, chosen[run])) if chosen[run] else "–"
        L.append(f"| {run} | {rn} | {c(run, ('chain', 'deep', 'pair'))} | {c(run, ('tree', 'deep', 'pair'))} | "
                 f"{c(run, 'wl heldout')} | " + " | ".join(c(run, g) for g in ("medium", "chains", "ood_chain", "ood_large", "lattice"))
                 + f" | {c(run, 'seconds', 0)} |")
    for shape in ("chain", "tree"):
        L += [f"\n## v2 {shape}s by components k: individual / pair accuracy\n",
              "| run | k=6 | k=8 | k=10 | k=12 |", "|---|---|---|---|---|"]
        for run in args.runs:
            L.append(f"| {run} | " + " | ".join(f"{c(run, (shape, k, 'acc'))} / {c(run, (shape, k, 'pair'))}" for k in (6, 8, 10, 12)) + " |")
    L += [f"\n## Bootstrap 95% CI of deep pair-accuracy difference vs {args.reference} (seeds and pairs resampled)\n",
          "| run | deep chain diff [CI] | deep tree diff [CI] | per-seed deep chain pair |", "|---|---|---|---|"]
    for run in args.runs:
        if run == args.reference or args.reference not in pairmat:
            continue
        cells = []
        for shape in ("chain", "tree"):
            a, b = np.stack(pairmat[run][shape]), np.stack(pairmat[args.reference][shape])
            dm, lo, hi = boot_diff(a, b)
            cells.append(f"{dm:+.2f} [{lo:+.2f}, {hi:+.2f}]")
        per_seed = ", ".join(f"{v:.2f}" for v in res[run][("chain", "deep", "pair")])
        L.append(f"| {run} | {cells[0]} | {cells[1]} | {per_seed} |")
    L += ["\n## Wheel/hinge pairs (never trained on): pair accuracy, and per-seed pattern over k = 3..15\n",
          "| run | all k | held-out k>=7 | per seed (Y = pair correct), k = 3..15 |", "|---|---|---|---|"]
    for run in args.runs:
        L.append(f"| {run} | {c(run, 'wl all')} | {c(run, 'wl heldout')} | {' '.join(res[run]['wl seed detail'])} |")
    if curves:
        L += ["\n## H2 diagnostic (NOT used for selection): deep-chain pair accuracy by rounds\n",
              "| run | " + " | ".join(f"r={r}" for r in args.rounds) + " |", "|---|" + "---|" * len(args.rounds)]
        for run, d in curves.items():
            L.append(f"| {run} | " + " | ".join(f"{st.mean(d[r]):.2f}" for r in args.rounds) + " |")
    text = "\n".join(L) + "\n"
    args.out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
