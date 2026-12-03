"""A14: certificate size x irrelevant context factorial (pre-registered Dec 3).

New set (seed 303): A6 construction at fixed block size b in {24, 36, 48}, certificate small / large (40 pairs per
cell), then the same base pair with one 1-sum tree attachment of a in {0, 16, 64} vertices at a random vertex (label
unchanged). Disjoint by signature from training and the discovery A6 set (the confirm splits are not read).
Models: MPNN, GIN, A', F, localized MPNN C, BN-C (rounds as in the discovery cache). Primary metric: margin AUROC per
cell; secondary: pair accuracy. Interaction = [AUROC(a=0) - AUROC(a=64)] at large certificate minus the same at small,
mean over b; 95% CI by bootstrap over base pairs (within cells) and seeds.

Usage: python -m analysis.A14_factorial
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import collections  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import sys  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.build_sets import a6_task, attachment  # noqa: E402
from analysis.cache_logits import MODELS as ALL_MODELS  # noqa: E402
from scripts.build_hard_dataset import signature  # noqa: E402
from scripts.diag_common import auroc, checkpoints, logits, records  # noqa: E402
from src.oracle import is_redundant  # noqa: E402

DATA = ROOT / "data_new/generated/a14_factorial.json"
OUT = ROOT / "results/discovery/A14_factorial.md"
MODELS = {k: v for k, v in ALL_MODELS.items() if k != "recurrent MPNN"}
BS, CERTS, ATT = (24, 36, 48), ("small", "large"), (0, 16, 64)


def task(args):
    b, tag, idx, seed = args
    pair = a6_task((b, tag, idx, seed))
    if not pair:
        return []
    rng = random.Random(seed + 7)
    out = []
    for a in ATT:
        mn, me = attachment("tree", a, rng)
        n = pair[0]["num_nodes"]
        anchor = rng.randrange(n)
        mp = {0: anchor, **{w: n + w - 1 for w in range(1, mn)}}
        add = {tuple(sorted((mp[x], mp[y]))) for x, y in me}
        for r in pair:
            E = {tuple(e) for e in r["edges"]} | add
            out.append(dict(r, graph_id=f"a14_{r['graph_id'][3:]}_a{a}", pair_id=f"a14_{r['pair_id'][3:]}_a{a}",
                            base_id=f"a14_{r['pair_id'][3:]}", num_nodes=n + max(mn - 1, 0),
                            edges=[list(e) for e in sorted(E)], attach_size=a, cert_tag=tag, family="a14_factorial"))
    for r in out[-2:]:  # 1-sum law spot check on the largest attachment
        assert int(is_redundant(r["num_nodes"], [tuple(e) for e in r["edges"]], tuple(r["candidate_edge"]))) == r["label"]
    return out


def build(per=40):
    if DATA.exists():
        return json.loads(DATA.read_text())["records"]
    base = 303 * 1_000_003
    tasks = [(b, t, i, base + 97 * j + i) for j, (b, t) in enumerate((b, t) for b in BS for t in CERTS)
             for i in range(int(per * 1.6))]
    with Pool(64) as pool:
        groups = pool.map(task, tasks, chunksize=1)
    ban = {signature(r) for r in records("mixed_masked_circ_train.json")}
    ban |= {signature(r) for r in records("discovery_a6_discovery.json")}
    kept, cnt = [], collections.Counter()
    for t, g in zip(tasks, groups):
        if not g or cnt[t[:2]] >= per or {signature(r) for r in g} & ban:
            continue
        cnt[t[:2]] += 1
        kept += g
    DATA.write_text(json.dumps({"meta": {"cells": {str(k): v for k, v in cnt.items()}}, "records": kept}) + "\n")
    print("built", len(kept), dict(cnt), flush=True)
    return kept


def pair_acc_cell(recs, pred):
    by = collections.defaultdict(list)
    for r, p in zip(recs, pred):
        by[r["pair_id"]].append(p == r["label"])
    return float(np.mean([all(v) for v in by.values()]))


def main() -> None:
    torch.set_num_threads(8)
    recs = build()
    cells = {(b, t, a): [i for i, r in enumerate(recs) if r["block_target"] == b and r["cert_tag"] == t
                         and r["attach_size"] == a] for b in BS for t in CERTS for a in ATT}
    y = np.array([r["label"] for r in recs])
    base = np.array([r["base_id"] for r in recs])
    lines = ["# A14: certificate size x irrelevant context (factorial; mean over seeds)", "",
             f"{len(recs)} records; 40 base pairs per (block, certificate) cell, each under a = 0 / 16 / 64 attached "
             "tree vertices. Cells: margin AUROC (pair accuracy).", ""]
    summary = []
    for name, (run, rounds) in MODELS.items():
        M = []
        for i, m in checkpoints(run):
            if rounds is not None:
                m.rounds = rounds[i]
            L = logits(m, recs)
            M.append((L[:, 1] - L[:, 0]).clamp(-1e4, 1e4).numpy())
        M = np.array(M)
        if not len(M):
            continue
        hdr = "| block | certificate | " + " | ".join(f"a={a}" for a in ATT) + " |"
        lines += [f"## {name}", "", hdr, "|---|---|" + "---|" * len(ATT)]
        for b in BS:
            for t in CERTS:
                cs = []
                for a in ATT:
                    ix = cells[(b, t, a)]
                    au = np.mean([auroc(M[s, ix], y[ix]) for s in range(len(M))])
                    pa = np.mean([pair_acc_cell([recs[i] for i in ix], (M[s, ix] > 0).astype(int)) for s in range(len(M))])
                    cs.append(f"{au:.2f} ({pa:.2f})")
                lines.append(f"| {b} | {t} | " + " | ".join(cs) + " |")

        def inter(Ms, pick):
            v = []
            for b in BS:
                d = {}
                for t in CERTS:
                    au = {a: np.mean([auroc(Ms[s][pick[(b, t, a)]], y[pick[(b, t, a)]]) for s in range(len(Ms))])
                          for a in (0, 64)}
                    d[t] = au[0] - au[64]
                v.append(d["large"] - d["small"])
            return float(np.mean(v))

        obs = inter(M, cells)
        rng = np.random.default_rng(0)
        boots = []
        for _ in range(500):
            Ms = M[rng.integers(0, len(M), len(M))]
            pick = {}
            for (b, t) in [(b, t) for b in BS for t in CERTS]:
                ids = sorted(set(base[cells[(b, t, 0)]]))
                chosen = rng.choice(ids, len(ids))
                for a in ATT:
                    by = collections.defaultdict(list)
                    for i in cells[(b, t, a)]:
                        by[base[i]].append(i)
                    pick[(b, t, a)] = np.array([i for c in chosen for i in by[c]])
            boots.append(inter(Ms, pick))
        lo, hi = np.percentile(boots, [2.5, 97.5])
        summary.append((name, obs, lo, hi))
        lines += ["", f"Interaction (large - small certificate, AUROC drop a=0 -> 64, mean over b): {obs:+.3f} "
                  f"[{lo:+.3f}, {hi:+.3f}]", ""]
        print(name, obs, lo, hi, flush=True)
    lines += ["## H-A14 decision", "", "| model | interaction | 95% CI | verdict (F primary: >= 0.05, CI excludes 0) |",
              "|---|---|---|---|"]
    for name, obs, lo, hi in summary:
        v = "supported" if obs >= 0.05 and lo > 0 else ("not supported" if hi < 0.05 or lo <= 0 else "–")
        lines.append(f"| {name} | {obs:+.3f} | [{lo:+.3f}, {hi:+.3f}] | {v} |")
    OUT.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
