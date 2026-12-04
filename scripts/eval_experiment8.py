"""Experiment 8 evaluation (pre-registered Dec 3; see notes/preregistration.md).

Arms: A = e6F_pairstate (existing F), B = e8B_cert (certificate counterfactual loss), C = e8C_rank (rank-increment
head); D = e8D (if trained). Evaluation rounds 10 for every arm (F's Experiment 6 choice; the config default for B / C;
nothing re-selected). New sets (seed 404, oracle-labelled, disjoint from training by signature):
  G-in  A6 construction, composed K4 / W4 / W5 chain core, b in {24, 36, 48} x certificate small / medium / large,
        40 pairs per cell (n, m, block size equal within a pair).
  G-out the same with cores chained from random non-K4 / non-wheel circuits of 6-8 vertices.
Also D4, hard_eval test, D4L size bins, ctx40, blk40, and certificate sufficiency / necessity on truth-redundant
G-out and D4L records.

Usage: python scripts/eval_experiment8.py
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import collections  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import sys  # noqa: E402
from itertools import combinations  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.build_sets import _record, circuit_of_size  # noqa: E402
from scripts.build_cert_targets import greedy_certificate  # noqa: E402
from scripts.build_hard_dataset import signature  # noqa: E402
from scripts.diag_common import checkpoints, logits, ms, records  # noqa: E402
from scripts.train import cert_examples  # noqa: E402
from src.diagnostic_generator import compose_meta, random_circuit  # noqa: E402
from src.laman import random_laman_graph  # noqa: E402
from src.oracle import is_redundant  # noqa: E402

GEN = ROOT / "data_new/generated"
OUT = ROOT / "results/eval_experiment8.md"
ARMS = {"A: F": "e6F_pairstate", "B: F + certificate loss": "e8B_cert", "C: F + rank head": "e8C_rank",
        "D: F + both": "e8D_both"}
BS, TAGS = (24, 36, 48), ("small", "medium", "large")
_RC = None


def rc_cache(seed=404_404, k=240):
    global _RC
    if _RC is None:
        rng = random.Random(seed)
        _RC = [random_circuit(rng.randint(6, 8), rng) for _ in range(k)]
    return _RC


def circuit_out(rng, target, tries=200):
    """Chain of random non-K4 / non-wheel circuits (6-8 vertices) with vertex count close to target."""
    best = None
    for _ in range(tries):
        comps, nv = [], 2
        while nv < target or not comps:
            t = rng.choice(rc_cache())
            comps.append(t)
            nv += t[0] - 2
        comp, _, cand = compose_meta(comps, "chain", rng)
        if best is None or abs(comp.n - target) < abs(best[0] - target):
            best = (comp.n, sorted(comp.edges), cand)
        if comp.n == target:
            break
    return best


def grid_task(args):
    b, tag, idx, seed, fam = args
    rng = random.Random(seed)
    frac = {"small": 0.0, "medium": 0.5, "large": 1.0}[tag]
    target_c = max(4, int(round(4 + frac * (b - 8))))
    circ = circuit_of_size if fam == "in" else circuit_out
    for _ in range(40):
        nc, EC, e = circ(rng, target_c)
        nl = b - nc + 2
        if nl < 4:
            continue
        L = random_laman_graph(nl, rng)
        x, y = rng.sample([w for w in range(nc) if w not in e], 2)
        mp = {0: x, 1: y, **{i: nc + i - 2 for i in range(2, nl)}}
        EL = {tuple(sorted((mp[a], mp[b_]))) for a, b_ in L}
        n = nc + nl - 2
        base_pos = (set(EC) - {e}) | EL
        f = rng.choice([g for g in EC if g != e])
        nonL = [p for p in combinations(sorted({mp[i] for i in range(nl)}), 2) if p not in EL and p != tuple(sorted((x, y)))]
        if not nonL:
            continue
        base_neg = (set(EC) - {e, f}) | EL | {rng.choice(nonL)}
        if not (is_redundant(n, sorted(base_pos), e) and not is_redundant(n, sorted(base_neg), e)):
            continue
        gid = f"e8{fam}_b{b}_{tag}_{idx}"
        ex = {"family": f"e8_grid_{fam}", "block_target": b, "circuit_size": nc, "size_tag": tag}
        return [_record(n, base_neg, e, 0, f"{gid}_neg", ex), _record(n, base_pos, e, 1, f"{gid}_pos", ex)]
    return []


def build_grid(fam, per=40):
    path = GEN / f"e8_grid_{fam}.json"
    if path.exists():
        return json.loads(path.read_text())["records"]
    if fam == "out":
        rc_cache()
    base = 404 * 1_000_003 + (0 if fam == "in" else 500_000)
    tasks = [(b, t, i, base + 97 * j + i, fam) for j, (b, t) in enumerate((b, t) for b in BS for t in TAGS)
             for i in range(int(per * 1.6))]
    with Pool(64) as pool:
        groups = pool.map(grid_task, tasks, chunksize=1)
    ban = {signature(r) for r in records("mixed_masked_circ_train.json")}
    kept, cnt = [], collections.Counter()
    for t, g in zip(tasks, groups):
        if not g or cnt[t[:2]] >= per or {signature(r) for r in g} & ban:
            continue
        cnt[t[:2]] += 1
        kept += g
    path.write_text(json.dumps({"meta": {"cells": {str(k): v for k, v in cnt.items()}}, "records": kept}) + "\n")
    print("grid", fam, len(kept), dict(cnt), flush=True)
    return kept


def pair_acc(recs, pred):
    by = collections.defaultdict(list)
    for r, p in zip(recs, pred):
        by[r["pair_id"]].append(p == r["label"])
    return float(np.mean([all(v) for v in by.values()])) if by else float("nan")


def cert_task(r):
    return dict(r, cert_edges=[list(e) for e in greedy_certificate(r["num_nodes"], [tuple(e) for e in r["edges"]],
                                                                    tuple(r["candidate_edge"]))])


def margins(m, recs):
    L = logits(m, recs)
    return (L[:, 1] - L[:, 0]).clamp(-1e4, 1e4).numpy()


def main() -> None:
    torch.set_num_threads(8)
    gin, gout = build_grid("in"), build_grid("out")
    mech = records("mech_sets.json")
    fam = ("cx_body", "cx_twin", "cx_bodybar", "cx_ear")
    sets = {"G-in": gin, "G-out": gout, "D4": records("diag_counterexamples.json"),
            "hard_eval": records("hard_eval.json", "test"),
            **{f"D4L {b}": [r for r in mech if r["mech_family"] == f"D4L {b}" and r["intervention"] == "none"]
               for b in ("<=34", "35-50", "51+")},
            "ctx40": [r for r in mech if r["mech_family"] in fam and r["intervention"] == "ctx40"],
            "blk40": [r for r in mech if r["mech_family"] in fam and r["intervention"] == "blk40"]}
    red = [r for r in gout if r["label"] == 1] + [r for r in mech if r["mech_family"].startswith("D4L")
                                                   and r["intervention"] == "none" and r["label"] == 1]
    with Pool(64) as pool:
        red = pool.map(cert_task, red, chunksize=2)
    rng = random.Random(8)
    cert_pairs = [cert_examples(r, rng) for r in red]
    cert_full = [dict(graph_id=f"cf{i}", pair_id=f"cf{i}", num_nodes=int(a.num_nodes), label=1,
                      edges=a.edge_index[:, ::2].t().tolist(), candidate_edge=a.candidate[0].tolist(),
                      circuit_edges=None, certificates=None) for i, (a, _) in enumerate(cert_pairs)]
    cert_minus = [dict(graph_id=f"cm{i}", pair_id=f"cm{i}", num_nodes=int(b.num_nodes), label=0,
                       edges=b.edge_index[:, ::2].t().tolist(), candidate_edge=b.candidate[0].tolist(),
                       circuit_edges=None, certificates=None) for i, (_, b) in enumerate(cert_pairs)]
    res = {}
    for arm, run in ARMS.items():
        per_seed = collections.defaultdict(list)
        cells = collections.defaultdict(list)
        for _s, m in checkpoints(run):
            m.rounds = 10
            m.localize = False
            for name, rs in sets.items():
                pred = (margins(m, rs) > 0).astype(int)
                per_seed[(name, "acc")].append(float(np.mean(pred == np.array([r["label"] for r in rs]))))
                per_seed[(name, "pair")].append(pair_acc(rs, pred))
                if name.startswith("G-"):
                    for b in BS:
                        for t in TAGS:
                            ix = [i for i, r in enumerate(rs) if r["block_target"] == b and r["size_tag"] == t]
                            cells[(name, b, t)].append({rs[i]["pair_id"]: all(pred[j] == rs[j]["label"] for j in ix
                                                                          if rs[j]["pair_id"] == rs[i]["pair_id"])
                                                        for i in ix})
            per_seed[("cert", "sufficiency")].append(float(np.mean(margins(m, cert_full) > 0)))
            per_seed[("cert", "necessity")].append(float(np.mean(margins(m, cert_minus) < 0)))
        if per_seed:
            res[arm] = (per_seed, cells)
        print(arm, "done", flush=True)

    def degr(cells, name, rng_=None):
        """Mean over b of pair accuracy(small) - pair accuracy(large); bootstrap over pairs and seeds if rng_."""
        S = len(cells[(name, BS[0], "small")])
        seeds = rng_.integers(0, S, S) if rng_ is not None else range(S)
        out = []
        for b in BS:
            v = {}
            for t in ("small", "large"):
                ids = sorted(cells[(name, b, t)][0])
                pick = rng_.choice(ids, len(ids)) if rng_ is not None else ids
                v[t] = np.mean([np.mean([cells[(name, b, t)][s][p] for p in pick]) for s in seeds])
            out.append(v["small"] - v["large"])
        return float(np.mean(out))

    lines = ["# Experiment 8: mathematically motivated losses on F (mean ± std over seeds; eval rounds 10)", ""]
    arms = list(res)
    cols = [("G-in", "pair"), ("G-out", "pair"), ("D4", "pair"), ("hard_eval", "acc"), ("D4L <=34", "pair"),
            ("D4L 35-50", "pair"), ("D4L 51+", "pair"), ("ctx40", "pair"), ("blk40", "pair"),
            ("cert", "sufficiency"), ("cert", "necessity")]
    lines += ["| arm | seeds | " + " | ".join(f"{a} {b}" for a, b in cols) + " |", "|---|---|" + "---|" * len(cols)]
    for arm in arms:
        ps = res[arm][0]
        lines.append(f"| {arm} | {len(ps[('D4', 'pair')])} | " + " | ".join(ms(ps[c]) for c in cols) + " |")
    for name in ("G-in", "G-out"):
        lines += ["", f"## {name}: pair accuracy by block size and certificate size", "",
                  "| arm | " + " | ".join(f"b={b} {t}" for b in BS for t in TAGS) + " | degradation (small - large) |",
                  "|---|" + "---|" * (len(BS) * len(TAGS) + 1)]
        for arm in arms:
            cells = res[arm][1]
            vals = [np.mean([np.mean(list(d.values())) for d in cells[(name, b, t)]]) for b in BS for t in TAGS]
            lines.append(f"| {arm} | " + " | ".join(f"{v:.2f}" for v in vals) + f" | {degr(cells, name):+.2f} |")
    lines += ["", "## Criteria (vs A)", "",
              "| arm | 1 G-in degradation reduction [95% CI] | 2 D4 / hard_eval change | 3 G-out reduction, D4L 51+ change | "
              "4 ctx40 change | 5 cert suff / nec change | verdict |", "|---|---|---|---|---|---|---|"]
    A = res.get("A: F")
    for arm in arms[1:]:
        ps, cells = res[arm]
        pa, ca = A
        rng_ = np.random.default_rng(0)
        boots = [degr(ca, "G-in", rng_) - degr(cells, "G-in", rng_) for _ in range(1000)]
        red_in = degr(ca, "G-in") - degr(cells, "G-in")
        lo, hi = np.percentile(boots, [2.5, 97.5])
        red_out = degr(ca, "G-out") - degr(cells, "G-out")
        mean = lambda d, k: float(np.mean(d[k]))  # noqa: E731
        d4 = mean(ps, ("D4", "pair")) - mean(pa, ("D4", "pair"))
        he = mean(ps, ("hard_eval", "acc")) - mean(pa, ("hard_eval", "acc"))
        l51 = mean(ps, ("D4L 51+", "pair")) - mean(pa, ("D4L 51+", "pair"))
        cx = mean(ps, ("ctx40", "pair")) - mean(pa, ("ctx40", "pair"))
        cs = mean(ps, ("cert", "sufficiency")) - mean(pa, ("cert", "sufficiency"))
        cn = mean(ps, ("cert", "necessity")) - mean(pa, ("cert", "necessity"))
        c1 = red_in >= 0.10 and lo > 0
        c2 = d4 >= -0.03 and he >= -0.02  # "within" read as: not worse by more than the tolerance
        c3 = red_out >= 0.05 and l51 >= -0.02
        c4 = cx >= -0.05
        v = "convincing" if (c1 and c2 and c3 and c4) else ("promising" if (c1 and c2) else "neither")
        lines.append(f"| {arm} | {red_in:+.3f} [{lo:+.3f}, {hi:+.3f}] {'✓' if c1 else '✗'} | {d4:+.3f} / {he:+.3f} "
                     f"{'✓' if c2 else '✗'} | {red_out:+.3f}, {l51:+.3f} {'✓' if c3 else '✗'} | {cx:+.3f} {'✓' if c4 else '✗'} | "
                     f"{cs:+.3f} / {cn:+.3f} | {v} |")
    lines += ["", f"Certificate tests: {len(cert_full)} truth-redundant G-out + D4L records; sufficiency = s(C) > 0 on the "
              "certificate-only graph, necessity = s(C - f) < 0 (f random)."]
    OUT.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
