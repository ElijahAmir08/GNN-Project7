"""Discovery-pipeline datasets (every label checked by the exact oracle). Two independent seeds per set:
"discovery" (used to form hypotheses) and "confirm" (held back for confirmatory tests only).

A6 witness sets: fixed block size b, varying witness size. Block = (C - e) glued to a Laman body L at two vertices
  x, y (not endpoints of e); C is a composed circuit of chosen size, so the candidate e is redundant with a witness
  inside C - e. Partner (independent): delete an edge f of C and add one non-edge inside L, so n, m and b are equal
  within a pair; the partner is kept only if the oracle says e is independent. Grid: b in {24, 36, 48} x circuit size
  small / medium / large. Degree profiles are NOT matched (this set measures error vs complexity, not shortcuts).
A4 surface: matched counterexample pairs ("body" family: composed circuit + Laman body joined by two bars; one graph,
  a rigidly linked candidate and a candidate across the flexible join, identical shortcut features and degree
  counts in hop rings 0-2 around the candidate (2 rather than D4's 4 hops, so 64-vertex blocks still match; same rule
  at every size)), block size b in {12, 16, 24, 32, 48, 64}, then one attachment at a single vertex (1-sum, label unchanged)
  of size a in {0, 8, 16, 32, 64} and topology path / tree / cycle / dense (Laman). Original vertex ids preserved.

Usage: python -m analysis.build_sets --which a6 a4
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


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.build_hard_dataset import signature  # noqa: E402
from src.circuit_generator import degree_profile  # noqa: E402
from src.counterexample_generator import TYPES  # noqa: E402
from src.diagnostic_generator import compose_meta  # noqa: E402
from src.hard_generator import _features  # noqa: E402
from src.laman import random_laman_graph  # noqa: E402
from src.oracle import is_redundant  # noqa: E402

GEN = ROOT / "data_new/generated"
SEEDS = {"discovery": 101, "confirm": 202}


def circuit_of_size(rng, target, tries=200):
    """Composed circuit (chain of K4 / W4 / W5) with vertex count as close to target as possible (>= 4)."""
    best = None
    for _ in range(tries):
        comps, nv = [], 2
        while nv < target:
            t = TYPES[rng.randrange(3)]()
            comps.append(t)
            nv += t[0] - 2
        if not comps:
            comps = [TYPES[0]()]
        comp, _, cand = compose_meta(comps, "chain", rng)
        if best is None or abs(comp.n - target) < abs(best[0] - target):
            best = (comp.n, sorted(comp.edges), cand)
        if comp.n == target:
            break
    return best


def _record(n, E, cand, label, gid, extra):
    return {"graph_id": gid, "pair_id": gid.rsplit("_", 1)[0], "base_id": gid.rsplit("_", 1)[0], "num_nodes": n,
            "edges": [list(e) for e in sorted(E)], "candidate_edge": list(cand), "label": label,
            "circuit_edges": None, "certificates": None, "split": "test", **extra}


def a6_task(args):
    b, size_tag, idx, seed = args
    rng = random.Random(seed)
    frac = {"small": 0.0, "medium": 0.5, "large": 1.0}[size_tag]
    target_c = max(4, int(round(4 + frac * (b - 8))))
    for _ in range(40):
        nc, EC, e = circuit_of_size(rng, target_c)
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
        g_add = rng.choice(nonL)
        base_neg = (set(EC) - {e, f}) | EL | {g_add}
        if not (is_redundant(n, sorted(base_pos), e) and not is_redundant(n, sorted(base_neg), e)):
            continue
        gid = f"a6_b{b}_{size_tag}_{idx}"
        ex = {"family": "a6_witness", "block_target": b, "circuit_size": nc, "size_tag": size_tag}
        return [_record(n, base_neg, e, 0, f"{gid}_neg", ex), _record(n, base_pos, e, 1, f"{gid}_pos", ex)]
    return []


def body_block(rng, b):
    """Composed circuit + Laman body joined by two disjoint bars, total b vertices (circuit about half)."""
    nc, EC, _ = circuit_of_size(rng, max(4, b // 2))
    nl = b - nc
    if nl < 4:
        return None
    E = set(EC) | {(a + nc, c + nc) for a, c in random_laman_graph(nl, rng)}
    a1, a2 = rng.sample(range(nc), 2)
    b1, b2 = (z + nc for z in rng.sample(range(nl), 2))
    E |= {tuple(sorted((a1, b1))), tuple(sorted((a2, b2)))}
    return nc + nl, E


def matched_candidates(n, E, rng, scan=2500):
    non = [p for p in combinations(range(n), 2) if p not in E]
    rng.shuffle(non)
    by = collections.defaultdict(list)
    for p in non[:scan]:
        by[_features(n, set(E), p) + degree_profile(n, sorted(E), p, hops=2)].append(p)
    groups = [ps for ps in by.values() if len(ps) >= 2]
    rng.shuffle(groups)
    for ps in groups:
        lab = {p: int(is_redundant(n, sorted(E), p)) for p in ps}
        pos = [p for p in ps if lab[p]]
        neg = [p for p in ps if not lab[p]]
        if pos and neg:
            return rng.choice(neg), rng.choice(pos)
    return None


def attachment(kind, a, rng):
    if a == 0:
        return 0, []
    if kind == "path":
        return a + 1, [(i, i + 1) for i in range(a)]
    if kind == "tree":
        return a + 1, [(rng.randrange(w), w) for w in range(1, a + 1)]
    if kind == "cycle":
        return a, [(i, (i + 1) % a) for i in range(a)]
    return a + 1, random_laman_graph(a + 1, rng)  # dense (rigid) module


def a4_task(args):
    b, idx, seed = args
    rng = random.Random(seed)
    for _ in range(30):
        bb = body_block(rng, b)
        if bb is None:
            continue
        n, E = bb
        got = matched_candidates(n, E, rng)
        if got is None:
            continue
        neg, pos = got
        out = []
        for kind in ("none", "path", "tree", "cycle", "dense"):
            for a in ((0,) if kind == "none" else (8, 16, 32, 64)):
                mn, me = attachment(kind, a, rng)
                anchor = rng.randrange(n)
                pivot = 0
                mp = {pivot: anchor, **{w: n + w - 1 for w in range(1, mn)}}
                E2 = set(E) | {tuple(sorted((mp[x], mp[y]))) for x, y in me}
                n2 = n + max(mn - 1, 0)
                gid = f"a4_b{b}_{idx}_{kind}{a}"
                ex = {"family": "a4_surface", "block_target": b, "attach_kind": kind, "attach_size": a, "n_old": n,
                      "a4_base": f"a4_b{b}_{idx}"}
                for lab, c in ((0, neg), (1, pos)):
                    out.append(_record(n2, E2, c, lab, f"{gid}_{'pos' if lab else 'neg'}", ex))
        for r in out[:2] + out[-2:]:  # spot-check the 1-sum law on the smallest and largest variants
            assert int(is_redundant(r["num_nodes"], [tuple(e) for e in r["edges"]], tuple(r["candidate_edge"]))) == r["label"]
        return out
    return []


def build(which, split, per_cell, workers):
    base = SEEDS[split] * 1_000_003
    if which == "a6":
        tasks = [(b, s, i, base + 97 * j + i) for j, (b, s) in enumerate((b, s) for b in (24, 36, 48)
                                                                         for s in ("small", "medium", "large"))
                 for i in range(int(per_cell * 1.5))]
        fn = a6_task
    else:
        tasks = [(b, i, base + 131 * j + i) for j, b in enumerate((12, 16, 24, 32, 48, 64)) for i in range(int(per_cell * (1.5 if b < 48 else 4)))]
        fn = a4_task
    with Pool(workers) as pool:
        groups = pool.map(fn, tasks, chunksize=1)
    train = set()
    for f in ("mixed_masked_circ_train.json",):
        train |= {signature(r) for r in json.loads((GEN / f).read_text())["records"]}
    kept, per, seen = [], collections.Counter(), set()
    if split == "confirm":  # the confirm split shares no graph with the discovery split
        dpath = GEN / f"discovery_{which}_discovery.json"
        assert dpath.exists(), "build the discovery split first"
        seen |= {signature(r) for r in json.loads(dpath.read_text())["records"]}
    for t, g in zip(tasks, groups):
        key = t[:2] if which == "a6" else t[:1]
        if not g or per[key] >= per_cell:
            continue
        sigs = {signature(r) for r in g}
        if sigs & train or sigs & seen:
            continue
        seen |= sigs
        per[key] += 1
        kept += g
    assert all(r["label"] in (0, 1) for r in kept)
    path = GEN / f"discovery_{which}_{split}.json"
    path.write_text(json.dumps({"meta": {"purpose": f"discovery pipeline {which} ({split})", "cells": {str(k): v for k, v in per.items()}},
                                "records": kept}) + "\n")
    print(which, split, len(kept), "records", dict(per), flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--which", nargs="+", default=["a6", "a4"])
    p.add_argument("--splits", nargs="+", default=["discovery", "confirm"])
    p.add_argument("--per-cell", type=int, default=40)
    p.add_argument("--workers", type=int, default=24)
    args = p.parse_args()
    for w in args.which:
        for s in args.splits:
            build(w, s, args.per_cell if w == "a6" else max(args.per_cell // 2, 10), args.workers)


if __name__ == "__main__":
    main()
