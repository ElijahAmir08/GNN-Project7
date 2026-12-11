"""Experiment 13: self-certifying explanations from the E1+E3 hybrid (notes/self_certify_preregistration.md).

  python -m scripts.self_certify train-transitions   # independent transition seeds 0-2
  python -m scripts.self_certify gen                 # fresh confirmation graphs
  python -m scripts.self_certify evaluate
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import statistics
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import networkx as nx
import numpy as np
import torch
from networkx.algorithms.isomorphism import GraphMatcher
from torch.nn import functional as F  # noqa: F401

from analysis.pebble import PebbleGame, pebble_rank
from scripts.frozen_readout_data import bare_hash
from scripts.neural_closure import make_graph, minimal_witness
from scripts.neuralize import (
    LearnedGame,
    Transition,
    e3_examples,
    e3_loss,
    rollout_examples,
    strict_rows,
)
from scripts.rigidity_pebble_reach import Reach, input_state
from scripts.rigidity_trace_pilot import graph_inputs

ROOT = Path("results")
OUT = ROOT / "self_certify"


# ----------------------------------------------------------------------------------------------- transitions


def train_transitions():
    torch.set_num_threads(4)
    moves, accepts = e3_examples(strict_rows("train"))
    vm, va = e3_examples(strict_rows("validation"))
    out = {}
    for seed in range(3):
        torch.manual_seed(seed)
        rng = random.Random(seed)
        net = Transition(True)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-2)
        pm, pa = list(moves), list(accepts)
        for step in range(1, 401):
            if step in (200, 300):
                rm, ra = rollout_examples(net, strict_rows("train"))
                pm += rm
                pa += ra
            loss = e3_loss(net, rng.sample(pm, min(128, len(pm))), rng.sample(pa, min(128, len(pa))))
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            out[seed] = float(e3_loss(net, vm[:300], va[:300]))
        torch.save(net.state_dict(), OUT / f"transition_s{seed}.pt")
        print("transition seed", seed, "val loss", out[seed], flush=True)
    (OUT / "transitions.json").write_text(json.dumps(out, indent=1))


# ----------------------------------------------------------------------------------------------- fresh data


def gen():
    from scripts.rigidity_radar_pilot import suites

    seen = {bare_hash(r["num_nodes"], r["edges"]) for rows in suites().values() for r in rows}
    for split in ("train", "val", "fresh", "big"):
        for g in torch.load(ROOT / "neural_closure" / f"{split}.pt", weights_only=False):
            seen.add(bare_hash(g["n"], g["edges"]))
    for r in strict_rows("train") + strict_rows("validation") + strict_rows("confirmation"):
        seen.add(bare_hash(r["num_nodes"], r["edges"]))
    jobs = [("test", f, s, f"sc13-{f}-{s}-{i}", False) for f in ("lattice", "geometric", "braced_grid")
            for s in (16, 32, 64) for i in range(30)]
    jobs += [("test", f, s, f"sc13-{f}-{s}-{i}", False) for f in ("laman_perturbed", "glued", "sparse_random")
             for s in (32, 48, 64) for i in range(30)]
    graphs = []
    with ProcessPoolExecutor(64) as pool:
        for g in pool.map(make_graph, jobs, chunksize=2):
            h = bare_hash(g["n"], g["edges"])
            if h in seen:
                continue
            seen.add(h)
            graphs.append(g)
    torch.save(graphs, OUT / "fresh_confirm.pt")
    print("fresh confirmation graphs", len(graphs), "pairs", sum(len(g["pairs"]) for g in graphs), flush=True)


# ----------------------------------------------------------------------------------------------- hybrid with recording


class CertGame(LearnedGame):
    """E1 reachability search + learned transitions; records the predicted reachable set of failed searches."""

    def __init__(self, n, reach, net, hops=None):
        super().__init__(n, None, net, "rounded")
        self.reach, self.hops = reach, hops
        self.last_fail = {}
        self.illegal_steps = 0

    def predicted_path(self, root, blocked):
        adj, source, goal = input_state(self, root, blocked)
        with torch.no_grad():
            pred = self.reach(adj[None], source[None], goal[None], self.hops or (self.n - 1))[0]
        reach_set = set((pred[1:] > 0.5).any(0).nonzero().flatten().tolist()) | {root}
        possible = ((pred > 0.5) & goal.bool()).nonzero()
        if not len(possible):
            return None, reach_set
        step, vertex = possible[0].tolist()
        path = [vertex]
        for depth in range(step - 1, -1, -1):
            if vertex == root:
                break
            conf = pred[depth].masked_fill(~adj[:, vertex].bool(), -1.0)
            if conf.max() < 0.5:
                return None, reach_set
            vertex = int(conf.argmax())
            path.append(vertex)
        if vertex != root or len(set(path)) != len(path):
            return None, reach_set
        return path[::-1], reach_set

    def _find(self, root, blocked):
        b = next(iter(blocked))
        path, reach_set = self.predicted_path(root, b)
        if path is None:
            self.last_fail[root] = reach_set
            return False
        self.search = lambda *_: path  # LearnedGame applies the learned transition to this path
        ok = super()._find(root, blocked)
        self.last_fail = {}
        self.illegal_steps += int(not legal(self))
        return ok

    def insert(self, u, v):
        ok = super().insert(u, v)
        if ok:
            self.illegal_steps += int(not legal(self))
        return ok


def legal(game):
    if any((not isinstance(p, int)) or p < 0 for p in game.peb):
        return False
    if any(p + len(o) != 2 for p, o in zip(game.peb, game.out, strict=True)):
        return False
    oriented = [(a, b) for a in range(game.n) for b in game.out[a]]
    und = {tuple(sorted(e)) for e in oriented}
    return len(und) == len(oriented) and und == {tuple(sorted(e)) for e in game.accepted}


def load_models(seed):
    reach = Reach()
    reach.load_state_dict(torch.load(ROOT / f"rigidity_pebble_reach_{seed}.pt", weights_only=True))
    net = Transition(True)
    net.load_state_dict(torch.load(OUT / f"transition_s{seed}.pt", weights_only=True))
    return reach.eval(), net.eval()


def build(n, edges, reach, net, hops=None):
    g = CertGame(n, reach, net, hops)
    for e in edges:
        g.insert(*e)
    return g


def decide(base, u, v):
    g = copy.deepcopy(base)
    g.last_fail = {}
    redundant = not g.insert(u, v)
    return redundant, g


def hybrid_redundant(n, edges, q, reach, net, hops=None):
    return decide(build(n, edges, reach, net, hops), *q)[0]


def exact_redundant(n, edges, q):
    g = PebbleGame(n)
    for e in edges:
        g.insert(*e)
    return not g.gather(*q)


def region_certificate(g, u, v):
    R = {u, v} | g.last_fail.get(u, set()) | g.last_fail.get(v, set())
    is_legal = legal(g)
    closed = all(g.out[w] <= R for w in R)
    pebbles = (sum(g.peb[w] for w in R) == 3) and all(g.peb[w] == 0 for w in R - {u, v})
    cert = [tuple(sorted(e)) for e in g.accepted if e[0] in R and e[1] in R]
    count_ok = len(cert) == 2 * len(R) - 3
    return R, cert, {"legal": is_legal, "closed": closed, "pebbles": pebbles, "count": count_ok,
                     "pass": is_legal and closed and pebbles and count_ok}


def model_minimize(n, cert, q, reach, net, rng):
    w = list(cert)
    for e in rng.sample(cert, len(cert)):
        trial = [x for x in w if x != e]
        if hybrid_redundant(n, trial, q, reach, net):
            w = trial
    return w


def component(base, n, edges, u, v):
    es = {tuple(sorted(e)) for e in edges}

    def rigid_pair(a, b):
        if a == b or tuple(sorted((a, b))) in es:
            return True
        g = copy.deepcopy(base)
        return not g.gather(a, b)

    W = {u, v} | {w for w in range(n) if w not in (u, v) and rigid_pair(u, w) and rigid_pair(v, w)}
    return [e for e in es if e[0] in W and e[1] in W]


def automorphisms(n, edges, u, v, limit=50):
    G = nx.Graph()
    G.add_nodes_from(range(n))
    G.add_edges_from(edges)
    out = []
    for m in GraphMatcher(G, G).isomorphisms_iter():
        if {m[u], m[v]} == {u, v} and any(m[i] != i for i in range(n)):
            out.append(m)
            if len(out) >= limit:
                break
    return out


# ----------------------------------------------------------------------------------------------- evaluation


def timed(fn, *a):
    t = time.perf_counter()
    r = fn(*a)
    return r, time.perf_counter() - t


def query_job(job):
    seed, name, rows, hops, deep = job
    torch.set_num_threads(1)
    reach, net = load_models(seed)
    rng = random.Random(seed)
    out, cache = [], {}
    for r in rows:
        n, edges, q = graph_inputs(r)
        key = (n, tuple(sorted(edges)))
        if key not in cache:
            cache = {key: build(n, edges, reach, net, hops)}
        base = cache[key]
        (red, g), t_dec = timed(decide, base, *q)
        rec = {"label": int(r["label"]), "pred": int(red), "t_decision": t_dec, "illegal_steps": g.illegal_steps,
               "n_edges": len(edges)}
        if red:
            (R, cert, chk), t_ext = timed(region_certificate, g, *q)
            rec.update(t_extract_and_check=t_ext, region_size=len(R), cert_size=len(cert), **{"chk_" + k: v for k, v in chk.items()})
            t = time.perf_counter()
            rec["oracle_valid"] = bool(exact_redundant(n, cert, q))
            rec["oracle_independent"] = pebble_rank(n, cert)[0] == len(cert)
            rec["t_oracle"] = time.perf_counter() - t
            if deep and r["label"]:
                mw = len(minimal_witness(n, edges, q, random.Random(0)))
                rec["min_witness"] = mw
                (bmin, t_min) = timed(model_minimize, n, cert, q, reach, net, rng)
                rec.update(b_size=len(bmin), t_minimize=t_min, b_oracle_valid=bool(exact_redundant(n, bmin, q)),
                           b_is_minimal=all(not exact_redundant(n, [x for x in bmin if x != e], q) for e in bmin))
                comp, t_comp = timed(component, base, n, edges, *q)
                rec.update(c_size=len(comp), t_component=t_comp, c_oracle_valid=bool(exact_redundant(n, comp, q)))
                rec["suff_a"] = bool(hybrid_redundant(n, cert, q, reach, net))
                rest = [e for e in edges if tuple(sorted(e)) not in set(cert)]
                rec["comp_a_flips"] = not hybrid_redundant(n, rest, q, reach, net)
                if name == "symmetric":
                    autos = automorphisms(n, edges, *q)
                    rec["n_autos"] = len(autos)
                    for tag, ex in (("a", cert), ("b", bmin), ("c", comp)):
                        s = {tuple(sorted(e)) for e in ex}
                        rec[f"sym_{tag}"] = all({tuple(sorted((m[a], m[b]))) for a, b in s} == s for m in autos)
        out.append(rec)
    return seed, name, hops, out


def evaluate(workers):
    from scripts.rigidity_radar_pilot import suites

    tests = suites()
    hard = tests["hard_eval"]
    sets = {
        "strict32": [r for r in strict_rows("confirmation") if r["num_nodes"] == 32],
        "strict48": [r for r in strict_rows("confirmation") if r["num_nodes"] == 48],
        "long": tests["long"],
        "d4": tests["d4"],
        "symmetric": [r for r in hard if r["family"] == "symmetric"],
    }
    for g in torch.load(OUT / "fresh_confirm.pt", weights_only=False):
        cell = f"fresh:{g['family']}@{g['key'].split('-')[2]}"
        for k, (a, b) in enumerate(g["pairs"]):
            for cand, lab in ((a, 1), (b, 0)):
                sets.setdefault(cell, []).append({"num_nodes": g["n"], "edges": [list(e) for e in sorted(g["edges"])],
                                                  "candidate_edge": list(cand), "label": lab,
                                                  "pair_id": f"{g['key']}-{k}"})
    jobs = []
    for seed in range(3):
        for name, rows in sets.items():
            deep = name in ("strict32", "strict48", "long", "symmetric") or name.endswith("@16") or name.endswith("@32")
            for i in range(0, len(rows), 20):
                jobs.append((seed, name, rows[i : i + 20], None, deep))
                if seed == 0:
                    jobs.append((seed, name, rows[i : i + 20], 2, False))  # degraded search, error detection
    jobs.sort(key=lambda j: (not j[4], -max(r["num_nodes"] for r in j[2])))
    res = {}
    with ProcessPoolExecutor(workers) as pool:
        for seed, name, hops, out in pool.map(query_job, jobs):
            res.setdefault(f"{'full' if hops is None else 'degraded'}|{seed}|{name}", []).extend(out)
    (OUT / "records.json").write_text(json.dumps(res))
    summarize(res)


def summarize(res):
    def med(xs):
        return float(statistics.median(xs)) if xs else None

    summary = {}
    for key, recs in res.items():
        kind, seed, name = key.split("|")
        red = [r for r in recs if r["pred"]]
        truly = [r for r in red if r["label"]]
        false = [r for r in red if not r["label"]]
        s = {
            "queries": len(recs),
            "accuracy": float(np.mean([r["pred"] == r["label"] for r in recs])),
            "false_redundant": len(false), "false_independent": sum(1 for r in recs if r["label"] and not r["pred"]),
            "illegal_steps": sum(r["illegal_steps"] for r in recs),
            "redundant_answers": len(red),
            "check_pass_rate": float(np.mean([r["chk_pass"] for r in red])) if red else None,
            "check_pass_true": float(np.mean([r["chk_pass"] for r in truly])) if truly else None,
            "false_redundant_flagged": float(np.mean([not r["chk_pass"] for r in false])) if false else None,
            "oracle_valid_given_pass": float(np.mean([r["oracle_valid"] for r in red if r["chk_pass"]])) if any(r["chk_pass"] for r in red) else None,
            "oracle_independent_given_pass": float(np.mean([r["oracle_independent"] for r in red if r["chk_pass"]])) if any(r["chk_pass"] for r in red) else None,
            "cert_fraction_of_bars": med([r["cert_size"] / max(1, r["n_edges"]) for r in red]),
            "t_decision": med([r["t_decision"] for r in recs]),
            "t_extract_and_check": med([r["t_extract_and_check"] for r in red]),
            "t_oracle": med([r["t_oracle"] for r in red]),
        }
        deep = [r for r in truly if "min_witness" in r]
        if deep:
            s.update(
                a_size_over_min=med([r["cert_size"] / r["min_witness"] for r in deep]),
                b_size_over_min=med([r["b_size"] / r["min_witness"] for r in deep]),
                c_size_over_min=med([r["c_size"] / r["min_witness"] for r in deep]),
                b_valid=float(np.mean([r["b_oracle_valid"] for r in deep])),
                b_minimal=float(np.mean([r["b_is_minimal"] for r in deep])),
                c_valid=float(np.mean([r["c_oracle_valid"] for r in deep])),
                sufficiency_a=float(np.mean([r["suff_a"] for r in deep])),
                comprehensiveness_a=float(np.mean([r["comp_a_flips"] for r in deep])),
                t_minimize=med([r["t_minimize"] for r in deep]),
                t_component=med([r["t_component"] for r in deep]),
            )
            sym = [r for r in deep if r.get("n_autos")]
            if sym:
                s.update(sym_queries=len(sym), **{f"sym_{t}": float(np.mean([r[f"sym_{t}"] for r in sym])) for t in "abc"})
        summary[key] = s
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("train-transitions", "gen", "evaluate"))
    p.add_argument("--workers", type=int, default=96)
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    {"train-transitions": train_transitions, "gen": gen}.get(a.cmd, lambda: evaluate(a.workers))()


if __name__ == "__main__":
    main()
