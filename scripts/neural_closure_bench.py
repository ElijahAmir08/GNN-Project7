"""Experiment 11 cost benchmark: CPU latency, batched throughput, peak memory and preprocessing cost.

Each (method, size, threads) cell runs in a fresh subprocess so peak RSS is attributable. No GPU is available on this
machine, so GPU latency is not measured. Writes results/neural_closure/bench.json.

  python -m scripts.neural_closure_bench            # run every cell
  python -m scripts.neural_closure_bench --cell ... # one cell (used internally)
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import resource
import statistics
import subprocess
import sys
import time

import numpy as np
import torch

from scripts.neural_closure import OUT, bare_collate, exact_closure, game_of, load, non_edges

SIZES = (16, 32, 64, 128)
METHODS = ("exact", "closure_net", "MPNN (exp3C)", "pair-state (A')", "pair-state + padding (F)", "RSP-Net",
           "pebble GNN")


def graphs_at(size, k=16):
    gs = [g for g in torch.load(OUT / "fresh.pt", weights_only=False) if g["key"].split("-")[3] == str(size)]
    random.Random(size).shuffle(gs)
    return gs[:k]


def rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def timed(fn, reps):
    fn()  # warm-up
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t)
    return statistics.median(ts)


def records_for(g, k, rng):
    ne = non_edges(g["n"], g["edges"])
    return [{"num_nodes": g["n"], "edges": [list(e) for e in sorted(g["edges"])], "candidate_edge": list(c),
             "label": 0, "graph_id": f"{g['key']}-{i}", "pair_id": i} for i, c in enumerate(rng.sample(ne, min(k, len(ne))))]


def cell(method, size, threads, arm, seed):
    torch.set_num_threads(threads)
    rng = random.Random(0)
    gs = graphs_at(size)
    n_ne = float(np.mean([len(non_edges(g["n"], g["edges"])) for g in gs]))
    out = {"method": method, "size": size, "threads": threads, "graphs": len(gs), "mean_missing_pairs": n_ne}
    base = rss_mb()
    if method == "exact":
        build = [timed(lambda g=g: game_of(g["n"], g["edges"]), 3) for g in gs]
        query, allp = [], []
        for g in gs:
            game = game_of(g["n"], g["edges"])
            qs = rng.sample(non_edges(g["n"], g["edges"]), min(20, len(non_edges(g["n"], g["edges"]))))
            query.append(timed(lambda game=game, qs=qs: [game.gather(*q) for q in qs], 3) / len(qs))
            allp.append(timed(lambda g=g: exact_closure(g["n"], g["edges"]), 1))
        out.update(preprocess_s=0.0, single_query_s=float(np.median(build) + np.median(query)),
                   reused_state_query_s=float(np.median(query)), all_pairs_s=float(np.median(allp)))
        out["all_pairs_queries_per_s"] = n_ne / out["all_pairs_s"]
        out["single_query_per_s"] = 1 / out["single_query_s"]
    elif method == "closure_net":
        model, ck = load(arm, seed)
        rounds = ck["rounds"]
        chunk = 16 if size >= 64 else None
        out["rounds"] = rounds
        out["preprocess_s"] = float(np.median([timed(lambda g=g: bare_collate([g]), 5) for g in gs]))
        with torch.no_grad():
            lat = [timed(lambda g=g: model.closure(model.encode(**bare_collate([g]), rounds=rounds, chunk=chunk)[0]),
                         3) for g in gs[:6]]
            out["single_query_s"] = out["all_pairs_s"] = float(np.median(lat))
            bs = 16 if size <= 64 else 4
            batch = bare_collate(gs[:bs])
            t = timed(lambda: model.closure(model.encode(batch["adj"], batch["mask"], rounds, chunk)[0]), 2)
        out["batch"] = bs
        out["batched_graphs_per_s"] = bs / t
        out["all_pairs_queries_per_s"] = bs * n_ne / t
        out["single_query_per_s"] = 1 / out["single_query_s"]
    elif method == "pebble GNN":
        from scripts.rigidity_pebble_reach import NeuralDecodeGame, Reach

        model = Reach()
        model.load_state_dict(torch.load("results/rigidity_pebble_reach_0.pt", weights_only=True))
        model.eval()
        per_q, build = [], []
        with torch.no_grad():
            for g in gs[: 4 if size <= 64 else 2]:
                t = time.perf_counter()
                game = NeuralDecodeGame(g["n"], model)
                for e in g["edges"]:
                    game.insert(*e)
                build.append(time.perf_counter() - t)
                qs = rng.sample(non_edges(g["n"], g["edges"]), 3)
                t = time.perf_counter()
                for q in qs:
                    copy.deepcopy(game).insert(*q)
                per_q.append((time.perf_counter() - t) / 3)
        out.update(preprocess_s=0.0, single_query_s=float(np.median(build) + np.median(per_q)),
                   reused_state_query_s=float(np.median(per_q)))
        out["all_pairs_s"] = float(np.median(build) + n_ne * np.median(per_q))
        out["all_pairs_queries_per_s"] = n_ne / out["all_pairs_s"]
        out["single_query_per_s"] = 1 / out["single_query_s"]
    else:
        recs = [r for g in gs for r in records_for(g, 4, rng)]
        if method == "RSP-Net":
            from scripts.neural_closure_baselines import rsp_model
            from scripts.rigidity_rsp_pilot import collate, prepare

            model = rsp_model(0)
            out["preprocess_s"] = float(np.median([timed(lambda r=r: prepare(r), 3) for r in recs[:16]]))

            def run(rs):
                with torch.no_grad():
                    return model(*collate([prepare(r) for r in rs])[:3])

        else:
            from scripts.diag_common import checkpoints, logits, model_input
            from scripts.neural_closure_baselines import MODELS
            from src.data import record_to_data

            run_name, rounds = MODELS[method]
            model = dict(checkpoints(run_name))[0]
            if rounds is not None:
                model.rounds = rounds
            out["preprocess_s"] = float(np.median(
                [timed(lambda r=r: record_to_data(model_input(model, r) or r), 3) for r in recs[:16]]))

            def run(rs):
                return logits(model, rs, bs=len(rs))

        out["single_query_s"] = float(np.median([timed(lambda r=r: run([r]), 3) for r in recs[:8]]))
        bs = 32
        t = timed(lambda: run(recs[:bs]), 2)
        out["batch"] = bs
        out["batched_queries_per_s"] = bs / t
        out["all_pairs_queries_per_s"] = bs / t
        out["all_pairs_s"] = n_ne / out["all_pairs_queries_per_s"]
        out["single_query_per_s"] = 1 / out["single_query_s"]
    out["peak_rss_mb_over_baseline"] = rss_mb() - base
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cell", nargs=3)
    p.add_argument("--arm", default="full")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    if a.cell:
        print("RESULT", json.dumps(cell(a.cell[0], int(a.cell[1]), int(a.cell[2]), a.arm, a.seed)))
        return
    results = []
    for size in SIZES:
        for method in METHODS:
            for threads in (1, 8) if method not in ("exact",) else (1,):
                proc = subprocess.run([sys.executable, "-W", "ignore", "-m", "scripts.neural_closure_bench", "--cell",
                                       method, str(size), str(threads), "--arm", a.arm, "--seed", str(a.seed)],
                                      capture_output=True, text=True, env={"OMP_NUM_THREADS": str(threads),
                                                                           "PATH": "/usr/bin:/bin"})
                line = [x for x in proc.stdout.splitlines() if x.startswith("RESULT")]
                res = json.loads(line[0][7:]) if line else {"method": method, "size": size, "threads": threads,
                                                            "error": proc.stderr[-800:]}
                results.append(res)
                print(json.dumps(res), flush=True)
                (OUT / "bench.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
