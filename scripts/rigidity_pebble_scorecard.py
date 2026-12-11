"""Evaluate learned pebble search and historical pair-state checkpoints."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from scripts.diag_common import checkpoints, logits
from scripts.rigidity_pebble_reach import NeuralDecodeGame, Reach
from scripts.rigidity_radar_pilot import metrics, suites
from scripts.rigidity_rsp_teachers import records
from scripts.rigidity_trace_pilot import graph_inputs

ROOT = Path("results")


@torch.no_grad()
def cohort(job):
    seed, name, rows = job
    torch.set_num_threads(1)
    model = Reach()
    model.load_state_dict(
        torch.load(ROOT / f"rigidity_pebble_reach_{seed}.pt", weights_only=True)
    )
    model.eval()
    pred = []
    for row in rows:
        n, bars, query = graph_inputs(row)
        game = NeuralDecodeGame(n, model)
        for bar in bars:
            game.insert(*bar)
        pred.append(not game.insert(*query))
    print(seed, name, len(rows), flush=True)
    return seed, name, pred


def main():
    torch.set_num_threads(1)
    tests = suites()
    order = sorted(tests, key=lambda k: len(tests[k]))
    jobs = [(seed, key, tests[key]) for seed in range(3) for key in order]
    predictions = {seed: {} for seed in range(3)}
    with ProcessPoolExecutor(max_workers=24) as pool:
        for seed, key, rows in pool.map(cohort, jobs):
            predictions[seed][key] = np.asarray(rows, dtype=bool)
            if len(predictions[seed]) == len(tests):
                result = {
                    seed: metrics(tests, p)
                    for seed, p in predictions.items()
                    if len(p) == len(tests)
                }
                (ROOT / "rigidity_pebble_scorecard.json").write_text(
                    json.dumps(result, indent=2)
                )
    pair_controls()


def pair_controls():
    confirmation = json.loads(
        (ROOT / "rigidity_rsp_intermediate_split.json").read_text()
    )["groups"]
    rows = records(confirmation, "confirmation", ("breaking_swap", "neutral_swap"))
    result = {}
    for name in ("pairstate_circ", "e6F_pairstate"):
        result[name] = {}
        for seed, model in checkpoints(name):
            result[name][seed] = {}
            for n in (32, 48):
                x = logits(model, [r for r in rows if r["num_nodes"] == n])
                score = (x[:, 1] - x[:, 0]).reshape(-1, 2)
                result[name][seed][n] = int(
                    ((score[:, 0] <= 0) & (score[:, 1] > 0)).sum()
                )
    (ROOT / "rigidity_pebble_pair_controls.json").write_text(
        json.dumps(result, indent=2)
    )


if __name__ == "__main__":
    main()
