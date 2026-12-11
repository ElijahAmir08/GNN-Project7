"""Control for the learned-search scorecard: the same one-path decoder and pebble rules, with the trained network
replaced by "every joint is reachable at every step". If this scores well, the decoder, not the learned search, does
the work. Usage: python -m scripts.rigidity_pebble_allopen_scorecard
"""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from scripts.rigidity_pebble_reach import NeuralDecodeGame
from scripts.rigidity_radar_pilot import metrics, suites
from scripts.rigidity_trace_pilot import graph_inputs


class AllOpen(torch.nn.Module):
    def forward(self, adj, source, goal, hops):
        return torch.ones(adj.shape[0], hops + 1, adj.shape[-1])


@torch.no_grad()
def cohort(job):
    name, rows = job
    torch.set_num_threads(1)
    pred = []
    for row in rows:
        n, bars, query = graph_inputs(row)
        game = NeuralDecodeGame(n, AllOpen())
        for bar in bars:
            game.insert(*bar)
        pred.append(not game.insert(*query))
    return name, np.asarray(pred, dtype=bool)


def main():
    tests = suites()
    with ProcessPoolExecutor(max_workers=8) as pool:
        decisions = dict(pool.map(cohort, tests.items()))
    out = metrics(tests, decisions)
    Path("results/rigidity_pebble_allopen_scorecard.json").write_text(json.dumps(out, indent=2))
    print(out)


if __name__ == "__main__":
    main()
