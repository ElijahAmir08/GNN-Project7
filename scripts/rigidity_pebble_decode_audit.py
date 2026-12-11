"""Audit greedy neural path decoding and Boolean recurrence."""

import itertools
import json
from pathlib import Path

import torch

from scripts.rigidity_pebble_reach import NeuralDecodeGame, Reach, evaluate, records

if __name__ == "__main__":
    torch.set_num_threads(1)
    root = Path("results")
    groups = json.loads((root / "rigidity_rsp_intermediate_split.json").read_text())[
        "groups"
    ]
    rows = records(groups, "confirmation", ("breaking_swap", "neutral_swap"))
    output = {}
    for seed in range(3):
        model = Reach()
        model.load_state_dict(
            torch.load(root / f"rigidity_pebble_reach_{seed}.pt", weights_only=True)
        )
        x = torch.tensor(list(itertools.product((0.0, 1.0), repeat=4)))
        with torch.no_grad():
            decision = model.update(x).flatten() > 0
        feasible = (x[:, 2] == 0) | (x[:, 0] == 1)
        correct = decision == x[:, :2].bool().any(1)
        scores = {
            "truth_table_correct_feasible": int((correct & feasible).sum()),
            "truth_table_feasible": int(feasible.sum()),
        }
        for size in (32, 48):
            scores[size] = evaluate(
                model, [r for r in rows if r["num_nodes"] == size], NeuralDecodeGame
            )
        output[seed] = scores
        print(
            seed,
            scores["truth_table_correct_feasible"],
            scores[32]["both"],
            scores[48]["both"],
            flush=True,
        )
        (root / "rigidity_pebble_decode_audit.json").write_text(
            json.dumps(output, indent=2)
        )
