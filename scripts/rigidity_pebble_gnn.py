"""Learn from pebble-game states, with exact-guided and neural-only evaluation."""

import json
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

from analysis.pebble import PebbleGame
from scripts.rigidity_rsp_teachers import records
from scripts.rigidity_trace_pilot import Search, graph_inputs, reaches, run
from src.rigidity_labels import make_graph


def state(game, query, blocked=()):
    n = game.n
    adj = torch.zeros(n, n)
    for u, ends in enumerate(game.out):
        adj[u, list(ends)] = 1
    marks = torch.zeros(n)
    marks[list(query)] = 1
    unavailable = torch.zeros(n)
    unavailable[list(blocked)] = 1
    return adj, torch.stack((torch.tensor(game.peb) / 2, marks, unavailable), 1)


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.input = nn.Linear(3, 24)
        self.update = nn.GRUCell(48, 24)
        self.priority = nn.Linear(24, 1)
        self.classifier = nn.Linear(48, 1)

    def forward(self, adj, x):
        h = self.input(x).tanh()
        for _ in range(4):
            msg = torch.cat((adj @ h, adj.T @ h), 1)
            h = self.update(msg, h)
        return self.priority(h).flatten(), self.classifier(
            torch.cat(((h * x[:, 1:2]).sum(0), h.mean(0)))
        ).squeeze()


class Trace(PebbleGame):
    def __init__(self, n, model=None):
        super().__init__(n)
        self.model = model
        self.examples = []

    def _neighbors(self, vertex, parent, blocked):
        choices = sorted(self.out[vertex] - parent.keys())
        if len(choices) < 2:
            return choices
        root = next(iter(parent))
        if self.model is not None:
            with torch.no_grad():
                priority, _ = self.model(*state(self, (root,), parent.keys() | blocked))
            return sorted(choices, key=lambda v: (float(priority[v]), v))
        distance = [
            reaches(self, v, parent.keys() | blocked) if v not in blocked else self.n
            for v in choices
        ]
        if min(distance) < max(distance) and min(distance) < self.n:
            self.examples.append(
                (*state(self, (root,), parent.keys() | blocked), choices, distance)
            )
        return choices


def basis_state(row):
    n, edges, q = graph_inputs(row)
    game = PebbleGame(n)
    for e in edges:
        game.insert(*e)
    return state(game, q)


def verify(n, edges, q, label, proof):
    if label:
        assert proof <= set(edges)
        assert make_graph(n, sorted(proof)).is_Rd_independent(dim=2)
        assert not make_graph(n, sorted(proof) + [q]).is_Rd_independent(dim=2)
    else:
        assert q in proof and proof - {q} <= set(edges)
        assert make_graph(n, sorted(proof)).is_Rd_independent(dim=2)
        assert len(proof) == len(pebble_game_basis(n, edges)) + 1


def pebble_game_basis(n, edges):
    game = PebbleGame(n)
    for e in edges:
        game.insert(*e)
    return game.accepted


def main():
    torch.set_num_threads(1)
    path = Path("results")
    groups = json.loads((path / "rigidity_rsp_intermediate_split.json").read_text())[
        "groups"
    ]
    roles = ("breaking_swap", "neutral_swap")
    fit = records(groups, "train", roles)
    val = records(groups, "validation", roles)
    test = records(groups, "confirmation", roles)
    trace = []
    for row in fit:
        n, e, q = graph_inputs(row)
        g = Trace(n)
        y, *_ = run(n, e, q, g)
        assert y == row["label"]
        trace.extend(g.examples)
    print("training trace states", len(trace), flush=True)
    datasets = [
        [(*basis_state(r), r["label"]) for r in rows] for rows in (fit, val, test)
    ]
    report = {}
    for seed in (0, 1):
        torch.manual_seed(seed)
        model = Policy()
        opt = torch.optim.AdamW(model.parameters(), lr=0.003)
        best = -1
        for _ in range(8):
            for idx in torch.randperm(len(trace)).split(16):
                terms = []
                for i in idx.tolist():
                    adj, x, choices, dist = trace[i]
                    scores = model(adj, x)[0][choices]
                    d = torch.tensor(dist)
                    good = d == d.min()
                    terms.append(F.softplus(scores[~good, None] - scores[good]).mean())
                opt.zero_grad()
                torch.stack(terms).mean().backward()
                opt.step()
            for idx in torch.randperm(len(fit)).split(8):
                loss = []
                for i in idx.tolist():
                    adj, x, y = datasets[0][i]
                    loss.append(
                        F.binary_cross_entropy_with_logits(
                            model(adj, x)[1], torch.tensor(float(y))
                        )
                    )
                opt.zero_grad()
                torch.stack(loss).mean().backward()
                opt.step()
            with torch.no_grad():
                pred = [float(model(a, x)[1]) for a, x, _ in datasets[1]]
            # Keep the default zero cutoff. Validation selects only the epoch.
            acc = sum(
                (p > 0) == bool(y)
                for p, (_, _, y) in zip(pred, datasets[1], strict=True)
            )
            if acc > best:
                best = acc
                selected = {k: v.clone() for k, v in model.state_dict().items()}
        model.load_state_dict(selected)
        torch.save(selected, path / f"rigidity_pebble_gnn_seed{seed}.pt")
        result = {}
        with torch.no_grad():
            for size in (32, 48):
                rows = [r for r in test if r["num_nodes"] == size]
                naive = []
                runs = {k: [] for k in ("default", "free", "gnn")}
                for r in rows:
                    n, e, q = graph_inputs(r)
                    naive.append(float(model(*basis_state(r))[1]))
                    for name, observations in runs.items():
                        start = perf_counter()
                        game = (
                            Trace(n, model)
                            if name == "gnn"
                            else Search(n, "free")
                            if name == "free"
                            else PebbleGame(n)
                        )
                        label, proof, base, query = run(n, e, q, game)
                        elapsed = perf_counter() - start
                        assert label == r["label"]
                        verify(n, e, q, label, proof)
                        observations.append(
                            {
                                "base_visits": base,
                                "query_visits": query,
                                "seconds": elapsed,
                                "proof": sorted(proof),
                            }
                        )
                logits = torch.tensor(naive).reshape(-1, 2)
                result[size] = {
                    "solver_hybrid_accuracy": 1.0,
                    "pairs": len(logits),
                    "neural_head_both": float(
                        ((logits[:, 0] <= 0) & (logits[:, 1] > 0)).float().mean()
                    ),
                    "neural_head_rank": float(
                        (logits[:, 1] > logits[:, 0]).float().mean()
                    ),
                    "logits": naive,
                    "runs": runs,
                }
        report[seed] = result
        (path / "rigidity_pebble_gnn.json").write_text(json.dumps(report, indent=2))
        print(seed, {n: v["neural_head_both"] for n, v in result.items()}, flush=True)


if __name__ == "__main__":
    main()
