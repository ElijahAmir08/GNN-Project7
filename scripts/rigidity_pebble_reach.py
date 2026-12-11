"""Neural pebble search with learned reachability and explicit legal state updates."""

import itertools
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from analysis.pebble import PebbleGame
from scripts.rigidity_rsp_teachers import records
from scripts.rigidity_trace_pilot import graph_inputs


def input_state(game, root, blocked):
    n = game.n
    adj = torch.zeros(n, n)
    for u, ends in enumerate(game.out):
        adj[u, list(ends)] = 1
    adj[:, blocked] = 0
    source = torch.zeros(n)
    source[root] = 1
    goal = torch.tensor(
        [int(p > 0 and v not in (root, blocked)) for v, p in enumerate(game.peb)]
    ).float()
    return adj, source, goal


class Reach(nn.Module):
    def __init__(self):
        super().__init__()
        self.update = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, 1))

    def forward(self, adj, source, goal, hops):
        active = source
        history = [source]
        for _ in range(hops):
            incoming = (adj.transpose(-1, -2) @ active.unsqueeze(-1)).squeeze(-1)
            inputs = torch.stack((active, incoming.clamp(max=1), source, goal), -1)
            active = self.update(inputs).squeeze(-1).sigmoid()
            history.append(active)
        return torch.stack(history, 1)


class Trace(PebbleGame):
    def __init__(self, n):
        super().__init__(n)
        self.examples = []

    def _find(self, root, blocked):
        adj, source, goal = input_state(self, root, next(iter(blocked)))
        reached = source
        targets = [source]
        for _ in range(8):
            reached = torch.maximum(reached, (adj.T @ reached).clamp(max=1))
            targets.append(reached)
        self.examples.append((adj, source, goal, torch.stack(targets)))
        return super()._find(root, blocked)


class NeuralGame(PebbleGame):
    def __init__(self, n, model):
        super().__init__(n)
        self.model = model
        self.calls = 0

    def _find(self, root, blocked):
        self.calls += 1
        adj, source, goal = input_state(self, root, next(iter(blocked)))
        pred = self.model(adj[None], source[None], goal[None], self.n - 1)[0]
        # Extract a path only through predicted frontiers. No exhaustive fallback.
        parent = {root: None}
        frontier = [root]
        target = None
        visited = 0
        for active in pred[1:]:
            following = []
            for u in frontier:
                for v in sorted(self.out[u]):
                    if v in blocked or v in parent or active[v] < 0.5:
                        continue
                    visited += 1
                    parent[v] = u
                    following.append(v)
                    if goal[v]:
                        target = v
                        break
                if target is not None:
                    break
            if target is not None or not following:
                break
            frontier = following
        self.work += visited
        if target is None:
            return False
        v = target
        while v != root:
            u = parent[v]
            self.out[u].remove(v)
            self.out[v].add(u)
            v = u
        self.peb[target] -= 1
        self.peb[root] += 1
        return True


class NeuralDecodeGame(NeuralGame):
    """Choose one arrival and decode one path without exploring alternatives."""

    def _find(self, root, blocked):
        self.calls += 1
        adj, source, goal = input_state(self, root, next(iter(blocked)))
        pred = self.model(adj[None], source[None], goal[None], self.n - 1)[0]
        possible = ((pred > 0.5) & goal.bool()).nonzero()
        if not len(possible):
            return False
        step, vertex = possible[0].tolist()
        path = [vertex]
        for depth in range(step - 1, -1, -1):
            if vertex == root:
                break
            confidence = pred[depth].masked_fill(~adj[:, vertex].bool(), -1.0)
            if confidence.max() < 0.5:
                return False
            vertex = int(confidence.argmax())
            path.append(vertex)
        if vertex != root or len(set(path)) != len(path):
            return False
        for child, parent in itertools.pairwise(path):
            self.out[parent].remove(child)
            self.out[child].add(parent)
        self.peb[path[0]] -= 1
        self.peb[root] += 1
        self.work += len(path) - 1
        return True


def collect(rows):
    examples = []
    for r in rows:
        n, edges, q = graph_inputs(r)
        game = Trace(n)
        for edge in edges:
            game.insert(*edge)
        assert (not game.insert(*q)) == bool(r["label"])
        examples.extend(game.examples)
    return tuple(torch.stack(v) for v in zip(*examples, strict=True))


@torch.no_grad()
def evaluate(model, rows, game_type=NeuralGame):
    scores = []
    for r in rows:
        n, edges, q = graph_inputs(r)
        game = game_type(n, model)
        for edge in edges:
            game.insert(*edge)
        prediction = int(not game.insert(*q))
        assert sum(game.peb) + len(game.accepted) == 2 * n
        scores.append(
            {
                "id": r["graph_id"],
                "truth": r["label"],
                "prediction": prediction,
                "searches": game.calls,
                "decoded_vertices": game.work,
            }
        )
    correct = [s["truth"] == s["prediction"] for s in scores]
    return {
        "pairs": len(scores) // 2,
        "both": sum(a and b for a, b in zip(correct[::2], correct[1::2], strict=True)),
        "independent": sum(correct[::2]),
        "redundant": sum(correct[1::2]),
        "queries": scores,
    }


def main():
    torch.set_num_threads(1)
    root = Path("results")
    groups = json.loads((root / "rigidity_rsp_intermediate_split.json").read_text())[
        "groups"
    ]
    roles = ("breaking_swap", "neutral_swap")
    train = records(groups, "train", roles)
    validation = records(groups, "validation", roles)
    test = records(groups, "confirmation", roles)
    train_states = collect(train)
    val_states = collect(validation)
    output = {"train_searches": len(train_states[0]), "seeds": {}}
    for seed in (0, 1, 2):
        torch.manual_seed(seed)
        model = Reach()
        opt = torch.optim.AdamW(model.parameters(), lr=0.01)
        best = float("inf")
        curve = []
        for epoch in range(1, 21):
            for idx in torch.randperm(len(train_states[0])).split(64):
                adj, src, goal, y = (x[idx] for x in train_states)
                pred = model(adj, src, goal, 8)
                loss = F.binary_cross_entropy(pred[:, 1:], y[:, 1:])
                opt.zero_grad()
                loss.backward()
                opt.step()
            with torch.no_grad():
                a, s, g, y = val_states
                pred = model(a, s, g, 8)
                loss = float(F.binary_cross_entropy(pred[:, 1:], y[:, 1:]))
                curve.append(loss)
                if loss < best:
                    best = loss
                    chosen = (
                        epoch,
                        {k: v.clone() for k, v in model.state_dict().items()},
                    )
        model.load_state_dict(chosen[1])
        torch.save(chosen[1], root / f"rigidity_pebble_reach_{seed}.pt")
        out = {"epoch": chosen[0], "validation_loss": curve}
        for size in (32, 48):
            out[size] = evaluate(model, [r for r in test if r["num_nodes"] == size])
        output["seeds"][seed] = out
        print(
            seed,
            [
                (n, out[n]["both"], out[n]["independent"], out[n]["redundant"])
                for n in (32, 48)
            ],
            flush=True,
        )
        (root / "rigidity_pebble_reach.json").write_text(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
