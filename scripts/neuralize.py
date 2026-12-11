"""Experiment 12: progressive neuralization of the pebble game, stages E1-E3.

See notes/neuralization_preregistration.md.

  python -m scripts.neuralize train-e2 --seed 0
  python -m scripts.neuralize train-e3
  python -m scripts.neuralize evaluate
"""

from __future__ import annotations

import argparse
import copy
import itertools
import json
import random
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from analysis.pebble import PebbleGame
from scripts.rigidity_pebble_reach import Reach, input_state
from scripts.rigidity_rsp_teachers import records
from scripts.rigidity_trace_pilot import graph_inputs

ROOT = Path("results")
OUT = ROOT / "neuralization"


# ----------------------------------------------------------------------------------------------- search states


def state_tensors(game, root, blocked):
    n = game.n
    adj = torch.zeros(n, n)
    for u, ends in enumerate(game.out):
        if ends:
            adj[u, list(ends)] = 1
    adj[:, blocked] = 0
    adj[blocked, :] = 0
    source = torch.zeros(n)
    source[root] = 1
    goal = torch.tensor([float(p > 0 and v != root and v != blocked) for v, p in enumerate(game.peb)])
    return adj, source, goal


def reachable_goal(adj, start, goal, avoid):
    """Can a goal vertex be reached from start (start itself counts) without entering `avoid`?"""
    if goal[start]:
        return True
    seen, stack = {start}, [start]
    while stack:
        w = stack.pop()
        for x in adj[w].nonzero().flatten().tolist():
            if x in seen or x in avoid:
                continue
            if goal[x]:
                return True
            seen.add(x)
            stack.append(x)
    return False


def allowed(adj, current, visited):
    return [j for j in adj[current].nonzero().flatten().tolist() if j not in visited]


def good_moves(adj, current, visited, goal):
    return [j for j in allowed(adj, current, visited) if reachable_goal(adj, j, goal, visited)]


class Recorder(PebbleGame):
    """Exact pebble game that records every search state (for E2) and every transition (for E3)."""

    def __init__(self, n):
        super().__init__(n)
        self.searches, self.moves, self.accepts = [], [], []

    def _find(self, root, blocked):
        b = next(iter(blocked))
        adj, source, goal = state_tensors(self, root, b)
        self.searches.append((adj, root, goal))
        # exact DFS for a path root -> target
        parent, stack = {root: None}, [root]
        while stack:
            w = stack.pop()
            self.work += 1
            if w != root and w != b and self.peb[w] > 0:
                path = [w]
                while parent[path[-1]] is not None:
                    path.append(parent[path[-1]])
                path = path[::-1]
                self.moves.append((self.snapshot(), path))
                exact_path_move(self, path)
                return True
            for x in self.out[w]:
                if x not in parent and x != b:
                    parent[x] = w
                    stack.append(x)
        return False

    def insert(self, u, v):
        if self.gather(u, v):
            self.accepts.append((self.snapshot(), (u, v)))
            exact_accept(self, u, v)
            self.accepted.append((u, v))
            return True
        self.rejected.append((u, v))
        return False

    def snapshot(self):
        return (list(self.peb), [set(s) for s in self.out])


def exact_path_move(game, path):
    for a, b in itertools.pairwise(path):
        game.out[a].remove(b)
        game.out[b].add(a)
    game.peb[path[-1]] -= 1
    game.peb[path[0]] += 1


def exact_accept(game, u, v):
    a, b = (u, v) if game.peb[u] >= game.peb[v] else (v, u)
    game.peb[a] -= 1
    game.out[a].add(b)


# ----------------------------------------------------------------------------------------------- E2 pointer policy


class Pointer(nn.Module):
    def __init__(self, d=16):
        super().__init__()
        self.d = d
        self.inp = nn.Linear(4, d)
        self.upd = nn.Sequential(nn.Linear(3 * d, d), nn.ReLU(), nn.Linear(d, d))
        self.score = nn.Sequential(nn.Linear(2 * d, d), nn.ReLU(), nn.Linear(d, 1))

    def forward(self, adj, goal, visited, current, source, rounds):
        """adj [B,n,n], flags [B,n]; returns per-vertex scores for moving from `current` [B]."""
        h = self.inp(torch.stack((goal, visited, F.one_hot(current, adj.shape[-1]).float(), source), -1))
        neg = torch.finfo(h.dtype).min
        a_out = adj.bool()[..., None]  # i -> j
        a_in = adj.transpose(1, 2).bool()[..., None]
        for _ in range(rounds):
            succ = torch.where(a_out, h[:, None, :, :], neg).amax(2)
            pred = torch.where(a_in, h[:, None, :, :], neg).amax(2)
            succ = torch.where(succ == neg, 0.0, succ)
            pred = torch.where(pred == neg, 0.0, pred)
            h = h + self.upd(torch.cat((h, succ, pred), -1))
        hc = h[torch.arange(len(current)), current]
        return self.score(torch.cat((hc[:, None].expand_as(h), h), -1)).squeeze(-1)


def walk(policy, adj, root, goal, kind="pointer", rng=None):
    """Walk from root along out-edges; returns path or None. kind: pointer | random | first."""
    n = adj.shape[0]
    visited, path = {root}, [root]
    current = root
    source = torch.zeros(n)
    source[root] = 1
    for _ in range(n):
        if current != root and goal[current]:
            return path
        options = allowed(adj, current, visited)
        if not options:
            return None
        if kind == "random":
            nxt = rng.choice(options)
        elif kind == "first":
            nxt = min(options)
        else:
            vis = torch.zeros(n)
            vis[list(visited)] = 1
            with torch.no_grad():
                s = policy(adj[None], goal[None], vis[None], torch.tensor([current]), source[None], max(1, n - 1))[0]
            nxt = max(options, key=lambda j: float(s[j]))
        visited.add(nxt)
        path.append(nxt)
        current = nxt
    return None


def search_states(rows):
    out = []
    for r in rows:
        n, edges, q = graph_inputs(r)
        g = Recorder(n)
        for e in edges:
            g.insert(*e)
        g.insert(*q)
        out.extend(g.searches)
    return out


def teacher_steps(states, rng, policy=None):
    """Per-step examples (adj, goal, visited, current, source, allowed mask, good mask)."""
    ex = []
    for adj, root, goal in states:
        n = adj.shape[0]
        if not reachable_goal(adj, root, goal, {root}) or goal[root]:
            continue
        visited, current = {root}, root
        source = torch.zeros(n)
        source[root] = 1
        for _ in range(n):
            if current != root and goal[current]:
                break
            opts = allowed(adj, current, visited)
            good = good_moves(adj, current, visited, goal)
            if not good:
                break
            vis = torch.zeros(n)
            vis[list(visited)] = 1
            am, gm = torch.zeros(n, dtype=torch.bool), torch.zeros(n, dtype=torch.bool)
            am[opts], gm[good] = True, True
            ex.append((adj, goal, vis, current, source, am, gm))
            if policy is None:
                nxt = rng.choice(good)
            else:
                with torch.no_grad():
                    s = policy(adj[None], goal[None], vis[None], torch.tensor([current]), source[None], n - 1)[0]
                nxt = max(opts, key=lambda j: float(s[j]))
            visited.add(nxt)
            current = nxt
    return ex


def step_loss(policy, batch):
    adj, goal, vis, cur, src, am, gm = batch
    s = policy(adj, goal, vis, cur, src, adj.shape[-1] - 1).masked_fill(~am, -1e9)
    logp = s.log_softmax(-1)
    return -(logp.masked_fill(~gm, -1e9).logsumexp(-1)).mean()


def stack(ex):
    return [torch.stack(x) if isinstance(x[0], torch.Tensor) else torch.tensor(x) for x in zip(*ex, strict=True)]


def walk_success(policy, states):
    ok = tot = 0
    for adj, root, goal in states:
        if goal[root] or not reachable_goal(adj, root, goal, {root}):
            continue
        tot += 1
        ok += walk(policy, adj, root, goal) is not None
    return ok / max(1, tot)


def strict_rows(split):
    groups = json.loads((ROOT / "rigidity_rsp_intermediate_split.json").read_text())["groups"]
    return records(groups, split, ("breaking_swap", "neutral_swap"))


def train_e2(seed):
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    train_states = search_states(strict_rows("train"))
    val_states = search_states(strict_rows("validation"))
    policy = Pointer()
    opt = torch.optim.AdamW(policy.parameters(), lr=3e-3)
    best, hist = None, []
    t0 = time.time()
    for epoch in range(1, 21):
        ex = teacher_steps(train_states, rng)
        if epoch > 10:
            ex += teacher_steps(rng.sample(train_states, min(len(train_states), 600)), rng, policy)
        rng.shuffle(ex)
        policy.train()
        tot = 0.0
        for i in range(0, len(ex), 64):
            loss = step_loss(policy, stack(ex[i : i + 64]))
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss) * len(ex[i : i + 64])
        policy.eval()
        vs = walk_success(policy, val_states[:400])
        hist.append({"epoch": epoch, "loss": tot / len(ex), "val_walk_success": vs, "steps": len(ex)})
        print("E2", seed, epoch, f"{tot / len(ex):.4f}", f"{vs:.4f}", f"{time.time() - t0:.0f}s", flush=True)
        if best is None or (vs, -epoch) > best[0]:
            best = ((vs, -epoch), epoch, copy.deepcopy(policy.state_dict()))
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save({"state": best[2], "epoch": best[1], "history": hist}, OUT / f"e2_pointer_s{seed}.pt")
    print("selected", seed, best[1], best[0][0], flush=True)


# ----------------------------------------------------------------------------------------------- E3 transitions


def edge_feats(game, path):
    """Directed bars a->b with local features, and the same features for the reversed orientation."""
    on = set(itertools.pairwise(path))
    root, target = path[0], path[-1]
    es = [(a, b) for a in range(game.n) for b in game.out[a]]

    def f(a, b):
        return [float((a, b) in on), float(a == root), float(b == root), float(a == target), float(b == target),
                float(game.peb[a]), float(game.peb[b])]

    return es, torch.tensor([f(a, b) for a, b in es]).reshape(-1, 7), torch.tensor([f(b, a) for a, b in es]).reshape(-1, 7)


class Transition(nn.Module):
    def __init__(self, conservative=True, d=16):
        super().__init__()
        self.conservative = conservative
        self.flip = nn.Sequential(nn.Linear(7, d), nn.ReLU(), nn.Linear(d, 1))
        self.flow = nn.Sequential(nn.Linear(7, d), nn.ReLU(), nn.Linear(d, 1))
        self.node = nn.Sequential(nn.Linear(4, d), nn.ReLU(), nn.Linear(d, 1))
        self.pay = nn.Sequential(nn.Linear(3, d), nn.ReLU(), nn.Linear(d, 1))

    def path_move(self, game, path):
        """Returns flip logits per directed bar and the pebble change per vertex."""
        es, x, xr = edge_feats(game, path)
        flips = self.flip(x).squeeze(-1)
        if self.conservative:
            f = (self.flow(x) - self.flow(xr)).squeeze(-1)  # flow into a from b, antisymmetric
            dp = torch.zeros(game.n)
            if es:
                idx = torch.tensor(es)
                dp = dp.index_add(0, idx[:, 0], f).index_add(0, idx[:, 1], -f)
        else:
            on_node = torch.zeros(game.n)
            on_node[path] = 1
            nf = torch.stack((on_node, F.one_hot(torch.tensor(path[0]), game.n).float(),
                              F.one_hot(torch.tensor(path[-1]), game.n).float(),
                              torch.tensor(game.peb, dtype=torch.float)), -1)
            dp = self.node(nf).squeeze(-1)
        return es, flips, dp

    def accept(self, game, u, v):
        """Pebble change for the two endpoints (u, v)."""
        x = torch.tensor([[float(game.peb[u]), float(game.peb[v]), 1.0], [float(game.peb[v]), float(game.peb[u]), 0.0]])
        s = self.pay(x).squeeze(-1)
        return -s.softmax(0) if self.conservative else -torch.sigmoid(s)


def e3_examples(rows):
    moves, accepts = [], []
    for r in rows:
        n, edges, q = graph_inputs(r)
        g = Recorder(n)
        for e in edges:
            g.insert(*e)
        g.insert(*q)
        for (peb, out), path in g.moves:
            moves.append((n, peb, out, path))
        for (peb, out), (u, v) in g.accepts:
            accepts.append((n, peb, out, (u, v)))
    return moves, accepts


def as_game(n, peb, out):
    g = PebbleGame(n)
    g.peb, g.out = list(peb), [set(s) for s in out]
    return g


def e3_loss(net, moves, accepts):
    loss = 0.0
    for n, peb, out, path in moves:
        g = as_game(n, peb, out)
        es, flips, dp = net.path_move(g, path)
        on = set(itertools.pairwise(path))
        yf = torch.tensor([float(e in on) for e in es])
        ydp = torch.zeros(n)
        ydp[path[0]] += 1
        ydp[path[-1]] -= 1
        loss = loss + F.binary_cross_entropy_with_logits(flips, yf) + F.mse_loss(dp, ydp)
    for n, peb, out, (u, v) in accepts:
        g = as_game(n, peb, out)
        d = net.accept(g, u, v)
        y = torch.tensor([-1.0, 0.0]) if peb[u] >= peb[v] else torch.tensor([0.0, -1.0])
        loss = loss + F.mse_loss(d, y)
    return loss / (len(moves) + len(accepts))


def rollout_examples(net, rows):
    """Run the learned transitions (exact search) and record each visited state with its action."""
    moves, accepts = [], []
    for r in rows:
        n, edges, q = graph_inputs(r)
        g = LearnedGame(n, exact_search, net.eval(), "rounded")
        g.record = (moves, accepts)
        for e in edges:
            g.insert(*e)
        g.insert(*q)
    net.train()
    return moves, accepts


class LearnedGame(PebbleGame):
    """Pebble game whose path moves and acceptances are applied by a learned transition network."""

    def __init__(self, n, search, net=None, mode="rounded", stats=None):
        super().__init__(n)
        self.search, self.net, self.mode = search, net, mode
        self.stats = stats if stats is not None else {"moves": 0, "legal": 0, "accepts": 0, "accept_legal": 0,
                                                      "max_conservation_error": 0.0, "non_integer": 0}

    def _find(self, root, blocked):
        path = self.search(self, root, next(iter(blocked)))
        if path is None:
            return False
        if self.net is None:
            exact_path_move(self, path)
            return True
        if getattr(self, "record", None) is not None:
            self.record[0].append((self.n, list(self.peb), [set(x) for x in self.out], path))
        ref = as_game(self.n, self.peb, self.out)
        exact_path_move(ref, path)
        with torch.no_grad():
            es, flips, dp = self.net.path_move(self, path)
        if self.mode == "rounded":
            dp = dp.round()
        for (a, b), z in zip(es, flips.tolist(), strict=True):
            if z > 0:
                self.out[a].discard(b)
                self.out[b].add(a)
        self.peb = [p + float(d) if self.mode == "continuous" else int(p + int(d)) for p, d in zip(self.peb, dp.tolist(), strict=True)]
        self.stats["moves"] += 1
        self.stats["legal"] += int(self.out == ref.out and all(abs(a - b) < 1e-6 for a, b in zip(self.peb, ref.peb, strict=True)))
        self.stats["max_conservation_error"] = max(self.stats["max_conservation_error"], abs(float(dp.sum())))
        self.stats["non_integer"] += int(any(abs(p - round(p)) > 1e-6 for p in self.peb))
        return True

    def insert(self, u, v):
        if not self.gather(u, v):
            self.rejected.append((u, v))
            return False
        if self.net is None:
            exact_accept(self, u, v)
        else:
            if getattr(self, "record", None) is not None:
                self.record[1].append((self.n, list(self.peb), [set(x) for x in self.out], (u, v)))
            ref = as_game(self.n, self.peb, self.out)
            exact_accept(ref, u, v)
            with torch.no_grad():
                d = self.net.accept(self, u, v)
            payer = u if float(d[0]) <= float(d[1]) else v
            other = v if payer == u else u
            if self.mode == "rounded":
                d = d.round()
            self.peb[u] += float(d[0]) if self.mode == "continuous" else int(d[0])
            self.peb[v] += float(d[1]) if self.mode == "continuous" else int(d[1])
            self.out[payer].add(other)
            self.stats["accepts"] += 1
            self.stats["accept_legal"] += int(self.out == ref.out and all(abs(a - b) < 1e-6 for a, b in zip(self.peb, ref.peb, strict=True)))
        self.accepted.append((u, v))
        return True


def train_e3():
    torch.set_num_threads(4)
    moves, accepts = e3_examples(strict_rows("train"))
    vm, va = e3_examples(strict_rows("validation"))
    out = {}
    for name, cons in (("conservative", True), ("unconstrained", False)):
        torch.manual_seed(0)
        net = Transition(cons)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-2)
        rng = random.Random(0)
        pool_m, pool_a = list(moves), list(accepts)
        for epoch in range(1, 401):
            if epoch in (200, 300):  # add states reached by the network's own rollouts, with exact targets
                rm, ra = rollout_examples(net, strict_rows("train"))
                pool_m += rm
                pool_a += ra
                print("E3", name, "rollout states", len(rm), len(ra), flush=True)
            ms, acc = rng.sample(pool_m, min(128, len(pool_m))), rng.sample(pool_a, min(128, len(pool_a)))
            loss = e3_loss(net, ms, acc)
            opt.zero_grad()
            loss.backward()
            opt.step()
            if epoch % 50 == 0:
                with torch.no_grad():
                    vl = float(e3_loss(net, vm[:300], va[:300]))
                print("E3", name, epoch, f"{float(loss):.5f}", f"val {vl:.5f}", flush=True)
        torch.save(net.state_dict(), OUT / f"e3_{name}.pt")
        out[name] = vl
    (OUT / "e3_train.json").write_text(json.dumps({"val_loss": out, "train_moves": len(moves),
                                                    "train_accepts": len(accepts)}, indent=1))


# ----------------------------------------------------------------------------------------------- evaluation


def reach_search(model):
    def search(game, root, blocked):
        adj, source, goal = input_state(game, root, blocked)
        with torch.no_grad():
            pred = model(adj[None], source[None], goal[None], game.n - 1)[0]
        possible = ((pred > 0.5) & goal.bool()).nonzero()
        if not len(possible):
            return None
        step, vertex = possible[0].tolist()
        path = [vertex]
        for depth in range(step - 1, -1, -1):
            if vertex == root:
                break
            conf = pred[depth].masked_fill(~adj[:, vertex].bool(), -1.0)
            if conf.max() < 0.5:
                return None
            vertex = int(conf.argmax())
            path.append(vertex)
        if vertex != root or len(set(path)) != len(path):
            return None
        return path[::-1]

    return search


def pointer_search(policy, kind="pointer", seed=0):
    rng = random.Random(seed)

    def search(game, root, blocked):
        adj, _, goal = state_tensors(game, root, blocked)
        return walk(policy, adj, root, goal, kind, rng)

    return search


def exact_search(game, root, blocked):
    adj, _, goal = state_tensors(game, root, blocked)
    if not reachable_goal(adj, root, goal, {root}) or goal[root]:
        return None
    path, visited, current = [root], {root}, root
    while not goal[current] or current == root:
        current = good_moves(adj, current, visited, goal)[0]
        visited.add(current)
        path.append(current)
    return path


def make_search(arm, seed):
    if arm.startswith("E1") or arm.startswith("E3"):
        if "exactsearch" in arm:
            return exact_search
        m = Reach()
        m.load_state_dict(torch.load(ROOT / f"rigidity_pebble_reach_{seed}.pt", weights_only=True))
        return reach_search(m.eval())
    p = Pointer()
    p.load_state_dict(torch.load(OUT / f"e2_pointer_s{seed}.pt", weights_only=False)["state"])
    kind = {"E2": "pointer", "E2+E3c": "pointer", "E2+E3u": "pointer", "E2-random": "random", "E2-first": "first"}[arm]
    return pointer_search(p.eval(), kind, seed)


def make_net(arm):
    if arm in ("E3c", "E2+E3c"):
        name = "conservative"
    elif arm in ("E3u", "E2+E3u"):
        name = "unconstrained"
    elif arm == "E3-identity":
        return "identity"
    else:
        return None
    net = Transition(name == "conservative")
    net.load_state_dict(torch.load(OUT / f"e3_{name}.pt", weights_only=True))
    return net.eval()


def predict_rows(arm, seed, rows, mode="rounded"):
    torch.set_num_threads(1)
    search = make_search(arm, seed)
    net = make_net(arm)
    stats = {"moves": 0, "legal": 0, "accepts": 0, "accept_legal": 0, "max_conservation_error": 0.0, "non_integer": 0}
    cache, pred, t0 = {}, [], time.time()
    for r in rows:
        n, edges, q = graph_inputs(r)
        key = (n, tuple(sorted(edges)))
        if key not in cache:
            if net == "identity":
                g = IdentityGame(n, search)
            else:
                g = LearnedGame(n, search, net, mode, stats)
            for e in edges:
                g.insert(*e)
            cache = {key: g}
        g = copy.deepcopy(cache[key])
        g.stats = stats
        pred.append(not g.insert(*q))
    return np.array(pred, bool), stats, (time.time() - t0) / max(1, len(rows))


class IdentityGame(LearnedGame):
    """Control: path moves and acceptances leave the state unchanged."""

    def _find(self, root, blocked):
        return self.search(self, root, next(iter(blocked))) is not None

    def insert(self, u, v):
        if self.gather(u, v):
            self.accepted.append((u, v))
            return True
        self.rejected.append((u, v))
        return False


def fresh_cells(max_n):
    cells = {}
    for split in ("fresh", "big"):
        p = ROOT / "neural_closure" / f"{split}.pt"
        for g in torch.load(p, weights_only=False):
            size = int(g["key"].split("-")[3])
            if size > max_n or not g["pairs"]:
                continue
            for k, (a, b) in enumerate(g["pairs"]):
                for cand, lab in ((a, 1), (b, 0)):
                    cells.setdefault(f"{g['family']}@{size}", []).append(
                        {"num_nodes": g["n"], "edges": [list(e) for e in sorted(g["edges"])], "candidate_edge": list(cand),
                         "label": lab, "pair_id": f"{g['key']}-{k}"})
    return cells


def eval_job(job):
    arm, seed, name, rows, mode = job
    pred, stats, sec = predict_rows(arm, seed, rows, mode)
    return arm, seed, name, mode, pred.tolist(), stats, sec


def evaluate(arms, max_n, workers):
    from scripts.rigidity_radar_pilot import metrics, suites

    tests = suites()
    strict = strict_rows("confirmation")
    tests["strict32"] = [r for r in strict if r["num_nodes"] == 32]
    tests["strict48"] = [r for r in strict if r["num_nodes"] == 48]
    for k, v in fresh_cells(max_n).items():
        tests["fresh:" + k] = v
    jobs = []
    for arm in arms:
        modes = ("rounded", "continuous") if arm in ("E3c", "E3u") else ("rounded",)
        for seed in range(3):
            for name, rows in tests.items():
                for mode in modes:
                    for i in range(0, len(rows), 40):  # chunks keep pairs together (even size)
                        jobs.append((arm, seed, name + f"#{i}", rows[i : i + 40], mode))
    jobs.sort(key=lambda j: -max(r["num_nodes"] for r in j[3]))
    collected = {}
    with ProcessPoolExecutor(workers) as pool:
        for arm, seed, name, mode, pred, stats, sec in pool.map(eval_job, jobs):
            base = name.split("#")[0]
            c = collected.setdefault((arm, seed, mode), {}).setdefault(base, {"pred": {}, "stats": [], "sec": []})
            c["pred"][int(name.split("#")[1])] = pred
            c["stats"].append(stats)
            c["sec"].append(sec)
    result = {}
    for (arm, seed, mode), per in collected.items():
        dec = {k: np.array(sum((v["pred"][i] for i in sorted(v["pred"])), []), bool) for k, v in per.items()}
        card = metrics({k: tests[k] for k in tests if k in dec and k in
                        ("hard_eval", "d4", "d4l", "v2_deep", "truss", "long", "clutter")}, dec)
        pairs = {}
        for k in dec:
            if k.startswith("strict") or k.startswith("fresh:"):
                y = np.array([r["label"] for r in tests[k]])
                p = dec[k].reshape(-1, 2)
                yy = y.reshape(-1, 2)
                both = ((p == yy).all(1)).mean()
                pairs[k] = {"pairs": len(p), "strict_pair_acc": float(both),
                            "false_redundant": int((dec[k] & (y == 0)).sum()),
                            "false_independent": int((~dec[k] & (y == 1)).sum())}
        st = {}
        for v in per.values():
            for s in v["stats"]:
                for kk, vv in s.items():
                    st[kk] = max(st.get(kk, 0), vv) if kk == "max_conservation_error" else st.get(kk, 0) + vv
        sec = float(np.mean([x for v in per.values() for x in v["sec"]]))
        result.setdefault(arm, {}).setdefault(mode, {})[seed] = {"model_card": card, "pairs": pairs,
                                                                  "transition_stats": st, "sec_per_query": sec}
        (OUT / "evaluation.json").write_text(json.dumps(result, indent=1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("train-e2", "train-e3", "evaluate"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--arms", nargs="+", default=["E1", "E2", "E2-random", "E2-first", "E3c", "E3u", "E3-identity",
                                                 "E2+E3c", "E2+E3u"])
    p.add_argument("--max-n", type=int, default=64)
    p.add_argument("--workers", type=int, default=96)
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.cmd == "train-e2":
        train_e2(a.seed)
    elif a.cmd == "train-e3":
        train_e3()
    else:
        evaluate(a.arms, a.max_n, a.workers)


if __name__ == "__main__":
    main()
