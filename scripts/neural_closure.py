"""Experiment 11: a purely neural rigidity-closure network (see notes/neural_closure_preregistration.md).

One forward pass over adjacency + degrees predicts, for every missing pair (u, v), whether adding bar uv is
redundant (u, v in a common rigid component). The exact pebble game is used only to make training/validation
targets and to score predictions afterwards.

  python -m scripts.neural_closure gen
  python -m scripts.neural_closure train --arm full --seed 0
  python -m scripts.neural_closure evaluate
"""

from __future__ import annotations

import argparse
import copy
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
from scripts.frozen_readout_data import bare_hash
from src.laman import random_laman_graph
from src.ood_generator import triangular_lattice

OUT = Path("results/neural_closure")
TRAIN_SIZES = range(8, 25)
FRESH = ("lattice", "geometric", "braced_grid")
TRAIN_FAMILIES = ("laman_perturbed", "glued", "sparse_random")
BIG_SIZES = (16, 32, 64, 128)
ROUND_CHOICES = (8, 12, 16)
AUX = ("edge", "node", "reach", "rank", "witness")
ARMS = {
    "full": dict(aux=AUX),
    "closure_only": dict(aux=()),
    "minus_edge": dict(aux=tuple(a for a in AUX if a != "edge")),
    "minus_node": dict(aux=tuple(a for a in AUX if a != "node")),
    "minus_reach": dict(aux=tuple(a for a in AUX if a != "reach")),
    "minus_rank": dict(aux=tuple(a for a in AUX if a != "rank")),
    "minus_witness": dict(aux=tuple(a for a in AUX if a != "witness")),
    "query_only": dict(aux=(), query_only=True),
    "mean_only": dict(aux=AUX, use_max=False),
}


# ----------------------------------------------------------------------------------------------- graph families


def relabel(n, edges, rng):
    perm = list(range(n))
    rng.shuffle(perm)
    out = sorted({tuple(sorted((perm[u], perm[v]))) for u, v in edges if u != v})
    rng.shuffle(out)  # record order = pebble insertion order for the order-dependent targets
    return n, out


def non_edges(n, edges):
    es = set(edges)
    return [(u, v) for u in range(n) for v in range(u + 1, n) if (u, v) not in es]


def fam_laman_perturbed(n, rng):
    e = set(random_laman_graph(n, rng))
    for _ in range(rng.randint(0, 3)):
        e.discard(rng.choice(sorted(e)))
    ne = non_edges(n, e)
    e.update(rng.sample(ne, min(len(ne), rng.randint(0, 3))))
    return n, e


def fam_glued(n, rng):
    k = rng.randint(2, 4)
    edges, count = set(), 0
    for i in range(k):
        remaining = n - count
        if remaining <= 0:
            break
        mode = "first" if i == 0 else rng.choice(("hinge", "rigid", "bars"))
        shared = {"first": 0, "hinge": 1, "rigid": 2, "bars": 0}[mode]
        new = remaining if i == k - 1 else max(1, min(remaining - (k - 1 - i), rng.randint(2, n // k + 2)))
        if new + shared < 3:
            new = 3 - shared
        piece = random_laman_graph(new + shared, rng)
        mapping = (rng.sample(range(count), shared) if shared else []) + list(range(count, count + new))
        edges |= {tuple(sorted((mapping[a], mapping[b]))) for a, b in piece}
        if mode == "bars":
            for _ in range(rng.randint(1, 3)):
                edges.add((rng.randrange(count), rng.randrange(count, count + new)))
        count += new
    return count, edges


def fam_sparse_random(n, rng):
    allp = [(u, v) for u in range(n) for v in range(u + 1, n)]
    m = min(len(allp), rng.randint(int(1.4 * n), int(2.2 * n)))
    return n, set(rng.sample(allp, m))


def fam_lattice(size, rng):
    L = {16: 4, 32: 6, 64: 8, 128: 11}[size]
    p = rng.choice((0.6, 0.7, 0.8))
    return L * L, {e for e in triangular_lattice(L) if rng.random() < p}


def fam_geometric(size, rng):
    k = rng.choice((3, 4))
    pts = np.array([[rng.random(), rng.random()] for _ in range(size)])
    d = ((pts[:, None] - pts[None]) ** 2).sum(-1)
    edges = set()
    for i in range(size):
        for j in np.argsort(d[i])[1 : k + 1]:
            edges.add(tuple(sorted((i, int(j)))))
    return size, edges


def fam_braced_grid(size, rng):
    r, c = {16: (4, 4), 32: (4, 8), 64: (8, 8), 128: (8, 16)}[size]
    q = rng.choice((0.4, 0.6, 0.8))
    idx = lambda i, j: i * c + j  # noqa: E731
    edges = set()
    for i in range(r):
        for j in range(c):
            if i + 1 < r:
                edges.add((idx(i, j), idx(i + 1, j)))
            if j + 1 < c:
                edges.add((idx(i, j), idx(i, j + 1)))
            if i + 1 < r and j + 1 < c and rng.random() < q:
                edges.add((idx(i, j), idx(i + 1, j + 1)) if rng.random() < 0.5 else (idx(i, j + 1), idx(i + 1, j)))
    return r * c, {tuple(sorted(e)) for e in edges}


FAMILIES = {
    "laman_perturbed": fam_laman_perturbed,
    "glued": fam_glued,
    "sparse_random": fam_sparse_random,
    "lattice": fam_lattice,
    "geometric": fam_geometric,
    "braced_grid": fam_braced_grid,
}


# ----------------------------------------------------------------------------------------------- exact targets


def game_of(n, edges):
    g = PebbleGame(n)
    for e in edges:
        g.insert(*e)
    return g


def redundant(n, edges, q):
    return not game_of(n, edges).gather(*q)


def exact_closure(n, edges, game=None):
    """All-pairs closure with one reusable pebble state: each query is one gather on the shared game."""
    g = game or game_of(n, edges)
    R = np.zeros((n, n), dtype=np.uint8)
    for u in range(n):
        for v in range(u + 1, n):
            R[u, v] = R[v, u] = not g.gather(u, v)
    return R


def minimal_witness(n, edges, q, rng):
    w = list(edges)
    order = list(edges)
    rng.shuffle(order)
    for e in order:
        trial = [x for x in w if x != e]
        if redundant(n, trial, q):
            w = trial
    return w


def make_graph(job):
    kind, family, size, key, full_targets = job
    rng = random.Random(key)
    n, edges = relabel(*FAMILIES[family](size if size else rng.choice(TRAIN_SIZES), rng), rng)
    g = game_of(n, edges)
    out = {"key": key, "family": family, "n": n, "edges": edges, "rank": len(g.accepted)}
    if full_targets:
        out["peb"] = list(g.peb)
        reach = np.zeros((n, n), dtype=np.uint8)
        for s in range(n):
            stack, seen = [s], {s}
            while stack:
                for x in g.out[stack.pop()]:
                    if x not in seen:
                        seen.add(x)
                        stack.append(x)
            reach[s, sorted(seen - {s})] = 1
        out["reach"] = reach
    R = exact_closure(n, edges, g)
    out["R"] = R
    ne = non_edges(n, edges)
    red = [p for p in ne if R[p]]
    ind = [p for p in ne if not R[p]]
    if full_targets:
        out["edge_circ"] = [int(redundant(n, [x for x in edges if x != e], e)) for e in edges]
        if red:
            q = rng.choice(red)
            w = set(minimal_witness(n, edges, q, rng))
            out["wq"], out["wt"] = q, [int(e in w) for e in edges]
    k = min(5, len(red), len(ind))
    out["pairs"] = list(zip(rng.sample(red, k), rng.sample(ind, k), strict=True))
    if kind == "test":
        out["min_witness"] = [len(minimal_witness(n, edges, r, rng)) for r, _ in out["pairs"]]
    return out


def gen():
    from scripts.rigidity_radar_pilot import suites

    OUT.mkdir(parents=True, exist_ok=True)
    blocked = {bare_hash(r["num_nodes"], r["edges"]) for rows in suites().values() for r in rows}
    jobs = {
        "train": [("train", TRAIN_FAMILIES[i % 3], None, f"nc-train-{i}", True) for i in range(6300)],
        "val": [("val", f, None, f"nc-val-small-{f}-{i}", False) for f in TRAIN_FAMILIES for i in range(20)]
        + [("val", f, 32, f"nc-val-32-{f}-{i}", False) for f in TRAIN_FAMILIES for i in range(20)],
        "fresh": [("test", f, s, f"nc-fresh-{f}-{s}-{i}", False) for f in FRESH for s in BIG_SIZES for i in range(40)],
        "big": [("test", f, s, f"nc-big-{f}-{s}-{i}", False) for f in TRAIN_FAMILIES for s in (64, 128)
                for i in range(40)],
    }
    seen = set(blocked)
    with ProcessPoolExecutor(96) as pool:
        for split in ("val", "fresh", "big", "train"):
            t = time.time()
            graphs = []
            for g in pool.map(make_graph, jobs[split], chunksize=4):
                h = bare_hash(g["n"], g["edges"])
                if h in seen:  # never reuse a test graph or a graph from another split
                    continue
                seen.add(h)
                graphs.append(g)
            if split == "train":
                graphs = graphs[:6000]
                assert len(graphs) == 6000
            torch.save(graphs, OUT / f"{split}.pt")
            print(split, len(graphs), f"{time.time() - t:.0f}s", flush=True)


# ----------------------------------------------------------------------------------------------- model


def mlp(i, o, h):
    return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, o))


class ClosureNet(nn.Module):
    """Shared node + pair encoder, weight-shared recurrent rounds, mean and max pairwise composition."""

    def __init__(self, d=32, use_max=True):
        super().__init__()
        self.d, self.use_max = d, use_max
        self.pin, self.nin = nn.Linear(3, d), nn.Linear(2, d)
        self.A, self.B = mlp(d, d, d), mlp(d, d, d)
        self.ngru = nn.GRUCell(2 * d, d)
        self.pgru = nn.GRUCell((2 if use_max else 1) * d + 3 * d, d)
        self.h_closure, self.h_edge = mlp(d, 1, d), mlp(d, 1, d)
        self.h_reach, self.h_wit = mlp(3 * d, 1, d), mlp(3 * d, 1, d)
        self.h_node, self.h_rank = mlp(d, 3, d), mlp(d, 1, d)

    def encode(self, adj, mask, rounds, chunk=None):
        b, n, _ = adj.shape
        d = self.d
        m = mask.float()
        pm = (m[:, :, None] * m[:, None, :])[..., None]
        deg = adj.sum(-1)
        eye = torch.eye(n).expand(b, n, n)
        z0 = self.pin(torch.stack((adj, eye, torch.ones_like(adj)), -1)) * pm
        h = self.nin(torch.stack((deg / 4, torch.ones_like(deg)), -1)) * m[..., None]
        cnt = m.sum(1).clamp_min(1)[:, None, None]
        neg = ((1 - m) * -1e9)[:, None, :, None, None]
        z = z0
        for _ in range(rounds):
            every = (z * pm).sum(2) / cnt
            near = (z * adj[..., None]).sum(2) / deg.clamp_min(1)[..., None]
            h = self.ngru(torch.cat((every, near), -1).reshape(-1, 2 * d), h.reshape(-1, d)).reshape(b, n, d)
            h = h * m[..., None]
            a, c = self.A(z) * pm, self.B(z) * pm
            parts = [torch.einsum("buwd,bwvd->buvd", a, c) / cnt[..., None]]
            if self.use_max:
                step = chunk or n
                parts.append(torch.cat([(a[:, i : i + step, :, None] * c[:, None] + neg).amax(2)
                                        for i in range(0, n, step)], 1))
            hu, hv = h[:, :, None], h[:, None]
            x = torch.cat(parts + [(hu + hv).expand(b, n, n, d), hu * hv, z0], -1)
            z = self.pgru(x.reshape(b * n * n, -1), z.reshape(-1, d)).reshape(b, n, n, d)
            z = (z + z.transpose(1, 2)) * 0.5 * pm
        return z, h

    def closure(self, z):
        return self.h_closure(z).squeeze(-1)

    def witness(self, z, gi, qu, qv, a, b):
        zu_a, zv_b, zu_b, zv_a = z[gi, qu, a], z[gi, qv, b], z[gi, qu, b], z[gi, qv, a]
        return self.h_wit(torch.cat((zu_a * zv_b + zu_b * zv_a, z[gi, a, b], z[gi, qu, qv]), -1)).squeeze(-1)


# ----------------------------------------------------------------------------------------------- batching


def tensors(g):
    n = g["n"]
    adj = torch.zeros(n, n)
    if g["edges"]:
        e = torch.tensor(g["edges"])
        adj[e[:, 0], e[:, 1]] = adj[e[:, 1], e[:, 0]] = 1
    return adj


def collate(graphs, rng=None):
    b, N = len(graphs), max(g["n"] for g in graphs)
    adj = torch.zeros(b, N, N)
    mask = torch.zeros(b, N, dtype=torch.bool)
    R = torch.zeros(b, N, N)
    for i, g in enumerate(graphs):
        n = g["n"]
        adj[i, :n, :n] = tensors(g)
        mask[i, :n] = True
        R[i, :n, :n] = torch.from_numpy(g["R"].astype(np.float32))
    batch = {"adj": adj, "mask": mask, "R": R, "graphs": graphs}
    if "peb" not in graphs[0]:
        return batch
    batch["peb"] = torch.full((b, N), -100, dtype=torch.long)
    batch["reach"] = torch.zeros(b, N, N)
    batch["rank"] = torch.tensor([g["rank"] / max(1, 2 * g["n"] - 3) for g in graphs])
    gi, ea, eb, ec, wgi, wqu, wqv, wa, wb, wt = ([] for _ in range(10))
    qsel = []
    for i, g in enumerate(graphs):
        n = g["n"]
        batch["peb"][i, :n] = torch.tensor(g["peb"])
        batch["reach"][i, :n, :n] = torch.from_numpy(g["reach"].astype(np.float32))
        for (u, v), c in zip(g["edges"], g["edge_circ"], strict=True):
            gi.append(i), ea.append(u), eb.append(v), ec.append(c)
        if "wq" in g:
            for (u, v), t in zip(g["edges"], g["wt"], strict=True):
                wgi.append(i), wqu.append(g["wq"][0]), wqv.append(g["wq"][1]), wa.append(u), wb.append(v)
                wt.append(t)
        if rng is not None:
            ne = non_edges(n, g["edges"])
            cls = [[p for p in ne if g["R"][p] == k] for k in (0, 1)]
            cls = [c for c in cls if c] or [ne]
            qsel.append((i, *rng.choice(rng.choice(cls))))
    T = torch.tensor
    batch["edges"] = (T(gi), T(ea), T(eb), T(ec, dtype=torch.float32))
    batch["wit"] = (T(wgi, dtype=torch.long), T(wqu, dtype=torch.long), T(wqv, dtype=torch.long),
                    T(wa, dtype=torch.long), T(wb, dtype=torch.long), T(wt, dtype=torch.float32))
    if qsel:
        batch["query"] = T(qsel)
    return batch


def batches_by_size(graphs, size, rng=None):
    order = sorted(range(len(graphs)), key=lambda i: (graphs[i]["n"], i))
    chunks = [order[i : i + size] for i in range(0, len(order), size)]
    if rng is not None:
        rng.shuffle(chunks)
    return chunks


def loss_fn(model, batch, arm, rounds):
    spec = ARMS[arm]
    adj, mask = batch["adj"], batch["mask"]
    z, h = model.encode(adj, mask, rounds)
    logits = model.closure(z)
    b, n = mask.shape
    eye = torch.eye(n, dtype=torch.bool)
    pm = mask[:, :, None] & mask[:, None, :] & ~eye
    if spec.get("query_only"):
        i, u, v = batch["query"].T
        loss = F.binary_cross_entropy_with_logits(logits[i, u, v], batch["R"][i, u, v])
    else:
        sel = pm & (adj == 0)
        loss = F.binary_cross_entropy_with_logits(logits[sel], batch["R"][sel])
    aux = spec["aux"]
    if "edge" in aux:
        gi, ea, eb, ec = batch["edges"]
        loss = loss + 0.5 * F.binary_cross_entropy_with_logits(model.h_edge(z[gi, ea, eb]).squeeze(-1), ec)
    if "node" in aux:
        loss = loss + 0.5 * F.cross_entropy(model.h_node(h).reshape(-1, 3), batch["peb"].reshape(-1),
                                            ignore_index=-100)
    if "reach" in aux:
        hu, hv = h[:, :, None].expand(b, n, n, -1), h[:, None].expand(b, n, n, -1)
        r = model.h_reach(torch.cat((z, hu, hv), -1)).squeeze(-1)
        loss = loss + 0.5 * F.binary_cross_entropy_with_logits(r[pm], batch["reach"][pm])
    if "rank" in aux:
        m = mask.float()[..., None]
        pred = model.h_rank((h * m).sum(1) / m.sum(1)).squeeze(-1).sigmoid()
        loss = loss + 0.5 * F.mse_loss(pred, batch["rank"])
    if "witness" in aux and len(batch["wit"][0]):
        gi, qu, qv, a, bb, t = batch["wit"]
        loss = loss + 0.5 * F.binary_cross_entropy_with_logits(model.witness(z, gi, qu, qv, a, bb), t)
    return loss


@torch.no_grad()
def predict(model, graphs, rounds, size=8, chunk=None):
    """List of n x n closure logits (numpy), one per graph, in input order."""
    model.eval()
    out = [None] * len(graphs)
    for idx in batches_by_size(graphs, size):
        batch = collate([graphs[i] for i in idx]) if "R" in graphs[idx[0]] else bare_collate([graphs[i] for i in idx])
        z, _ = model.encode(batch["adj"], batch["mask"], rounds, chunk)
        logits = model.closure(z)
        for j, i in enumerate(idx):
            n = graphs[i]["n"]
            out[i] = logits[j, :n, :n].numpy()
    return out


def bare_collate(graphs):
    b, N = len(graphs), max(g["n"] for g in graphs)
    adj = torch.zeros(b, N, N)
    mask = torch.zeros(b, N, dtype=torch.bool)
    for i, g in enumerate(graphs):
        adj[i, : g["n"], : g["n"]] = tensors(g)
        mask[i, : g["n"]] = True
    return {"adj": adj, "mask": mask}


def score_graphs(graphs, logits):
    both, npairs, tp, tn, fp, fn = 0, 0, 0, 0, 0, 0
    pf_red, pf_ind = 0, 0
    for g, x in zip(graphs, logits, strict=True):
        n = g["n"]
        nonedge = np.ones((n, n), bool)
        for u, v in g["edges"]:
            nonedge[u, v] = nonedge[v, u] = False
        iu = np.triu_indices(n, 1)
        sel = nonedge[iu]
        y, p = g["R"][iu][sel].astype(bool), (x[iu] > 0)[sel]
        tp += int((y & p).sum())
        tn += int((~y & ~p).sum())
        fp += int((~y & p).sum())
        fn += int((y & ~p).sum())
        for r, i in g["pairs"]:
            ok_r, ok_i = x[r] > 0, x[i] <= 0
            both += int(ok_r and ok_i)
            pf_red += int(not ok_i)
            pf_ind += int(not ok_r)
            npairs += 1
    pos, neg = tp + fn, tn + fp
    return {
        "pairs": npairs,
        "strict_pair_acc": both / max(1, npairs),
        "pair_false_redundant": pf_red / max(1, npairs),
        "pair_false_independent": pf_ind / max(1, npairs),
        "all_pairs_queries": pos + neg,
        "all_pairs_errors": fp + fn,
        "all_pairs_acc": (tp + tn) / max(1, pos + neg),
        "false_redundant_rate": fp / max(1, neg),
        "false_independent_rate": fn / max(1, pos),
        "balanced_acc": 0.5 * (tp / max(1, pos) + tn / max(1, neg)),
    }


def val_key(model, val, rounds):
    s = score_graphs(val, predict(model, val, rounds))
    return (s["strict_pair_acc"], s["balanced_acc"]), s


def train(arm, seed, epochs=30):
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    data = torch.load(OUT / "train.pt", weights_only=False)
    val = torch.load(OUT / "val.pt", weights_only=False)
    model = ClosureNet(use_max=ARMS[arm].get("use_max", True))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    rng = random.Random(1000 + seed)
    best, history = None, []
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for idx in batches_by_size(data, 16, rng):
            batch = collate([data[i] for i in idx], rng)
            loss = loss_fn(model, batch, arm, 8)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += float(loss) * len(idx)
        key, s = val_key(model, val, 8)
        history.append({"epoch": epoch, "loss": total / len(data), "val": s, "seconds": time.time() - t0})
        print(arm, seed, epoch, f"{total / len(data):.4f}", f"{s['strict_pair_acc']:.3f}", f"{s['balanced_acc']:.4f}",
              f"{time.time() - t0:.0f}s", flush=True)
        if best is None or key > best[0]:
            best = (key, epoch, copy.deepcopy(model.state_dict()))
    model.load_state_dict(best[2])
    by_rounds = {}
    for r in ROUND_CHOICES:
        by_rounds[r] = val_key(model, val, r)
    rounds = max(ROUND_CHOICES, key=lambda r: (by_rounds[r][0], -r))
    torch.save({"state": best[2], "arm": arm, "seed": seed, "epoch": best[1], "rounds": rounds,
                "history": history, "val_by_rounds": {r: v[1] for r, v in by_rounds.items()}},
               OUT / f"{arm}_s{seed}.pt")
    print("selected", arm, seed, "epoch", best[1], "rounds", rounds, flush=True)


def load(arm, seed):
    ck = torch.load(OUT / f"{arm}_s{seed}.pt", weights_only=False)
    model = ClosureNet(use_max=ARMS[ck["arm"]].get("use_max", True))
    model.load_state_dict(ck["state"])
    model.eval()
    return model, ck


# ----------------------------------------------------------------------------------------------- evaluation


def suite_graphs(rows):
    """Unique base graphs of a model-card suite, and for each record (graph index, candidate)."""
    index, graphs, refs = {}, [], []
    for r in rows:
        key = (r["num_nodes"], tuple(sorted(map(tuple, r["edges"]))))
        if key not in index:
            index[key] = len(graphs)
            graphs.append({"n": r["num_nodes"], "edges": [tuple(e) for e in r["edges"]]})
        refs.append((index[key], tuple(r["candidate_edge"])))
    return graphs, refs


def witness_eval(model, graphs, rounds, limit=None):
    """Witness-head and closure-derived component witnesses for truly redundant pair queries, checked exactly."""
    res = {"queries": 0, "head_valid": 0, "component_valid": 0, "head_size": [], "component_size": [], "min_size": []}
    with torch.no_grad():
        for g in graphs[:limit]:
            if not g["pairs"]:
                continue
            b = bare_collate([g])
            z, _ = model.encode(b["adj"], b["mask"], rounds, chunk=16)
            R = model.closure(z)[0].numpy() > 0
            np.fill_diagonal(R, True)
            E = g["edges"]
            for (u, v), mn in zip([p[0] for p in g["pairs"]], g["min_witness"], strict=True):
                res["queries"] += 1
                a = torch.tensor([e[0] for e in E])
                bb = torch.tensor([e[1] for e in E])
                k = len(E)
                s = model.witness(z, torch.zeros(k, dtype=torch.long), torch.full((k,), u), torch.full((k,), v), a, bb)
                head = [e for e, x in zip(E, s.tolist(), strict=True) if x > 0]
                comp = [(x, y) for x, y in E if R[u, x] and R[u, y] and R[v, x] and R[v, y]]
                for name, w in (("head", head), ("component", comp)):
                    if redundant(g["n"], w, (u, v)):
                        res[f"{name}_valid"] += 1
                        res[f"{name}_size"].append(len(w) / mn)
                res["min_size"].append(mn)
    q = max(1, res["queries"])
    return {
        "queries": res["queries"],
        "head_valid": res["head_valid"] / q,
        "component_valid": res["component_valid"] / q,
        "head_size_over_minimal": float(np.median(res["head_size"])) if res["head_size"] else None,
        "component_size_over_minimal": float(np.median(res["component_size"])) if res["component_size"] else None,
    }


def eval_one(job):
    arm, seed = job
    torch.set_num_threads(4)
    from scripts.rigidity_radar_pilot import metrics, suites

    model, ck = load(arm, seed)
    rounds = ck["rounds"]
    out = {"epoch": ck["epoch"], "rounds": rounds, "val": ck["val_by_rounds"][rounds]}
    tests = suites()
    decisions = {}
    for name, rows in tests.items():
        graphs, refs = suite_graphs(rows)
        logits = predict(model, graphs, rounds, size=4, chunk=16)
        decisions[name] = np.array([logits[gi][c] > 0 for gi, c in refs])
        y = np.array([r["label"] for r in rows])
        out.setdefault("card_errors", {})[name] = {
            "false_redundant": int((decisions[name] & (y == 0)).sum()),
            "false_independent": int((~decisions[name] & (y == 1)).sum()),
            "queries": len(rows),
        }
    out["model_card"] = metrics(tests, decisions)
    for split in ("fresh", "big"):
        graphs = torch.load(OUT / f"{split}.pt", weights_only=False)
        logits = predict(model, graphs, rounds, size=4, chunk=16)
        cells, groups = {}, {}
        for g, x in zip(graphs, logits, strict=True):
            groups.setdefault(f"{g['family']}@{g['key'].split('-')[3]}", []).append((g, x))
        for k, v in groups.items():
            cells[k] = score_graphs([a for a, _ in v], [b for _, b in v])
        out[split] = cells
        out[f"{split}_witness"] = {k: witness_eval(model, [a for a, _ in v], rounds, limit=10) for k, v in groups.items()}
    print("evaluated", arm, seed, flush=True)
    return arm, seed, out


def evaluate():
    jobs = [(a, s) for a in ARMS for s in range(3) if (OUT / f"{a}_s{s}.pt").exists()]
    result = {}
    with ProcessPoolExecutor(len(jobs)) as pool:
        for arm, seed, out in pool.map(eval_one, jobs):
            result.setdefault(arm, {})[seed] = out
            (OUT / "evaluation.json").write_text(json.dumps(result, indent=1, default=float))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("gen", "train", "evaluate"))
    p.add_argument("--arm", default="full")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=30)
    a = p.parse_args()
    if a.cmd == "gen":
        gen()
    elif a.cmd == "train":
        train(a.arm, a.seed, a.epochs)
    else:
        evaluate()


if __name__ == "__main__":
    main()
