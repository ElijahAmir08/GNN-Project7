"""Experiment 11 comparisons: score the earlier models on the fresh and larger in-family matched pairs, and RSP-Net
on the eight model-card tests (see notes/neural_closure_preregistration.md).

Writes results/neural_closure/baselines.json.
"""

from __future__ import annotations

import copy
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from scripts.neural_closure import OUT

MODELS = {
    "MPNN (exp3C)": ("exp3C_mpnn", None),
    "pair-state (A')": ("pairstate_circ", None),
    "pair-state + padding (F)": ("e6F_pairstate", 10),
}


def pair_records(graphs):
    """Matched same-graph pairs as candidate records, in (redundant, independent) order."""
    recs = []
    for gi, g in enumerate(graphs):
        for k, (r, i) in enumerate(g["pairs"]):
            for cand, label in ((r, 1), (i, 0)):
                recs.append({"num_nodes": g["n"], "edges": [list(e) for e in sorted(g["edges"])],
                             "candidate_edge": list(cand), "label": label, "pair_id": f"{gi}-{k}", "graph": gi,
                             "graph_id": f"{g['key']}-{k}-{label}"})
    return recs


def pair_metrics(pred):
    """pred: bool redundant decisions in (redundant, independent) pair order."""
    p = np.asarray(pred, bool).reshape(-1, 2)
    if not len(p):
        return {"pairs": 0}
    return {"pairs": len(p), "strict_pair_acc": float((p[:, 0] & ~p[:, 1]).mean()),
            "pair_false_redundant": float(p[:, 1].mean()), "pair_false_independent": float((~p[:, 0]).mean())}


def cells():
    out = {}
    for split in ("fresh", "big"):
        for g in torch.load(OUT / f"{split}.pt", weights_only=False):
            out.setdefault(f"{split}:{g['family']}@{g['key'].split('-')[3]}", []).append(g)
    return out


def rsp_model(seed):
    from scripts.diag_common import checkpoints
    from scripts.rigidity_rsp_pilot import RSPNet

    backbone = dict(checkpoints("e6F_pairstate"))[seed]
    model = RSPNet(copy.deepcopy(backbone), 3, True, 4)
    model.load_state_dict(torch.load(f"results/rigidity_rsp_replay/{seed}_feedback.pt", weights_only=True))
    return model.eval()


@torch.no_grad()
def rsp_predict(model, recs):
    from scripts.rigidity_rsp_pilot import collate, prepare

    pred = []
    for i in range(0, len(recs), 8):
        adj, cand, masks, _, present, _ = collate([prepare(r) for r in recs[i : i + 8]])
        score = model(adj, cand, masks)[0]
        pred.extend(((score > 0) & present).tolist())
    return np.array(pred, bool)


@torch.no_grad()
def pebble_predict(seed, recs):
    from scripts.rigidity_pebble_reach import NeuralDecodeGame, Reach

    model = Reach()
    model.load_state_dict(torch.load(f"results/rigidity_pebble_reach_{seed}.pt", weights_only=True))
    model.eval()
    pred, base = [], {}
    for r in recs:
        key = r["graph"]
        if key not in base:
            game = NeuralDecodeGame(r["num_nodes"], model)
            for e in r["edges"]:
                game.insert(*e)
            base = {key: game}
        game = copy.deepcopy(base[key])
        pred.append(not game.insert(*r["candidate_edge"]))
    return np.array(pred, bool)


def job(spec):
    kind, name, seed, cell = spec
    torch.set_num_threads(2)
    if kind == "card":  # RSP-Net on the model-card tests
        from scripts.rigidity_radar_pilot import metrics, suites

        tests = suites()
        model = rsp_model(seed)
        return spec, metrics(tests, {k: rsp_predict(model, v) for k, v in tests.items()})
    recs = pair_records(cells()[cell])
    if not recs:
        return spec, {"pairs": 0}
    if name == "RSP-Net":
        pred = rsp_predict(rsp_model(seed), recs)
    elif name == "pebble GNN":
        pred = pebble_predict(seed, recs)
    else:
        from scripts.diag_common import checkpoints, logits

        run, rounds = MODELS[name]
        model = dict(checkpoints(run))[seed]
        if rounds is not None:
            model.rounds = rounds
        x = logits(model, recs, bs=16)
        pred = (x[:, 1] > x[:, 0]).numpy()
    return spec, pair_metrics(pred)


def main():
    names = list(cells())
    specs = [("card", "RSP-Net", s, None) for s in (0, 1)]
    for cell in names:
        specs += [("pairs", m, s, cell) for m in MODELS for s in range(3)]
        specs += [("pairs", "RSP-Net", s, cell) for s in (0, 1)]
        specs += [("pairs", "pebble GNN", s, cell) for s in range(3)]
    specs.sort(key=lambda s: ("128" not in str(s[3]), s[1] != "pebble GNN"))  # slowest first
    result = {}
    with ProcessPoolExecutor(64) as pool:
        for (kind, name, seed, cell), out in pool.map(job, specs):
            result.setdefault(kind, {}).setdefault(name, {}).setdefault(str(cell), {})[seed] = out
            (OUT / "baselines.json").write_text(json.dumps(result, indent=1))
            print(kind, name, seed, cell, out.get("strict_pair_acc", out), flush=True)


if __name__ == "__main__":
    main()
