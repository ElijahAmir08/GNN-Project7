"""Shared helpers for the Experiment 5 diagnostics (see notes/preregistration.md)."""

from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch_geometric.loader import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import NUM_NODE_FEATURES, record_to_data  # noqa: E402
from src.localize import localize_record, resistance_features  # noqa: E402
from src.models import model_from_config  # noqa: E402

GEN = ROOT / "data_new/generated"
# Existing checkpoints. Pair-state rounds are the per-seed validation-chosen counts from Experiment 4
# (results/eval_experiment4_wlfix.md); they are not re-selected on any diagnostic set.
EXISTING = {"exp3C_mpnn": None, "exp3D_gin": None, "pairstate_circ": [10, 12, 10, 12, 12]}


def records(name, split=None):
    rs = json.loads((GEN / name).read_text())["records"]
    return [r for r in rs if split is None or r.get("split") == split]


def checkpoints(run):
    """Yields (seed_index, model) for results/<run>/seed*/model.pt, or for results/<run>_s*/seed*/model.pt."""
    paths = sorted((ROOT / "results" / run).glob("seed*/model.pt")) or sorted(
        (ROOT / "results").glob(f"{run}_s*/seed*/model.pt"))
    rounds = EXISTING.get(run)
    for i, ck_path in enumerate(paths):
        ck = torch.load(ck_path, weights_only=False)
        m = model_from_config(ck["config"], NUM_NODE_FEATURES)
        m.load_state_dict(ck["state_dict"])
        m.eval()
        m.localize = bool(ck["config"].get("localize", False))  # Experiment 6; toggled for the 2x2 controls
        if rounds is not None:
            m.rounds = rounds[i]
        yield i, m


def model_input(model, r):
    """Record -> record the network sees (None: no common block, prediction 'independent' by the lemma)."""
    if getattr(model, "localize", False):
        r = localize_record(r)
        if r is None:
            return None
    if getattr(model, "readout", None) == "rgate":
        r = dict(r, res=resistance_features(r))
    return r


@torch.no_grad()
def logits(model, recs, bs=64):
    """[len(recs), 2] logits; records without a common block under localization get (0, -inf)."""
    out = torch.zeros(len(recs), 2)
    out[:, 1] = -float("inf")
    todo, datas = [], []
    for i, r in enumerate(recs):
        x = model_input(model, r)
        if x is not None:
            todo.append(i)
            datas.append(record_to_data(x))
    rg = getattr(model, "readout", None) == "rgate"
    res = []
    for b in DataLoader(datas, batch_size=bs):
        res.append(model(b.x, b.edge_index, b.batch, b.candidate, res=b.res) if rg
                   else model(b.x, b.edge_index, b.batch, b.candidate))
    if todo:
        out[torch.tensor(todo)] = torch.cat(res)
    return out


def predict(model, recs, bs=64):
    return logits(model, recs, bs).argmax(-1).tolist()


def pair_acc(recs, pred):
    """Fraction of pairs with both members correct."""
    pairs = collections.defaultdict(list)
    for r, p in zip(recs, pred):
        pairs[r["pair_id"]].append(p == r["label"])
    return float(np.mean([all(v) for v in pairs.values()])) if pairs else float("nan")


def ms(v, d=2):
    v = [x for x in v if x == x]
    return f"{np.mean(v):.{d}f}±{np.std(v):.{d}f}" if v else "–"


def fit_logistic(X, y, l2=1e-3, steps=200):
    X = torch.as_tensor(X, dtype=torch.float)
    y = torch.as_tensor(y, dtype=torch.float)
    w = torch.zeros(X.size(1), requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=steps, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(X @ w + b, y) + l2 * (w ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach().numpy(), float(b.detach())


def auroc(scores, labels):
    s, lab = np.asarray(scores, float), np.asarray(labels, int)
    pos, neg = s[lab == 1], s[lab == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    ranks = np.empty(len(order))
    allv = np.concatenate([pos, neg])[order]
    # average ranks for ties
    i = 0
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and allv[j + 1] == allv[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))
