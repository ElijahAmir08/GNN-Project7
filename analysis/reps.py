"""Shared helpers for A10-A14 (see notes/preregistration.md, "Representation geometry and matroid consistency").

Representations of frozen checkpoints (no training): head-space candidate vectors and mean-pooled states per layer /
round, for MPNN (exp3C), GIN (exp3D), pair-state A' and F, plus same-architecture untrained networks. Localization is
off for these four (as in Experiment 7), so original vertex ids are what the network sees.
"""

from __future__ import annotations

import sys
from pathlib import Path

import networkx as nx
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.build_cert_targets import greedy_certificate  # noqa: E402
from scripts.diag_common import checkpoints  # noqa: E402
from scripts.mech_probe import F_ROUNDS, MODELS, pair_state_rounds, untrained_like  # noqa: E402
from src.data import record_to_data  # noqa: E402
from src.localize import candidate_block  # noqa: E402
from src.oracle import rigidity_rank  # noqa: E402

__all__ = ["MODELS", "load_models", "reps", "is_pairstate", "light_features", "rank_avg", "spearman"]


def is_pairstate(m):
    return hasattr(m, "pair_states")


def load_models(run, untrained=False):
    """Yields (seed, model) with localization off; F uses its Experiment 6 rounds."""
    if untrained:
        for s in range(5):
            m = untrained_like(run, s)
            if is_pairstate(m):
                m.rounds = 10
            yield s, m
        return
    for s, m in checkpoints(run):
        if run.startswith("e6F"):
            m.rounds = F_ROUNDS[s]
        m.localize = False
        yield s, m


@torch.no_grad()
def reps(model, recs, rounds=None):
    """Per record and layer key: (candidate head vector, pooled vector).
    MPNN / GIN keys 1-4 and 'all'; pair-state keys = `rounds` (default 1, 2, 4, 8) plus 'chosen'.
    Returns dict key -> (H [n_recs, d], P [n_recs, d])."""
    out = {}
    ps = is_pairstate(model)
    for r in recs:
        d = record_to_data(r)
        u, v = r["candidate_edge"]
        if ps:
            spec = sorted(set(rounds or (1, 2, 4, 8)) | {model.rounds})
            zs = pair_state_rounds(model, d, spec)
            items = {t: zs[t] for t in spec if rounds is None or t in rounds}
            items["chosen"] = zs[model.rounds]
            for k, z in items.items():
                out.setdefault(k, ([], []))
                out[k][0].append(z[u, v].numpy())
                out[k][1].append(z.mean((0, 1)).numpy())
        else:
            h = model.node_embeddings(d.x, d.edge_index, torch.zeros(d.x.size(0), dtype=torch.long))
            F0 = d.x.size(1)
            hid = (h.size(1) - F0) // 4
            lay = {t: h[:, F0 + hid * (t - 1): F0 + hid * t] for t in (1, 2, 3, 4)}
            lay["all"] = h
            for k, hh in lay.items():
                out.setdefault(k, ([], []))
                out[k][0].append(torch.cat([hh[u] + hh[v], hh[u] * hh[v]]).numpy())
                out[k][1].append(hh.mean(0).numpy())
    return {k: (np.array(a), np.array(b)) for k, (a, b) in out.items()}


def decision_key(model):
    return "chosen" if is_pairstate(model) else "all"


def _rigid_components(nb, eb):
    try:
        from src.rigidity_labels import make_graph
        return len(make_graph(nb, eb).rigid_components(dim=2))
    except Exception:  # noqa: BLE001
        return np.nan


def light_features(r):
    """Mathematical quantities for RSA (all exact): n, m, density, degree histogram, nullity, dof, block dof,
    rigid components of the block, witness (greedy minimal certificate size, redundant only), label."""
    n, E, c = r["num_nodes"], [tuple(e) for e in r["edges"]], tuple(r["candidate_edge"])
    m = len(E)
    g = nx.Graph()
    g.add_nodes_from(range(n))
    g.add_edges_from(E)
    deg = np.bincount([min(dd, 15) for _, dd in g.degree], minlength=16) / n
    rank = rigidity_rank(n, E)
    B = candidate_block(n, E, c)
    if B is None:
        bdof, rc = np.nan, np.nan
    else:
        idx = {w: i for i, w in enumerate(sorted(B))}
        EB = [(idx[a], idx[b]) for a, b in E if a in idx and b in idx]
        bdof = 2 * len(B) - 3 - rigidity_rank(len(B), EB)
        rc = _rigid_components(len(B), EB)
    wit = len(greedy_certificate(n, E, c)) if r["label"] == 1 else np.nan
    return {"logn": np.log(n), "m": m, "density": m / n, "deg": deg.tolist(), "nullity": m - rank,
            "dof": 2 * n - 3 - rank, "block_dof": bdof, "rigid_comps": rc, "witness": wit, "label": r["label"]}


def rank_avg(x):
    """Average ranks with ties (scipy is not installed)."""
    x = np.asarray(x, float)
    _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    start = np.concatenate([[0], np.cumsum(cnt)[:-1]])
    return (start + (cnt + 1) / 2.0)[inv]


def spearman(a, b):
    ra, rb = rank_avg(a), rank_avg(b)
    if ra.std() == 0 or rb.std() == 0:
        return np.nan
    return float(np.corrcoef(ra, rb)[0, 1])
