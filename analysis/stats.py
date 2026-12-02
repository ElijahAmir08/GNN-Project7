"""Statistics shared by the discovery analyses: cluster bootstrap (clusters = base structures, seeds resampled
separately), Holm correction, variance inflation factors."""

from __future__ import annotations

import numpy as np


def cluster_boot(values, clusters, B=2000, seed=0):
    """values: array [seeds, records] (or [records]); clusters: label per record (records from one base structure
    share a label). Resamples seeds and clusters. Returns (mean, lo, hi) of the overall mean."""
    v = np.atleast_2d(np.asarray(values, float))
    cl = np.asarray(clusters)
    uniq = np.unique(cl)
    idx = {c: np.where(cl == c)[0] for c in uniq}
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(B):
        ss = rng.integers(0, v.shape[0], v.shape[0])
        pick = np.concatenate([idx[c] for c in rng.choice(uniq, len(uniq))])
        out.append(np.nanmean(v[ss][:, pick]))
    return float(np.nanmean(v)), float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def boot_p_greater(values, clusters, threshold=0.0, B=4000, seed=0):
    """One-sided bootstrap p-value for mean(values) > threshold (cluster + seed resampling)."""
    v = np.atleast_2d(np.asarray(values, float))
    cl = np.asarray(clusters)
    uniq = np.unique(cl)
    idx = {c: np.where(cl == c)[0] for c in uniq}
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(B):
        ss = rng.integers(0, v.shape[0], v.shape[0])
        pick = np.concatenate([idx[c] for c in rng.choice(uniq, len(uniq))])
        hits += np.nanmean(v[ss][:, pick]) <= threshold
    return (hits + 1) / (B + 1)


def holm(pvals):
    """Holm-Bonferroni adjusted p-values (same order as given)."""
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(running, 1.0)
    return adj


def vif(X):
    X = np.asarray(X, float)
    X = X[~np.isnan(X).any(1)]
    out = []
    for j in range(X.shape[1]):
        o = np.delete(X, j, 1)
        A = np.c_[o, np.ones(len(o))]
        coef, *_ = np.linalg.lstsq(A, X[:, j], rcond=None)
        r2 = 1 - ((X[:, j] - A @ coef) ** 2).sum() / max(((X[:, j] - X[:, j].mean()) ** 2).sum(), 1e-12)
        out.append(1 / max(1 - r2, 1e-9))
    return out
