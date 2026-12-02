"""Small interpretable models (scikit-learn is not installed): depth-limited CART and L1 logistic regression."""

from __future__ import annotations

import numpy as np


def _gini(y):
    if len(y) == 0:
        return 0.0
    p = y.mean()
    return 2 * p * (1 - p)


class Tree:
    """Binary classification tree, axis-aligned splits, depth <= max_depth, leaves >= min_leaf samples."""

    def __init__(self, max_depth=3, min_leaf=20):
        self.max_depth, self.min_leaf = max_depth, min_leaf

    def fit(self, X, y, names):
        self.names = names
        self.root = self._grow(np.asarray(X, float), np.asarray(y, float), 0)
        return self

    def _grow(self, X, y, depth):
        node = {"p": float(y.mean()) if len(y) else 0.5, "n": int(len(y))}
        if depth >= self.max_depth or len(y) < 2 * self.min_leaf or y.min() == y.max():
            return node
        best = None
        for j in range(X.shape[1]):
            xs = X[:, j]
            ok = ~np.isnan(xs)
            vals = np.unique(xs[ok])
            if len(vals) < 2:
                continue
            for t in np.unique(np.quantile(vals, np.linspace(0.05, 0.95, 19))):
                left = ok & (xs <= t)
                right = ~left
                if left.sum() < self.min_leaf or right.sum() < self.min_leaf:
                    continue
                g = left.mean() * _gini(y[left]) + right.mean() * _gini(y[right])
                if best is None or g < best[0]:
                    best = (g, j, t, left, right)
        if best is None or best[0] >= _gini(y) - 1e-9:
            return node
        _, j, t, left, right = best
        node.update(feat=j, thr=float(t), left=self._grow(X[left], y[left], depth + 1),
                    right=self._grow(X[right], y[right], depth + 1))
        return node

    def _pred(self, node, x):
        while "feat" in node:
            v = x[node["feat"]]
            node = node["left"] if (not np.isnan(v) and v <= node["thr"]) else node["right"]
        return node["p"]

    def predict_proba(self, X):
        return np.array([self._pred(self.root, x) for x in np.asarray(X, float)])

    def rules(self, node=None, depth=0):
        node = node or self.root
        if "feat" not in node:
            return [f"{'  ' * depth}-> P(redundant prediction) = {node['p']:.2f} (n={node['n']})"]
        name = self.names[node["feat"]]
        return ([f"{'  ' * depth}if {name} <= {node['thr']:.3g}:"] + self.rules(node["left"], depth + 1)
                + [f"{'  ' * depth}else ({name} > {node['thr']:.3g}):"] + self.rules(node["right"], depth + 1))


def l1_logistic(X, y, lam=0.01, steps=3000, lr=0.1):
    """Proximal gradient (ISTA) for L1-penalized logistic regression on standardized X. Returns (w, b, mu, sd)."""
    X = np.asarray(X, float)
    mu, sd = np.nanmean(X, 0), np.nanstd(X, 0) + 1e-9
    Z = np.nan_to_num((X - mu) / sd)
    w, b = np.zeros(Z.shape[1]), 0.0
    for _ in range(steps):
        p = 1 / (1 + np.exp(-(Z @ w + b)))
        gw, gb = Z.T @ (p - y) / len(y), (p - y).mean()
        w = w - lr * gw
        w = np.sign(w) * np.maximum(np.abs(w) - lr * lam, 0)
        b -= lr * gb
    return w, b, mu, sd


def l1_predict(model, X):
    w, b, mu, sd = model
    Z = np.nan_to_num((np.asarray(X, float) - mu) / sd)
    return 1 / (1 + np.exp(-(Z @ w + b)))


def auroc(s, y):
    s, y = np.asarray(s, float), np.asarray(y, int)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())
