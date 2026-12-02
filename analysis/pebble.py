"""Instrumented (2,3)-pebble game (Jacobs & Hendrickson 1997; Lee & Streinu 2008) for generic 2D rigidity.

Each vertex starts with 2 pebbles. An edge (u, v) is accepted (independent) iff 4 pebbles can be gathered on u and v
by reversing directed paths; an accepted edge is oriented away from the endpoint that pays one pebble. The number of
accepted edges equals the generic rigidity rank. `work` counts vertex visits in the pebble searches, so it measures
the search effort of this exact algorithm. It depends on the edge order, so callers average it over several orders.
"""

from __future__ import annotations

import random


class PebbleGame:
    def __init__(self, n: int):
        self.n = n
        self.peb = [2] * n
        self.out = [set() for _ in range(n)]  # directed pebble graph: w -> x
        self.work = 0
        self.accepted = []
        self.rejected = []

    def _find(self, root, blocked):
        """DFS from root along out-edges for a vertex (not in blocked) holding a free pebble; reverse the path and move
        the pebble to root. Returns True on success."""
        parent = {root: None}
        stack = [root]
        while stack:
            w = stack.pop()
            self.work += 1
            if w != root and w not in blocked and self.peb[w] > 0:
                x = w  # reverse the path root -> ... -> w, moving one pebble from w to root
                while parent[x] is not None:
                    p = parent[x]
                    self.out[p].discard(x)
                    self.out[x].add(p)
                    x = p
                self.peb[w] -= 1
                self.peb[root] += 1
                return True
            for x in self.out[w]:
                if x not in parent:
                    parent[x] = w
                    stack.append(x)
        return False

    def gather(self, u, v):
        while self.peb[u] + self.peb[v] < 4:
            if self.peb[u] < 2 and self._find(u, {v}):
                continue
            if self.peb[v] < 2 and self._find(v, {u}):
                continue
            return False
        return True

    def insert(self, u, v) -> bool:
        if u == v:
            raise ValueError("self loop")
        if self.gather(u, v):
            a, b = (u, v) if self.peb[u] >= self.peb[v] else (v, u)
            self.peb[a] -= 1
            self.out[a].add(b)
            self.accepted.append((u, v))
            return True
        self.rejected.append((u, v))
        return False


def pebble_rank(n, edges, order_seed=None):
    es = list(edges)
    if order_seed is not None:
        random.Random(order_seed).shuffle(es)
    g = PebbleGame(n)
    for u, v in es:
        g.insert(u, v)
    return len(g.accepted), g.work


def candidate_work(n, edges, cand, orders=5):
    """Mean pebble-search work to decide the candidate after inserting the base edges in a random order, and the
    mean total work, over `orders` orders. Also returns the decision (True = independent)."""
    cw, tw, dec = [], [], set()
    for s in range(orders):
        es = list(edges)
        random.Random(s).shuffle(es)
        g = PebbleGame(n)
        for u, v in es:
            g.insert(u, v)
        before = g.work
        dec.add(g.insert(*cand))
        cw.append(g.work - before)
        tw.append(g.work)
    assert len(dec) == 1, "pebble game decision must not depend on the order"
    return sum(cw) / orders, sum(tw) / orders, dec.pop()
