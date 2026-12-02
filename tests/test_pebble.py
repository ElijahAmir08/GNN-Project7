import random

from analysis.pebble import candidate_work, pebble_rank
from src.laman import random_laman_graph
from src.oracle import is_redundant, rigidity_rank


def test_pebble_rank_matches_oracle_on_random_graphs():
    rng = random.Random(0)
    for t in range(60):
        n = rng.randint(4, 14)
        pairs = [(a, b) for a in range(n) for b in range(a + 1, n)]
        edges = rng.sample(pairs, rng.randint(n, min(len(pairs), 3 * n)))
        r, _ = pebble_rank(n, edges, order_seed=t)
        assert r == rigidity_rank(n, edges)


def test_pebble_decision_matches_oracle_and_laman_is_full_rank():
    rng = random.Random(1)
    for n in range(4, 12):
        lam = random_laman_graph(n, rng)
        assert pebble_rank(n, lam, order_seed=n)[0] == 2 * n - 3
        non = [(a, b) for a in range(n) for b in range(a + 1, n) if (a, b) not in set(lam)]
        base = lam[:-2]
        for c in non[:4]:
            _, _, indep = candidate_work(n, base, c, orders=3)
            assert indep == (not is_redundant(n, base, c))
