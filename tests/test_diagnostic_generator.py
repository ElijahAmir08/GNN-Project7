import random

import networkx as nx

from src.circuit_generator import wheel_circuit
from src.diagnostic_generator import (
    TRAIN_TYPES, block_stats, is_circuit, k34, make_pair_meta, pad_pair, random_circuit, to_records)


def _pair(seed=3, k=3):
    rng = random.Random(seed)
    types = list(TRAIN_TYPES.values())
    comps = [types[rng.randrange(3)]() for _ in range(k)]
    decoys = [types[rng.randrange(3)]() for _ in range(3)]
    return rng, make_pair_meta(rng, comps, "chain", decoys)


def test_labels_follow_block_count_rule():
    rng, pm = _pair()
    for r in to_records(pm, "t", "circuit_chain", rng):
        assert r["label"] == r["intended_label"]
        assert (r["block_slack"] == 0) == (r["label"] == 1)


def test_padding_keeps_labels_and_block_but_grows_n():
    rng, pm = _pair()
    base = to_records(pm, "t", "circuit_chain", random.Random(0))
    for fam in ("laman", "circuit", "tree"):
        pp = pad_pair(pm, fam, 40, rng)
        assert pp is not None
        recs = to_records(pp, "p", "circuit_chain", random.Random(1))
        for a, b in zip(base, recs):
            assert b["num_nodes"] >= 38 > a["num_nodes"]
            assert b["label"] == a["label"] and b["block_size"] == a["block_size"]
            assert len(b["pad_vertices"]) == b["num_nodes"] - a["num_nodes"]
            # padding vertices are outside the candidate's block
            _, _, _, blk = block_stats(b["num_nodes"], [tuple(e) for e in b["edges"]], tuple(b["candidate_edge"]))
            assert not set(b["pad_vertices"]) & blk


def test_one_step_decisive_edge_is_across_the_boundary():
    rng = random.Random(5)
    pm = make_pair_meta(rng, [TRAIN_TYPES["K4"](), TRAIN_TYPES["W5"]()], "chain", [TRAIN_TYPES["W5"]()],
                        tries=80, f_min_comp_dist=1)
    assert pm is not None and pm["f_comp_dist"] == 1


def test_unseen_circuits_are_circuits_and_not_wheels():
    n, e = random_circuit(7, random.Random(2))
    assert n == 7 and is_circuit(n, e)
    g = nx.Graph(e)
    assert not nx.is_isomorphic(g, nx.Graph(wheel_circuit(6)[1]))
    assert is_circuit(*k34())


def test_k4_plus_ear_breaks_block_count_rule():
    from src.oracle import is_redundant
    E = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3), (2, 4), (4, 5), (3, 5)]
    _, slack, _, _ = block_stats(6, E, (3, 4))
    assert slack == 0 and not is_redundant(6, E, (3, 4))  # count says redundant, rigidity says independent


def test_counterexample_pairs_share_block_and_differ_in_label():
    from src.counterexample_generator import make_cx_pair, to_cx_records
    for fam in ("body", "twin", "bodybar"):
        got = make_cx_pair(fam, random.Random(1))
        assert got is not None
        a, b = to_cx_records(*got, "t", fam, random.Random(2))
        assert (a["label"], b["label"]) == (0, 1)
        assert a["block_slack"] == b["block_slack"] and a["block_size"] == b["block_size"]
        if fam == "bodybar":
            assert nx.edge_connectivity(nx.Graph([tuple(e) for e in a["edges"]])) >= 3
