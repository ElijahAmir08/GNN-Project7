import torch
from torch_geometric.loader import DataLoader

from src.data import NUM_NODE_FEATURES, record_to_data
from src.pairstate import PairStateReasoner
from src.wl_family import pair_records


def rec(edges, cand, n, label=0):
    return {"graph_id": "t", "num_nodes": n, "edges": edges, "candidate_edge": cand, "label": label, "circuit_edges": None}


def model(rounds=4, seed=0):
    torch.manual_seed(seed)
    m = PairStateReasoner(NUM_NODE_FEATURES, hidden=16, num_layers=rounds).eval()
    return m


def test_permutation_and_endpoint_swap_invariance():
    m = model()
    edges = [(0, 1), (0, 2), (1, 2), (1, 3), (2, 4), (3, 4)]
    d = record_to_data(rec([list(e) for e in edges], [0, 3], 5))
    out = m(d.x, d.edge_index, None, d.candidate)
    perm = [3, 0, 4, 1, 2]
    p_edges = sorted(sorted((perm[u], perm[v])) for u, v in edges)
    pd = record_to_data(rec(p_edges, sorted([perm[0], perm[3]]), 5))
    pd.candidate = torch.tensor([[perm[3], perm[0]]])          # endpoints given in swapped order
    assert torch.allclose(out, m(pd.x, pd.edge_index, None, pd.candidate), atol=1e-5)


def test_batched_equals_single_despite_padding():
    m = model()
    r1 = rec([[0, 1], [0, 2], [1, 2], [2, 3]], [0, 3], 4)
    r2 = rec([[0, 1], [0, 4], [1, 2], [2, 3], [3, 4], [4, 5], [5, 6]], [1, 6], 7)
    d1, d2 = record_to_data(r1), record_to_data(r2)
    batch = next(iter(DataLoader([d1, d2], batch_size=2)))
    out_b = m(batch.x, batch.edge_index, batch.batch, batch.candidate)
    out_s = torch.cat([m(d.x, d.edge_index, None, d.candidate) for d in (d1, d2)])
    assert torch.allclose(out_b, out_s, atol=1e-5)


def test_states_are_symmetric_and_rounds_changeable():
    m = model()
    d = record_to_data(rec([[0, 1], [1, 2], [2, 3]], [0, 3], 4))
    for r in (2, 8):
        m.rounds = r
        z, _, _ = m.pair_states(d.x, d.edge_index, None, d.candidate)
        assert torch.allclose(z, z.transpose(1, 2), atol=1e-6)


def test_wheel_hinge_separation_before_training_and_its_fading():
    """Expressivity check only (not a result). Untrained, the pair-state model
    separates the k = 3 wheel/hinge pair (1-WL models cannot), but the gap at the
    candidate pair fades to rounding level by k = 6: the same signal-fading
    barrier as DS-GIN (recorded before training in the pre-registration)."""
    m = model(rounds=8).double()
    gaps = {}
    for k in (3, 6):
        a, b = (record_to_data(r) for r in pair_records(k))
        oa = m(a.x.double(), a.edge_index, None, a.candidate)
        ob = m(b.x.double(), b.edge_index, None, b.candidate)
        gaps[k] = (oa - ob).abs().max().item()
    assert gaps[3] > 1e-10           # separated (absolute gap; no relative tolerance)
    assert gaps[6] < 1e-3 * gaps[3]  # but the signal has faded by k = 6


def test_bottleneck_prediction_depends_only_on_selected_subgraph():
    """Experiment 7: with the selection fixed, deleting unselected edges or adding an isolated vertex leaves the
    classifier's output unchanged (it sees only the selected edges and their endpoints plus the candidate)."""
    from src.bottleneck import CertBottleneck
    from src.data import NUM_NODE_FEATURES, record_to_data
    torch.manual_seed(0)
    m = CertBottleneck(NUM_NODE_FEATURES, hidden=16, num_layers=2, ps_hidden=8, ps_rounds=3).eval()
    edges = [[0, 1], [0, 2], [1, 2], [1, 3], [2, 3], [2, 4], [3, 4], [4, 5]]
    keep = torch.tensor([1, 1, 1, 0, 1, 0, 1, 0], dtype=torch.float)
    rec = {"graph_id": "t", "num_nodes": 6, "edges": edges, "candidate_edge": [0, 3], "label": 1}
    d = record_to_data(rec)
    out = m(d.x, d.edge_index, None, d.candidate, edge_keep=keep)
    kept_edges = [e for e, k in zip(edges, keep.tolist()) if k]
    rec2 = dict(rec, num_nodes=7, edges=kept_edges)  # unselected edges removed, an extra isolated vertex added
    d2 = record_to_data(rec2)
    out2 = m(d2.x, d2.edge_index, None, d2.candidate, edge_keep=torch.ones(len(kept_edges)))
    assert torch.allclose(out, out2, atol=1e-5)
