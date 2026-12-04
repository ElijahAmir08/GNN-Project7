"""Recurrent pair-state reasoner (Experiment 4; see notes/preregistration.md).

Every ordered vertex pair (u, v) carries a state z_uv in R^d, kept symmetric.
One shared update is applied `rounds` times:

    m_uv  = (1 / n) * sum_w  A(z_uw) ⊙ B(z_wv)      (factorized message over paths u-w-v,
                                                     computed as a batched matrix product)
    m     = (m + m^T) / 2                          (keeps states symmetric)
    z_uv  <- GRU(z_uv, [m_uv, z0_uv])              (z0 = initial state, re-injected each round)

Initial state from [adjacency, u == v, candidate pair, endpoint marks m_u + m_v, 1]
only: no degrees, rigidity rank, components, certificates or oracle outputs.
Prediction: MLP(z_uv) for the candidate pair; no whole-graph pooling. The mean
over w keeps messages size-stable. This is a PPGN / 2-FWL-style pair
architecture (Maron et al., 2019), not a rigidity algorithm.

Cost per round: O(n^3 d) time, O(n^2 d) memory (n = vertices per graph).
Interface matches the other models: forward(x, edge_index, batch, candidate).
Edge-mask explainers are not supported (no message-passing layers).
"""

from __future__ import annotations

import torch
from torch import nn
from torch_geometric.utils import to_dense_adj, to_dense_batch

N_INIT = 5  # adjacency, diagonal, candidate pair, endpoint marks, constant


class PairStateReasoner(nn.Module):
    def __init__(self, in_dim, hidden=32, num_layers=8, dropout=0.0, readout="pair"):
        super().__init__()
        del in_dim, readout  # node features are only used for the endpoint marks; head reads the pair state
        self.rounds = num_layers
        self.hidden = hidden
        self.init = nn.Linear(N_INIT, hidden)
        self.A = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
        self.B = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
        self.gru = nn.GRUCell(2 * hidden, hidden)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 2))

    def pair_states(self, x, edge_index, batch, candidate):
        """Returns final states z [B, N, N, d], node mask [B, N], local candidate [B, 2]."""
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        xd, mask = to_dense_batch(x, batch)                       # [B, N, F], [B, N]
        B, N = mask.shape
        adj = to_dense_adj(edge_index, batch, max_num_nodes=N)    # [B, N, N]
        ptr = torch.zeros(B + 1, dtype=torch.long, device=x.device)
        ptr[1:] = torch.bincount(batch, minlength=B).cumsum(0)
        cand = candidate - ptr[:-1, None]                         # local indices
        pm = (mask[:, :, None] & mask[:, None, :]).float()        # valid pairs
        eye = torch.eye(N, device=x.device).expand(B, N, N)
        cpair = torch.zeros(B, N, N, device=x.device)
        ar = torch.arange(B, device=x.device)
        cpair[ar, cand[:, 0], cand[:, 1]] = 1.0
        cpair[ar, cand[:, 1], cand[:, 0]] = 1.0
        marks = xd[..., 1]                                        # is_candidate_endpoint
        endp = marks[:, :, None] + marks[:, None, :]
        feats = torch.stack([adj, eye, cpair, endp, torch.ones_like(adj)], dim=-1) * pm[..., None]
        z0 = self.init(feats) * pm[..., None]
        z = z0
        n = mask.sum(1).clamp(min=1).float()[:, None, None, None]  # vertices per graph
        d = self.hidden
        for _ in range(self.rounds):
            a = (self.A(z) * pm[..., None]).permute(0, 3, 1, 2)   # [B, d, N, N]
            b = (self.B(z) * pm[..., None]).permute(0, 3, 1, 2)
            m = torch.matmul(a, b).permute(0, 2, 3, 1) / n        # mean over w of A(z_uw) ⊙ B(z_wv)
            m = 0.5 * (m + m.transpose(1, 2))
            z = self.gru(torch.cat([m, z0], -1).reshape(-1, 2 * d), z.reshape(-1, d)).reshape(B, N, N, d)
            z = 0.5 * (z + z.transpose(1, 2)) * pm[..., None]
        return z, mask, cand

    def forward(self, x, edge_index, batch=None, candidate=None):
        z, _, cand = self.pair_states(x, edge_index, batch, candidate)
        ar = torch.arange(z.size(0), device=z.device)
        return self.head(z[ar, cand[:, 0], cand[:, 1]])

    def enable_rank(self, hidden: int):
        """Experiment 8 arm C: separate head predicting the rank increment r(A + e) - r(A) from the candidate pair
        state. Added only when requested, so other checkpoints load unchanged."""
        self.rank_head = nn.Sequential(nn.Linear(self.hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def rank_logits(self, x, edge_index, batch=None, candidate=None):
        z, _, cand = self.pair_states(x, edge_index, batch, candidate)
        ar = torch.arange(z.size(0), device=z.device)
        return self.rank_head(z[ar, cand[:, 0], cand[:, 1]]).squeeze(-1)
