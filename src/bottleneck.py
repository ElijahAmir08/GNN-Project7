"""Experiment 7 Task 2: minimal certificate bottleneck (see notes/preregistration.md).

  selector    MPNN node embeddings (candidate marked) -> edge logit s_e = MLP([h_a + h_b, h_a * h_b, h_u + h_v])
  selection   hard mask m_e = 1[s_e > 0] in the forward pass, straight-through sigmoid gradient in the backward pass
  classifier  pair-state reasoner on the SELECTED SUBGRAPH ONLY: adjacency = selected edges, vertex set = endpoints of
              selected edges plus the candidate endpoints (every other vertex is masked out of every sum)

The prediction therefore depends on the input graph only through S = {e : m_e = 1}. Nothing from the oracle is used at
inference. For an "independent" prediction, S is evidence the model looked at, not a proof of independence.
Interface matches the other models: forward(x, edge_index, batch, candidate). After a forward pass:
  self.last_scores  undirected edge logits (edge i of the record = edge_index column 2i)
  self.last_mask    hard undirected selection (0/1)
"""

from __future__ import annotations

import torch
from torch import nn
from torch_geometric.utils import to_dense_adj, to_dense_batch

from src.pairstate import PairStateReasoner


class CertBottleneck(nn.Module):
    def __init__(self, in_dim, hidden=64, num_layers=4, dropout=0.1, readout="pair", ps_hidden=32, ps_rounds=8):
        super().__init__()
        del readout
        from src.models import EdgeMPNN, mlp  # local import: src.models registers this class (avoids a cycle)
        self.selector = EdgeMPNN(in_dim, hidden, num_layers, dropout, "pair")
        emb = self.selector.emb_dim
        self.edge_head = mlp([3 * emb, hidden, 1])
        # initialization: start by selecting every edge (bias +3), so the classifier first learns as a plain pair-state
        # model on the whole graph and the sparsity / certificate losses then prune the selection
        nn.init.constant_(self.edge_head[-1].bias, 3.0)
        self.cls = PairStateReasoner(in_dim, ps_hidden, ps_rounds)
        self.rounds = ps_rounds
        self.last_scores = self.last_mask = self.last_prob = None

    def edge_logits(self, x, edge_index, batch, candidate):
        h = self.selector.node_embeddings(x, edge_index, batch)
        a, b = edge_index[0, ::2], edge_index[1, ::2]
        hu, hv = h[candidate[:, 0]], h[candidate[:, 1]]
        g = batch[a]
        return self.edge_head(torch.cat([h[a] + h[b], h[a] * h[b], (hu + hv)[g]], -1)).squeeze(-1)

    def forward(self, x, edge_index, batch=None, candidate=None, edge_keep=None):
        """edge_keep: optional fixed 0/1 undirected selection (used for faithfulness / necessity tests)."""
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        s = self.edge_logits(x, edge_index, batch, candidate)
        p = torch.sigmoid(s)
        hard = (s > 0).float() if edge_keep is None else edge_keep.float()
        m = hard + p - p.detach() if (self.training and edge_keep is None) else hard
        self.last_scores, self.last_mask, self.last_prob = s, hard, p
        return self.classify(x, edge_index, batch, candidate, m)

    def classify(self, x, edge_index, batch, candidate, m):
        c = self.cls
        c.rounds = self.rounds
        w = m.repeat_interleave(2)  # directed weights
        xd, mask = to_dense_batch(x, batch)
        B, N = mask.shape
        adj = to_dense_adj(edge_index, batch, edge_attr=w, max_num_nodes=N)
        ptr = torch.zeros(B + 1, dtype=torch.long, device=x.device)
        ptr[1:] = torch.bincount(batch, minlength=B).cumsum(0)
        cand = candidate - ptr[:-1, None]
        # vertex set of the selected subgraph: endpoints of selected edges + candidate endpoints
        touched = torch.zeros(x.size(0), device=x.device)
        sel = m.detach() > 0.5
        touched[edge_index[0, ::2][sel]] = 1.0
        touched[edge_index[1, ::2][sel]] = 1.0
        touched[candidate.reshape(-1)] = 1.0
        keep, _ = to_dense_batch(touched, batch)
        keep = (keep > 0.5) & mask
        pm = (keep[:, :, None] & keep[:, None, :]).float()
        eye = torch.eye(N, device=x.device).expand(B, N, N)
        ar = torch.arange(B, device=x.device)
        cpair = torch.zeros(B, N, N, device=x.device)
        cpair[ar, cand[:, 0], cand[:, 1]] = 1.0
        cpair[ar, cand[:, 1], cand[:, 0]] = 1.0
        marks = xd[..., 1]
        feats = torch.stack([adj, eye, cpair, marks[:, :, None] + marks[:, None, :], torch.ones_like(adj)], -1) * pm[..., None]
        z0 = c.init(feats) * pm[..., None]
        z = z0
        n = keep.sum(1).clamp(min=1).float()[:, None, None, None]
        d = c.hidden
        for _ in range(c.rounds):
            a_ = (c.A(z) * pm[..., None]).permute(0, 3, 1, 2)
            b_ = (c.B(z) * pm[..., None]).permute(0, 3, 1, 2)
            msg = torch.matmul(a_, b_).permute(0, 2, 3, 1) / n
            msg = 0.5 * (msg + msg.transpose(1, 2))
            z = c.gru(torch.cat([msg, z0], -1).reshape(-1, 2 * d), z.reshape(-1, d)).reshape(B, N, N, d)
            z = 0.5 * (z + z.transpose(1, 2)) * pm[..., None]
        return c.head(z[ar, cand[:, 0], cand[:, 1]])
