import json
from pathlib import Path

import torch
from torch.nn import functional as F

from scripts.rigidity_pebble_gnn import Policy, graph_inputs, records

torch.set_num_threads(1)
p = Path("results")
groups = json.loads((p / "rigidity_rsp_intermediate_split.json").read_text())["groups"]
roles = ("breaking_swap", "neutral_swap")


def raw(r):
    n, edges, q = graph_inputs(r)
    a = torch.zeros(n, n)
    for u, v in edges:
        a[u, v] = a[v, u] = 1
    x = torch.zeros(n, 3)
    x[:, 0] = 1
    x[list(q), 1] = 1
    return a, x, float(r["label"])


fit, val, test = [
    [raw(r) for r in records(groups, s, roles)]
    for s in ("train", "validation", "confirmation")
]
out = {}
for seed in (0, 1):
    torch.manual_seed(seed)
    m = Policy()
    opt = torch.optim.AdamW(m.parameters(), lr=0.003)
    best = -1
    for _ in range(8):
        for ids in torch.randperm(len(fit)).split(8):
            z = [
                F.binary_cross_entropy_with_logits(
                    m(*fit[i][:2])[1], torch.tensor(fit[i][2])
                )
                for i in ids.tolist()
            ]
            opt.zero_grad()
            torch.stack(z).mean().backward()
            opt.step()
        with torch.no_grad():
            acc = sum((float(m(a, x)[1]) > 0) == bool(y) for a, x, y in val)
        if acc > best:
            best = acc
            state = {k: v.clone() for k, v in m.state_dict().items()}
    m.load_state_dict(state)
    with torch.no_grad():
        o = {}
        for n in (32, 48):
            z = torch.tensor(
                [m(a, x)[1].item() for a, x, y in test if len(a) == n]
            ).reshape(-1, 2)
            o[n] = {
                "both": int(((z[:, 0] <= 0) & (z[:, 1] > 0)).sum()),
                "rank": int((z[:, 1] > z[:, 0]).sum()),
                "pairs": len(z),
            }
        out[seed] = o
(p / "rigidity_pebble_gnn_raw.json").write_text(json.dumps(out, indent=2))
print(out)
