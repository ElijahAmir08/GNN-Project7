# Upper-bound intervention: pool over the candidate's 2-connected block (diagnostic only)

Pair accuracy, mean ± std over 5 seeds. Node states are computed on the full graph in both rows.

| run | pool | shallow | deep k=6 | deep k=8 | deep k=10 | deep k=12 | padded n~48 |
|---|---|---|---|---|---|---|---|
| exp3C_mpnn | whole-graph pool (as trained) | 0.99±0.00 | 0.90±0.04 | 0.82±0.08 | 0.77±0.10 | 0.73±0.13 | 0.32±0.09 |
| exp3C_mpnn | pool over candidate's block (oracle, diagnostic) | 0.47±0.11 | 0.39±0.10 | 0.31±0.11 | 0.27±0.10 | 0.22±0.11 | 0.08±0.03 |
| exp3D_gin | whole-graph pool (as trained) | 0.98±0.01 | 0.88±0.04 | 0.82±0.05 | 0.73±0.04 | 0.71±0.09 | 0.46±0.10 |
| exp3D_gin | pool over candidate's block (oracle, diagnostic) | 0.10±0.03 | 0.24±0.09 | 0.23±0.05 | 0.25±0.04 | 0.22±0.05 | 0.01±0.01 |
