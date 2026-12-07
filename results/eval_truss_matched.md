# Matched truss test (frozen checkpoints, 5 seeds; pre-registered Dec 7)

## cross-panel (primary): 40 pairs, 10-18 joints

Oracle label disagreements: 0. Records whose graph occurs in training (WL hash): 0.

| model | pair accuracy [95% CI] | redundant right | independent right | redundant ranked higher |
|---|---|---|---|---|
| MPNN, masked training | 0.85 [0.71, 0.96] | 0.89 | 0.96 | 0.99 |
| GIN, masked training | 0.73 [0.58, 0.87] | 0.74 | 0.99 | 0.98 |
| MPNN (exp3C) | 0.91 [0.82, 0.97] | 0.94 | 0.96 | 1.00 |
| GIN (exp3D) | 0.85 [0.76, 0.93] | 0.95 | 0.89 | 0.98 |
| MPNN + localization (C) | 0.81 [0.68, 0.92] | 0.81 | 1.00 | 0.99 |
| pair-state (A') | 0.98 [0.94, 1.00] | 0.98 | 1.00 | 1.00 |
| pair-state + padding (F) | 0.96 [0.86, 1.00] | 0.96 | 1.00 | 0.99 |

## panel (K4 rule scores 100%): 15 pairs, 10-18 joints

Oracle label disagreements: 0. Records whose graph occurs in training (WL hash): 0.

| model | pair accuracy [95% CI] | redundant right | independent right | redundant ranked higher |
|---|---|---|---|---|
| MPNN, masked training | 0.69 [0.47, 0.91] | 1.00 | 0.69 | 1.00 |
| GIN, masked training | 0.72 [0.49, 0.93] | 1.00 | 0.72 | 1.00 |
| MPNN (exp3C) | 0.92 [0.80, 1.00] | 0.99 | 0.93 | 1.00 |
| GIN (exp3D) | 0.63 [0.39, 0.85] | 1.00 | 0.63 | 1.00 |
| MPNN + localization (C) | 0.97 [0.88, 1.00] | 1.00 | 0.97 | 1.00 |
| pair-state (A') | 1.00 [1.00, 1.00] | 1.00 | 1.00 | 1.00 |
| pair-state + padding (F) | 1.00 [1.00, 1.00] | 1.00 | 1.00 | 1.00 |
