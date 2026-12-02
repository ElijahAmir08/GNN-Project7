# Experiment 4: recurrent pair-state reasoner vs same-data baselines

All runs trained on mixed_masked_circ_train. Recurrent models evaluated at the round count chosen on validation (per seed). Mean ± std over seeds; test sets evaluated once.

## Summary across graph families

| run | rounds (val-chosen) | deep chain pair | deep tree pair | wheel/hinge held-out pair | medium | chains | ood_chain | ood_large | lattice | train s/seed |
|---|---|---|---|---|---|---|---|---|---|---|
| pairstate_circ | 10,12,10,12,12 | 0.11±0.08 | 0.28±0.10 | 0.27±0.33 | 1.00±0.00 | 0.93±0.06 | 0.78±0.10 | 0.50±0.00 | 0.56±0.05 | 3956±701 |
| recmpnn_circ | 8,10,10,10,8 | 0.52±0.11 | 0.82±0.10 | 0.00±0.00 | 1.00±0.00 | 0.99±0.01 | 0.95±0.05 | 0.70±0.08 | 0.68±0.03 | 880±172 |
| exp3C_mpnn | – | 0.77±0.10 | 0.88±0.06 | 0.00±0.00 | 1.00±0.00 | 0.99±0.02 | 0.92±0.06 | 0.65±0.08 | 0.66±0.06 | 656±63 |
| circ_gin | – | 0.69±0.13 | 0.72±0.10 | 0.00±0.00 | 1.00±0.00 | 1.00±0.00 | 0.83±0.05 | 0.55±0.03 | 0.69±0.02 | 219±15 |

## v2 chains by components k: individual / pair accuracy

| run | k=6 | k=8 | k=10 | k=12 |
|---|---|---|---|---|
| pairstate_circ | 0.69±0.12 / 0.38±0.24 | 0.52±0.04 / 0.04±0.08 | 0.51±0.02 / 0.02±0.04 | 0.50±0.00 / 0.00±0.00 |
| recmpnn_circ | 0.94±0.03 / 0.87±0.06 | 0.78±0.06 / 0.56±0.11 | 0.62±0.06 / 0.23±0.11 | 0.70±0.08 / 0.41±0.15 |
| exp3C_mpnn | 0.97±0.01 / 0.93±0.02 | 0.89±0.06 / 0.77±0.12 | 0.81±0.07 / 0.63±0.14 | 0.87±0.07 / 0.73±0.15 |
| circ_gin | 0.90±0.02 / 0.80±0.04 | 0.87±0.07 / 0.73±0.14 | 0.79±0.10 / 0.58±0.19 | 0.82±0.09 / 0.65±0.17 |

## v2 trees by components k: individual / pair accuracy

| run | k=6 | k=8 | k=10 | k=12 |
|---|---|---|---|---|
| pairstate_circ | 0.88±0.09 / 0.76±0.18 | 0.64±0.10 / 0.28±0.19 | 0.53±0.04 / 0.07±0.08 | 0.50±0.01 / 0.01±0.01 |
| recmpnn_circ | 0.99±0.01 / 0.98±0.02 | 0.94±0.05 / 0.88±0.11 | 0.89±0.06 / 0.77±0.13 | 0.82±0.12 / 0.63±0.24 |
| exp3C_mpnn | 0.97±0.02 / 0.95±0.03 | 0.95±0.04 / 0.90±0.09 | 0.92±0.03 / 0.84±0.06 | 0.92±0.06 / 0.83±0.12 |
| circ_gin | 0.93±0.01 / 0.87±0.04 | 0.92±0.04 / 0.85±0.08 | 0.81±0.08 / 0.61±0.16 | 0.78±0.08 / 0.57±0.16 |

## Bootstrap 95% CI of deep pair-accuracy difference vs exp3C_mpnn (seeds and pairs resampled)

| run | deep chain diff [CI] | deep tree diff [CI] | per-seed deep chain pair |
|---|---|---|---|
| pairstate_circ | -0.66 [-0.78, -0.52] | -0.60 [-0.72, -0.48] | 0.24, 0.05, 0.02, 0.08, 0.16 |
| recmpnn_circ | -0.25 [-0.39, -0.11] | -0.06 [-0.17, +0.05] | 0.57, 0.47, 0.68, 0.36, 0.51 |
| circ_gin | -0.08 [-0.23, +0.08] | -0.16 [-0.28, -0.03] | 0.48, 0.84, 0.60, 0.74, 0.78 |

## Wheel/hinge pairs (never trained on): pair accuracy, and per-seed pattern over k = 3..15

| run | all k | held-out k>=7 | per seed (Y = pair correct), k = 3..15 |
|---|---|---|---|
| pairstate_circ | 0.45±0.27 | 0.27±0.33 | YYYYYYnnnnnnn YYnnnnnnnnnnn YYYnnnnnnnnnn YYYYYYnnnnnnn YYYYnYYYYYYYY |
| recmpnn_circ | 0.00±0.00 | 0.00±0.00 | nnnnnnnnnnnnn nnnnnnnnnnnnn nnnnnnnnnnnnn nnnnnnnnnnnnn nnnnnnnnnnnnn |
| exp3C_mpnn | 0.00±0.00 | 0.00±0.00 | nnnnnnnnnnnnn nnnnnnnnnnnnn nnnnnnnnnnnnn nnnnnnnnnnnnn nnnnnnnnnnnnn |
| circ_gin | 0.00±0.00 | 0.00±0.00 | nnnnnnnnnnnnn nnnnnnnnnnnnn nnnnnnnnnnnnn nnnnnnnnnnnnn nnnnnnnnnnnnn |

## H2 diagnostic (NOT used for selection): deep-chain pair accuracy by rounds

| run | r=4 | r=6 | r=8 | r=10 | r=12 | r=16 |
|---|---|---|---|---|---|---|
| pairstate_circ | 0.04 | 0.08 | 0.08 | 0.10 | 0.11 | 0.17 |
| recmpnn_circ | 0.14 | 0.30 | 0.49 | 0.56 | 0.60 | 0.50 |
