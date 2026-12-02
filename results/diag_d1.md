# Experiment 5 D1: depth vs size (pair accuracy, mean ± std over 5 seeds)

Records 6782. Padding = 1-sum attachments (label provably unchanged), identical in both pair members; it grows n but not the candidate's block. Mean n / mean block size per condition in header.

| run | shallow k=2-4 | deep k=6 | deep k=8 | deep k=10 | deep k=12 |
|---|---|---|---|---|---|
| (n / block) | 21 / 11 | 31 / 20 | 36 / 26 | 42 / 32 | 48 / 38 |
| exp3C_mpnn | 0.99±0.00 | 0.90±0.04 | 0.82±0.08 | 0.77±0.10 | 0.73±0.13 |
| exp3D_gin | 0.98±0.01 | 0.88±0.04 | 0.82±0.05 | 0.73±0.04 | 0.71±0.09 |
| pairstate_circ | 0.97±0.03 | 0.49±0.19 | 0.18±0.15 | 0.05±0.06 | 0.01±0.03 |

## Padded shallow twins at matched n (pair accuracy)

| run | family | n~30 (deep k=6) | n~36 (deep k=8) | n~42 (deep k=10) | n~48 (deep k=12) | drop ratio (shallow-padded)/(shallow-deep), mean over n |
|---|---|---|---|---|---|---|
| exp3C_mpnn | laman | 0.74±0.12 | 0.58±0.14 | 0.50±0.15 | 0.46±0.14 | 2.36 |
| exp3C_mpnn | circuit | 0.75±0.05 | 0.47±0.09 | 0.28±0.08 | 0.13±0.07 | 3.02 |
| exp3C_mpnn | tree | 0.80±0.14 | 0.59±0.23 | 0.43±0.18 | 0.37±0.17 | 2.33 |
| exp3D_gin | laman | 0.67±0.07 | 0.61±0.08 | 0.54±0.07 | 0.48±0.03 | 2.30 |
| exp3D_gin | circuit | 0.81±0.02 | 0.64±0.06 | 0.51±0.07 | 0.36±0.08 | 2.04 |
| exp3D_gin | tree | 0.75±0.12 | 0.65±0.19 | 0.57±0.21 | 0.53±0.22 | 1.94 |
| pairstate_circ | laman | 0.94±0.07 | 0.72±0.21 | 0.35±0.22 | 0.12±0.14 | 0.48 |
| pairstate_circ | circuit | 0.91±0.11 | 0.66±0.24 | 0.28±0.21 | 0.09±0.10 | 0.54 |
| pairstate_circ | tree | 0.92±0.13 | 0.64±0.30 | 0.27±0.23 | 0.09±0.11 | 0.55 |

## Where the errors are: accuracy on independent (neg) / redundant (pos) members

| run | shallow | padded (all, n~48) | deep k=12 |
|---|---|---|---|
| exp3C_mpnn | 1.00±0.00 / 0.99±0.00 | 0.71 / 0.62 | 0.81±0.17 / 0.92±0.08 |
| exp3D_gin | 0.99±0.01 / 0.99±0.00 | 0.83 / 0.62 | 0.88±0.03 / 0.84±0.10 |
| pairstate_circ | 0.99±0.01 / 0.98±0.03 | 1.00 / 0.10 | 1.00±0.00 / 0.01±0.03 |

## Per-record logistic regression of correctness (standardized coefficients, 95% bootstrap CI)

A: independent records (the decisive circuit edge f has a composition distance). B: all records, graph distance of the decisive edge from the candidate. Negative = hurts accuracy.

| run | regression | log n | log block size | distance | VIF (n, block, dist) |
|---|---|---|---|---|---|
| exp3C_mpnn | A | -0.52 [-0.65, -0.38] | -0.01 [-0.18, +0.08] | -0.13 [-0.36, +0.01] | 1.0, 1.7, 1.7 |
| exp3C_mpnn | B | -0.71 [-0.81, -0.63] | +0.18 [+0.07, +0.29] | -0.01 [-0.06, +0.04] | 1.0, 1.4, 1.4 |
| exp3D_gin | A | -0.20 [-0.35, +0.00] | -0.04 [-0.25, +0.08] | -0.16 [-0.28, -0.05] | 1.0, 1.7, 1.7 |
| exp3D_gin | B | -0.56 [-0.65, -0.49] | +0.13 [+0.07, +0.19] | -0.05 [-0.11, +0.02] | 1.0, 1.4, 1.4 |
| pairstate_circ | A | +0.46 [+0.24, +0.62] | -0.88 [-1.36, -0.32] | +0.11 [-0.14, +0.40] | 1.0, 1.7, 1.7 |
| pairstate_circ | B | -1.18 [-1.49, -0.87] | -0.34 [-0.55, -0.21] | -0.07 [-0.11, -0.03] | 1.0, 1.4, 1.4 |

## Pre-registered attribution

| run | size (ratio>=0.5 in >=2 families) | size falsified (padded within 0.10 of shallow in >=2 families) | block size (CI<0, reg A) | composition distance (CI<0, reg A) |
|---|---|---|---|---|
| exp3C_mpnn | True | False | False | False |
| exp3D_gin | True | False | False | True |
| pairstate_circ | True | False | True | False |
