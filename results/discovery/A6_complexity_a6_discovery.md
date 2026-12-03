# A6: which structural quantity predicts failure?

Held-out-family AUROC of a univariate logistic model of the error (0.5 = no information; below 0.5 = the relationship learned on the other families REVERSES on the held-out family); 'gain over log n' = AUROC of [log n + measure] minus AUROC of log n alone. Mean over seeds.


## redundant candidates (2047 records)

| model | log n | log block | witness size | witness radius | block nullity | rigid components | log pebble work | WL novelty | u-v connectivity | block diameter | candidate distance |
|---|---|---|---|---|---|---|---|---|---|---|---|
| GIN (exp3D) | 0.73 | 0.66 (-0.10) | 0.49 (-0.01) | 0.48 (-0.05) | 0.70 (+0.10) | 0.59 (-0.00) | 0.65 (-0.03) | 0.54 (-0.04) | 0.49 (-0.03) | 0.54 (+0.03) | 0.45 (-0.04) |
| MPNN (exp3C) | 0.72 | 0.64 (-0.10) | 0.42 (+0.01) | 0.42 (-0.08) | 0.71 (+0.13) | 0.65 (+0.04) | 0.56 (-0.01) | 0.45 (-0.05) | 0.44 (-0.03) | 0.58 (+0.03) | 0.45 (-0.04) |
| MPNN + localization (C) | 0.79 | 0.82 (+0.03) | 0.42 (-0.06) | 0.48 (-0.09) | 0.44 (+0.00) | 0.69 (+0.04) | 0.69 (-0.04) | 0.55 (-0.02) | 0.51 (-0.01) | 0.71 (-0.02) | 0.50 (-0.03) |
| certificate bottleneck (BN-C) | 0.55 | 0.52 (-0.07) | 0.65 (+0.10) | 0.57 (+0.02) | 0.51 (-0.03) | 0.58 (+0.05) | 0.60 (+0.05) | 0.52 (-0.02) | 0.58 (+0.04) | 0.57 (-0.04) | 0.49 (-0.03) |
| pair-state (A') | 0.86 | 0.86 (+0.00) | 0.84 (+0.02) | 0.79 (+0.03) | 0.46 (-0.00) | 0.53 (+0.00) | 0.85 (+0.03) | 0.60 (+0.01) | 0.44 (-0.03) | 0.79 (-0.01) | 0.46 (-0.00) |
| pair-state + padding (F) | 0.67 | 0.69 (+0.00) | 0.83 (+0.08) | 0.82 (+0.13) | 0.52 (+0.01) | 0.50 (+0.01) | 0.73 (+0.06) | 0.53 (-0.01) | 0.46 (-0.04) | 0.64 (-0.01) | 0.47 (-0.01) |
| recurrent MPNN | 0.76 | 0.76 (-0.01) | 0.56 (-0.04) | 0.48 (+0.02) | 0.70 (+0.10) | 0.59 (-0.00) | 0.65 (-0.02) | 0.56 (-0.04) | 0.50 (-0.00) | 0.57 (+0.07) | 0.45 (-0.04) |

## independent candidates (2047 records)

| model | log n | log block | witness size | witness radius | block nullity | rigid components | log pebble work | WL novelty | u-v connectivity | block diameter | candidate distance |
|---|---|---|---|---|---|---|---|---|---|---|---|
| GIN (exp3D) | 0.35 | 0.43 (+0.00) | nan (+nan) | nan (+nan) | 0.74 (+0.34) | 0.49 (+0.05) | 0.50 (+0.12) | 0.49 (+0.04) | 0.55 (+0.01) | 0.49 (+0.24) | 0.43 (-0.01) |
| MPNN (exp3C) | 0.37 | 0.48 (+0.00) | nan (+nan) | nan (+nan) | 0.75 (+0.31) | 0.50 (+0.03) | 0.53 (+0.10) | 0.50 (+0.02) | 0.51 (-0.03) | 0.53 (+0.21) | 0.42 (-0.05) |
| MPNN + localization (C) | 0.41 | 0.39 (-0.01) | nan (+nan) | nan (+nan) | 0.86 (+0.46) | 0.80 (+0.29) | 0.40 (-0.02) | 0.58 (+0.09) | 0.31 (-0.08) | 0.35 (+0.06) | 0.38 (-0.03) |
| certificate bottleneck (BN-C) | 0.76 | 0.74 (-0.02) | nan (+nan) | nan (+nan) | 0.62 (+0.03) | 0.50 (-0.03) | 0.74 (-0.02) | 0.58 (-0.00) | 0.52 (-0.01) | 0.73 (+0.00) | 0.44 (-0.02) |
| pair-state (A') | 0.43 | 0.47 (-0.01) | nan (+nan) | nan (+nan) | 0.47 (-0.01) | 0.51 (+0.03) | 0.50 (-0.00) | 0.43 (-0.04) | 0.49 (-0.07) | 0.50 (-0.05) | 0.54 (+0.05) |
| pair-state + padding (F) | 0.55 | 0.60 (+0.04) | nan (+nan) | nan (+nan) | 0.57 (+0.05) | 0.59 (+0.08) | 0.55 (-0.01) | 0.53 (+0.03) | 0.47 (-0.00) | 0.63 (+0.03) | 0.48 (-0.01) |
| recurrent MPNN | 0.36 | 0.43 (-0.00) | nan (+nan) | nan (+nan) | 0.77 (+0.35) | 0.30 (-0.08) | 0.60 (+0.14) | 0.55 (+0.02) | 0.58 (-0.03) | 0.62 (+0.29) | 0.42 (-0.06) |

## Controlled: a6_discovery (block size fixed, witness size varied); pair accuracy

| model | b=24 small | b=24 medium | b=24 large | b=36 small | b=36 medium | b=36 large | b=48 small | b=48 medium | b=48 large | large - small at fixed b (mean) |
|---|---|---|---|---|---|---|---|---|---|---|
| MPNN (exp3C) | 0.80 | 0.33 | 0.15 | 0.14 | 0.40 | 0.25 | 0.07 | 0.28 | 0.21 | -0.13 |
| GIN (exp3D) | 0.74 | 0.30 | 0.23 | 0.54 | 0.30 | 0.29 | 0.41 | 0.27 | 0.22 | -0.32 |
| recurrent MPNN | 0.11 | 0.07 | 0.10 | 0.10 | 0.17 | 0.14 | 0.12 | 0.12 | 0.13 | +0.01 |
| pair-state (A') | 0.86 | 0.65 | 0.44 | 0.91 | 0.15 | 0.12 | 0.66 | 0.01 | 0.00 | -0.62 |
| pair-state + padding (F) | 0.95 | 0.78 | 0.26 | 1.00 | 0.49 | 0.16 | 1.00 | 0.21 | 0.11 | -0.81 |
| MPNN + localization (C) | 0.94 | 0.26 | 0.12 | 0.43 | 0.12 | 0.19 | 0.22 | 0.11 | 0.12 | -0.39 |
| certificate bottleneck (BN-C) | 0.60 | 0.26 | 0.15 | 0.46 | 0.08 | 0.11 | 0.31 | 0.11 | 0.00 | -0.37 |
