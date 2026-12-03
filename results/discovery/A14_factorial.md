# A14: certificate size x irrelevant context (factorial; mean over seeds)

1440 records; 40 base pairs per (block, certificate) cell, each under a = 0 / 16 / 64 attached tree vertices. Cells: margin AUROC (pair accuracy).

## MPNN (exp3C)

| block | certificate | a=0 | a=16 | a=64 |
|---|---|---|---|---|
| 24 | small | 0.92 (0.62) | 0.81 (0.40) | 0.77 (0.09) |
| 24 | large | 0.78 (0.22) | 0.76 (0.02) | 0.75 (0.06) |
| 36 | small | 0.76 (0.16) | 0.68 (0.29) | 0.67 (0.10) |
| 36 | large | 0.77 (0.26) | 0.75 (0.01) | 0.70 (0.09) |
| 48 | small | 0.67 (0.07) | 0.65 (0.25) | 0.67 (0.14) |
| 48 | large | 0.67 (0.19) | 0.65 (0.00) | 0.65 (0.03) |

Interaction (large - small certificate, AUROC drop a=0 -> 64, mean over b): -0.040 [-0.104, +0.033]

## GIN (exp3D)

| block | certificate | a=0 | a=16 | a=64 |
|---|---|---|---|---|
| 24 | small | 0.98 (0.77) | 0.97 (0.33) | 0.98 (0.29) |
| 24 | large | 0.69 (0.28) | 0.66 (0.09) | 0.66 (0.11) |
| 36 | small | 0.90 (0.52) | 0.91 (0.46) | 0.93 (0.42) |
| 36 | large | 0.75 (0.36) | 0.68 (0.08) | 0.66 (0.07) |
| 48 | small | 0.89 (0.38) | 0.87 (0.42) | 0.94 (0.39) |
| 48 | large | 0.61 (0.19) | 0.56 (0.07) | 0.58 (0.06) |

Interaction (large - small certificate, AUROC drop a=0 -> 64, mean over b): +0.072 [+0.003, +0.146]

## pair-state (A')

| block | certificate | a=0 | a=16 | a=64 |
|---|---|---|---|---|
| 24 | small | 1.00 (0.88) | 0.94 (0.85) | 0.89 (0.09) |
| 24 | large | 0.83 (0.42) | 0.71 (0.08) | 0.58 (0.00) |
| 36 | small | 1.00 (0.89) | 0.86 (0.45) | 0.96 (0.00) |
| 36 | large | 0.71 (0.09) | 0.60 (0.00) | 0.57 (0.00) |
| 48 | small | 0.86 (0.66) | 0.98 (0.20) | 0.93 (0.00) |
| 48 | large | 0.55 (0.00) | 0.51 (0.00) | 0.52 (0.00) |

Interaction (large - small certificate, AUROC drop a=0 -> 64, mean over b): +0.109 [-0.044, +0.251]

## pair-state + padding (F)

| block | certificate | a=0 | a=16 | a=64 |
|---|---|---|---|---|
| 24 | small | 1.00 (0.97) | 1.00 (0.97) | 1.00 (1.00) |
| 24 | large | 0.81 (0.28) | 0.85 (0.35) | 0.82 (0.12) |
| 36 | small | 1.00 (1.00) | 1.00 (1.00) | 1.00 (1.00) |
| 36 | large | 0.75 (0.10) | 0.76 (0.11) | 0.69 (0.02) |
| 48 | small | 1.00 (1.00) | 1.00 (1.00) | 1.00 (1.00) |
| 48 | large | 0.65 (0.12) | 0.66 (0.09) | 0.60 (0.02) |

Interaction (large - small certificate, AUROC drop a=0 -> 64, mean over b): +0.033 [-0.008, +0.071]

## MPNN + localization (C)

| block | certificate | a=0 | a=16 | a=64 |
|---|---|---|---|---|
| 24 | small | 1.00 (0.92) | 1.00 (0.92) | 1.00 (0.92) |
| 24 | large | 0.70 (0.24) | 0.70 (0.24) | 0.70 (0.24) |
| 36 | small | 1.00 (0.53) | 1.00 (0.53) | 1.00 (0.53) |
| 36 | large | 0.66 (0.17) | 0.66 (0.17) | 0.66 (0.17) |
| 48 | small | 1.00 (0.15) | 1.00 (0.15) | 1.00 (0.15) |
| 48 | large | 0.64 (0.21) | 0.64 (0.21) | 0.64 (0.21) |

Interaction (large - small certificate, AUROC drop a=0 -> 64, mean over b): +0.000 [+0.000, +0.000]

## certificate bottleneck (BN-C)

| block | certificate | a=0 | a=16 | a=64 |
|---|---|---|---|---|
| 24 | small | 0.90 (0.61) | 0.87 (0.58) | 0.82 (0.50) |
| 24 | large | 0.64 (0.19) | 0.66 (0.17) | 0.61 (0.13) |
| 36 | small | 0.77 (0.48) | 0.73 (0.42) | 0.75 (0.45) |
| 36 | large | 0.61 (0.07) | 0.59 (0.06) | 0.60 (0.04) |
| 48 | small | 0.67 (0.34) | 0.63 (0.34) | 0.54 (0.28) |
| 48 | large | 0.57 (0.03) | 0.56 (0.03) | 0.57 (0.03) |

Interaction (large - small certificate, AUROC drop a=0 -> 64, mean over b): -0.065 [-0.118, -0.003]

## H-A14 decision

| model | interaction | 95% CI | verdict (F primary: >= 0.05, CI excludes 0) |
|---|---|---|---|
| MPNN (exp3C) | -0.040 | [-0.104, +0.033] | not supported |
| GIN (exp3D) | +0.072 | [+0.003, +0.146] | supported |
| pair-state (A') | +0.109 | [-0.044, +0.251] | not supported |
| pair-state + padding (F) | +0.033 | [-0.008, +0.071] | not supported |
| MPNN + localization (C) | +0.000 | [+0.000, +0.000] | not supported |
| certificate bottleneck (BN-C) | -0.065 | [-0.118, -0.003] | not supported |
