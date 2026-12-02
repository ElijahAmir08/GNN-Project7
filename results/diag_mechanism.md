# Experiment 5 post-hoc mechanism check: where does irrelevant (1-sum) structure enter?

Padded shallow twins (D1). Pair accuracy, mean ± std over 5 seeds. Evaluation-time interventions only.

| run | condition | all padded | n~30 (mean of families) | n~36 (mean of families) | n~42 (mean of families) | n~48 (mean of families) |
|---|---|---|---|---|---|---|
| exp3C_mpnn | as is | 0.51±0.09 | 0.76 | 0.55 | 0.40 | 0.32 |
| exp3C_mpnn | I1 pool without padding | 0.86±0.01 | 0.96 | 0.90 | 0.83 | 0.76 |
| exp3C_mpnn | I2 clean candidate, padded pool | 0.52±0.08 | 0.77 | 0.56 | 0.42 | 0.35 |
| exp3C_mpnn | unpadded source (reference) | 0.99±0.00 | – | – | – | – |
| exp3D_gin | as is | 0.59±0.08 | 0.74 | 0.64 | 0.54 | 0.46 |
| exp3D_gin | I1 pool without padding | 0.55±0.07 | 0.76 | 0.60 | 0.46 | 0.38 |
| exp3D_gin | I2 clean candidate, padded pool | 0.56±0.04 | 0.75 | 0.62 | 0.50 | 0.40 |
| exp3D_gin | unpadded source (reference) | 0.98±0.01 | – | – | – | – |
| pairstate_circ | as is | 0.49±0.16 | 0.92 | 0.68 | 0.30 | 0.10 |
| pairstate_circ | I3 norm by unpadded n | 0.55±0.19 | 0.84 | 0.64 | 0.43 | 0.31 |
| pairstate_circ | I4 padding out of sum | 0.28±0.15 | 0.66 | 0.30 | 0.13 | 0.06 |
| pairstate_circ | unpadded source (reference) | 0.97±0.03 | – | – | – | – |

## D3: pair accuracy by component type and graph size (test_id + transfer sets)

| run | K3,4, n 17-22 (22) | K3,4, n<=16 (6) | random circuit, n 17-22 (135) | random circuit, n<=16 (45) | random circuit, n>=23 (86) | seen types, n 17-22 (35) | seen types, n<=16 (77) | wheel W7-10, n 17-22 (47) | wheel W7-10, n>=23 (54) |
|---|---|---|---|---|---|---|---|---|---|
| exp3C_mpnn | 0.67±0.07 | 0.63±0.19 | 0.87±0.03 | 1.00±0.00 | 0.66±0.09 | 1.00±0.00 | 1.00±0.00 | 0.99±0.01 | 0.86±0.02 |
| exp3D_gin | 0.67±0.13 | 0.70±0.19 | 0.85±0.03 | 0.98±0.02 | 0.64±0.05 | 0.98±0.02 | 1.00±0.00 | 0.94±0.04 | 0.79±0.06 |
| pairstate_circ | 0.29±0.36 | 0.40±0.34 | 0.92±0.06 | 0.99±0.01 | 0.40±0.14 | 1.00±0.00 | 0.99±0.02 | 0.97±0.03 | 0.79±0.22 |
| d3_mpnn | 0.64±0.00 | 0.78±0.08 | 0.79±0.05 | 0.96±0.03 | 0.55±0.02 | 0.98±0.01 | 1.00±0.01 | 0.60±0.23 | 0.50±0.30 |
| d3_gin | 0.65±0.04 | 0.44±0.08 | 0.74±0.01 | 0.84±0.04 | 0.56±0.04 | 0.97±0.02 | 1.00±0.01 | 0.52±0.11 | 0.39±0.13 |
| d3_pairstate_ft | 0.26±0.36 | 0.33±0.47 | 0.87±0.06 | 0.97±0.01 | 0.29±0.16 | 1.00±0.00 | 0.99±0.01 | 0.92±0.07 | 0.59±0.29 |
