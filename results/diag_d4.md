# Block-count counterexamples (D4): pair accuracy (individual accuracy), mean ± std over seeds

453 pairs. Block-count rule: 0.50 individual, 0.00 pair. cx_body: slack 0; cx_twin: slack +1 (more edges than Laman, still flexible); cx_ear: 6 pairs only (anecdotal).

| run | cx_body | cx_bodybar | cx_ear | cx_twin | all | indep. / redundant member acc | K4+ear correct (seeds) | unmatched ear cases acc (200, indep.) |
|---|---|---|---|---|---|---|---|---|
| exp3C_mpnn | 0.13±0.03 (0.56) | 0.29±0.05 (0.61) | 0.17±0.00 (0.58) | 0.00±0.00 (0.50) | 0.14±0.02 (0.56) | 0.27±0.07 / 0.85±0.05 | 0/5 | 0.27±0.32 |
| exp3D_gin | 0.09±0.03 (0.54) | 0.39±0.08 (0.68) | 0.07±0.08 (0.53) | 0.00±0.00 (0.50) | 0.16±0.03 (0.57) | 0.22±0.05 / 0.93±0.04 | 0/5 | 0.03±0.03 |
| pairstate_circ | 0.96±0.02 (0.98) | 0.92±0.03 (0.96) | 1.00±0.00 (1.00) | 1.00±0.00 (1.00) | 0.96±0.02 (0.98) | 0.99±0.01 / 0.97±0.01 | 5/5 | 1.00±0.00 |
| circ_mpnn | 0.17±0.08 (0.57) | 0.53±0.11 (0.75) | 0.20±0.24 (0.60) | 0.00±0.00 (0.50) | 0.24±0.06 (0.61) | 0.34±0.06 / 0.87±0.03 | 0/5 | 0.07±0.05 |
| circ_gin | 0.17±0.04 (0.57) | 0.45±0.04 (0.71) | 0.43±0.23 (0.72) | 0.00±0.00 (0.50) | 0.21±0.02 (0.60) | 0.31±0.04 / 0.88±0.03 | 0/5 | 0.10±0.04 |
| maskaug_mpnn | 0.01±0.01 (0.50) | 0.31±0.13 (0.65) | 0.00±0.00 (0.50) | 0.00±0.00 (0.50) | 0.10±0.04 (0.55) | 0.11±0.05 / 0.99±0.01 | 0/5 | 0.05±0.07 |

## Structural references per family

| family | pairs | 1-WL distinguishable pairs | 2-edge-cut rule pair acc |
|---|---|---|---|
| cx_body | 150 | 1.00 | 0.95 |
| cx_bodybar | 150 | 1.00 | 0.00 |
| cx_ear | 6 | 1.00 | 1.00 |
| cx_twin | 147 | 1.00 | 1.00 |
| all | 453 | 1.00 | 0.65 |
