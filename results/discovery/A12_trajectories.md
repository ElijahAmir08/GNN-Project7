# A12: representation trajectories under controlled edits (descriptive; mean ± std over 5 seeds)

Decision-layer head vector. 'decision drift' = change along the decision direction toward the wrong class, in D4 class-mean separations (label-preserving edits: T1-T3); 'jump at label change' = the step where the oracle label changes moves the decision projection more than the 90th percentile of the other steps (T4, T5); 'crosses midpoint before k*' = the projection reaches the redundant side before the circuit closes. Density / size drift in D4 standard deviations.

## T1 attachment (40 trajectories)

| model | rel change | decision drift to wrong class (sep) | ends on wrong side | jump at label change | share of decision change at label change | crosses midpoint before k* | density drift (SD) | size drift (SD) |
|---|---|---|---|---|---|---|---|---|
| MPNN (exp3C) | 0.74±0.04 | 0.14±0.02 | 0.22±0.03 | – | – | – | 0.71±0.40 | 0.78±0.59 |
| GIN (exp3D) | 3264.52±3021.28 | 0.12±0.40 | 0.24±0.05 | – | – | – | -7.52±20.07 | 11.13±14.54 |
| pair-state (A') | 1.78±0.29 | 0.52±0.01 | 0.57±0.01 | – | – | – | 0.56±1.16 | 1.02±1.16 |
| pair-state (F) | 0.97±0.27 | 0.11±0.03 | 0.04±0.01 | – | – | – | 2.20±0.76 | 3.02±0.54 |

## T2 block growth (40 trajectories)

| model | rel change | decision drift to wrong class (sep) | ends on wrong side | jump at label change | share of decision change at label change | crosses midpoint before k* | density drift (SD) | size drift (SD) |
|---|---|---|---|---|---|---|---|---|
| MPNN (exp3C) | 2.85±0.23 | 0.25±0.05 | 0.40±0.03 | – | – | – | 3.86±1.81 | 2.94±2.13 |
| GIN (exp3D) | 49764.10±49979.81 | -0.20±2.15 | 0.48±0.09 | – | – | – | -1.58±42.91 | 58.00±80.91 |
| pair-state (A') | 1.67±0.16 | 0.52±0.01 | 0.57±0.00 | – | – | – | 0.65±0.49 | 1.38±0.72 |
| pair-state (F) | 1.13±0.38 | 0.17±0.04 | 0.10±0.02 | – | – | – | 2.27±0.84 | 2.98±0.71 |

## T3 independent edges (40 trajectories)

| model | rel change | decision drift to wrong class (sep) | ends on wrong side | jump at label change | share of decision change at label change | crosses midpoint before k* | density drift (SD) | size drift (SD) |
|---|---|---|---|---|---|---|---|---|
| MPNN (exp3C) | 0.76±0.01 | 0.13±0.05 | 0.16±0.03 | – | – | – | 1.14±0.08 | 0.59±0.13 |
| GIN (exp3D) | 1.08±0.26 | 0.13±0.07 | 0.21±0.05 | – | – | – | 1.46±0.03 | 0.92±0.16 |
| pair-state (A') | 0.34±0.12 | -0.00±0.03 | 0.03±0.03 | – | – | – | -0.21±0.45 | -0.09±0.25 |
| pair-state (F) | 0.42±0.18 | -0.01±0.01 | 0.01±0.01 | – | – | – | 0.02±0.26 | 0.07±0.34 |

## T5 certificate removal (40 trajectories)

| model | rel change | decision drift to wrong class (sep) | ends on wrong side | jump at label change | share of decision change at label change | crosses midpoint before k* | density drift (SD) | size drift (SD) |
|---|---|---|---|---|---|---|---|---|
| MPNN (exp3C) | 263.15±230.98 | – | – | 0.37±0.11 | 0.19±0.02 | – | -625.49±1059.05 | 226.02±174.91 |
| GIN (exp3D) | 199717.10±13986.70 | – | – | 0.18±0.12 | 0.13±0.05 | – | 301.45±427.52 | -324.98±1151.65 |
| pair-state (A') | 2.61±0.42 | – | – | 0.99±0.01 | 0.83±0.02 | – | 1.13±1.17 | 0.95±0.57 |
| pair-state (F) | 3.61±1.45 | – | – | 0.99±0.01 | 0.78±0.09 | – | -1.03±2.08 | 1.56±1.63 |

## T4 closing (circuit) (40 trajectories)

| model | rel change | decision drift to wrong class (sep) | ends on wrong side | jump at label change | share of decision change at label change | crosses midpoint before k* | density drift (SD) | size drift (SD) |
|---|---|---|---|---|---|---|---|---|
| MPNN (exp3C) | 1.00±0.00 | – | – | 0.03±0.04 | 0.00±0.00 | 0.93±0.15 | 1008.22±930.70 | -4362.25±5255.94 |
| GIN (exp3D) | 0.99±0.00 | – | – | 0.06±0.08 | 0.01±0.01 | 0.90±0.20 | 278.92±833.15 | -466.85±858.87 |
| pair-state (A') | 1.10±0.06 | – | – | 0.83±0.11 | 0.35±0.08 | 0.14±0.06 | -3.24±1.43 | -1.15±0.73 |
| pair-state (F) | 1.24±0.30 | – | – | 0.88±0.08 | 0.35±0.05 | 0.10±0.04 | 0.08±3.78 | -1.74±2.00 |

## T4 closing (laman) (40 trajectories)

| model | rel change | decision drift to wrong class (sep) | ends on wrong side | jump at label change | share of decision change at label change | crosses midpoint before k* | density drift (SD) | size drift (SD) |
|---|---|---|---|---|---|---|---|---|
| MPNN (exp3C) | 1.00±0.00 | – | – | 0.57±0.47 | 0.14±0.07 | 0.80±0.40 | 1008.67±932.95 | -4365.96±5257.08 |
| GIN (exp3D) | 1.00±0.00 | – | – | 0.23±0.11 | 0.07±0.03 | 0.82±0.29 | 280.41±832.15 | -465.35±853.22 |
| pair-state (A') | 0.98±0.08 | – | – | 0.91±0.05 | 0.49±0.09 | 0.01±0.01 | -2.68±1.55 | -1.15±0.35 |
| pair-state (F) | 1.44±0.49 | – | – | 0.97±0.02 | 0.53±0.07 | 0.03±0.03 | -0.26±3.72 | -2.22±1.97 |

## H-A12 (i) decision, T4

- circuit: jump rate MPNN (exp3C) 0.03, GIN (exp3D) 0.06, pair-state (A') 0.83, pair-state (F) 0.88; premature crossing MPNN (exp3C) 0.93, GIN (exp3D) 0.90, pair-state (A') 0.14, pair-state (F) 0.10
- laman: jump rate MPNN (exp3C) 0.57, GIN (exp3D) 0.23, pair-state (A') 0.91, pair-state (F) 0.97; premature crossing MPNN (exp3C) 0.80, GIN (exp3D) 0.82, pair-state (A') 0.01, pair-state (F) 0.03
