# A13: matroid-consistency benchmark (behaviour; mean ± std over seeds; labels from the exact oracle)

## (1) Closure monotonicity under edge additions

Truth-redundant records the model predicts redundant at k = 0; k random non-edges added (truth stays redundant). Cell = flip rate to independent.

| model | set | k=1 | k=2 | k=4 | k=8 |
|---|---|---|---|---|---|
| MPNN (exp3C) | D4 | 0.01±0.01 | 0.00±0.00 | 0.00±0.00 | 0.00±0.00 |
| MPNN (exp3C) | D4L | 0.00±0.00 | 0.00±0.00 | 0.00±0.00 | 0.00±0.00 |
| MPNN (exp3C) | hard_eval | 0.01±0.01 | 0.01±0.00 | 0.00±0.00 | 0.00±0.00 |
| GIN (exp3D) | D4 | 0.00±0.01 | 0.00±0.00 | 0.00±0.00 | 0.00±0.00 |
| GIN (exp3D) | D4L | 0.00±0.01 | 0.00±0.00 | 0.00±0.00 | 0.00±0.00 |
| GIN (exp3D) | hard_eval | 0.00±0.00 | 0.01±0.00 | 0.00±0.00 | 0.00±0.00 |
| pair-state (A') | D4 | 0.00±0.00 | 0.00±0.00 | 0.01±0.00 | 0.00±0.00 |
| pair-state (A') | D4L | 0.00±0.01 | 0.01±0.02 | 0.02±0.02 | 0.04±0.04 |
| pair-state (A') | hard_eval | 0.00±0.00 | 0.00±0.00 | 0.00±0.00 | 0.00±0.00 |
| pair-state + padding (F) | D4 | 0.00±0.01 | 0.00±0.00 | 0.01±0.01 | 0.00±0.00 |
| pair-state + padding (F) | D4L | 0.01±0.01 | 0.01±0.01 | 0.01±0.01 | 0.01±0.01 |
| pair-state + padding (F) | hard_eval | 0.00±0.00 | 0.00±0.00 | 0.00±0.00 | 0.00±0.00 |
| MPNN + localization (C) | D4 | 0.00±0.00 | 0.00±0.00 | 0.00±0.00 | 0.00±0.00 |
| MPNN + localization (C) | D4L | 0.00±0.00 | 0.00±0.00 | 0.00±0.00 | 0.00±0.00 |
| MPNN + localization (C) | hard_eval | 0.02±0.01 | 0.01±0.01 | 0.00±0.00 | 0.00±0.00 |
| certificate bottleneck (BN-C) | D4 | 0.16±0.07 | 0.20±0.12 | 0.33±0.17 | 0.51±0.25 |
| certificate bottleneck (BN-C) | D4L | 0.03±0.04 | 0.06±0.05 | 0.12±0.09 | 0.30±0.19 |
| certificate bottleneck (BN-C) | hard_eval | 0.06±0.04 | 0.16±0.09 | 0.30±0.18 | 0.53±0.34 |

## (2) Basis exchange

Laman B, non-edge e; f in B is redundant in B - f + e iff f is in the fundamental circuit C(e, B). consistency = agreement with C-membership on records whose (B, e) the model calls redundant.

| model | n | acc e in B | acc f in C | acc f not in C | consistency |
|---|---|---|---|---|---|
| MPNN (exp3C) | 10 | 1.00±0.00 | 1.00±0.00 | 0.65±0.20 | 0.85±0.08 |
| MPNN (exp3C) | 20 | 0.71±0.18 | 0.70±0.12 | 0.93±0.03 | 0.83±0.05 |
| MPNN (exp3C) | 40 | 0.09±0.07 | 0.07±0.06 | 0.99±0.01 | 0.63±0.08 |
| GIN (exp3D) | 10 | 1.00±0.00 | 1.00±0.00 | 0.05±0.04 | 0.61±0.02 |
| GIN (exp3D) | 20 | 0.77±0.11 | 0.76±0.13 | 0.73±0.20 | 0.77±0.06 |
| GIN (exp3D) | 40 | 0.25±0.17 | 0.23±0.21 | 0.93±0.10 | 0.68±0.07 |
| pair-state (A') | 10 | 0.93±0.05 | 0.94±0.04 | 1.00±0.00 | 0.98±0.01 |
| pair-state (A') | 20 | 0.37±0.07 | 0.35±0.08 | 0.97±0.02 | 0.86±0.02 |
| pair-state (A') | 40 | 0.00±0.00 | 0.00±0.00 | 1.00±0.00 | – |
| pair-state + padding (F) | 10 | 0.93±0.05 | 0.94±0.04 | 1.00±0.00 | 0.98±0.01 |
| pair-state + padding (F) | 20 | 0.38±0.10 | 0.34±0.10 | 0.95±0.04 | 0.84±0.04 |
| pair-state + padding (F) | 40 | 0.01±0.01 | 0.00±0.01 | 1.00±0.00 | 0.42±0.00 |
| MPNN + localization (C) | 10 | 1.00±0.00 | 1.00±0.00 | 0.66±0.01 | 0.86±0.00 |
| MPNN + localization (C) | 20 | 0.92±0.06 | 0.91±0.06 | 0.78±0.06 | 0.85±0.01 |
| MPNN + localization (C) | 40 | 0.16±0.14 | 0.15±0.15 | 0.98±0.02 | 0.76±0.07 |
| certificate bottleneck (BN-C) | 10 | 0.94±0.01 | 0.98±0.01 | 0.94±0.04 | 0.96±0.02 |
| certificate bottleneck (BN-C) | 20 | 0.64±0.12 | 0.66±0.09 | 0.88±0.06 | 0.81±0.01 |
| certificate bottleneck (BN-C) | 40 | 0.73±0.03 | 0.73±0.10 | 0.80±0.07 | 0.79±0.01 |

## (3) Circuit elimination (2-sum of two circuits)

Accuracy per item type; elimination cost = single-circuit accuracy - 2-sum accuracy.

| model | circuit size | single circuit: f on C1 - f | 2-sum: f on G - f | 2-sum minus g: f on G - f - g | shared edge s on G | elimination cost |
|---|---|---|---|---|---|---|
| MPNN (exp3C) | 6 | 1.00±0.00 | 1.00±0.00 | 1.00±0.01 | 1.00±0.00 | 0.00±0.00 |
| MPNN (exp3C) | 12 | 1.00±0.00 | 0.99±0.01 | 0.55±0.15 | 1.00±0.00 | 0.01±0.01 |
| GIN (exp3D) | 6 | 1.00±0.00 | 1.00±0.01 | 0.99±0.01 | 1.00±0.00 | 0.00±0.01 |
| GIN (exp3D) | 12 | 0.98±0.02 | 0.89±0.10 | 0.47±0.02 | 1.00±0.00 | 0.10±0.08 |
| pair-state (A') | 6 | 1.00±0.00 | 0.99±0.03 | 0.99±0.01 | 1.00±0.00 | 0.01±0.03 |
| pair-state (A') | 12 | 0.90±0.15 | 0.59±0.30 | 0.94±0.05 | 0.99±0.01 | 0.31±0.16 |
| pair-state + padding (F) | 6 | 1.00±0.00 | 1.00±0.00 | 0.96±0.04 | 1.00±0.00 | 0.00±0.00 |
| pair-state + padding (F) | 12 | 1.00±0.00 | 0.54±0.10 | 0.92±0.08 | 1.00±0.01 | 0.46±0.10 |
| MPNN + localization (C) | 6 | 1.00±0.00 | 1.00±0.00 | 1.00±0.00 | 1.00±0.00 | 0.00±0.00 |
| MPNN + localization (C) | 12 | 1.00±0.00 | 0.99±0.01 | 0.96±0.06 | 1.00±0.00 | 0.01±0.01 |
| certificate bottleneck (BN-C) | 6 | 1.00±0.00 | 0.94±0.04 | 0.98±0.01 | 0.93±0.05 | 0.06±0.04 |
| certificate bottleneck (BN-C) | 12 | 0.83±0.07 | 0.89±0.07 | 0.50±0.10 | 0.86±0.16 | -0.07±0.01 |

Oracle check of the 2-sum construction: 0 of 480 items differ from the theoretical label.

## (4) Rank via a probe (dof = 2n - 3 - rank, decision-layer pooled state)

Probe fit on 1019 records (D4, D4L, hard_eval, D1 shallow, v2 deep), held-out R^2 on 481; tested on 80 matroid sequences (2676 steps, 2596 submodularity triples). Truth: increment AUROC 1, 0 violations. A counting rule is monotone by construction, so the increment test is the diagnostic one.

| representation | held-out R^2 | increment AUROC | monotonicity violations | submodularity violations |
|---|---|---|---|---|
| structural probe [n, m, degrees] | 0.23 | 0.48 | 0.00 | 0.00 |
| MPNN (exp3C) | 0.77±0.01 | 0.72±0.10 | 0.05±0.05 | 0.06±0.02 |
| GIN (exp3D) | 0.63±0.04 | 0.70±0.07 | 0.07±0.05 | 0.12±0.04 |
| pair-state (A') | 0.52±0.05 | 0.79±0.07 | 0.02±0.01 | 0.01±0.00 |
| pair-state (F) | 0.58±0.03 | 0.79±0.12 | 0.02±0.01 | 0.03±0.04 |
