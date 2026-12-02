# Experiment 5 D3: one-step composition (pair accuracy, mean ± std over seeds)

Independent: an edge of B (2-sum boundary, dependency crosses) is deleted; redundant: the matching edge of B' (hung at one joint) is deleted. Block-count rule 1.00 and degree-profile classifier 0.50 on all sets.

| run | seeds | val acc | test_id | test_type | test_size | operation learned | not reusable |
|---|---|---|---|---|---|---|---|
| exp3C_mpnn (zero-shot) | 5 | – | 1.00±0.00 | 0.88±0.02 | 0.79±0.04 | False | True |
| exp3D_gin (zero-shot) | 5 | – | 0.99±0.01 | 0.88±0.02 | 0.75±0.04 | False | True |
| pairstate_circ (zero-shot) | 5 | – | 0.99±0.01 | 0.86±0.07 | 0.66±0.14 | False | True |
| d3_mpnn (trained) | 3 | 1.00±0.00 | 0.99±0.01 | 0.83±0.03 | 0.54±0.16 | False | True |
| d3_gin (trained) | 3 | 1.00±0.00 | 0.99±0.00 | 0.77±0.01 | 0.49±0.08 | False | True |
| d3_pairstate (trained) | 3 | 0.50±0.00 | 0.00±0.00 | 0.00±0.00 | 0.00±0.00 | False | False |
| d3_pairstate_ft (trained) | 3 | 1.00±0.00 | 0.99±0.01 | 0.83±0.09 | 0.53±0.12 | False | True |

## By type of the composed component B (pair accuracy)

| run | K3,4 | K4/W4/W5 | W7-W10 | random 6-8 | random 9-12 |
|---|---|---|---|---|---|
| exp3C_mpnn | 0.66±0.08 | 1.00±0.00 | 0.92±0.01 | 0.92±0.03 | 0.66±0.08 |
| exp3D_gin | 0.68±0.13 | 0.99±0.01 | 0.86±0.05 | 0.91±0.02 | 0.63±0.05 |
| pairstate_circ | 0.31±0.34 | 0.99±0.01 | 0.87±0.13 | 0.95±0.03 | 0.44±0.16 |
| d3_mpnn | 0.67±0.02 | 0.99±0.01 | 0.55±0.27 | 0.86±0.04 | 0.54±0.05 |
| d3_gin | 0.61±0.05 | 0.99±0.00 | 0.45±0.12 | 0.80±0.01 | 0.54±0.04 |
| d3_pairstate | 0.00±0.00 | 0.00±0.00 | 0.00±0.00 | 0.00±0.00 | 0.00±0.00 |
| d3_pairstate_ft | 0.27±0.39 | 0.99±0.01 | 0.75±0.17 | 0.93±0.04 | 0.31±0.16 |

## Where the errors are: independent / redundant member accuracy

| run | test_id | test_type | test_size |
|---|---|---|---|
| exp3C_mpnn | 1.00±0.00 / 1.00±0.00 | 0.98±0.02 / 0.90±0.02 | 0.93±0.03 / 0.85±0.06 |
| exp3D_gin | 1.00±0.00 / 1.00±0.00 | 0.94±0.03 / 0.93±0.01 | 0.90±0.03 / 0.82±0.04 |
| pairstate_circ | 1.00±0.00 / 1.00±0.01 | 0.99±0.01 / 0.87±0.09 | 0.97±0.03 / 0.68±0.14 |
| d3_mpnn | 0.99±0.01 / 1.00±0.00 | 0.92±0.02 / 0.91±0.05 | 0.66±0.24 / 0.87±0.08 |
| d3_gin | 0.99±0.00 / 1.00±0.00 | 0.81±0.02 / 0.95±0.01 | 0.59±0.11 / 0.88±0.03 |
| d3_pairstate | 0.33±0.47 / 0.67±0.47 | 0.33±0.47 / 0.67±0.47 | 0.33±0.47 / 0.67±0.47 |
| d3_pairstate_ft | 0.99±0.01 / 1.00±0.00 | 0.99±0.01 / 0.84±0.10 | 0.94±0.07 / 0.59±0.16 |
