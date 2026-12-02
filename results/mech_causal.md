# Experiment 7 Task 1: causal tests (pair accuracy, mean ± std over 5 seeds)

(a) mean-ablation of one direction at the head input; (b) interchange patching from the unmodified source graph (old vertices keep their ids). 'Uses' (pre-registered) = ablation drops D4 pair accuracy >= 0.20 more than the random-direction mean.


**GIN (exp3D): ablation D4**

| condition | pair acc |
|---|---|
| none | 0.16±0.03 |
| R direction | 0.15±0.03 |
| log-n direction | 0.16±0.03 |
| random (mean of 10) | 0.05±0.06 |
| random (min of 10) | 0.03±0.06 |

**MPNN (exp3C): ablation D4**

| condition | pair acc |
|---|---|
| none | 0.14±0.02 |
| R direction | 0.14±0.02 |
| log-n direction | 0.14±0.02 |
| random (mean of 10) | 0.14±0.02 |
| random (min of 10) | 0.14±0.02 |

**pair-state (A'): ablation D4**

| condition | pair acc |
|---|---|
| none | 0.96±0.02 |
| R direction | 0.63±0.23 |
| log-n direction | 0.96±0.01 |
| random (mean of 10) | 0.96±0.01 |
| random (min of 10) | 0.95±0.02 |

**pair-state (F): ablation D4**

| condition | pair acc |
|---|---|
| none | 0.98±0.01 |
| R direction | 0.92±0.06 |
| log-n direction | 0.98±0.01 |
| random (mean of 10) | 0.98±0.01 |
| random (min of 10) | 0.98±0.01 |

**GIN (exp3D): ablation blk40**

| condition | pair acc |
|---|---|
| none | 0.18±0.05 |
| log-n direction | 0.17±0.05 |

**MPNN (exp3C): ablation blk40**

| condition | pair acc |
|---|---|
| none | 0.04±0.05 |
| log-n direction | 0.04±0.05 |

**pair-state (A'): ablation blk40**

| condition | pair acc |
|---|---|
| none | 0.05±0.06 |
| log-n direction | 0.03±0.03 |

**pair-state (F): ablation blk40**

| condition | pair acc |
|---|---|
| none | 0.88±0.06 |
| log-n direction | 0.88±0.06 |

**GIN (exp3D): patch blk40**

| condition | pair acc |
|---|---|
| no patch | 0.18±0.05 |
| source graph | 0.16±0.03 |
| old nodes @ layer 1 | 0.07±0.05 |
| old nodes @ layer 2 | 0.05±0.02 |
| old nodes @ layer 3 | 0.12±0.03 |
| pool from source | 0.06±0.07 |
| candidate terms from source | 0.22±0.06 |

**MPNN (exp3C): patch blk40**

| condition | pair acc |
|---|---|
| no patch | 0.04±0.05 |
| source graph | 0.14±0.02 |
| old nodes @ layer 1 | 0.01±0.01 |
| old nodes @ layer 2 | 0.00±0.01 |
| old nodes @ layer 3 | 0.00±0.00 |
| pool from source | 0.11±0.02 |
| candidate terms from source | 0.04±0.06 |

**pair-state (A'): patch blk40**

| condition | pair acc |
|---|---|
| no patch | 0.05±0.06 |
| source graph | 0.96±0.02 |
| old block @ round 1 | 0.04±0.06 |
| z_uv only @ round 1 | 0.04±0.05 |
| old block @ round 2 | 0.03±0.03 |
| z_uv only @ round 2 | 0.04±0.04 |
| old block @ round 4 | 0.09±0.12 |
| z_uv only @ round 4 | 0.04±0.03 |
| old block @ round 6 | 0.20±0.24 |
| z_uv only @ round 6 | 0.06±0.04 |
| old block @ round 8 | 0.32±0.31 |
| z_uv only @ round 8 | 0.09±0.05 |
| old block @ round 9 | 0.73±0.08 |
| z_uv only @ round 9 | 0.11±0.05 |
| old block @ round 11 | 0.87±0.08 |
| z_uv only @ round 11 | 0.26±0.30 |

**pair-state (F): patch blk40**

| condition | pair acc |
|---|---|
| no patch | 0.88±0.06 |
| source graph | 0.98±0.01 |
| old block @ round 1 | 0.86±0.06 |
| z_uv only @ round 1 | 0.88±0.06 |
| old block @ round 2 | 0.81±0.04 |
| z_uv only @ round 2 | 0.88±0.06 |
| old block @ round 4 | 0.75±0.10 |
| z_uv only @ round 4 | 0.88±0.06 |
| old block @ round 6 | 0.77±0.16 |
| z_uv only @ round 6 | 0.89±0.05 |
| old block @ round 8 | 0.89±0.06 |
| z_uv only @ round 8 | 0.90±0.03 |
| old block @ round 9 | 0.96±0.01 |
| z_uv only @ round 9 | 0.82±0.10 |

**GIN (exp3D): patch ctx40**

| condition | pair acc |
|---|---|
| no patch | 0.20±0.08 |
| source graph | 0.16±0.03 |
| old nodes @ layer 1 | 0.32±0.03 |
| old nodes @ layer 2 | 0.32±0.02 |
| old nodes @ layer 3 | 0.28±0.02 |
| pool from source | 0.08±0.04 |
| candidate terms from source | 0.30±0.07 |

**MPNN (exp3C): patch ctx40**

| condition | pair acc |
|---|---|
| no patch | 0.08±0.06 |
| source graph | 0.14±0.02 |
| old nodes @ layer 1 | 0.27±0.09 |
| old nodes @ layer 2 | 0.25±0.08 |
| old nodes @ layer 3 | 0.21±0.07 |
| pool from source | 0.12±0.02 |
| candidate terms from source | 0.10±0.06 |

**pair-state (A'): patch ctx40**

| condition | pair acc |
|---|---|
| no patch | 0.05±0.06 |
| source graph | 0.96±0.02 |
| old block @ round 1 | 0.06±0.09 |
| z_uv only @ round 1 | 0.05±0.05 |
| old block @ round 2 | 0.04±0.04 |
| z_uv only @ round 2 | 0.04±0.05 |
| old block @ round 4 | 0.07±0.10 |
| z_uv only @ round 4 | 0.05±0.04 |
| old block @ round 6 | 0.17±0.23 |
| z_uv only @ round 6 | 0.06±0.05 |
| old block @ round 8 | 0.30±0.30 |
| z_uv only @ round 8 | 0.07±0.06 |
| old block @ round 9 | 0.68±0.10 |
| z_uv only @ round 9 | 0.06±0.01 |
| old block @ round 11 | 0.86±0.09 |
| z_uv only @ round 11 | 0.30±0.34 |

**pair-state (F): patch ctx40**

| condition | pair acc |
|---|---|
| no patch | 0.95±0.01 |
| source graph | 0.98±0.01 |
| old block @ round 1 | 0.93±0.01 |
| z_uv only @ round 1 | 0.95±0.01 |
| old block @ round 2 | 0.89±0.02 |
| z_uv only @ round 2 | 0.95±0.01 |
| old block @ round 4 | 0.76±0.11 |
| z_uv only @ round 4 | 0.95±0.01 |
| old block @ round 6 | 0.66±0.23 |
| z_uv only @ round 6 | 0.95±0.01 |
| old block @ round 8 | 0.69±0.29 |
| z_uv only @ round 8 | 0.95±0.01 |
| old block @ round 9 | 0.96±0.02 |
| z_uv only @ round 9 | 0.94±0.01 |
