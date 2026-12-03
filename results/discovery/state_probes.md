# Mathematical state probes beyond Experiment 7: edge independence

Edge independence positive rate: D4 0.45, D4L 0.47, v2-type 0.57. AUROC for independence (probe fit on the D4 training split).

Structural baseline AUROC: held-out D4 0.86, D4L 0.79, v2-type 0.97.

| model | state | layer | indep held-out D4 | indep shuffled | indep D4L | indep v2type |
|---|---|---|---|---|---|---|
| MPNN (exp3C) | trained | 1 | 0.67±0.00 | 0.50±0.03 | 0.67±0.00 | 0.67±0.00 |
| MPNN (exp3C) | trained | 2 | 0.80±0.01 | 0.48±0.05 | 0.79±0.01 | 0.80±0.01 |
| MPNN (exp3C) | trained | 3 | 0.87±0.01 | 0.49±0.05 | 0.85±0.01 | 0.89±0.01 |
| MPNN (exp3C) | trained | 4 | 0.92±0.01 | 0.49±0.07 | 0.88±0.02 | 0.93±0.01 |
| MPNN (exp3C) | trained | all | 0.94±0.00 | 0.50±0.04 | 0.89±0.01 | 0.95±0.01 |
| MPNN (exp3C) | untrained | 1 | 0.61±0.01 | – | 0.55±0.01 | 0.50±0.02 |
| MPNN (exp3C) | untrained | 2 | 0.71±0.01 | – | 0.55±0.01 | 0.48±0.02 |
| MPNN (exp3C) | untrained | 3 | 0.73±0.01 | – | 0.57±0.01 | 0.48±0.01 |
| MPNN (exp3C) | untrained | 4 | 0.74±0.01 | – | 0.56±0.01 | 0.48±0.01 |
| MPNN (exp3C) | untrained | all | 0.76±0.01 | – | 0.59±0.01 | 0.52±0.02 |
| GIN (exp3D) | trained | 1 | 0.68±0.00 | 0.49±0.03 | 0.67±0.00 | 0.69±0.00 |
| GIN (exp3D) | trained | 2 | 0.80±0.00 | 0.48±0.06 | 0.83±0.00 | 0.84±0.01 |
| GIN (exp3D) | trained | 3 | 0.86±0.01 | 0.49±0.06 | 0.81±0.09 | 0.87±0.02 |
| GIN (exp3D) | trained | 4 | 0.88±0.01 | 0.50±0.07 | 0.77±0.06 | 0.85±0.03 |
| GIN (exp3D) | trained | all | 0.93±0.00 | 0.49±0.05 | 0.82±0.06 | 0.90±0.01 |
| GIN (exp3D) | untrained | 1 | 0.61±0.02 | – | 0.62±0.04 | 0.63±0.03 |
| GIN (exp3D) | untrained | 2 | 0.70±0.01 | – | 0.56±0.01 | 0.53±0.02 |
| GIN (exp3D) | untrained | 3 | 0.74±0.01 | – | 0.59±0.01 | 0.54±0.03 |
| GIN (exp3D) | untrained | 4 | 0.78±0.02 | – | 0.60±0.02 | 0.57±0.03 |
| GIN (exp3D) | untrained | all | 0.84±0.01 | – | 0.68±0.03 | 0.73±0.02 |
| pair-state (A') | trained | 1 | 0.82±0.00 | 0.56±0.09 | 0.70±0.00 | 0.75±0.01 |
| pair-state (A') | trained | 2 | 0.87±0.02 | 0.53±0.10 | 0.70±0.03 | 0.85±0.04 |
| pair-state (A') | trained | 4 | 0.91±0.03 | 0.53±0.10 | 0.75±0.01 | 0.90±0.06 |
| pair-state (A') | trained | 8 | 0.90±0.02 | 0.53±0.14 | 0.76±0.02 | 0.81±0.07 |
| pair-state (A') | trained | chosen | 0.89±0.03 | 0.53±0.15 | 0.77±0.03 | 0.77±0.08 |
| pair-state (A') | untrained | 1 | 0.69±0.02 | – | 0.60±0.04 | 0.67±0.05 |
| pair-state (A') | untrained | 2 | 0.68±0.02 | – | 0.55±0.01 | 0.58±0.02 |
| pair-state (A') | untrained | 4 | 0.66±0.04 | – | 0.54±0.02 | 0.58±0.03 |
| pair-state (A') | untrained | 8 | 0.67±0.01 | – | 0.54±0.01 | 0.56±0.02 |
| pair-state (A') | untrained | chosen | 0.66±0.01 | – | 0.54±0.01 | 0.58±0.01 |
| pair-state (F) | trained | 1 | 0.81±0.00 | 0.55±0.10 | 0.71±0.00 | 0.75±0.00 |
| pair-state (F) | trained | 2 | 0.87±0.03 | 0.52±0.12 | 0.70±0.04 | 0.86±0.08 |
| pair-state (F) | trained | 4 | 0.91±0.03 | 0.52±0.16 | 0.77±0.02 | 0.92±0.03 |
| pair-state (F) | trained | 8 | 0.89±0.01 | 0.50±0.16 | 0.78±0.02 | 0.81±0.03 |
| pair-state (F) | trained | chosen | 0.88±0.01 | 0.51±0.16 | 0.80±0.02 | 0.76±0.05 |
| pair-state (F) | untrained | 1 | 0.69±0.02 | – | 0.60±0.04 | 0.67±0.05 |
| pair-state (F) | untrained | 2 | 0.68±0.02 | – | 0.55±0.01 | 0.58±0.02 |
| pair-state (F) | untrained | 4 | 0.66±0.04 | – | 0.54±0.02 | 0.58±0.03 |
| pair-state (F) | untrained | 8 | 0.67±0.01 | – | 0.54±0.01 | 0.56±0.02 |
| pair-state (F) | untrained | chosen | 0.66±0.02 | – | 0.54±0.01 | 0.57±0.00 |
