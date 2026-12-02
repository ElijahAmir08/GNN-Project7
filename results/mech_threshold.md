# Experiment 7 post-hoc: threshold shift vs loss of ranking (descriptive; mean ± std over seeds)

D4 families; blk = in-block Henneberg-I growth (label and old rigid links unchanged); ctx40 = 1-sum padding.
margin AUROC = ranking quality of the model's own logit margin; a high AUROC with low accuracy means the
decision threshold moved with size while the ordering of redundant vs independent survived.

| model | set | n | margin AUROC | accuracy | pred redundant | pair acc |
|---|---|---|---|---|---|---|
| MPNN (exp3C) | none | 906 | 0.59±0.01 | 0.56±0.01 | 0.79±0.06 | 0.14±0.02 |
| MPNN (exp3C) | blk10 | 906 | 0.59±0.02 | 0.56±0.01 | 0.46±0.06 | 0.16±0.02 |
| MPNN (exp3C) | blk20 | 906 | 0.56±0.03 | 0.53±0.02 | 0.30±0.13 | 0.12±0.03 |
| MPNN (exp3C) | blk40 | 906 | 0.53±0.03 | 0.50±0.01 | 0.12±0.19 | 0.04±0.05 |
| MPNN (exp3C) | ctx40 | 906 | 0.54±0.01 | 0.51±0.02 | 0.84±0.21 | 0.08±0.06 |
| GIN (exp3D) | none | 906 | 0.64±0.03 | 0.57±0.02 | 0.86±0.04 | 0.16±0.03 |
| GIN (exp3D) | blk10 | 906 | 0.61±0.02 | 0.57±0.01 | 0.53±0.06 | 0.18±0.02 |
| GIN (exp3D) | blk20 | 906 | 0.59±0.01 | 0.56±0.02 | 0.52±0.11 | 0.18±0.03 |
| GIN (exp3D) | blk40 | 906 | 0.57±0.01 | 0.54±0.01 | 0.59±0.20 | 0.18±0.05 |
| GIN (exp3D) | ctx40 | 906 | 0.62±0.01 | 0.56±0.02 | 0.79±0.09 | 0.20±0.08 |
| pair-state (A') | none | 906 | 1.00±0.00 | 0.98±0.01 | 0.49±0.01 | 0.96±0.02 |
| pair-state (A') | blk10 | 906 | 0.96±0.03 | 0.91±0.04 | 0.45±0.04 | 0.81±0.09 |
| pair-state (A') | blk20 | 906 | 0.77±0.10 | 0.72±0.08 | 0.27±0.09 | 0.45±0.17 |
| pair-state (A') | blk40 | 906 | 0.53±0.07 | 0.52±0.03 | 0.03±0.04 | 0.05±0.06 |
| pair-state (A') | ctx40 | 906 | 0.56±0.09 | 0.52±0.03 | 0.03±0.04 | 0.05±0.06 |
| pair-state (F) | none | 906 | 1.00±0.00 | 0.99±0.00 | 0.50±0.00 | 0.98±0.01 |
| pair-state (F) | blk10 | 906 | 1.00±0.00 | 0.97±0.01 | 0.51±0.02 | 0.95±0.03 |
| pair-state (F) | blk20 | 906 | 0.99±0.00 | 0.95±0.04 | 0.52±0.04 | 0.90±0.07 |
| pair-state (F) | blk40 | 906 | 0.98±0.00 | 0.94±0.03 | 0.49±0.05 | 0.88±0.06 |
| pair-state (F) | ctx40 | 906 | 1.00±0.00 | 0.98±0.01 | 0.48±0.01 | 0.95±0.01 |
