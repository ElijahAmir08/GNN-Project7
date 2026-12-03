# A6 confounds: unique predictive contribution of each group to held-out-family error prediction

Redundant candidates. 'full' = all groups; 'drop X' = AUROC lost when group X is removed (positive = X carries information the others do not). 95% CI over seeds and base structures.

| model | full AUROC | drop mathematical | drop architectural | drop distributional | drop witness only |
|---|---|---|---|---|---|
| GIN (exp3D) | 0.76 | +0.102 [+0.047, +0.168] | -0.012 [-0.046, +0.021] | +0.098 [+0.027, +0.183] | +0.010 [-0.011, +0.042] |
| MPNN (exp3C) | 0.70 | +0.104 [+0.044, +0.167] | -0.044 [-0.112, +0.025] | +0.035 [-0.051, +0.181] | +0.011 [-0.018, +0.040] |
| MPNN + localization (C) | 0.87 | +0.223 [+0.125, +0.331] | -0.003 [-0.027, +0.017] | +0.042 [-0.012, +0.106] | -0.009 [-0.025, +0.001] |
| certificate bottleneck (BN-C) | 0.61 | +0.064 [+0.028, +0.097] | -0.017 [-0.051, +0.012] | +0.036 [-0.042, +0.127] | +0.017 [-0.003, +0.057] |
| pair-state (A') | 0.90 | -0.002 [-0.038, +0.021] | +0.010 [-0.008, +0.044] | +0.029 [-0.022, +0.082] | -0.004 [-0.020, +0.012] |
| pair-state + padding (F) | 0.78 | -0.004 [-0.019, +0.015] | +0.025 [-0.019, +0.072] | -0.014 [-0.090, +0.112] | +0.003 [-0.016, +0.048] |
| recurrent MPNN | 0.80 | +0.060 [+0.033, +0.095] | +0.039 [-0.000, +0.097] | +0.045 [-0.030, +0.145] | -0.015 [-0.033, -0.002] |

## Collinearity (variance inflation factors, MPNN receptive field)

| witness | block_nullity | rigid_comps | radius_excess | cand_dist | block_diam | wl_novel_frac | beyond_train_n | log_n |
|---|---|---|---|---|---|---|---|---|
| 5.3 | 1.6 | 2.7 | 4.5 | 1.1 | 5.5 | 1.5 | 3.5 | 6.6 |

## Greedy vs exact witness as a predictor (450 records with an exact minimum)

| model | witness-only AUROC (greedy) | (exact) |
|---|---|---|
| GIN (exp3D) | 0.47 | 0.47 |
| MPNN (exp3C) | 0.26 | 0.26 |
| MPNN + localization (C) | nan | nan |
| certificate bottleneck (BN-C) | 0.27 | 0.26 |
| pair-state (A') | 0.76 | 0.76 |
| pair-state + padding (F) | 0.68 | 0.69 |
| recurrent MPNN | nan | nan |
