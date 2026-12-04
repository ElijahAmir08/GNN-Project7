# Experiment 8: mathematically motivated losses on F (mean ± std over seeds; eval rounds 10)

| arm | seeds | G-in pair | G-out pair | D4 pair | hard_eval acc | D4L <=34 pair | D4L 35-50 pair | D4L 51+ pair | ctx40 pair | blk40 pair | cert sufficiency | cert necessity |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A: F | 5 | 0.55±0.06 | 0.47±0.03 | 0.98±0.01 | 1.00±0.00 | 0.94±0.01 | 0.82±0.03 | 0.66±0.05 | 0.95±0.01 | 0.88±0.06 | 0.66±0.02 | 0.99±0.00 |
| B: F + certificate loss | 5 | 0.52±0.07 | 0.43±0.05 | 0.73±0.23 | 0.98±0.02 | 0.80±0.16 | 0.62±0.13 | 0.42±0.13 | 0.79±0.14 | 0.70±0.18 | 0.71±0.10 | 0.96±0.03 |
| C: F + rank head | 5 | 0.50±0.03 | 0.44±0.01 | 0.97±0.02 | 1.00±0.00 | 0.96±0.01 | 0.82±0.05 | 0.69±0.03 | 0.97±0.01 | 0.88±0.02 | 0.68±0.03 | 0.99±0.01 |

## G-in: pair accuracy by block size and certificate size

| arm | b=24 small | b=24 medium | b=24 large | b=36 small | b=36 medium | b=36 large | b=48 small | b=48 medium | b=48 large | degradation (small - large) |
|---|---|---|---|---|---|---|---|---|---|---|
| A: F | 0.99 | 0.77 | 0.24 | 1.00 | 0.53 | 0.09 | 1.00 | 0.21 | 0.10 | +0.86 |
| B: F + certificate loss | 0.86 | 0.56 | 0.40 | 0.99 | 0.34 | 0.16 | 0.99 | 0.24 | 0.12 | +0.72 |
| C: F + rank head | 0.99 | 0.68 | 0.33 | 1.00 | 0.29 | 0.10 | 1.00 | 0.07 | 0.03 | +0.84 |

## G-out: pair accuracy by block size and certificate size

| arm | b=24 small | b=24 medium | b=24 large | b=36 small | b=36 medium | b=36 large | b=48 small | b=48 medium | b=48 large | degradation (small - large) |
|---|---|---|---|---|---|---|---|---|---|---|
| A: F | 0.94 | 0.78 | 0.21 | 0.98 | 0.21 | 0.03 | 1.00 | 0.03 | 0.03 | +0.88 |
| B: F + certificate loss | 0.85 | 0.45 | 0.26 | 0.93 | 0.17 | 0.09 | 0.98 | 0.06 | 0.04 | +0.79 |
| C: F + rank head | 0.90 | 0.64 | 0.21 | 0.99 | 0.21 | 0.02 | 0.99 | 0.01 | 0.03 | +0.87 |

## Criteria (vs A)

| arm | 1 G-in degradation reduction [95% CI] | 2 D4 / hard_eval change | 3 G-out reduction, D4L 51+ change | 4 ctx40 change | 5 cert suff / nec change | verdict |
|---|---|---|---|---|---|---|
| B: F + certificate loss | +0.135 [+0.012, +0.255] ✓ | -0.253 / -0.022 ✗ | +0.093, -0.244 ✗ | -0.161 ✗ | +0.052 / -0.032 | neither |
| C: F + rank head | +0.013 [-0.078, +0.102] ✗ | -0.015 / +0.002 ✓ | +0.010, +0.029 ✗ | +0.017 ✓ | +0.018 / +0.002 | neither |

Certificate tests: 764 truth-redundant G-out + D4L records; sufficiency = s(C) > 0 on the certificate-only graph, necessity = s(C - f) < 0 (f random).
