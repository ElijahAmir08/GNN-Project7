# Experiment 6: explanation invariance under 1-sum attachments (edge occlusion, top-6)

100 shallow D1 records, each padded with ~20 vertices (ids preserved). Mean ± std over 5 seeds. Localized arms (C, E): zero attribution to attached edges by design.

| arm | top-6 Jaccard (source vs padded) | top-6 share on attached edges | |attribution| mass on attached edges |
|---|---|---|---|
| A exp3C | 0.26±0.02 | 0.24±0.08 | 0.26±0.06 |
| B +padding aug | 0.41±0.03 | 0.24±0.03 | 0.20±0.01 |
| C +localization | 0.87±0.06 | 0.00±0.00 | 0.00±0.00 |
| D +resistance gate | 0.31±0.03 | 0.24±0.02 | 0.28±0.01 |
| A' pairstate | 0.20±0.07 | 0.22±0.03 | 0.19±0.04 |
| E +localization | 0.87±0.06 | 0.01±0.00 | 0.00±0.00 |
| F +padding aug | 0.40±0.05 | 0.15±0.03 | 0.07±0.01 |
