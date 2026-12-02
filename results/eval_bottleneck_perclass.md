# Experiment 7 supplement: per-class accuracy of the bottleneck (mean ± std over 3 seeds)

acc|red = accuracy on truth-redundant records; acc|ind = accuracy on truth-independent records (equals reasoning-from-evidence on independents, since oracle(S) = 0 for every S); |S| ind = mean selection size on independents.

| model | set | n red / ind | acc|red | acc|ind | |S| ind |
|---|---|---|---|---|---|
| BN-C | hard_eval | 180 / 180 | 0.82±0.05 | 1.00±0.00 | 0.4 |
| BN-C | D1 shallow | 239 / 239 | 0.91±0.02 | 0.91±0.04 | 7.9 |
| BN-C | v2 deep | 240 / 240 | 0.96±0.03 | 0.18±0.04 | 38.4 |
| BN-C | D4 | 453 / 453 | 0.80±0.09 | 0.36±0.15 | 23.7 |
| BN-C | D4L | 404 / 404 | 0.81±0.09 | 0.13±0.06 | 54.3 |
| BN-L (0.05) | hard_eval | 180 / 180 | 0.94±0.05 | 0.40±0.36 | 4.8 |
| BN-L (0.05) | D1 shallow | 239 / 239 | 0.45±0.41 | 0.56±0.41 | 3.7 |
| BN-L (0.05) | v2 deep | 240 / 240 | 0.42±0.42 | 0.58±0.42 | 3.4 |
| BN-L (0.05) | D4 | 453 / 453 | 0.67±0.29 | 0.51±0.38 | 3.5 |
| BN-L (0.05) | D4L | 404 / 404 | 0.48±0.38 | 0.57±0.42 | 3.4 |
| BN-L sweep (0.002) | hard_eval | 180 / 180 | 0.99±0.01 | 0.66±0.47 | 0.1 |
| BN-L sweep (0.002) | D1 shallow | 239 / 239 | 0.87±0.10 | 0.57±0.40 | 2.4 |
| BN-L sweep (0.002) | v2 deep | 240 / 240 | 0.85±0.18 | 0.25±0.21 | 9.2 |
| BN-L sweep (0.002) | D4 | 453 / 453 | 0.99±0.01 | 0.14±0.10 | 10.2 |
| BN-L sweep (0.002) | D4L | 404 / 404 | 0.99±0.01 | 0.11±0.10 | 18.2 |
