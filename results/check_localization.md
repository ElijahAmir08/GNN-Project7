# Localization implementation test

Padded/source pairs: 5640. No common block in both (identical by definition): 84. Localized inputs isomorphic (candidate marks preserved): 5556/5556.

| model | max |logit difference| padded vs source | prediction agreement |
|---|---|---|
| pairstate (random init, localized) | 2.98e-08 | 1.0000 |
| mpnn (random init, localized) | 4.17e-07 | 1.0000 |
| e6E_pairstate seed 0 | 4.83e-06 | 1.0000 |
| e6E_pairstate seed 1 | 2.74e-06 | 1.0000 |
| e6E_pairstate seed 2 | 1.24e-05 | 1.0000 |
| e6E_pairstate seed 3 | 1.06e-05 | 1.0000 |
| e6E_pairstate seed 4 | 2.48e-05 | 1.0000 |
| e6C_mpnn seed 0 | 4.29e-06 | 1.0000 |
| e6C_mpnn seed 1 | 5.72e-06 | 1.0000 |
| e6C_mpnn seed 2 | 5.72e-06 | 1.0000 |
| e6C_mpnn seed 3 | 4.29e-06 | 1.0000 |
| e6C_mpnn seed 4 | 3.81e-06 | 1.0000 |
