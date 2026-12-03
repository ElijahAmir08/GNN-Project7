# A3: what rule did each model learn?

Fidelity = agreement of an interpretable surrogate with the MODEL's prediction on held-out family groups. 'truth' rows fit the true label (what the bank can express). A model whose predictions a cheap-statistics surrogate reproduces much better than it reproduces the truth is using cheap statistics.

| target | tree (cheap) | L1 (cheap) | tree (cheap + rigidity) | L1 (cheap + rigidity) | model accuracy |
|---|---|---|---|---|---|
| truth | 0.74 | 0.57 | 0.85 | 0.71 | – |
| GIN (exp3D) | 0.78 | 0.75 | 0.78 | 0.75 | 0.76 |
| MPNN (exp3C) | 0.84 | 0.81 | 0.84 | 0.83 | 0.77 |
| MPNN + localization (C) | 0.89 | 0.81 | 0.89 | 0.87 | 0.78 |
| certificate bottleneck (BN-C) | 0.80 | 0.74 | 0.73 | 0.72 | 0.65 |
| pair-state (A') | 0.78 | 0.72 | 0.76 | 0.74 | 0.79 |
| pair-state + padding (F) | 0.72 | 0.64 | 0.79 | 0.68 | 0.86 |
| recurrent MPNN | 0.87 | 0.66 | 0.83 | 0.70 | 0.78 |

## Does the rule change with size? Depth-3 tree on cheap + rigidity features, small vs large graphs


**truth, n <= 34** (n=2442)

```
if block_dof <= 0.15:
  -> P(redundant prediction) = 1.00 (n=627)
else (block_dof > 0.15):
  if lam <= 2.2:
    if nullity <= 0.2:
      -> P(redundant prediction) = 0.24 (n=156)
    else (nullity > 0.2):
      -> P(redundant prediction) = 0.02 (n=674)
  else (lam > 2.2):
    if rigid_comps <= 5.5:
      -> P(redundant prediction) = 0.95 (n=337)
    else (rigid_comps > 5.5):
      -> P(redundant prediction) = 0.35 (n=648)
```

**truth, n > 34** (n=1652)

```
if block_dof <= 0.75:
  -> P(redundant prediction) = 1.00 (n=410)
else (block_dof > 0.75):
  if lam <= 2.05:
    if nullity <= 1.1:
      -> P(redundant prediction) = 0.40 (n=189)
    else (nullity > 1.1):
      -> P(redundant prediction) = 0.08 (n=521)
  else (lam > 2.05):
    if rigid_comps <= 6.75:
      -> P(redundant prediction) = 0.92 (n=129)
    else (rigid_comps > 6.75):
      -> P(redundant prediction) = 0.44 (n=403)
```

**GIN (exp3D), n <= 34** (n=2442)

```
if block_slack <= -0.8:
  if block <= 18.6:
    if rigid_comps <= 5.1:
      -> P(redundant prediction) = 0.20 (n=99)
    else (rigid_comps > 5.1):
      -> P(redundant prediction) = 0.04 (n=411)
  else (block > 18.6):
    if rank <= 51.4:
      -> P(redundant prediction) = 0.59 (n=341)
    else (rank > 51.4):
      -> P(redundant prediction) = 0.13 (n=239)
else (block_slack > -0.8):
  if block_rank <= 56.4:
    if cand_dist <= 3:
      -> P(redundant prediction) = 0.98 (n=1269)
    else (cand_dist > 3):
      -> P(redundant prediction) = 0.79 (n=34)
  else (block_rank > 56.4):
    if pebble_total_work <= 432:
      -> P(redundant prediction) = 0.04 (n=26)
    else (pebble_total_work > 432):
      -> P(redundant prediction) = 1.00 (n=23)
```

**GIN (exp3D), n > 34** (n=1652)

```
if block_slack <= -0.8:
  if block_nullity <= 0.25:
    if m <= 66.4:
      -> P(redundant prediction) = 0.34 (n=41)
    else (m > 66.4):
      -> P(redundant prediction) = 0.07 (n=706)
  else (block_nullity > 0.25):
    if rigid_comps <= 35.6:
      -> P(redundant prediction) = 0.94 (n=31)
    else (rigid_comps > 35.6):
      -> P(redundant prediction) = 0.54 (n=24)
else (block_slack > -0.8):
  if nullity <= 0.55:
    -> P(redundant prediction) = 0.05 (n=22)
  else (nullity > 0.55):
    if nullity <= 3:
      -> P(redundant prediction) = 0.88 (n=570)
    else (nullity > 3):
      -> P(redundant prediction) = 0.99 (n=258)
```

**MPNN (exp3C), n <= 34** (n=2442)

```
if block_slack <= -0.8:
  if kappa <= 2.35:
    if nullity <= 1.05:
      -> P(redundant prediction) = 0.20 (n=223)
    else (nullity > 1.05):
      -> P(redundant prediction) = 0.03 (n=417)
  else (kappa > 2.35):
    if pebble_total_work <= 140:
      -> P(redundant prediction) = 0.09 (n=145)
    else (pebble_total_work > 140):
      -> P(redundant prediction) = 0.46 (n=305)
else (block_slack > -0.8):
  if block_rank <= 56.4:
    if cand_dist <= 3:
      -> P(redundant prediction) = 0.98 (n=1269)
    else (cand_dist > 3):
      -> P(redundant prediction) = 0.79 (n=34)
  else (block_rank > 56.4):
    if m <= 60.2:
      -> P(redundant prediction) = 0.11 (n=27)
    else (m > 60.2):
      -> P(redundant prediction) = 1.00 (n=22)
```

**MPNN (exp3C), n > 34** (n=1652)

```
if block_slack <= -0.8:
  if block_nullity <= 0.25:
    if rigid_comps <= 16.8:
      -> P(redundant prediction) = 0.05 (n=566)
    else (rigid_comps > 16.8):
      -> P(redundant prediction) = 0.23 (n=181)
  else (block_nullity > 0.25):
    if rigid_comps <= 35.6:
      -> P(redundant prediction) = 0.87 (n=31)
    else (rigid_comps > 35.6):
      -> P(redundant prediction) = 0.29 (n=24)
else (block_slack > -0.8):
  if nullity <= 0.55:
    -> P(redundant prediction) = 0.00 (n=22)
  else (nullity > 0.55):
    if kappa <= 0.3:
      -> P(redundant prediction) = 0.58 (n=33)
    else (kappa > 0.3):
      -> P(redundant prediction) = 0.96 (n=795)
```

**MPNN + localization (C), n <= 34** (n=2442)

```
if block_slack <= -0.8:
  if kappa <= 2.35:
    if nullity <= 1.05:
      -> P(redundant prediction) = 0.15 (n=223)
    else (nullity > 1.05):
      -> P(redundant prediction) = 0.01 (n=417)
  else (kappa > 2.35):
    if pebble_total_work <= 140:
      -> P(redundant prediction) = 0.09 (n=145)
    else (pebble_total_work > 140):
      -> P(redundant prediction) = 0.35 (n=305)
else (block_slack > -0.8):
  if block_rank <= 56.4:
    if nullity <= 0.3:
      -> P(redundant prediction) = 0.95 (n=135)
    else (nullity > 0.3):
      -> P(redundant prediction) = 1.00 (n=1168)
  else (block_rank > 56.4):
    if pebble_total_work <= 432:
      -> P(redundant prediction) = 0.08 (n=26)
    else (pebble_total_work > 432):
      -> P(redundant prediction) = 1.00 (n=23)
```

**MPNN + localization (C), n > 34** (n=1652)

```
if block_slack <= -0.8:
  if m <= 67.3:
    if n <= 35:
      -> P(redundant prediction) = 0.00 (n=32)
    else (n > 35):
      -> P(redundant prediction) = 0.40 (n=25)
  else (m > 67.3):
    -> P(redundant prediction) = 0.00 (n=745)
else (block_slack > -0.8):
  if block_diam <= 12.1:
    if block <= 46.9:
      -> P(redundant prediction) = 0.95 (n=680)
    else (block > 46.9):
      -> P(redundant prediction) = 0.79 (n=84)
  else (block_diam > 12.1):
    if kappa <= 2.05:
      -> P(redundant prediction) = 0.00 (n=63)
    else (kappa > 2.05):
      -> P(redundant prediction) = 0.35 (n=23)
```

**certificate bottleneck (BN-C), n <= 34** (n=2442)

```
if block_slack <= -0.8:
  if block <= 18.6:
    if n <= 27.6:
      -> P(redundant prediction) = 0.11 (n=480)
    else (n > 27.6):
      -> P(redundant prediction) = 0.53 (n=30)
  else (block > 18.6):
    if cand_dist <= 3:
      -> P(redundant prediction) = 0.61 (n=516)
    else (cand_dist > 3):
      -> P(redundant prediction) = 0.27 (n=64)
else (block_slack > -0.8):
  if block_slack <= 1.05:
    if block_nullity <= 0.1:
      -> P(redundant prediction) = 0.96 (n=559)
    else (block_nullity > 0.1):
      -> P(redundant prediction) = 0.88 (n=650)
  else (block_slack > 1.05):
    if density <= 1.9:
      -> P(redundant prediction) = 0.21 (n=43)
    else (density > 1.9):
      -> P(redundant prediction) = 0.84 (n=100)
```

**certificate bottleneck (BN-C), n > 34** (n=1652)

```
if block_dof <= 7.5:
  if rigid_comps <= 5.4:
    if kappa <= 2.1:
      -> P(redundant prediction) = 1.00 (n=574)
    else (kappa > 2.1):
      -> P(redundant prediction) = 0.90 (n=63)
  else (rigid_comps > 5.4):
    if tri_endpoints <= 4.4:
      -> P(redundant prediction) = 0.93 (n=831)
    else (tri_endpoints > 4.4):
      -> P(redundant prediction) = 0.75 (n=110)
else (block_dof > 7.5):
  if nullity <= 0.5:
    -> P(redundant prediction) = 0.14 (n=21)
  else (nullity > 0.5):
    if tri_endpoints <= 1:
      -> P(redundant prediction) = 0.35 (n=23)
    else (tri_endpoints > 1):
      -> P(redundant prediction) = 0.67 (n=30)
```

**pair-state (A'), n <= 34** (n=2442)

```
if block_dof <= 0.15:
  if block <= 18.2:
    if block <= 17.4:
      -> P(redundant prediction) = 1.00 (n=415)
    else (block > 17.4):
      -> P(redundant prediction) = 0.86 (n=29)
  else (block > 18.2):
    if pebble_total_work <= 378:
      -> P(redundant prediction) = 0.64 (n=116)
    else (pebble_total_work > 378):
      -> P(redundant prediction) = 0.30 (n=67)
else (block_dof > 0.15):
  if lam <= 2.2:
    if nullity <= 1:
      -> P(redundant prediction) = 0.14 (n=238)
    else (nullity > 1):
      -> P(redundant prediction) = 0.01 (n=592)
  else (lam > 2.2):
    if rigid_comps <= 5.5:
      -> P(redundant prediction) = 0.93 (n=337)
    else (rigid_comps > 5.5):
      -> P(redundant prediction) = 0.33 (n=648)
```

**pair-state (A'), n > 34** (n=1652)

```
if n <= 41.8:
  if lam <= 2.05:
    if block <= 34.7:
      -> P(redundant prediction) = 0.02 (n=313)
    else (block > 34.7):
      -> P(redundant prediction) = 0.13 (n=62)
  else (lam > 2.05):
    if block_nullity <= 0.25:
      -> P(redundant prediction) = 0.11 (n=111)
    else (block_nullity > 0.25):
      -> P(redundant prediction) = 0.46 (n=120)
else (n > 41.8):
  if rank <= 80:
    if density <= 1.93:
      -> P(redundant prediction) = 0.04 (n=70)
    else (density > 1.93):
      -> P(redundant prediction) = 0.23 (n=22)
  else (rank > 80):
    if rank <= 85.6:
      -> P(redundant prediction) = 0.03 (n=212)
    else (rank > 85.6):
      -> P(redundant prediction) = 0.00 (n=742)
```

**pair-state + padding (F), n <= 34** (n=2442)

```
if block_dof <= 0.15:
  if block <= 17:
    if block <= 15.2:
      -> P(redundant prediction) = 1.00 (n=374)
    else (block > 15.2):
      -> P(redundant prediction) = 0.93 (n=41)
  else (block > 17):
    if block <= 22.4:
      -> P(redundant prediction) = 0.65 (n=124)
    else (block > 22.4):
      -> P(redundant prediction) = 0.39 (n=88)
else (block_dof > 0.15):
  if lam <= 2.2:
    if block <= 25.3:
      -> P(redundant prediction) = 0.04 (n=760)
    else (block > 25.3):
      -> P(redundant prediction) = 0.24 (n=70)
  else (lam > 2.2):
    if rigid_comps <= 5.5:
      -> P(redundant prediction) = 0.94 (n=337)
    else (rigid_comps > 5.5):
      -> P(redundant prediction) = 0.34 (n=648)
```

**pair-state + padding (F), n > 34** (n=1652)

```
if lam <= 2.05:
  if block_diam <= 7.6:
    if nullity <= 2.2:
      -> P(redundant prediction) = 0.29 (n=531)
    else (nullity > 2.2):
      -> P(redundant prediction) = 0.06 (n=146)
  else (block_diam > 7.6):
    if block_nullity <= 1.2:
      -> P(redundant prediction) = 0.09 (n=240)
    else (block_nullity > 1.2):
      -> P(redundant prediction) = 0.00 (n=107)
else (lam > 2.05):
  if block_slack <= -0.4:
    if m <= 66.1:
      -> P(redundant prediction) = 0.62 (n=26)
    else (m > 66.1):
      -> P(redundant prediction) = 0.22 (n=228)
  else (block_slack > -0.4):
    if block_nullity <= 2.2:
      -> P(redundant prediction) = 0.69 (n=196)
    else (block_nullity > 2.2):
      -> P(redundant prediction) = 0.44 (n=178)
```

**recurrent MPNN, n <= 34** (n=2442)

```
if block_slack <= -0.8:
  if block <= 18.6:
    if rigid_comps <= 5.1:
      -> P(redundant prediction) = 0.20 (n=99)
    else (rigid_comps > 5.1):
      -> P(redundant prediction) = 0.05 (n=411)
  else (block > 18.6):
    if kappa <= 2.15:
      -> P(redundant prediction) = 0.19 (n=300)
    else (kappa > 2.15):
      -> P(redundant prediction) = 0.51 (n=280)
else (block_slack > -0.8):
  if block_rank <= 56.4:
    if block <= 21.2:
      -> P(redundant prediction) = 1.00 (n=1140)
    else (block > 21.2):
      -> P(redundant prediction) = 0.97 (n=163)
  else (block_rank > 56.4):
    if pebble_total_work <= 413:
      -> P(redundant prediction) = 0.13 (n=23)
    else (pebble_total_work > 413):
      -> P(redundant prediction) = 0.96 (n=26)
```

**recurrent MPNN, n > 34** (n=1652)

```
if block_slack <= -0.8:
  if rigid_comps <= 16.6:
    if block_diam <= 8.15:
      -> P(redundant prediction) = 0.04 (n=553)
    else (block_diam > 8.15):
      -> P(redundant prediction) = 0.63 (n=27)
  else (rigid_comps > 16.6):
    if dof <= 2.7:
      -> P(redundant prediction) = 0.00 (n=20)
    else (dof > 2.7):
      -> P(redundant prediction) = 0.74 (n=202)
else (block_slack > -0.8):
  if nullity <= 0.55:
    -> P(redundant prediction) = 0.09 (n=22)
  else (nullity > 0.55):
    if block_dof <= 0.3:
      -> P(redundant prediction) = 0.97 (n=397)
    else (block_dof > 0.3):
      -> P(redundant prediction) = 0.88 (n=431)
```

## Full-data trees (all graphs)


**truth**

```
if block_dof <= 0.75:
  -> P(redundant prediction) = 1.00 (n=1037)
else (block_dof > 0.75):
  if lam <= 2.2:
    if nullity <= 1.1:
      -> P(redundant prediction) = 0.28 (n=427)
    else (nullity > 1.1):
      -> P(redundant prediction) = 0.04 (n=1113)
  else (lam > 2.2):
    if block_nullity <= 0.55:
      -> P(redundant prediction) = 0.33 (n=795)
    else (block_nullity > 0.55):
      -> P(redundant prediction) = 0.81 (n=722)
```

**GIN (exp3D)**

```
if block_slack <= -0.8:
  if deg_max <= 6.4:
    if block_rank <= 27.2:
      -> P(redundant prediction) = 0.09 (n=151)
    else (block_rank > 27.2):
      -> P(redundant prediction) = 0.57 (n=368)
  else (deg_max > 6.4):
    if lam <= 2.35:
      -> P(redundant prediction) = 0.07 (n=906)
    else (lam > 2.35):
      -> P(redundant prediction) = 0.20 (n=467)
else (block_slack > -0.8):
  if nullity <= 0.55:
    if block_rank <= 42:
      -> P(redundant prediction) = 0.96 (n=114)
    else (block_rank > 42):
      -> P(redundant prediction) = 0.21 (n=63)
  else (nullity > 0.55):
    if block_diam <= 6:
      -> P(redundant prediction) = 0.98 (n=1432)
    else (block_diam > 6):
      -> P(redundant prediction) = 0.89 (n=593)
```

**MPNN (exp3C)**

```
if block_slack <= -0.8:
  if deg_max <= 6.4:
    if block_rank <= 27.2:
      -> P(redundant prediction) = 0.09 (n=151)
    else (block_rank > 27.2):
      -> P(redundant prediction) = 0.46 (n=368)
  else (deg_max > 6.4):
    if rigid_comps <= 16.8:
      -> P(redundant prediction) = 0.08 (n=1146)
    else (rigid_comps > 16.8):
      -> P(redundant prediction) = 0.19 (n=227)
else (block_slack > -0.8):
  if kappa <= 0.8:
    if pebble_total_work <= 1.03e+03:
      -> P(redundant prediction) = 0.08 (n=36)
    else (pebble_total_work > 1.03e+03):
      -> P(redundant prediction) = 0.80 (n=20)
  else (kappa > 0.8):
    if nullity <= 0.55:
      -> P(redundant prediction) = 0.80 (n=161)
    else (nullity > 0.55):
      -> P(redundant prediction) = 0.97 (n=1985)
```

**MPNN + localization (C)**

```
if block_slack <= -0.8:
  if kappa <= 2.35:
    if nullity <= 0.25:
      -> P(redundant prediction) = 0.11 (n=303)
    else (nullity > 0.25):
      -> P(redundant prediction) = 0.01 (n=993)
  else (kappa > 2.35):
    if rank <= 65:
      -> P(redundant prediction) = 0.28 (n=464)
    else (rank > 65):
      -> P(redundant prediction) = 0.00 (n=132)
else (block_slack > -0.8):
  if block_diam <= 12.4:
    if nullity <= 0.35:
      -> P(redundant prediction) = 0.81 (n=161)
    else (nullity > 0.35):
      -> P(redundant prediction) = 0.98 (n=1941)
  else (block_diam > 12.4):
    if kappa <= 2.05:
      -> P(redundant prediction) = 0.00 (n=77)
    else (kappa > 2.05):
      -> P(redundant prediction) = 0.35 (n=23)
```

**certificate bottleneck (BN-C)**

```
if block_slack <= -0.8:
  if block_rank <= 32:
    if n <= 27.2:
      -> P(redundant prediction) = 0.11 (n=480)
    else (n > 27.2):
      -> P(redundant prediction) = 0.55 (n=31)
  else (block_rank > 32):
    if density <= 1.88:
      -> P(redundant prediction) = 0.57 (n=645)
    else (density > 1.88):
      -> P(redundant prediction) = 0.92 (n=736)
else (block_slack > -0.8):
  if kappa <= 0.8:
    if wl_novel_frac <= 0.287:
      -> P(redundant prediction) = 0.08 (n=24)
    else (wl_novel_frac > 0.287):
      -> P(redundant prediction) = 0.50 (n=32)
  else (kappa > 0.8):
    if kappa <= 5.15:
      -> P(redundant prediction) = 0.93 (n=2098)
    else (kappa > 5.15):
      -> P(redundant prediction) = 0.50 (n=48)
```

**pair-state (A')**

```
if n <= 35.4:
  if block_dof <= 0.15:
    if block <= 20:
      -> P(redundant prediction) = 0.96 (n=493)
    else (block > 20):
      -> P(redundant prediction) = 0.41 (n=156)
  else (block_dof > 0.15):
    if lam <= 2.2:
      -> P(redundant prediction) = 0.05 (n=861)
    else (lam > 2.2):
      -> P(redundant prediction) = 0.53 (n=1014)
else (n > 35.4):
  if n <= 42.6:
    if block_nullity <= 0.25:
      -> P(redundant prediction) = 0.05 (n=436)
    else (block_nullity > 0.25):
      -> P(redundant prediction) = 0.29 (n=172)
  else (n > 42.6):
    if rank <= 84.7:
      -> P(redundant prediction) = 0.03 (n=200)
    else (rank > 84.7):
      -> P(redundant prediction) = 0.00 (n=762)
```

**pair-state + padding (F)**

```
if block_slack <= -0.8:
  if kappa <= 2.35:
    if dof <= 2.7:
      -> P(redundant prediction) = 0.25 (n=343)
    else (dof > 2.7):
      -> P(redundant prediction) = 0.09 (n=953)
  else (kappa > 2.35):
    if pebble_total_work <= 126:
      -> P(redundant prediction) = 0.09 (n=134)
    else (pebble_total_work > 126):
      -> P(redundant prediction) = 0.45 (n=462)
else (block_slack > -0.8):
  if lam <= 2.2:
    if block_nullity <= 0.3:
      -> P(redundant prediction) = 0.57 (n=741)
    else (block_nullity > 0.3):
      -> P(redundant prediction) = 0.02 (n=488)
  else (lam > 2.2):
    if block_rank <= 42.4:
      -> P(redundant prediction) = 0.99 (n=483)
    else (block_rank > 42.4):
      -> P(redundant prediction) = 0.55 (n=490)
```

**recurrent MPNN**

```
if block_slack <= -0.8:
  if block_diam <= 8.4:
    if kappa <= 2.35:
      -> P(redundant prediction) = 0.12 (n=1204)
    else (kappa > 2.35):
      -> P(redundant prediction) = 0.33 (n=555)
  else (block_diam > 8.4):
    if dof <= 7:
      -> P(redundant prediction) = 0.83 (n=90)
    else (dof > 7):
      -> P(redundant prediction) = 0.56 (n=43)
else (block_slack > -0.8):
  if kappa <= 0.8:
    if pebble_total_work <= 831:
      -> P(redundant prediction) = 0.12 (n=33)
    else (pebble_total_work > 831):
      -> P(redundant prediction) = 0.87 (n=23)
  else (kappa > 0.8):
    if block_rank <= 57.9:
      -> P(redundant prediction) = 0.99 (n=1480)
    else (block_rank > 57.9):
      -> P(redundant prediction) = 0.89 (n=666)
```
