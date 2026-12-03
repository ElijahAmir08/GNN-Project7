# A3 falsification: surrogate rule vs mathematics on cases where they disagree

Fit pool: benchmark records with n <= 34 (2442); test pool: everything else (16174: larger benchmark graphs, A4 surface, matroid sequences). Surrogate = depth-3 tree on cheap statistics fit to the MODEL's decisions. On test records where surrogate != truth: 'follows rule' = network agrees with the surrogate. 95% CI: bootstrap over base structures and seeds. Behavioural evidence only, not an internal mechanism.

| model | fidelity on fit pool | fidelity on test pool | disagreement cases | follows rule | follows truth |
|---|---|---|---|---|---|
| GIN (exp3D) | 0.89 | 0.51 | 8997 | 0.24 [0.22, 0.26] | 0.76 |

<details><summary>GIN (exp3D): surrogate rule</summary>

```
if block_slack <= -0.8:
  if block <= 18.6:
    if articulation_points <= 1.05:
      -> P(redundant prediction) = 0.14 (n=200)
    else (articulation_points > 1.05):
      -> P(redundant prediction) = 0.04 (n=310)
  else (block > 18.6):
    if n <= 28:
      -> P(redundant prediction) = 0.59 (n=344)
    else (n > 28):
      -> P(redundant prediction) = 0.13 (n=236)
else (block_slack > -0.8):
  if block <= 5.5:
    -> P(redundant prediction) = 0.58 (n=33)
  else (block > 5.5):
    if cand_dist <= 3:
      -> P(redundant prediction) = 0.97 (n=1278)
    else (cand_dist > 3):
      -> P(redundant prediction) = 0.71 (n=41)
```
</details>

| MPNN (exp3C) | 0.89 | 0.50 | 8762 | 0.23 [0.21, 0.25] | 0.77 |

<details><summary>MPNN (exp3C): surrogate rule</summary>

```
if block_slack <= -0.8:
  if kappa <= 2.35:
    if articulation_points <= 1.05:
      -> P(redundant prediction) = 0.20 (n=205)
    else (articulation_points > 1.05):
      -> P(redundant prediction) = 0.04 (n=435)
  else (kappa > 2.35):
    if block_diam <= 4:
      -> P(redundant prediction) = 0.14 (n=188)
    else (block_diam > 4):
      -> P(redundant prediction) = 0.48 (n=262)
else (block_slack > -0.8):
  if block <= 5.5:
    -> P(redundant prediction) = 0.58 (n=33)
  else (block > 5.5):
    if cand_dist <= 3:
      -> P(redundant prediction) = 0.97 (n=1278)
    else (cand_dist > 3):
      -> P(redundant prediction) = 0.71 (n=41)
```
</details>

| MPNN + localization (C) | 0.92 | 0.48 | 8762 | 0.20 [0.18, 0.22] | 0.80 |

<details><summary>MPNN + localization (C): surrogate rule</summary>

```
if block_slack <= -0.8:
  if kappa <= 2.35:
    if articulation_points <= 1.05:
      -> P(redundant prediction) = 0.15 (n=205)
    else (articulation_points > 1.05):
      -> P(redundant prediction) = 0.02 (n=435)
  else (kappa > 2.35):
    if n <= 15.8:
      -> P(redundant prediction) = 0.08 (n=109)
    else (n > 15.8):
      -> P(redundant prediction) = 0.33 (n=341)
else (block_slack > -0.8):
  if block <= 5.5:
    -> P(redundant prediction) = 0.58 (n=33)
  else (block > 5.5):
    if cand_dist <= 3:
      -> P(redundant prediction) = 0.99 (n=1278)
    else (cand_dist > 3):
      -> P(redundant prediction) = 0.78 (n=41)
```
</details>

| certificate bottleneck (BN-C) | 0.83 | 0.92 | 3397 | 0.75 [0.74, 0.77] | 0.25 |

<details><summary>certificate bottleneck (BN-C): surrogate rule</summary>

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
    if lam <= 2.25:
      -> P(redundant prediction) = 0.89 (n=739)
    else (lam > 2.25):
      -> P(redundant prediction) = 0.96 (n=470)
  else (block_slack > 1.05):
    if density <= 1.9:
      -> P(redundant prediction) = 0.21 (n=43)
    else (density > 1.9):
      -> P(redundant prediction) = 0.84 (n=100)
```
</details>

| pair-state (A') | 0.82 | 0.72 | 6019 | 0.37 [0.34, 0.40] | 0.63 |

<details><summary>pair-state (A'): surrogate rule</summary>

```
if block_slack <= -0.8:
  if kappa <= 2.35:
    if articulation_points <= 1.05:
      -> P(redundant prediction) = 0.18 (n=205)
    else (articulation_points > 1.05):
      -> P(redundant prediction) = 0.03 (n=435)
  else (kappa > 2.35):
    if n <= 17.1:
      -> P(redundant prediction) = 0.13 (n=155)
    else (n > 17.1):
      -> P(redundant prediction) = 0.48 (n=295)
else (block_slack > -0.8):
  if lam <= 2.2:
    if articulation_points <= 1.05:
      -> P(redundant prediction) = 0.12 (n=313)
    else (articulation_points > 1.05):
      -> P(redundant prediction) = 0.72 (n=440)
  else (lam > 2.2):
    if block <= 22.8:
      -> P(redundant prediction) = 0.99 (n=479)
    else (block > 22.8):
      -> P(redundant prediction) = 0.46 (n=120)
```
</details>

| pair-state + padding (F) | 0.81 | 0.69 | 6096 | 0.23 [0.21, 0.25] | 0.77 |

<details><summary>pair-state + padding (F): surrogate rule</summary>

```
if block_slack <= -0.8:
  if kappa <= 2.35:
    if articulation_points <= 1.05:
      -> P(redundant prediction) = 0.19 (n=205)
    else (articulation_points > 1.05):
      -> P(redundant prediction) = 0.05 (n=435)
  else (kappa > 2.35):
    if n <= 17.1:
      -> P(redundant prediction) = 0.13 (n=155)
    else (n > 17.1):
      -> P(redundant prediction) = 0.51 (n=295)
else (block_slack > -0.8):
  if lam <= 2.2:
    if articulation_points <= 1.05:
      -> P(redundant prediction) = 0.13 (n=313)
    else (articulation_points > 1.05):
      -> P(redundant prediction) = 0.70 (n=440)
  else (lam > 2.2):
    if block <= 22.8:
      -> P(redundant prediction) = 0.99 (n=479)
    else (block > 22.8):
      -> P(redundant prediction) = 0.48 (n=120)
```
</details>

| recurrent MPNN | 0.89 | 0.53 | 8774 | 0.22 [0.20, 0.25] | 0.78 |

<details><summary>recurrent MPNN: surrogate rule</summary>

```
if block_slack <= -0.8:
  if block <= 18.6:
    if kappa <= 2.35:
      -> P(redundant prediction) = 0.04 (n=340)
    else (kappa > 2.35):
      -> P(redundant prediction) = 0.16 (n=170)
  else (block > 18.6):
    if kappa <= 2.15:
      -> P(redundant prediction) = 0.19 (n=300)
    else (kappa > 2.15):
      -> P(redundant prediction) = 0.51 (n=280)
else (block_slack > -0.8):
  if block <= 5.5:
    -> P(redundant prediction) = 0.58 (n=33)
  else (block > 5.5):
    if block <= 29.8:
      -> P(redundant prediction) = 0.99 (n=1266)
    else (block > 29.8):
      -> P(redundant prediction) = 0.87 (n=53)
```
</details>

