# Experiment 11 results: purely neural rigidity closure

Dec 10, 2026. Pre-registration: `notes/neural_closure_preregistration.md` (sha256 in
`results/neural_closure/prereg_sha256.txt`, locked before training). No amendments. Every arm and seed was selected
on validation before any test set was scored.

Raw outputs:
- `results/neural_closure/evaluation.json`: the 9 arms × 3 seeds;
- `baselines.json`: the earlier models on the fresh and larger families, and RSP-Net on the model-card tests;
- `bench.json`: costs.

## Verdict against the decision rules

- **Matches exact accuracy: no.** No arm reaches 100% on any test category beyond 16 joints. At 128 joints the
  full arm still makes tens of thousands of all-pairs errors per family.
- **Faster than the exact pebble game: no, in every measured regime.** Single query, all pairs, 1 or 8 threads,
  16–128 joints. The exact baseline is pure Python and the network runs in PyTorch's C++ kernels, and the exact
  game is still 4–9 times faster at answering all pairs.
- **Supervision targets that contribute** (rule: at least 5 points mean drop on the fresh families at 64 and 128
  joints, lower in at least 2 of 3 seeds):
  - contribute: bar-in-a-circuit (+19.2), pebble count (+7.6), reachability (+5.2, barely);
  - no evidence: rank (+4.3), witness (+3.2), and dense all-pairs versus one candidate per graph (+4.6, 2/3 seeds).
- **Max composition:** +37.7 points over the average-only version, lower in all 3 seeds.
  - The average-only version had the best validation score (32 joints) but collapsed at 64 and 128 joints. Small-size
    validation did not predict size transfer.
- **Caveat:** closure_only (62.6) scores the same as full (62.1), yet single-target removals hurt. The targets
  interact rather than add. Three seeds; treat the ablation as suggestive.

## Accuracy

Model-card tests. Full arm; the first number is the mean over 3 seeds, the second the minimum:

| Test | Score |
|---|---|
| familiar | 87 / 82 |
| same-graph pairs | 56 / 47 |
| larger same-graph pairs | 19 / 9 |
| deep circuits | 31 / 17 |
| clutter | 64 / 52 |
| long proof: redundant | 100 / 100 |
| long proof: independent | 30 / 20 |
| matched trusses | 95 / 90 |

- **Error direction:** mostly false "redundant". On seed 0:
  - same-graph pairs: 210 false redundant against 16 false independent;
  - larger same-graph pairs: 344 against 22.

  The pebble GNN scores 100% on all eight tests.

Fresh families, strict pair accuracy (mean over seeds). Columns are joint counts:

| Family | 16 | 32 | 64 | 128 |
|---|---|---|---|---|
| lattice | 99 | 91 | 82 | 70 |
| geometric | 61 | 50 | 54 | 41 |
| braced grid | 100 | 83 | 7 (5 pairs) | no pairs (always rigid) |

Baselines at 128 joints:

| Model | Lattice | Geometric |
|---|---|---|
| MPNN | 14 | 6 |
| pair-state | 0 | 0 |
| padded pair-state | 20 | 34 |
| RSP-Net | 34 | 48 |
| pebble GNN | 100 | 100 |

**Witness head:** valid in 94–100% of cases at 16 joints and 30–87% at 128. A valid witness is 1.0–1.5 times the
minimal size on small graphs.

**RSP-Net on the model-card tests** (seeds 0 and 1):

| Test | Seed 0 | Seed 1 |
|---|---|---|
| familiar | 67 | 70 |
| same-graph pairs | 54 | 79 |
| larger same-graph pairs | 57 | 65 |
| deep circuits | 4 | 5 |
| matched trusses | 0 | 30 |
| clutter | 100 | 100 |
| long proof: redundant | 100 | 50 |
| long proof: independent | 35 | 85 |

## Cost

Measured on CPU. No GPU is available on this machine, so GPU latency was not measured. Medians:

| Joints | Exact pebble game, all pairs | Closure network, all pairs (8 threads) | Pebble GNN, all pairs | Closure network memory |
|---|---|---|---|---|
| 16 | 0.6 ms (151k queries/s) | 5 ms (33k/s) | 0.26 s | 44 MB |
| 32 | 2 ms (205k/s) | 23 ms (46k/s) | 2.5 s | 270 MB |
| 64 | 20 ms (95k/s) | 143 ms (26k/s) | 20 s | 500 MB |
| 128 | 137 ms (55k/s) | 384 ms (16k/s) | 157–170 s | 531 MB |

- **Single query** on one reused exact state: 8 µs to 1.5 ms. The closure network needs a full pass, 5 ms to 1 s.
- **Preprocessing:** under 0.13 ms for every neural model except RSP-Net (up to 2 ms, for block localization). The
  exact game needs none.
- **Throughput of the other models:** the end-to-end per-candidate models answer 5–4,000 queries/s.
  - The closure network is the fastest learned model for all pairs: 13–100 times the MPNN's throughput and up to
    3,000 times the pair-state models'. This is because one pass answers every pair.
- **Scaling:** the network costs O(T n³ d) per graph. The exact game costs about O(n² · m) for all pairs, and it has
  small constants at these sizes.

## Interpretation

Compressing the exact computation into a fixed number of parallel dense rounds did not keep exactness here.
- The network is close to exact only at the training sizes.
- Like the earlier message-passing models, it over-predicts redundancy as graphs grow.
- The pebble GNN stays exact because it keeps the discrete bookkeeping and only learns the reachability step. In
  this experiment, that bookkeeping is the part the dense network failed to compress.
