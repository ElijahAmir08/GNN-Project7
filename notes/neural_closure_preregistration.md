# Pre-registration: neural rigidity closure (Experiment 11)

Written Dec 10, 2026, before any model in this experiment was trained. The sha256 of this file is recorded in
`results/neural_closure/prereg_sha256.txt` before training starts. Changes after that point go in a dated
"Amendments" section at the end and are reported as deviations.

## Question

Can a purely neural network compress the exact rigidity computation into a fixed number of parallel tensor
operations, matching the exact pebble game's answers while answering more queries per second?

## Target

For a base graph G on n joints, the generic 2D rigidity closure matrix R. R[u, v] = 1 iff adding bar uv to G is
redundant. Equivalently, u and v lie in a common rigid component. One forward pass predicts R for every missing
pair, so every candidate-bar query on G is answered at once.

## Inference rules (enforced in code)

At inference the network sees only:
- the adjacency matrix;
- the node degrees;
- a padding mask.

It does not see:
- candidate marks;
- block localization;
- pebble states;
- ranks or oracle outputs;
- any search.

The exact pebble game is called only:
- to make training and validation targets;
- to score predictions after inference, including checking whether a witness is valid.

## Model: closure network

Each node v has a state h_v. Each joint pair (u, v) has a state z_uv.

Initial states:
- pair state: from [A_uv, 1(u = v), 1];
- node state: from [deg/4, 1].

T rounds of one shared update (the same weights every round):
1. Node update: h_v ← GRU(h_v, [mean over all w of z_vw, mean over neighbours w of z_vw]).
2. Hierarchical pairwise composition. Paths are joined through every middle joint w by two aggregators:
   - mean over w of A(z_uw) ⊙ B(z_wv), a size-normalized sum;
   - max over w of A(z_uw) ⊙ B(z_wv), a tropical/boolean-style closure step.

   Each round composes the current pair states, so the range of a composition can double per round.
3. Pair update: z_uv ← GRU(z_uv, [mean, max, h_u + h_v, h_u ⊙ h_v, z0_uv]), then symmetrize.

Heads:
- closure R (pair);
- edge-in-a-circuit (pair, read on existing edges);
- final pebble count per node (node, 3 classes);
- directed pebble reachability (pair, asymmetric through [z_uv, h_u, h_v]);
- rigidity rank / (2n − 3) (pooled nodes);
- witness. For a query (u, v) and an existing edge (a, b), the witness head reads
  [z_ua ⊙ z_vb + z_ub ⊙ z_va, z_ab, z_uv]. The witness for any query therefore comes from the same single pass.

Hidden size 32. The network trains with T = 8 rounds.

## Supervision targets (all from the exact pebble game at data-generation time)

| Target | Level | Notes |
|---|---|---|
| closure R | pair | order-invariant; the main target |
| edge in a circuit | edge | order-invariant |
| final pebble count | node | depends on the insertion order. Uses the record's edge order. |
| pebble reachability | pair | Directed reachability in the final pebble orientation. Depends on the insertion order. |
| rank | graph | order-invariant |
| minimal witness | edge, per query | One sampled redundant missing pair per graph. Greedy single-pass minimization gives a circuit minus the query bar. |

The two order-dependent targets cannot be identified from the network's inputs. They are included because the
question asks for them, and the ablation measures whether they help.

## Data

### Training: three families, 8–24 joints, 6,000 graphs

- **laman_perturbed:** a random Laman graph, then 0–3 bars deleted and 0–3 added.
- **glued:** 2–4 random Laman pieces glued at one shared joint (hinge), two shared joints, or by 1–3 bars.
- **sparse_random:** G(n, m) with m between 1.4n and 2.2n.

### Validation

The same three families at 16–24 joints (60 graphs) and at 32 joints (60 graphs). Each validation graph has up to
5 matched same-graph pairs: one redundant missing bar and one independent missing bar.

### Fresh test families (never generated for training or validation)

- **lattice:** triangular lattice patches with a random fraction of bars kept;
- **geometric:** k-nearest-neighbour graphs on random points in the plane, k ∈ {3, 4};
- **braced_grid:** square grids with random diagonal braces.

Sizes target about 16, 32, 64 and 128 joints; lattice uses L = 4, 6, 8, 11. There are 40 graphs per family and
size, with up to 5 matched pairs per graph.

### Larger in-family test

The training families at 64 and 128 joints, 40 graphs each. This separates family shift from size shift.

### Model-card suites

All eight categories, scored exactly as in `results/model_card_metrics.json`, using `scripts/rigidity_radar_pilot.py`
`suites()` and `metrics()`.

### Overlap check

Graph hashes of all training and validation graphs must not match any test graph. This is asserted in code.

## Training and selection

- Optimizer: AdamW, learning rate 1e-3, 30 epochs, batches of 16 grouped by size, gradient clipping at 1.
- Seeds: 0, 1, 2.
- Epoch selection: validation strict pair accuracy (both members right), pooled over both validation sets. Ties go
  to all-pairs balanced accuracy on validation.
- Test-time rounds: chosen afterwards on validation from {8, 12, 16}, by the same key.
- No test set is looked at before every arm and seed is selected.

## Arms (supervision ablations)

1. **full:** all six targets. Loss weights: closure 1; every auxiliary target 0.5.
2. **closure_only.**
3. **full − edge.**
4. **full − node.**
5. **full − reach.**
6. **full − rank.**
7. **full − witness.**
8. **query_only:** the closure loss on one sampled missing pair per graph, balanced by class. This mimics
   single-candidate training on the same graphs.
9. **full, mean-only composition:** the architecture ablation of the max composition.

## Comparisons

| Comparison | Source |
|---|---|
| original MPNN (exp3C) | existing checkpoints |
| original pair-state (pairstate_circ) | existing checkpoints |
| padding-trained pair-state (e6F) | existing checkpoints |
| RSP-Net | the `rigidity_rsp_replay` feedback checkpoints, seeds 0 and 1 |
| recurrent pebble GNN | `rigidity_pebble_reach_{0,1,2}.pt`, decoded by `NeuralDecodeGame` |
| exact pebble game with reusable state | built once per graph; each query is one gather on the shared state, with no copy |

The model-card numbers for the earlier models come from `results/model_card_metrics.json`. On the fresh families,
the end-to-end models are scored per candidate on the same matched pairs.

## Metrics

- Strict pair accuracy.
- Class-specific error rates: false redundant and false independent, over the pair queries and over all missing
  pairs.
- Valid witness recovery. Among truly redundant queries, the fraction whose predicted witness edge set, checked
  exactly, makes the query bar redundant. Two witnesses are scored:
  - the witness head, with threshold 0;
  - a component witness derived from the predicted closure: every edge (a, b) with R̂ > 0 between each of a, b and
    each of u, v.

  The size of each witness is reported against the greedy minimal witness.
- CPU latency per graph (batch 1), for one thread and eight threads.
- Batched throughput: graphs per second and queries per second, for all missing pairs and for a single query.
- Peak memory: the peak resident set in a fresh process, minus the baseline after imports.
- Preprocessing cost: edge list → model input tensors.
- **GPU latency:** no GPU is available on this machine (`nvidia-smi` fails), so it is not measured and is reported
  as not measured.

## Decision rules (fixed now)

- **"Matches exact pebble game accuracy"** is claimed only if a selected arm scores 100% on every test category,
  in every seed, with zero errors on all-pairs queries. Otherwise the gap is reported by category.
- **"Faster"** is claimed only for the regime (single query vs all pairs, batch size, graph size) where the measured
  median throughput beats the exact baseline on the same CPU. It is also stated that the exact baseline is pure
  Python, while the network runs in PyTorch's C++ kernels.
- **A supervision target "contributes to generalization"** only if removing it lowers mean strict pair accuracy on
  the fresh families at 64 and 128 joints by at least 5 points (mean over three seeds), and lowers it in at least
  2 of 3 seeds. Otherwise: no evidence that it contributes.
- **Dense versus single-query supervision:** the same rule, comparing closure_only with query_only.
