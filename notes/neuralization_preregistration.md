# Pre-registration: progressive neuralization of the pebble game, stages E1–E3 (Experiment 12)

Written Dec 10, 2026, before any E2 or E3 model was trained. The sha256 of this file is recorded in
`results/neuralization/prereg_sha256.txt` before training. Later changes go in an "Amendments" section.

## Question

The pebble-game GNN (E1) learns only reachability and is exact on every test we have. Which of the remaining
hand-written components can be replaced by a learned one without losing that, and where does it break?

## Stages run now

- **E0, the exact pebble game:** the oracle and the speed baseline.
- **E1, the current pebble GNN, frozen:**
  - Reach checkpoints `results/rigidity_pebble_reach_{0,1,2}.pt` and the `NeuralDecodeGame` decoder.
  - The decoder picks the first predicted arrival and backtracks through the predicted rounds, with no fallback.
  - Reproduced here in the same harness.
- **E2, learned path selection:**
  - A pointer policy walks from the search root along out-edges, one vertex at a time. It has no reachability
    decoder and no backtracking search.
  - **Architecture:** a recurrent, permutation-equivariant GNN. Hidden size 16, n − 1 weight-shared rounds of
    max-aggregated messages along and against edge directions. Node inputs are flags: goal, visited, current, root.
  - **Scoring:** next vertex j gets MLP([h_current, h_j]), with a softmax over the allowed moves.
  - **Supervision:** the set of moves from which a free pebble is still reachable,
    with loss L = −log Σ_{a∈A*} π(a).
  - **Training:** epochs 1–10 on teacher-forced walks along random valid paths. Epochs 11–20 add states from the
    policy's own rollouts (DAgger), with A* recomputed exactly at every visited state.
  - **Selection:** 3 seeds; checkpoint chosen by validation walk success on 24-joint search states.
  - **Still hand-written:** the allowed-move mask (unvisited out-neighbours, excluding the blocked endpoint), stop
    when the current vertex holds a free pebble, a step budget of n, the transitions and the decision.
- **E3, learned state transitions:** two learned updates replace the exact ones.
  - **Path move:** reverse the path's bars, and move one pebble from the target to the root.
  - **Acceptance:** cover the new bar with one pebble from an endpoint, and orient it away from that endpoint.
  - **Features:**
    - path move: each directed bar gets local flags (on the path, root or target endpoint, pebble counts);
    - acceptance: the two endpoints' pebble counts and which endpoint comes first.
  - **Two versions:**
    - **conservative:** a pebble flow f_ab = φ(x_ab) − φ(x_ba), antisymmetric by construction, so total pebbles are
      conserved during a path move. In acceptance, a softmax over the two endpoints consumes exactly one pebble.
    - **unconstrained:** per-node pebble changes from an MLP; acceptance is per-endpoint independent decrements.
  - Bar flips come from a per-bar logit in both versions.
  - **Training:** exact transitions recorded on the training graphs, plus states from the network's own rollouts.
  - **Inference modes:**
    - *rounded:* flips thresholded at 0, pebble changes rounded to integers;
    - *continuous:* pebble counts kept as floats, to measure how errors accumulate.
  - Run on top of E1 search (E3 alone) and of E2 search (E2+E3, cumulative).

## Controls

- **E2 random policy:** uniform over the allowed moves.
- **E2 first-index policy:** always the lowest-index allowed move.

These show whether the hand-written move mask does the work.

- **E3 identity transition:** the state never changes. This shows whether the learned transitions matter.

## Data

- **Training:** the 20-joint strict training graphs (24 pairs), as in E1.
- **Validation:** the 24-joint strict validation graphs (16 pairs).
- **Tests:**
  - all eight model-card categories (`scripts/rigidity_radar_pilot.py`);
  - the strict confirmation pairs at 32 and 48 joints;
  - the Experiment 11 fresh families and the larger training-family graphs, at 16–64 joints.
    128 joints is included if time allows; if it is dropped, that will be stated.

## Metrics

- Strict pair accuracy and class-specific errors.
- Walk success: the fraction of searches that find a free pebble when one exists.
- For learned transitions:
  - transition legality, meaning an exact match to the exact transition from the same state and action;
  - conservation residual;
  - integer validity;
  - final-state agreement with the exact game after inserting the whole base graph.
- CPU time per query.

## Promotion rule (fixed now)

A stage is promoted only if two conditions hold:
- **On validation:** it matches E1's strict pair accuracy.
- **On tests:** in every seed, it scores 100% on every model-card category and on the strict 32- and 48-joint pairs.

Otherwise the report gives the first category and size where it falls short.

**Decision correctness when a learned transition makes the state illegal:** this is reported as observed. It is not
corrected.
