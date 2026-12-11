# Experiment queue

Last updated Dec 10, 2026. Run in this order. Each experiment gets its own hash-locked pre-registration before
training or scoring.

## Done

### Experiment 12: progressive neuralization of the pebble game, stages E1–E3

Results: `notes/neuralization_results.md`.
- E1 reproduced.
- E3 learned transitions promoted, but only with discrete (rounded) state.
- E2 learned path choice not promoted: forward walks without backtracking fail off the training size.
- E2 follow-up candidate, needing its own pre-registration: weight informative steps, validate on larger graphs,
  select after the own-rollout phase.

Pre-registration: `notes/neuralization_preregistration.md`. Code: `scripts/neuralize.py`. Outputs:
`results/neuralization/`.

- **E1:** the frozen pebble GNN. Reproduced: 24/24 pairs at 48 joints.
- **E2:** learned path choice (pointer policy).
- **E3:** learned state updates, conservative and unconstrained.
- **Combined:** E2+E3.
- **Controls:** random and first-choice policies, identity transition.
- **Tests:** the eight model-card tests, the strict 32- and 48-joint pairs, and the new families up to 64 joints.

### Experiment 13: self-certifying explanations

Results: `notes/self_certify_results.md`.
- E1+E3 with 3 independent seeds: 100% on 537 fresh confirmation graphs, with zero illegal states.
- Search-region certificate: passes the local check 100%, oracle-valid and independent 100%, minimal-size (median),
  faithful by construction, extraction under 1 ms.
- Rigid component: 100% symmetric but 3× minimal on the symmetric family.
- The degraded searcher's false "redundant" answers are 100% flagged.

### Experiment 14: group-orbit explanations (done)

Results: `notes/proof_orbits_results.md`.
- Relabel sampling (16 random relabelings and insertion orders of the same hybrid) gives a family that is 100% /
  99.8% symmetric, with every member valid and minimal.
- It covers about 100% of the proof orbit at 2.5 times minimal size (rigid component: 3.1), with no automorphism
  search.
- On graphs with non-equivalent proofs it covers 88% of the reference proofs, against 73% for the orbit.
- It is slower than VF2 on these small graphs.

## Next experiments (priority order, set Dec 10)

| # | Experiment | Builds on |
|---|---|---|
| 14 | Group-orbit representations of equivalent minimal proofs | Experiment 13 symmetry result |
| 15 | Learned path reconstruction by bidirectional relational composition | item 3 below (E2b) |
| 16 | Learned termination and final decision (E4), trained with intact/broken proof pairs | E1+E3 |
| 17 | Algebraic constraint composition with sheaf-inspired representations | separate branch, Phase 4 |
| 18 | Parallel distillation into a fully neural GNN | must beat Experiment 11 |

### Experiment 14 notes

**Witness orbit.** For a minimal witness W and the group Γ_e of automorphisms fixing the candidate setwise, the
explanation is the orbit Orb(W) = {gW : g ∈ Γ_e}.
- Each member is minimal, and the family is symmetric by construction.
- An orbit need not contain every minimal proof: proofs unrelated by any automorphism can exist. So report:
  - coverage of all minimal proofs (enumerated exactly on small graphs);
  - the number of orbits.
- The research question is whether a model can produce the orbit, or one representative per orbit, without listing
  Aut(G) by search. A first baseline is the E1+E3 certificate plus its automorphic images.
- Compare against the rigid component, which is 100% symmetric but 3× minimal in Experiment 13, and against the
  oracle-built "set of proofs" from Figure 3.
- Claims about universal self-certification need the invariants proved or verified on every run. They are verified
  per run today; that is not a general proof.

## Current architecture

**E1+E3 (rounded)**, kept frozen as the reference:
- **Learned:**
  - the reachability search (E1);
  - the pebble-move and acceptance transitions (E3), with rounded integer state.
- **Still hand-written:**
  - the reachability decoder: earliest predicted arrival, then backtracking;
  - rounding of the predicted pebble changes and flip thresholds;
  - the four-pebble decision and stopping rule;
  - pebble initialization.

Further development does not depend on the failed E2 pointer policy.

## Queued

### 1. Experiment 13: self-certifying explanations from the pebble GNN's own search

**Idea.** When E1 calls a bar redundant, its last search has failed. Take R̂, the joints its reachability output
marks reachable from u and v at that failure.
- In the exact game, a region that is closed (no directed bar leaves it) and holds only the 3 pebbles on u and v
  spans exactly 2|R̂| − 3 independent bars. It is rigid and contains u–v, so its bars are a certificate.
- The certificate check needs no oracle.
- A failed check flags a possible false "redundant", the hybrid's only possible error.

**Explanations to score** (all from the same frozen E1 checkpoints, no new training):
- (a) bars induced by R̂, the raw search region;
- (b) R̂ minimized by greedy deletion, with the exact game used only to score;
- (c) the full rigid component containing u and v, which does not depend on insertion order or labelling;
- (d) for independent answers, the four pebble-gathering paths.

**Metrics:**
- the share of redundant answers whose certificate check passes, and the oracle validity of those certificates;
- false "redundant" answers caught by the check (recall), and correct answers wrongly flagged;
- proof size relative to the greedy minimal witness;
- symmetry consistency on the Figure 3 symmetric family: the explanation should map onto itself under automorphisms
  that fix the candidate;
- CPU cost of extracting and checking.

**Compare against:** EdgeGrad (56% valid proofs on 40 long-proof queries), the witness teacher (73%), and the
Experiment 11 closure-net witness head (30–87%). Use the same queries and budgets where they apply.

**Tests:** the long-proof queries, the strict 32- and 48-joint pairs, D4, the symmetric family, and the new families
up to 64 joints.

**Known limit:** E2's pointer policy walks a single path and never forms a reachable set, so only E1, or E2 with an
added reachability readout, can produce (a)–(c).

### 2. Experiment 14 onward: group-theoretic and algebraic neural rigidity

This is a multi-phase research program, not one experiment. **Gate:** no full architecture is built until the
isolated transition and composition pilots below generalize to larger graphs.

**Phase 1: literature and mathematics.**
- **Topics:**
  - group-equivariant, tensor-product, Lie and gauge-equivariant GNNs;
  - group synchronization and groupoid architectures;
  - invertible state-transition networks;
  - symmetric and orbit rigidity matrices, and symmetry-adapted decompositions;
  - gain graphs, periodic and crystallographic rigidity;
  - cellular and rigidity sheaves;
  - rigidity matroids and subspace lattices;
  - neural algorithmic reasoning.
- **Deliverable:** `notes/related_work_algebraic.md`, separating established theorems from our architectural
  hypotheses.
- **Must state** which pebble-game operations are invertible group actions (bar reversal, the Z2 flip), which are
  partial reversible actions (a path move, legal only from some states), and which accumulate irreversibly
  (accepting a bar).
- **Working framing**, to be verified in the review.
  - Rigidity is defined by the E(2) action on joint positions; its combinatorics keeps only the dimension count
    2n − 3.
  - Generic rigidity is a matroid. Its closure operator never removes bars, can only grow, and applying it twice
    changes nothing, so it is a semilattice/lattice structure, not a group.
  - Pebble states form a groupoid of partial moves.
  - Group actions are genuinely combinatorial only for symmetric frameworks: gain graphs with group-dependent
    counts.
    - Check: Schulze (reflection and rotation symmetry), Jordán–Kaszanitzky–Tanigawa (cyclic groups),
      Malestein–Theran (periodic).
  - Architectural hypothesis: semilattice (join) composition should matter more than group structure.
    - Post-hoc hint: max composition was +37.7 points in Experiment 11.

**Phase 2: freeze and audit the hybrid.** Done in Experiment 12, E1: frozen, reproduced, and every remaining
hand-written operation listed. The full model-card baseline exists (`results/rigidity_pebble_scorecard.json`).

**Phase 3: progressive replacement.**
- **Partly covered by Experiment 12:**
  - the pointer policy (permutation-equivariant);
  - conservation-preserving pebble transfers;
  - learned bar flips;
  - training on own rollouts.
- **Still to do:**
  - a structured (groupoid / Z2) transition against an unstructured one with the same parameter count;
  - learned stopping and the four-pebble decision (E4), trained with intact/broken proof pairs;
  - learned initialization;
  - cumulative versus single replacements.

**Phase 4: algebraic representations** (isolated pilots first).
- **Targets** come from rigidity matrices at random generic positions: motion-space projectors, row spaces, rank,
  and the PSD operator Σ r rᵀ of normalized rigidity rows.
  - These targets depend on the chosen positions. Generic rank is position-independent, so targets must be averaged
    over positions or limited to position-independent quantities (rank, redundancy, circuits).
- **Pilot A, composition:** a learned operator C(z_A, z_B) predicts the consequences of combining two constraint
  sets. Measure associativity, commutativity, idempotence and monotonicity, building them into the architecture
  where possible.
  - Pass gate: generalizes to compositions deeper than seen in training.
- **Pilot B, gauge-equivariant transport:** edge-specific compatibility maps, with SE(2) equivariance only when
  coordinates are used.

**Phase 5: merge the two branches.**
- Train the pebble execution branch and the algebraic branch to agree.
- Distill k execution steps into one composition (k = 2, 4, 8, 16).
- Remove the execution branch and test neural-only inference.
- Experiment 11 is the existing failed baseline for neural-only compression and must be beaten.

**Phase 6: evaluation.**
- **Baselines:**
  - the optimized exact game;
  - MPNN, pair-state, padded pair-state and RSP-Net;
  - the E1 hybrid;
  - unstructured and structured replacements;
  - the final compressed network.
- **Metrics:**
  - strict pair accuracy and class errors;
  - proof validity;
  - action legality, inverse consistency, conservation, equivariance;
  - composition generalization;
  - CPU and GPU cost, throughput, memory.
- **Test sets:**
  - unseen families;
  - asymmetric and highly symmetric graphs;
  - modular graphs, larger graphs, long proofs, branching searches and attachments.
- **Fresh confirmation splits** not used in development. The strict 48-joint suite is now heavily reused.
- **Neural-only inference may not use:** exact search, pebble-game steps, rank, null spaces or oracle features. Any
  proof check is reported separately.

### 3. Next replacement of the reachability decoder (E2b)

Do not commit to a forward path before the model has shown that the path reaches an available pebble.

**Candidates:**
- a bidirectional recurrent GNN: forward reachability from the root, backward from free pebbles, then decode where
  they meet;
- relational composition over pairs, i.e. reach(u, w) ∘ reach(w, v);
- max-based (semilattice) reachability representations.

**Requirements:**
- weight the informative steps;
- validate on larger graphs than training;
- select after any own-rollout phase;
- use fresh confirmation sets;
- list every remaining hand-written inference step.

### 4. Discrete state representations for E3

**Approach:**
- represent orientation changes as discrete Z2 group actions on bars;
- keep pebble states as integers with conservation built in;
- use group theory only for reversible operations (flips, path moves between legal states), and matroid or
  semilattice theory for accumulating constraints (acceptance, closure).

**Requirements:** train independent seeds for the transition networks, not only for the reachability checkpoints.

## Separate branch

The group-theoretic and algebraic program (item 2) stays a separate experimental branch. It does not gate or replace
work on E1+E3.
