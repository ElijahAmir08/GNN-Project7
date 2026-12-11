# Experiment 12 results: progressive neuralization, stages E1–E3

Dec 10, 2026. Pre-registration: `notes/neuralization_preregistration.md` (sha256 in
`results/neuralization/prereg_sha256.txt`). Raw results: `results/neuralization/evaluation.json`.

## Deviations, both before any test scoring

- **E3 training lengthened.** The first E3 run took only 30 gradient steps (validation loss about 0.1). Training was
  increased to 400 steps, with own-rollout states added at steps 200 and 300, as the pre-registration specified.
- **E2 selection tie-break.** Validation walk success reached 100% at epochs 1–2 in all seeds. Ties went to the
  earliest epoch, so every selected E2 checkpoint precedes the own-rollout (DAgger) phase.

## Promotion verdicts

| Stage | Verdict | Evidence |
|---|---|---|
| E1, frozen pebble GNN | reproduced | 100% on all eight categories and strict 32/48, 3 seeds; 100% on every new family up to 64 joints |
| E2, learned path choice | **not promoted** | First shortfalls: same-graph pairs 84% (min 72%) and strict 32 joints 35% |
| E3, learned transitions (rounded) | **promoted**, both versions | 100% on every test, 3 seeds; 322,188 path moves and 201,637 acceptances all legal (seed 0) |
| E3, learned transitions (continuous) | fails | No transition legal; decisions near chance (familiar graphs 49%) |
| E2+E3 | not promoted | Identical to E2: the transitions are exact, so E2's errors are all that remain |

## Findings

1. **Learned state transitions are easy when discretized and fragile when not.**
   - Both versions match the exact pebble game on every transition once pebble changes are rounded and flips
     thresholded.
   - Without rounding, every state becomes non-integer and decisions collapse (about 20% on same-graph pairs).
   - Conservation by architecture works as designed:
     - conservative version: total pebble error at most 4e-7;
     - unconstrained version: drifts by up to 8,686 pebbles.

     It does not save the decisions, though: integer validity, not conservation, is the binding constraint.
   - The identity control (state never changes) scores 0% on most tests, so the transitions do real work.
   - Caveat: these transitions depend only on local flags (on-path, root, target), so they are easy to learn by
     design.
2. **Learned path choice fails off the training size, even though each step is at most a binary choice.**
   - In the pebble game each joint has at most two outgoing bars.
   - E2 scores:
     - same-graph pairs 84%, larger pairs 40%, deep circuits 32%;
     - long proofs 96% redundant but 48% independent;
     - strict pairs 35% and 25% (32 and 48 joints).
   - On the new families it falls from 95–98% at 16 joints to 13–61% at 64. On several 64-joint cells it does no
     better than the random policy.
   - All its errors are false "redundant": a walk takes the wrong branch, hits a dead end, and there is no
     backtracking.
   - E1 does not have this problem. Its decoder backtracks from the earliest predicted arrival through the predicted
     reachability rounds, so it uses global reachability and never commits to a dead branch.
3. **The allowed-move mask alone is not enough.** The random policy (familiar 88%, strict 48 22%) and the
   first-choice policy (familiar 80%, trusses 2.5%) both fail, so masking does not secretly do the work.
4. **Cost.** E2 is about 14 times slower per query than E1 (2.2 s vs 0.15 s): it reruns the GNN at every step of
   every walk.

## Interpretation and caveats

**What can be learned:** the local bookkeeping (pebble transfers, bar flips, acceptance), provided the state is kept
discrete.

**What broke in this experiment:** replacing global reachability plus backtracking with a forward, step-by-step
choice.

**This may be partly a training problem, not a hard limit.**
- Most training steps were uninformative: every allowed move could still reach a pebble.
- Validation walk success saturated at 24 joints, so it could not separate checkpoints.
- A follow-up would need a new pre-registration with three changes:
  - weight the informative steps (where some allowed move is a dead end);
  - validate on larger graphs;
  - select after the own-rollout phase.

**Scope:** stages E4–E6 (learned decision, algebraic state, compression) were not run.
