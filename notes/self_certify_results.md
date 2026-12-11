# Experiment 13 results: self-certifying explanations from the E1+E3 hybrid

Dec 10, 2026. Pre-registration: `notes/self_certify_preregistration.md` (sha256 in
`results/self_certify/prereg_sha256.txt`). Raw outputs: `results/self_certify/records.json` and `summary.json`.

- **Architecture:** E1+E3 (rounded), with 3 independent seeds. Reach checkpoint s is paired with a transition
  network trained from scratch with seed s.
- **Test sets:**
  - 537 fresh confirmation graphs (1,636 matched pairs) across six families at 16–64 joints, all new;
  - strict 32 and 48 joints, the 40 long-proof queries, D4, and the symmetric family.
- **Scope of the extra explanations:** model minimization (b) and the rigid component (c) ran on the "deep" sets:
  strict, long, symmetric, and the fresh cells at 16 and 32 joints.

## Accuracy and legality (E1+E3, three independent seeds)

- **Accuracy:** 100% on every set, including every fresh confirmation cell, in all three seeds. There were no false
  redundant answers.
- **Legality:** zero illegal states across every learned transition of every run.

## Computational faithfulness

- **(a) By construction:** the certificate is built from the same network outputs that made the decision.
- **Sufficiency:** the hybrid run on the certificate alone answers "redundant" in 100% of deep-set queries.
- **Comprehensiveness:** removing the certificate flips the answer to "independent":
  - 97–100% on the fresh, strict and long sets;
  - **0% on the symmetric family**, because the mirror-image proof remains. This is the expected and correct
    behaviour.

## Mathematical validity

- **Local check passes** (legal, closed, exactly 3 pebbles on u and v) on 100% of redundant answers in every set.
- **Oracle, given a pass:** the certificate forces u–v in 100% of cases, and its bars are independent in 100%
  (I-oracle). So the theorem's assumptions held in practice.
- **(b) and (c):** the oracle also confirms both in 100% of deep-set queries.

## Minimality (median size / greedy minimal witness)

- **(a) Search-region certificate:** 1.0 in every deep set. The failed search's region is already a minimal proof in
  the median case. It is 8–88% of all bars, depending on the set: 80% on long, 88% on strict 48, 8–29% on the fresh
  64-joint lattice and geometric graphs.
- **(b) Model-minimized:** 1.0, and exactly minimal (removing any bar breaks it) in 100% of deep-set queries.
- **(c) Rigid component:** 1.0–3.0 times minimal: 1.0 on strict, 1.24 on long, 1.5–1.9 on fresh, 3.0 on symmetric.

## Symmetry (60 symmetric-family queries)

| Explanation | Unchanged under every automorphism fixing the candidate | Size vs minimal |
|---|---|---|
| (a) search region | 3% | 1.0 |
| (b) model-minimized | 3% | 1.0 |
| (c) rigid component | **100%** | 3.0 |

This reproduces the Figure 3 trade-off with explanations produced by the model itself: minimal proofs break symmetry,
and the symmetric explanation is not minimal.

## Error detection (degraded searcher: same checkpoints, reachability rounds cut to 2)

- **False "redundant" answers:** 100% fail the local check in every set (for example, 273/273 on D4).
- **Soundness:** nothing that passed was invalid; every passing certificate was oracle-valid.
- **Incompleteness:** most of the degraded searcher's true "redundant" answers also fail (0–49% certified). The check
  is sound but incomplete. A weak search returns regions that are not closed, so it declines to certify rather than
  certifying wrongly.

## Costs (median CPU seconds per query)

| Step | Time |
|---|---|
| decision (E1+E3, with a reused base state) | 0.006–0.021 |
| extraction and local check | <0.001 |
| independent oracle verification | ≤0.001 |
| model minimization (b) | 0.06 (16 joints) to 25 (strict 48) |
| rigid component (c) | 0.05–0.8 |

## Comparison with earlier explainers (40 long-proof queries)

| Explainer | Result |
|---|---|
| EdgeGrad | a valid proof within the top 90% of bars, 56% of the time |
| witness teacher | the same measure, 73% |
| **(a) search-region certificate** | valid, faithful by construction, and minimal-size in 100%, using 80% of bars (the proof itself is 80% of the bars on this set) |

The budgets differ, so this is not a matched comparison. (a) is not a ranking.

## Caveats

- **This explains the hybrid, not an end-to-end GNN.** The certificate relies on the hand-written pebble invariant
  and the four-pebble rule. The learned components are reachability and the transitions.
- **The minimality result is a median.** It reflects the generator families: proofs in the strict and long sets are
  unique by construction.
- **Error detection** was tested with an induced degradation, because the real hybrid made no errors.
