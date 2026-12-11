# Pre-registration: self-certifying explanations from the E1+E3 hybrid (Experiment 13)

Written Dec 10, 2026, before any Experiment 13 code was run on test data. The sha256 is recorded in
`results/self_certify/prereg_sha256.txt`.

## Architecture

E1+E3 (rounded): the learned reachability search (E1), plus learned pebble moves and acceptances (E3, conservative),
with integer rounding. It uses three **independent seeds**. Seed s pairs Reach checkpoint s with a transition network
trained from scratch with seed s. The transition networks are retrained here for seeds 0–2 with the Experiment 12
code.

**Still hand-written at inference:**
- the reachability decoder (earliest arrival, then backtracking);
- rounding of predicted pebble changes and flip thresholds;
- the four-pebble decision and stopping rule;
- pebble initialization.

## The certificate and its assumptions

When the hybrid calls u–v redundant, let R̂ be {u, v} plus the joints its decisive failed searches predicted
reachable (activation > 0.5 in any round).
- Decisive searches are the last failed searches from u and from v after the most recent successful search.
- An endpoint holding 2 pebbles has no outgoing bars, so it adds nothing.

**Claim.** Suppose three conditions hold:
- **(L) legal state:** pebble counts are non-negative integers; peb(w) + outdeg(w) = 2 for every joint; and the
  oriented bars are exactly the accepted bars, each oriented once;
- **(C) closed:** no oriented bar leaves R̂;
- **(P) pebble-exhausted:** R̂ holds exactly 3 pebbles, all on u and v.

Then:
- the accepted bars inside R̂ number Σ_{w∈R̂} outdeg(w) = 2|R̂| − 3;
- if they are also **(I) independent**, R̂ is rigid and contains u and v, so u–v is redundant;
- the certificate is the accepted bars induced on R̂.

**(I) is guaranteed by the pebble-game theorem** (Lee–Streinu), provided every step of the run was a legal pebble
move and every acceptance followed the four-pebble rule. We verify it two ways:
- **(L-run):** state legality is checked after every transition of the run;
- **(I-oracle):** the certificate's bars are checked to be independent with the exact rank, reported separately as
  independent verification.

## Explanations

- **(a) Search-region certificate:** the accepted bars induced on R̂.
- **(b) Model-minimized:** greedy deletion within (a). A bar is removed if the same hybrid, run only on the remaining
  bars, still answers "redundant". No exact solver is used.
- **(c) Rigid component:** W = {u, v} ∪ {w : the hybrid answers "redundant or existing bar" for both u–w and v–w}.
  The explanation is the base bars induced on W. It does not depend on insertion order. It needs 2n extra hybrid
  queries.

## Three properties, kept separate

**Computational faithfulness.**
- (a) is built from the same network outputs that produced the decision, so it is faithful by construction.
- Behavioural checks:
  - sufficiency: the hybrid run on the explanation bars alone answers "redundant";
  - comprehensiveness: the hybrid run with the explanation bars removed answers "independent". This is reported
    but not expected, because other proofs may exist.

**Mathematical validity.**
- The local check (L, C, P) passes.
- The exact oracle confirms that the explanation bars force u–v.
- The explanation bars are independent (I-oracle).

**Minimality.** Explanation size divided by the size of a greedy minimal witness; also whether the explanation is
itself minimal.

## Error detection

The hybrid can err only by calling an independent bar redundant. E1+E3 is expected to be near-exact, so errors are
induced with a degraded variant: the same checkpoints with reachability rounds cut to 2.

Metrics:
- **recall:** false "redundant" answers that fail the local check;
- **false flags:** true "redundant" answers that fail it.

## Symmetry

On the 60 redundant queries of the symmetric family, find the automorphisms of the base graph that fix the
candidate pair (VF2, up to 50). Report the fraction of queries whose explanation maps onto itself under all of them,
for (a), (b) and (c).

## Costs, reported separately (median CPU seconds per query)

- decision;
- extraction of R̂ and its certificate;
- the local check;
- independent oracle verification;
- model minimization;
- component construction.

## Data

- **Fresh confirmation graphs**, never used before, with hash-checked disjointness from every earlier split:
  - lattice, geometric and braced-grid families at 16, 32 and 64 joints;
  - laman_perturbed, glued and sparse_random at 32, 48 and 64 joints;
  - 30 graphs per cell, with up to 5 matched pairs each.
- **Existing sets:**
  - strict pairs at 32 and 48 joints;
  - the 40 long-proof redundant queries (`long`, the same queries as the EdgeGrad 56% and witness-teacher 73%
    results);
  - same-graph counterexamples (D4);
  - the symmetric family.

## Comparison

On the 40 long-proof queries, compare against EdgeGrad and the witness teacher.
- Their scores measure whether a valid proof lies within the top 90% of bars.
- For (a)–(c), report validity at the explanation's own size, and its size as a fraction of all bars.
