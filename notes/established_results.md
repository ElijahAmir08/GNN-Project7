# Established results (Experiments 1-6 frozen Dec 2; additions dated)

Results here are final and do not depend on Experiment 7. Every number comes from `notes/preregistration.md` and
`results/*.md` (5 seeds, mean ± std; "pair accuracy" = both members of a matched pair correct). Later experiments
cannot change this section; they can only add to it.

## Task and ground truth
Edge-level generic 2D rigidity: given a graph and a proposed non-edge uv, is uv **redundant** (dependent in the
rigidity matroid) or **independent**? Labels come from an exact numerical oracle (rigidity-matrix rank at random
realizations), validated against PyRigi's pebble game with 0 mismatches on graphs up to 100 joints. All CPU.

## 1. Accuracy is not rule learning
- On small in-distribution graphs every learned model is near perfect, and oracle-graded explanations show the gap:
  post-hoc explainers (GNNExplainer, PGExplainer) rarely return a valid rigidity certificate even when the model is
  right (e.g. edge_medium, F∧V for MPNN: PGExplainer 1.3%, GNNExplainer 5.6%; oracle certificate 100%;
  `results/oracle_tables.md`). Faithful to the model and correct by the mathematics are different properties.
- 1-WL limit: the wheel/hinge family (hub + C_2k, redundant, vs hub + two C_k, independent) is provably
  1-WL-indistinguishable; MPNN/GIN score 0.00 pair accuracy on it, and a DS-GIN separates it only for k <= 6.

## 2. Controlled composed-circuit benchmark (v2)
- Matched pairs of composed K4/wheel circuits (chains vs trees of 2-sums, k = 2..12): identical 7 shortcut
  features and full degree profiles; a degree-profile classifier scores exactly 0.500; all labels triple-checked;
  0 overlap with training. (v1 had a degree shortcut at 0.69 and was rebuilt; all conclusions re-verified on v2.)
- 420/420 pairs have different 1-WL signatures, so deep failures are not expressivity failures.
- Models trained on everything else fail deep compositions (deep-chain pair accuracy MPNN 0.10, GIN 0.16), and
  depth hurts at fixed size (k = 6 chain vs tree: masked MPNN 0.41 vs 0.87).
- Information is present but misread: a linear probe on the classifier input recovers the label at 0.85-0.99 where
  the models score 0.51-0.74; the trained head orders matched pairs correctly 88-97% of the time, but the score of
  independent graphs drifts with size across the threshold. The decision is read from the whole-graph sum, which
  mixes rigidity information with a size component.

## 3. Fixes that target one failure move it elsewhere (Milestones 1A/1B, Experiment 3)
| intervention | deep chain / tree pair acc | ood_large | trade-off |
|---|---|---|---|
| baseline (masked MPNN) | 0.10 / 0.28 | 0.82 | – |
| + shallow circuits in training (MPNN) | 0.59 / 0.79 | 0.63 | ood_large -0.19 |
| + mean readout (MPNN) | 0.51 / 0.84 | 0.68 | lattice +0.17, 1-sum violations 25.6% -> 15.5% |
| + rigid-component auxiliary target (exp3C) | 0.77 / 0.88 | 0.65 | best R_ij recovery (AUROC 0.91) |
Structural supervision makes rigid components decodable but does not give a family-independent decision rule
(for GIN an irrelevant auxiliary target does as well); ood_large always pays.

## 4. The deep failure is mostly size, not depth (Experiment 5, pre-registered)
- Padding shallow twins with irrelevant 1-sum attachments (label provably unchanged) to the size of deep graphs is
  as bad or worse than depth: at ~48 vertices exp3C 0.13-0.46 (three padding families) vs deep 0.73.
- Per-record regression: graph size is the dominant negative factor (MPNN log n -0.71 [-0.81, -0.63]); composition
  distance of the decisive edge contributes little once size is controlled.
- Mechanism (evaluation-time intervention): excluding padding from exp3C's whole-graph pool restores 0.51 -> 0.86;
  for GIN the padding corrupts node states; the pair-state model's 1/n averaging dilutes the signal.
- Mathematical tool (general, proved; 4652/4652 records): **block localization lemma**. uv is independent if u, v
  share no 2-connected block; otherwise uv is redundant in G iff it is redundant in G[B]. Irrelevant context is
  exactly what hangs off cut vertices. (The stronger "edge count of the block" rule holds only on the v2 generator;
  K4 + ear is a counterexample; it is not used as a claim.)

## 5. Benchmark success is not rigidity (counterexample suite D4)
453 matched pairs, each ONE graph with two candidates in the same 2-connected block (identical n, m, block, block
slack, degree profiles; block-count rule 0.50 / pair 0.00; all pairs 1-WL-distinguishable). Families include
3-edge-connected body-bar frameworks where no 2-edge-cut rule decides.
| model | D4 pair accuracy | K4 + ear correct |
|---|---|---|
| exp3C MPNN / exp3D GIN (best on v2) | 0.14 / 0.16 | 0/5 seeds |
| other MPNN/GIN runs | 0.10-0.24 | 0/5 |
| pair-state (2-FWL-style; worst on v2) | **0.96** (body-bar 0.92) | 5/5 |
The models that generalize best on composed circuits behave as if dense blocks were redundant; the model that detects
flexible joins fails to extrapolate in size.

## 6. Two kinds of size (Experiment 6, pre-registered, 5 seeds, matched training)
- **Irrelevant context** (attachments at cut vertices): exact block localization solves attachment invariance (implementation
  test: identical inputs and outputs for 5556/5556 padded/source pairs), and it can be partly learned from data (pair-state +
  1-sum padding augmentation: padded-graph pair accuracy 0.04 -> 0.90; explanation mass on attached edges 0.19 -> 0.07).
- **Growth of the relevant structure** (the candidate's block) is not: the best arm's counterexample accuracy falls
  0.94 -> 0.82 -> 0.66 as mean block size grows 29 -> 38 -> 50 vertices, and it collapses on ood_large (blocks ~34).
- Localizing an MPNN fixes size (1.00) and v2 (0.92 / 0.96, consistent with counting inside the block) but leaves
  counterexamples at 0.13 / D4L 0.01. **No model combines rigidity discrimination with size extrapolation.**

## Additions after Dec 2
7. **Opposite failures (post-hoc, seen on four graph sets).** At 24 joints, as proofs lengthen from about 5 to 37 bars, the
   pair-state model F keeps independent bars right (0.94-0.97) and loses redundant ones (0.24-0.30); the MPNN does the
   reverse (0.18-0.26 independent, 0.91-0.97 redundant). The longest training proof has 33 bars.
   `results/proof_length_range.md`.
8. **Neither architecture dominates (Experiment 10).** With degrees, bar count and rank matched, F orders pairs at 0.94 at
   16 joints and at chance at 32 and 48; the MPNN orders them at 0.98-1.00, though a degree-2 pruning rule solves that set.
9. **Interventions that did not work (Experiments 8 and 9).** Certificate loss, rank-increment head, and a new linear
   readout on a frozen encoder all missed their preset criteria.
10. **Matched trusses (Elijah's cross-panel set, 40 pairs, no truss training).** Pair-state 0.96-0.98, MPNN exp3C 0.91; the
   gap is too small to rank them. `results/eval_truss_matched.md`.
11. **Symmetry.** When certificates come in symmetric copies, no single explanation is both symmetric and minimal; on the
   symmetric family single explanations are valid proofs in 0-3.3% of cases, and oracle-built certificate sets in 100%
   (masked-trained MPNN, GIN, DS-GIN). `results/oracle_maskaug_features.md`.

## Claim wording (adopted Dec 3 after review)
- Learned attachment invariance is conditional: a later exploratory analysis (discovery A4, unconfirmed) finds F's
  invariance holds for small blocks (12-16 vertices) and fails for blocks of 24+ vertices.
- "Pair-state discriminates rigidity" means: it learns and uses rigidity-related representations on the tested small
  graphs, not that it learned the general rule.
- For MPNN / GIN, say "rigidity probes do not outperform simple structural baselines", not "no representation".
- Interpretable surrogates identify candidate rules consistent with model behaviour, not the rule a model computes.

## Corrections made along the way (report them)
v1 benchmark confounded (rebuilt); recurrent rounds once chosen on test (withdrawn, re-chosen on validation); a
block-swap counterfactual leaked labels (redone label-agnostically, conclusion reversed); a wheel/hinge held-out
mask bug (0.56 -> 0.27); block-level train/test overlap for localized models (pre-registered amendment, clean
subsets used); the block-count characterization (withdrawn; replaced by the localization lemma).

## One-paragraph summary
GNNs reach near-perfect accuracy on rigidity without learning the rule. On controlled benchmarks, failures that look
like missing compositional reasoning are mostly sensitivity to irrelevant graph size. An exact decomposition
(block localization) removes it; padding augmentation reduces it. Counterexamples with matched statistics then separate two
capabilities: message-passing models that generalize well on composed circuits behave consistently with a density heuristic and fail
rigidity counterexamples, while a pair-state model discriminates rigidity but cannot extrapolate as the relevant
structure grows. Post-hoc explanations are faithful to models without being mathematically valid certificates.
