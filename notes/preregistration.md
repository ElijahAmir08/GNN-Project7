# Pre-registration: diagnostic phase (written Nov 23, 2026, before running Experiments 0–3)

Three candidate bottlenecks for why the GNNs do not learn the rigidity rule:
1. **Expressivity**: the model cannot represent the required distinction.
2. **Propagation**: the distinction is representable but its signal decays with composition.
3. **Wrong computation**: the information is available but the model learns shortcuts.

Rules for every experiment: hyperparameters, round counts and epochs are chosen on validation
data only; test sets are evaluated once per configuration; results are reported per family and
per composition depth (never pooled into one OOD number); confidence intervals by paired
bootstrap over examples, plus the spread across training seeds.

## Experiment 0: controlled benchmark (gate, no learning)
Family A: wheel/hinge pairs (`src/wl_family.py`, existing).
Family B: composed rigidity circuits (`src/circuit_generator.py`): K4 and wheel circuits joined
by 2-sums into a **chain** (composition depth = number of components − 1) or a **balanced
tree** (depth = tree height) with the same number of components, so depth varies at fixed size.
Matched pairs: decoy Laman modules are attached at single joints; the positive deletes a decoy
edge (certificate C − e intact, label redundant), the negative deletes a circuit edge f ≠ e
(label independent); both deletions are chosen to give identical seven shortcut features.

Gate (must pass before any training):
- every label equal under the exact oracle and PyRigi's pebble game;
- every stored certificate valid and minimal;
- the seven-feature lookup is at exactly 50% on matched pairs.

## Experiment 1: is it expressivity?
H1a. On Family A, every 1-WL model outputs identical values on each pair (already verified).
H1b. On Family B, positive and negative members are generally NOT 1-WL-equivalent (they
differ in where an edge was deleted). Prediction: ≥ 90% of Family B pairs have different
1-WL signatures, so Family B failures are not expressivity failures.
H1c. Biconnectivity or resistance-distance features fix Family A at all held-out k.
H1d. Those features do not by themselves fix deep Family B compositions (2-sums of circuits are
2-connected: no cut vertex marks the answer).
Falsifiers: H1b fails if many Family B pairs are 1-WL-equivalent; H1c fails if resistance
features leave held-out Family A pairs at chance; H1d fails if they solve all depths.
Next action: expressivity-limited examples are reported separately from learnable ones.

## Experiment 2: does the signal decay with composition?
Measure the normalized separation Δ_k = ||h(G+) − h(G−)|| / (½(||h(G+)|| + ||h(G−)||) + ε)
on graph-level embeddings, at initialization and after training, in float32 and float64,
by message-passing round.
H2a. Δ_k decreases with chain depth for existing models.
H2b. At equal size, chains (deep) separate worse than balanced trees (shallow).
H2c. Accuracy by depth tracks Δ_k.
Falsifiers: H2b fails if chain ≈ tree at equal size (then size, not depth, is the driver);
H2c fails if Δ_k stays large while accuracy collapses (then the problem is optimization or the
objective, not propagation).
A decay bound Δ_k ≤ Cρ^k is a conjecture unless proven for a linearized model.

## Experiment 3: does structural supervision teach the rule?
Same backbone and training budget for all of:
- A: candidate labels only;
- B: A + extra candidate-marked queries on the same graphs (more labels, same content);
- C: A + all-pairs rigid-component targets R_ij through a symmetric pairwise head;
- D: A + an equally sized rigidity-irrelevant pairwise target (i, j within 2 hops).
Run with a 1-WL backbone and a more expressive one.
H3. C beats A, B and D on held-out depths and OOD families, with fewer 1-sum violations and
better R_ij recovery.
Falsifiers: C ≈ B (more labels explain it) or C ≈ D (any auxiliary target explains it), or
C improves familiar graphs only.
Next action if H3 fails: algorithm-aligned processor (pebble-game supervision) as future work.

## Outcomes so far (Nov 23)
Experiment 0 (scripts/build_circuit_benchmark.py): 840 records, 420 matched pairs, 30 chain/tree twins per k = 2..12.
Gates passed: G1 labels oracle = intended = PyRigi 840/840; G2 certificates valid + minimal 840/840;
G3 shortcut features identical 420/420 (feature baseline exactly 50%). Leakage vs all training sets: 0/840.
H1b CONFIRMED: 420/420 pairs have different 1-WL signatures -> Family B failures are not expressivity.
Existing checkpoints (scripts/eval_circuit_depth.py), pair accuracy, chain vs tree at equal size:
  k=6 (depth 5 vs 2): masked MPNN 0.41 vs 0.87, masked GIN 0.49 vs 0.83, mixed GIN 0.47 vs 0.80.
  Recurrent models collapse on deep chains to "redundant" (independent-class accuracy 0.01–0.10).
H2b CONFIRMED at the accuracy level: depth hurts at fixed size (size also hurts: trees decline with k).
Experiment 2 (scripts/separation_by_depth.py): normalized separation of matched pairs shrinks with k
  (masked MPNN 0.38 -> 0.12; ~100x larger than at initialization) but is the SAME for chains and trees at
  equal k (k=6: 0.19 vs 0.22). H2a confirmed; H2c FALSIFIED: accuracy does not track separation.
Experiment 2b (scripts/probe_by_depth.py): a linear probe on frozen classifier inputs (5-fold CV by pair)
  recovers the label at 0.85–0.99 for every depth, where models score 0.51–0.74 on deep chains (recurrent
  MPNN: model 0.51, probe 0.96 at chain k=6). A probe fit only on shallow composed circuits (k <= 4)
  reaches 0.79–0.89 on deep chains (models 0.66–0.74).
Interpretation (per pre-registered rule): the label information survives composition in the
representation; the failure is mostly in how the learned readout maps it to a decision (bottleneck 3,
"wrong computation" / objective), with a smaller residual shift across depth (CV probe 0.95 vs shallow-
fit probe 0.80 on deep chains). Caveat: the shallow-fit probe is trained on the same family, the models'
heads on other families, so part of its advantage is in-family calibration.

## Analysis before any new training (Nov 23, scripts/head_diagnostics.py + counterfactuals)
D1/D2 (head vs probe, same input = the head's input vector): on deep chains the trained heads still ORDER
matched pairs correctly 88–97% of the time and never reverse them (0.00); failures are "both called
redundant" (46–97% of pairs). Negatives' logit difference drifts from about −7 (shallow) to −2.4..+7
(deep) while positives stay positive; the head-input norm roughly doubles (e.g. 123 -> 257).
D4: probes fit on shallow chains vs shallow trees transfer about equally to deep chains (0.71–0.88 vs
0.70–0.85): the label direction does not rotate with depth (hypothesis C weakened).
Causal tests:
- Rescaling the whole-graph sum term by (mean train size / n): accuracy got WORSE everywhere, including
  shallow graphs. "Sum magnitude alone causes the drift" is not supported.
- First block-swap test was flawed: it replaced a block with its shallow SAME-LABEL mean, which leaks the
  label; its apparent fix is discarded.
- Label-agnostic block swap (block set to its mean over ALL shallow examples): swapping the endpoint-sum or
  endpoint-product block changes deep accuracy by ≤ 0.03; swapping the whole-graph-sum block drops deep
  accuracy to chance (0.46–0.56) and pair accuracy to ~0. The recurrent MPNN differs (endpoint-driven).
Conclusion: for fixed-depth models the decision is read mainly from the whole-graph sum, which carries
both the label information and a size-dependent component that grows with the graph; the head reads a
combination that shifts with size, so negatives drift across the threshold while ordering is preserved.
This supports hypothesis B (rigidity information entangled with size/composition in the global readout),
not D (wrong direction) or C (rotating direction). It reconciles F10 (pair readout removes the global term:
fixes large lattices, loses chains, because the label information lives there).

## Audit of everything since the benchmark (Nov 23) — v1 confounded, rebuilt as v2, all conclusions re-verified
Checks that PASSED on v1: probe shuffled-label controls 0.45–0.52; head(H) reproduces model predictions
840/840 (the captured vector is the true head input); recurrent models evaluated at 10 rounds (val-chosen);
per-block probes show label decodable from the graph-sum block (0.93–0.98), not the endpoint blocks
(0.55–0.73), so the block-swap reading was not an off-manifold artifact.
Check that FAILED on v1: a rigidity-free logistic regression on degree counts around the candidate reached
0.69 (0.62–0.73 per subgroup). Cause: positives damaged Laman decoys, negatives damaged circuit motifs.
v1 numbers are therefore confounded by a degree shortcut and are superseded.
v2 (circuit_bench_v2.json): decoys are circuit components (K4 / wheels) hung at one joint; pairs must match the
seven features AND the full degree profile (rings 0–4 around the candidate, global degree histogram, n, |E|,
cut vertices). Gates: G1 840/840, G2 840/840, G3 420/420, G4 profiles identical 420/420, degree-profile
classifier 0.500. Leakage vs training: 0/840; overlap with v1: 0. 1-WL distinguishable: 420/420.
v2 re-verification (all conclusions hold; numbers are lower than v1 because the shortcut is gone):
- Depth hurts at fixed size: k=6 chain vs tree pair accuracy, masked MPNN 0.17 vs 0.53, masked GIN 0.21 vs 0.49.
- Separation equal for chains and trees at equal k (masked MPNN k=6: 0.138 vs 0.146): H2c still falsified.
- CV probe on deep groups 0.86–0.95 vs models 0.51–0.68; shuffled labels ~0.50; UNTRAINED same-architecture
  network 0.53–0.71 (training creates most of the decodable information; for GIN some is generic, 0.71 on chains).
- Label decodable from the graph-sum block 0.89–0.94, endpoint blocks 0.51–0.61 (recurrent MPNN tree 0.75).
- Shallow-fit probe on deep groups 0.72–0.88 vs models 0.51–0.68.
- Heads still order deep-chain pairs correctly 0.79–0.96 (probe 0.94–0.99); failures mostly "both redundant";
  negatives' logit difference drifts upward (masked MPNN −1.7 -> +3.4); head-input norm roughly doubles.
Note: in head_diagnostics the shallow-row probe accuracy/ordering is in-sample (probe fit on shallow data);
only deep rows are held out.
Size vs label (v2, all examples): graph size is linearly decodable from the head input (CV R² 0.97–0.98); the
size direction and the shallow-fit label direction are nearly orthogonal (cosine −0.04 to −0.06), so the two
are separable in principle. The head's logit difference on negatives tracks log n more than the probe's does
(masked MPNN +0.68 vs +0.29; recurrent MPNN +0.74 vs +0.39; GIN +0.46 vs +0.38; mixed MPNN +0.32 vs +0.26).
Reading: size is encoded alongside, and almost orthogonal to, the rigidity signal; trained heads (most clearly
the MPNNs) partly read the size component, which drifts negatives across the threshold on larger graphs.

## Milestone 1A: retrained heads on frozen encoders (Nov 24, scripts/head_retrain.py)
Fresh head-training set: circuit_shallow_train_v2.json (k = 2..4, seed 1, all v2 gates passed, degree-profile
classifier 0.500, 0/1800 overlap with the benchmark). Selection on validation only; benchmark deep groups
evaluated once. Mean ± std over 5 encoder seeds.
- Retraining the head on the SAME original data barely helps: deep-chain pair accuracy MPNN 0.10 -> 0.27–0.29,
  GIN 0.16 -> 0.12–0.16. The original head's training procedure is not the bottleneck.
- A head trained on fresh shallow circuits only (frozen encoder) extrapolates to deep ones: MPNN 0.65 ± 0.06,
  GIN 0.44–0.47; negatives' score −6 (drift gone); ordering 0.94–0.97. The encoder supports depth extrapolation.
- But it costs other families: ood_large 0.82 -> 0.53–0.56 (MPNN), chains/medium drop; trained on both data
  sources, deep chain 0.57 (MPNN) / 0.40 (GIN) with ood_large still 0.59 / 0.61 (from 0.82 / 0.76).
- Label directions fit per family (shared standardization) are only partly aligned: cosine 0.32–0.60
  (original data vs circuits 0.49–0.60; circuits vs ood_large 0.32–0.35). Diagnostic only (ood_large direction
  fit on that set itself).
Decision (pre-registered gate): a readout-only fix does NOT pass — it improves deep compositions only by
sacrificing existing OOD performance. The representation encodes rigidity partly family-specifically; the
size drift is one symptom. Next: an intervention on the representation (Milestone 1B), not the head.

## Milestone 1B pre-registration (written Nov 24, before training)
Intervene on the representation (whole model retrained), matched budgets: MPNN and GIN, 4 layers, 60 epochs,
5 seeds each, model selection on validation only.
- Baseline: existing maskaug_{mpnn,gin} (masked training, sum readout, no composed circuits).
- 1B-1 "circ": masked training data + the fresh shallow composed circuits (k = 2..4, seed 1; same train/val
  pair split as Milestone 1A), sum readout. Control for exposure to the family.
- 1B-2 "circ+mean": same data, global term = mean pool instead of sum (size-normalized readout).
Evaluation (held out, once): deep v2 benchmark (k >= 6) chain/tree pair accuracy, ordering, negatives' score;
stress sets (medium, chains, ood_chain, ood_large, lattice); 1-sum violation rate (rule tests); cosine between
label directions fit on original data vs circuits vs ood_large.
Predictions:
P1 (circ): deep-chain pair accuracy rises well above the baseline (≥ 0.40 for MPNN) because the encoder sees the
family; ood_large stays within 0.05 of the baseline; cross-family label-direction cosine increases.
P2 (circ+mean): negatives' score drift with size shrinks and deep-chain pair accuracy ≥ P1; lattice accuracy
improves (size-normalized global term); 1-sum violations fall; ood_large not below P1 − 0.05.
Falsifiers: P1 fails if deep chains improve only by losing > 0.05 on ood_large (same trade-off as 1A, now in the
representation); P2 fails if mean pooling does not change drift or 1-sum behaviour relative to P1.
Gate: proceed with readout/representation research only if a condition improves deep v2 without materially
sacrificing pair discrimination or existing OOD accuracy, consistently across seeds.

## Milestone 1B outcome (Nov 24; results/eval_milestone1b.md, results/rules_1b.md; 5 seeds each)
| run | deep chain pair | deep tree pair | ood_large | lattice | 1-sum@20 | cos circ–ood_large |
| maskaug_mpnn | 0.10 | 0.28 | 0.82 | 0.65 | 25.6% | 0.35 |
| circ_mpnn | 0.59 | 0.79 | 0.63 | 0.65 | 24.3% | 0.47 |
| circmean_mpnn | 0.51 | 0.84 | 0.68 | 0.82 | 15.5% | 0.49 |
| maskaug_gin | 0.16 | 0.30 | 0.76 | 0.64 | 12.8% | 0.32 |
| circ_gin | 0.69 | 0.72 | 0.55 | 0.69 | 25.0% | 0.29 |
| circmean_gin | 0.65 | 0.76 | 0.67 | 0.78 | 20.3% | 0.36 |
P1: deep chains ≥ 0.40 YES (0.59 / 0.69); ood_large within 0.05 NO (−0.19 / −0.21); direction alignment mixed.
P2: lattice improves YES (+0.17 / +0.14); 1-sum violations fall YES for MPNN, NO for GIN; deep chains ≥ P1 NO
(slightly lower); ood_large ≥ P1 − 0.05 YES.
Gate: FAILED for all four conditions (ood_large drops 0.09–0.21). Adding a family to training fixes that family
and costs another; size normalization softens but does not remove the trade-off. Per the stopping rule,
readout/data-coverage fixes are closed. Next: a family-invariant training target (Experiment 3, all-pairs
rigid components) with controls B (more candidate labels) and D (rigidity-irrelevant pairwise target); gate:
deep v2 chains improve AND ood_large within 0.05 of baseline AND cross-family direction cosine increases.

## Experiment 3 design details (fixed Nov 24, before building data or training)
Shared: training data = mixed_masked_circ_train (as in 1B), sum readout, 4 layers, 60 epochs, 5 seeds,
MPNN and GIN, selection on validation candidate accuracy only. A = existing circ_{mpnn,gin}.
Auxiliary pairs: for every train/val graph, up to 96 vertex pairs that are NOT edges, sampled uniformly
(seeded per graph); C and D use the SAME pairs, so they get identical numbers of auxiliary labels.
- B: each train/val graph gets 4 extra candidate-marked queries (other non-edges, oracle-labelled), i.e.
  5x the candidate labels. (Matching C's ~96 labels/graph with marked queries is infeasible: each needs its
  own forward pass. B tests "more labels of the same kind" within budget.)
- C: auxiliary target R_ij = 1 iff i and j are rigidly linked (adding bar ij is redundant), exact oracle.
- D: auxiliary target = 1 iff hop distance(i, j) <= 2 (structural, rigidity-irrelevant).
C and D: symmetric pairwise head on node embeddings, MLP([h_i + h_j, h_i * h_j]) -> 1 logit; loss =
candidate CE + 1.0 * BCE(aux). lambda = 1.0 fixed (not tuned).
Extra measurement: R_ij recovery for every model via a pairwise linear probe on frozen node embeddings,
fit on the fresh shallow circuits and tested on the deep benchmark graphs (AUROC).
Gate (unchanged): deep v2 chains improve AND ood_large within 0.05 of the masked baseline AND cross-family
direction cosine increases; plus C must beat B and D (otherwise "more labels" or "any auxiliary target"
explains it).
Deviation recorded before training: B has ~5.7x the training records of A, so "60 epochs" would give B
5.7x the optimizer steps. To compare supervision rather than compute, B trains for 11 epochs (≈ the same
number of optimizer steps as A's 60). C and D add their auxiliary labels on the same batches as A (60 epochs).

## Experiment 3 outcome (Nov 24; results/eval_exp3.md, rules_exp3.md, rigid_recovery_exp3.md; 5 seeds each)
| model | cond | deep chain | deep tree | ood_large | cos circ–ood_large | R_ij AUROC | 1-sum@20 |
| MPNN | base | 0.10 | 0.28 | 0.82 | 0.35 | 0.822 | 25.6% |
| MPNN | A | 0.59 | 0.79 | 0.63 | 0.47 | 0.817 | 24.3% |
| MPNN | B | 0.43 | 0.40 | 0.55 | 0.44 | 0.822 | 14.1% |
| MPNN | C | 0.77 | 0.88 | 0.65 | 0.46 | 0.912 | 20.8% |
| MPNN | D | 0.65 | 0.86 | 0.65 | 0.42 | 0.856 | 25.9% |
| GIN | base | 0.16 | 0.30 | 0.76 | 0.32 | 0.788 | 12.8% |
| GIN | A | 0.69 | 0.72 | 0.55 | 0.29 | 0.838 | 25.0% |
| GIN | B | 0.62 | 0.68 | 0.57 | 0.44 | 0.831 | 17.1% |
| GIN | C | 0.68 | 0.79 | 0.67 | 0.29 | 0.901 | 17.4% |
| GIN | D | 0.76 | 0.84 | 0.64 | 0.30 | 0.855 | 19.9% |
Gate: FAILED for both backbones (ood_large −0.17 / −0.09 vs baseline; cross-family cosine not increased).
H3 partially supported: C gives the best R_ij recovery for both backbones (0.90–0.91, own head 0.90–0.91 on
deep graphs); for MPNN, C beats A, B and D on deep chains (+0.18 over A, +0.12 over D; Welch t over 5 seeds
≈ 2.7 and 2.4, suggestive) and trees; for GIN, D ≥ C, so the GIN gain is not structure-specific.
Conclusion across Milestones 1A, 1B and Experiment 3: readout fixes, data coverage, size normalization and
structural supervision each improve the failure they target, but none yields a family-independent decision
rule; ood_large always pays. Structural supervision teaches the structure (decodable) without making the
decision rule use it consistently (MPNN partly, GIN not).

## Experiment 4: recurrent pair-state reasoner (pre-registered Nov 24, before implementation runs)
### Review: unresolved failures and strongest verified baselines (numbers re-read from results/*.md)
Training distribution for every new run = mixed_masked_circ_train (masked data + shallow v2 circuits k = 2..4);
the "same-data" baselines below were trained on exactly this file.
| test | strongest same-data baseline | value | strongest any-data | value |
| deep v2 chain pair (k >= 6) | exp3C_mpnn (rigid aux) | 0.77 ± 0.10 | same | |
| deep v2 tree pair | exp3C_mpnn | 0.88 ± 0.06 | same | |
| ood_large accuracy | circmean_mpnn | 0.68 ± 0.07 | maskaug_mpnn (no circuits) | 0.82 ± 0.06 |
| lattice accuracy | circmean_mpnn | 0.82 ± 0.02 | maskaug_mpnn_pair | 0.91 |
| 1-sum violations @20 | exp3B_mpnn | 14.1% | randmask_gin | 7.5% |
| wheel/hinge held-out k=7..15 | none | 0.00 | none (all models 0.00) | |
Unresolved: (i) the family trade-off (no model keeps ood_large while learning circuits), (ii) wheel/hinge (provable
1-WL limit, DS-GIN only k <= 6), (iii) 1-sum invariance, (iv) degradation with composition depth.
The earlier recurrent models (fam_recmpnn/recdsgin) were trained on different data, so a recurrent MPNN is
retrained here on the same file as a control.

### Model (src/pairstate.py)
State z_uv in R^d for every ordered vertex pair, kept symmetric. Init from [adjacency, u == v, candidate pair,
endpoint marks m_u + m_v, 1] via a linear map (no degrees, no rank, no oracle features). Each round (shared
weights): m_uv = mean_w A(z_uw) ⊙ B(z_wv) (factorized phi, computed as a batched matrix product), symmetrized;
z <- GRU(z, [m, z_init]). Rounds sampled per batch from [4, 10] in training so depth can vary at test time;
the evaluation round count is chosen on validation only. Prediction = MLP(z_uv) for the candidate pair; no
whole-graph pooling. Mean (not sum) over w keeps messages size-stable (lesson from Milestone 1B).
This is a PPGN / 2-FWL-style pair architecture (Maron et al. 2019); it is NOT a rigidity algorithm, and we make
no matroid-reasoning claim unless experiments support one.
Complexity per round: O(n^3 d) time (the matrix product), O(n^2 d) memory. With d = 32: n = 31 (largest training
graph) ≈ 1e6 mult-adds; n = 100 (largest lattice) ≈ 3.2e7 per round per graph — practical on CPU for our sizes.
Not supported yet: edge-mask explainers (no message-passing layers); not needed before H4.

### Controls (all trained on mixed_masked_circ_train, 4 layers or rounds, 60 epochs, 5 seeds, val selection)
already trained: circ_mpnn, circ_gin, circmean_{mpnn,gin}, exp3{B,C,D}_{mpnn,gin};
new: recmpnn_circ (weight-tied recurrent MPNN, rounds 4..10), pairstate_circ (new model).

### Hypotheses
H1 (composition): pairstate deep-v2 chain AND tree pair accuracy exceed the best same-data baseline (exp3C_mpnn
0.77 / 0.88), consistently across seeds, reported per k (6, 8, 10, 12) and as individual and pair accuracy.
H2 (iteration): on deep v2, accuracy at more rounds than the validation choice does not collapse (no drop > 0.05
from the chosen count up to 16 rounds); reported as a diagnostic curve, never used for selection.
H3 (structure): pairstate improves at least one independent test: wheel/hinge held-out pairs > 0.25 (chance;
all baselines 0.00), or 1-sum@20 violations below the best same-data baseline (14.1%).
Regression check: ood_large not below the best same-data baseline (0.68) by more than 0.05; chains and lattice
reported.
H4 (explanations): deferred; not implemented unless H1 and H3 pass.
### Stopping rules
Pilot (1 seed, 20 epochs): if training/validation accuracy < 0.90, only correctness/optimization debugging.
Continue only if H1 holds across seeds AND H3 holds AND no major regression. If shallow is learned but deep fails:
document and stop architectural tuning (no attention, extra layers or new losses without a new hypothesis).
If more rounds hurt, record it; no test-time depth search.
Pre-training observation (recorded before any training): untrained, in float64, the pair-state model separates
the k = 3 wheel/hinge pair (output gap ~5e-8) but at k = 6 the candidate-pair gap is ~1e-16 (rounding level):
mean aggregation over w dilutes the distinguishing signal, the same fading barrier as DS-GIN. Prediction for H3
(wheel/hinge part) is therefore pessimistic unless training amplifies the signal (it did not for earlier models).
Pilot procedure (cost-saving, decided before results): all 5 pairstate seeds launched in parallel; the pilot gate is
applied to seed 0's log at epoch 20 (train and val accuracy >= 0.90), otherwise runs are stopped for debugging.
Cost: pairstate 14,946 parameters (GIN 79,686; MPNN 125,186); ~60 s/epoch on 32 CPU threads.
Pilot gate (Nov 24, seed 0, epoch 20): train 0.946, val 0.937 -> PASSED (>= 0.90). Learning curve is noisy
(epoch 10 dip to 0.876 / 0.870; epoch 15 0.972 / 0.967), consistent with rounds sampled per batch. Other seeds at
epoch 10: val 0.903–0.961. Full 5-seed runs continue.

### Experiment 4 outcome (Nov 24; results/eval_experiment4.md, results/eval_experiment4_wlfix.md, results/rules_e4.md)
Evaluation bug found and fixed before interpretation: the wheel/hinge held-out mask in eval_experiment4.py was
misaligned (pair ids sort as strings, 'wlfam10' < 'wlfam3'), so the first report's held-out value for pairstate
(0.56) was wrong. Corrected value below (results/eval_experiment4_wlfix.md); no other script used this pattern and
all other runs are 0.00 either way.
- H1 FAILS, decisively. Deep v2 pair accuracy: pairstate chain 0.11±0.08, tree 0.28±0.10 vs exp3C_mpnn 0.77 / 0.88
  (bootstrap diff -0.66 [-0.78,-0.52] / -0.60 [-0.72,-0.48]). Per k it decays to chance by k = 8-10 (chain pair
  0.38 -> 0.04 -> 0.02 -> 0.00). Shallow is learned (in-distribution val 0.94-0.96; medium 1.00; chains 0.93), deep
  fails. Pairstate is no better than maskaug_mpnn (0.10 / 0.28), the model never shown circuits.
- H2 passes, but trivially: 0.11 at the chosen 10-12 rounds -> 0.17 at 16 (no collapse, at a near-floor level).
  For comparison recmpnn_circ peaks at 12 rounds (0.60) and drops to 0.50 at 16.
- H3 nominally passes, not robustly. Wheel/hinge held-out pair accuracy 0.27±0.33 (> 0.25), but driven by one seed:
  per seed 0.22, 0.00, 0.00, 0.22, 0.89 (seed 4 correct for k = 3-6 and 8-15, output gap ~9 logits). Four of five
  seeds separate only the small k seen at training sizes. The pre-training "fading" prediction was too pessimistic:
  training CAN amplify the 2-FWL-level signal (seed 4), but does not reliably do so. 1-sum@20 9.1% < 14.1% is a
  base-rate artifact: pairstate predicts redundant on 31% of the source examples (truth 50%); conditional on a
  redundant prediction, attaching a 20-vertex Laman graph flips it 27.8±7.2% of the time (recmpnn 25.1, exp3C_mpnn 44.4).
- Regression check FAILS (major): ood_large 0.50±0.00 (predicts independent on 99-100% of graphs with 24-48
  vertices; training max 31), lattice 0.56 (vs 0.66-0.82), ood_chain 0.78 (vs 0.92).
- Cost: 3956±701 s/seed training (5 parallel), ~10x GIN, ~6x exp3C_mpnn; O(n^3 d) per round.
Stopping rule applied: H1 fails and a major regression is present -> STOP architectural tuning of the pair-state
model (no attention, extra rounds, new losses). H4 (explanations) is not justified and was not implemented. A
certificate-generating / neural pebble-game model is not justified by this evidence as an incremental next step:
added expressivity did not buy compositional generalization; the size-extrapolation failure is the binding problem.
The best same-data models remain exp3C_mpnn (chains/trees) and exp3D_gin; course-paper conclusions are unchanged.

## Experiment 5: diagnosis of the composition failure (pre-registered Dec 1, before data generation or evaluation)
Scope: diagnosis only. No new architecture, no pebble game, no certificate heads. Existing checkpoints:
exp3C_mpnn, exp3D_gin (strongest Experiment 3) and pairstate_circ (Experiment 4, val-chosen rounds per seed),
5 seeds each. Model training only in D3 (one-step diagnostic). v1/v2 files are not modified.
Mathematical fact checked before writing this (data property, not a model result): on all 840 v2 and 1800
shallow-training records, label = 1 iff the 2-connected block of the base graph containing both candidate
endpoints has exactly 2|V_B| - 3 edges (slack 0); independent records have slack -1 (or, in 7 records, a block that
includes decoys, still correctly classified). So v2 requires two primitives: (i) identify the candidate's block
(cut-vertex detection, beyond 1-WL; Zhang et al. ICLR 2023), (ii) an exact count over it, where the pos/neg
difference is one edge out of ~2|V_B|. "Block-count rule" is reported as a structural reference (expected 1.00).
Variables per record: total vertices n, block size |V_B|, shape (chain/tree), and the location of the decisive
deleted edge (independent: circuit edge f; redundant: decoy edge g): its composition-tree distance from the
candidate's component (f only) and its graph distance from the candidate.

D1 depth vs size. Fresh shallow twins (k = 2, 3, 4; v2 construction, new seed) evaluated unpadded and padded by
1-sum attachments (label provably unchanged) to n ~ 30, 36, 42, 48 (v2 mean n at k = 6, 8, 10, 12), with three
padding families: random Laman modules (5-8 vertices), intact circuit components (K4/W4/W5, same motifs as v2
decoys), and trees (flexible). Both pair members get identical padding at the same anchors; pairs must keep
identical 7 shortcut features and degree profiles; a degree-profile classifier must be <= 0.55 (CV). Fresh deep
twins (k = 6..12, same construction, new seed) with location metadata. Oracle verifies every label (G1), PyRigi on a
random 200; WL-hash overlap with every training file must be 0.
  Size attribution (model M): padded-shallow pair accuracy at matched n falls by >= half of M's unpadded-shallow ->
  deep drop at the same n, in >= 2 of 3 padding families. Falsified if padded stays within 0.10 of unpadded.
  Block-size / composition attribution: deep failure not reproduced by padding, AND per-record logistic regression
  of correctness on standardized [log n, log |V_B|, f composition distance] (all D1 records, 5 seeds, seed-and-
  pair bootstrap CI) gives a negative coefficient whose CI excludes 0. |V_B| -> "block size (count)"; distance ->
  "composition depth". Both, either or neither may be supported; collinearity is reported (VIF).
D2 intermediate information. Targets on non-edge vertex pairs inside the candidate's block: R_ij = rigidly linked
(exact oracle). Secondary: label from the candidate pair. Frozen features per layer (MPNN/GIN: [h_i+h_j, h_i*h_j]
per layer and all layers; pairstate: z_ij after rounds 1, 2, 4, 8 and the chosen count). Logistic probes fit ONLY on
70% of fresh shallow pairs (k = 2..4, by pair id); evaluated on held-out shallow and on deep (k = 6..12) by AUROC,
split by graph distance (2, 3, 4, 5+) and composition distance (0, 1, 2, 3+), all graphs and independent graphs
only. Structural baseline: same probe on [graph distance, common neighbours, deg_i, deg_j, n, |V_B|, block slack].
Label probe: shallow-fit probe on the head input applied to deep (pair accuracy), plus deep 5-fold CV (presence).
  Loss of information: deep R_ij AUROC (best layer) < 0.60, or within 0.03 of the structural baseline, AND deep-CV
  label probe within 0.05 of the model's own pair accuracy.
  Misuse of available information: deep-CV label probe >= model pair accuracy + 0.10. If additionally the
  shallow-fit probe fails on deep (< model + 0.05), the information is present but re-encoded with depth (not
  reusable); if the shallow-fit probe also succeeds, the head misreads it.
D3 one-step composition. Two circuits A (holds the candidate) and B, joined by a controlled boundary; a copy B' of
B's type hangs at one joint. Independent: delete an edge of B (2-sum boundary: dependency crosses). Redundant:
delete the matching edge of B' (1-sum boundary: it cannot). Same gates as D1. Splits built from independent seeds,
WL-disjoint from each other and from training files: train / val / test_id with A, B in {K4, W4, W5};
test_type: B in unseen circuits (random circuits extracted from Laman + edge, 5-8 vertices, not K4/wheels; K_{3,4});
test_size: B in {W7..W10} and random circuits with 9-12 vertices. Zero-shot: the 15 existing checkpoints. Trained:
mpnn and gin (Experiment 3 hyperparameters, final label only) and pairstate (Experiment 4 hyperparameters), 3 seeds,
40 epochs, best validation epoch, test sets evaluated once.
  Operation not reusable: unseen-type or unseen-size pair accuracy < test_id - 0.20, for zero-shot and trained.
  Operation learned: test_id >= 0.90 and unseen within 0.10 of test_id.
Decision mapping (one recommendation, or stop): size -> size-invariant aggregation experiment; block size (count)
-> exact-count architecture experiment; composition distance with information lost -> propagation-depth
experiment; information present but misread -> readout experiment; operation not reusable at one step -> one-step
operation learning before any multi-step reasoner. If no criterion is met consistently across models: stop.
The exponential-compounding (p^k) model is NOT assumed; it is tested only if D3 shows a reliable one-step
operation and D1 attributes the failure to composition distance.
Deviation (Dec 1, during D3 construction, before any evaluation): the only circuit on 5 vertices is W4 (a training
type), so the search for unseen 5-vertex circuits failed; test_type uses random non-wheel circuits with 6-8 vertices
(plus K_{3,4}). D1 built and gated: 6782 records, G1 6782/6782 (PyRigi 200/200), G3 3391/3391, G4 0.500,
0 training overlaps, block-count rule 1.000.
Deviation (Dec 1, after D3 training, before interpreting D3): d3_pairstate did not train (loss fixed at ln 2 from
epoch 1, all 3 seeds; lr 3e-4 and 3e-3 also flat). At initialization the candidate-pair state varies across D3
graphs by ~1e-4 (mean aggregation dilutes a one-edge difference; there are no easy examples in D3). It is an
optimization failure, excluded from the reusability verdict. Supplementary (labelled, not pre-registered):
d3_pairstate_ft, the same training initialized from pairstate_circ seed s (s = 0, 1, 2).

### Experiment 5 outcome (Dec 1; results/diag_d1.md, diag_d2.md, diag_d3.md, diag_mechanism.md, diag_block_pool.md)
D1 (pre-registered). Fresh deep twins reproduce v2 (pair acc at k = 12: exp3C 0.73, exp3D 0.71, pairstate 0.01).
Padding shallow twins with irrelevant 1-sum attachments (block unchanged, label provably unchanged) to the same n
is as bad or WORSE than depth: at n ~ 48, exp3C 0.13-0.46 and exp3D 0.36-0.53 (three families) vs deep 0.73 / 0.71;
drop ratio 1.9-3.0 (size criterion met in 3/3 families); pairstate ratio 0.48-0.55 (met in 2/3).
Regression B (all records): log n -0.71 [-0.81,-0.63] (exp3C), -0.56 (exp3D), -1.18 (pairstate); block size
+0.18 / +0.13 (larger block at fixed n is EASIER: less irrelevant structure) and -0.34 for pairstate; graph
distance of the decisive edge ~0. Regression A (independent records only; pre-registered): composition distance
CI < 0 only for exp3D (-0.16 [-0.28,-0.05]); block size CI < 0 only for pairstate (-0.88). Caveat found while
interpreting: A is restricted to one class, so class-bias drift confounds it (pairstate's log n is POSITIVE in A
because it predicts "independent" more often as n grows: padded n~48 neg 1.00 / pos 0.10). B is the cleaner test.
D2 (pre-registered). R_ij (rigid linkage inside the block, independent graphs, probes fit on shallow): MPNN/GIN
best layer 0.73 on deep vs structural baseline 0.71 (and 0.79-0.86 vs 0.81 on shallow): they never represent
pairwise linkage beyond simple structure. Pairstate: 0.99-1.00 on shallow, on deep decaying with composition
distance (0.89, 0.79, 0.68, 0.59 for cd 0-3+; confounded with deep graphs being larger). Label at the head input:
deep-CV probe 0.95 / 0.89 vs model 0.80 / 0.79 (present), shallow-fit probe 0.82 / 0.74 (does not transfer):
"misuse, re-encoded" criteria met for both. Pairstate 0.29 vs 0.18: criterion met literally (+0.11), but label
information is mostly absent; the "lost" criterion is missed only by its second clause (0.11 > 0.05).
D3 (pre-registered). Zero-shot test_id 0.99-1.00, test_type 0.86-0.88, test_size 0.66-0.79 -> "not reusable"
criterion met (size split). Trained one-step models transfer worse (test_size 0.49-0.54). d3_pairstate did not
train (see deviation); supplementary d3_pairstate_ft: 0.99 / 0.83 / 0.53. By size (diag_mechanism.md): unseen random
circuits with n <= 16 are solved zero-shot (0.98-1.00) and fall with n (n >= 23: 0.40-0.66), so the transfer drop is
mostly size; the exception is K_{3,4} (0.63-0.70 even at n <= 16; 28 pairs), a genuine type failure.
Post-hoc mechanism checks (not pre-registered; evaluation-time interventions, oracle never a model input):
exp3C: excluding padding from the whole-graph pool recovers padded pair acc 0.51 -> 0.86 (n~30: 0.96), while clean
candidate states with the padded pool stay at 0.52: the global sum pool is the main entry point. exp3D: neither
fix alone helps (0.55 / 0.56): padding corrupts node states through unnormalized local sum aggregation. pairstate:
normalizing by unpadded n 0.49 -> 0.55; removing padding from the sum but keeping 1/n 0.28: 1/n dilution is the
larger effect, contamination the smaller. Restricting the pool to the exact candidate block (upper bound) breaks
even shallow graphs (0.47 / 0.10): heads are calibrated on whole-graph pools (off-manifold; uninformative).
Mathematical reading: label = Laman count over the candidate's 2-connected block, invariant to 1-sums; every model
aggregates over the whole graph (sum pool, unnormalized sums, or 1/n mean), so representations are not 1-sum
invariant and structure that provably cannot matter shifts the decision. Composition depth adds little once n is
controlled (MPNN/GIN).
Attribution: size = YES (all three); composition depth = NO (exp3C), weak (exp3D, regression A only), NO
(pairstate); block size = NO (MPNN/GIN), YES (pairstate); information lost = NO (MPNN/GIN), substantively yes for
pairstate at distance (criterion missed narrowly); misuse = YES (MPNN/GIN: present at depth, decision direction
shifts with size); one-step operation = reusable across circuit types at in-range sizes except K_{3,4}; fails with size.
Recommendation (one experiment): 1-sum-invariant aggregation. Pre-register it separately before running.

### Correction to the Experiment 5 write-up (Dec 1, prompted by review)
The block-count rule ("redundant iff the candidate's 2-connected block has 2|V|-3 edges") is a property of the v2
construction, NOT a characterization of generic rigidity. Counterexample (verified with the oracle): K4 on
{0,1,2,3} plus the ear 2-4-5-3 (n = 6, m = 9 = 2n-3, 2-connected, rank 8): the block rule says (3,4) is
redundant, the oracle says independent. On records outside the v2 family mix (hard_eval, ood_suite, chains,
edge_medium) the rule is wrong on 405 of 3969 records with a common block. The sentence "Mathematical reading:
label = Laman count over the candidate's 2-connected block" above is withdrawn; the correct target is
rigidity-matroid closure. What IS general (proof sketch, and 4652/4652 records verified):
  Block localization lemma. Let G be simple, uv a non-edge. (i) The 2D generic rigidity matroid of a 1-sum is the
  direct sum of the parts' matroids (rank is additive), so every circuit lies in one block. (ii) If u, v share no
  block, uv is independent: a circuit C through uv would give C - uv = C1 U_c C2 split at a cut vertex c with C1, C2
  independent, so |E(C)| <= 2|V(C)| - 3 < 2|V(C)| - 2. (iii) If u, v share the block B, uv is redundant in G iff it is
  redundant in G[B] (the blocks of G + uv are B + uv and the unchanged others).
So exact block localization removes irrelevant 1-sum context without deciding rigidity inside the block.

### Block-count counterexamples (D4; Dec 1; results/diag_d4.md; evaluation only, prerequisite for Experiment 6)
diag_counterexamples.json: 453 pairs, each ONE base graph with two candidates in the same 2-connected block
(identical n, m, block, block slack, 7 shortcut features, degree profiles; one rigidly linked, one across a flexible
join). Families: body (circuit + Laman body, 2 bars; slack 0; 150), twin (two circuits, 2 bars; slack +1; 147),
ear (K4 + ear generalized; 6 only: degree-2 ear vertices rarely match a rigid candidate's profile), bodybar (four
Laman bodies, 8 bars, block 3-edge-connected; slack -1; 150). Gates: G1 906/906 (PyRigi 200/200), G3 453/453, G4 0.500,
0 training overlap, block-count rule 0.50 / pair 0.00. Sizes 10-34 vertices (inside the training range).
Structural references: all 453 pairs are 1-WL distinguishable (candidate marked). The theorem "an edge across a
2-edge cut whose sides have >= 2 vertices is independent" (same counting argument as the localization lemma)
solves body 0.95, twin 1.00, ear 1.00, bodybar 0.00 (by construction).
Result (pair accuracy, mean over 5 seeds): exp3C_mpnn 0.14 (body 0.13, bodybar 0.29, twin 0.00), exp3D_gin 0.16,
circ_mpnn 0.24, circ_gin 0.21, maskaug_mpnn 0.10: every 1-WL model calls nearly everything redundant
(independent-member accuracy 0.11-0.34) and gets K4 + ear wrong in 5/5 seeds. pairstate_circ 0.96 (body 0.96,
bodybar 0.92, twin 1.00, ear 1.00), K4 + ear correct in 5/5 seeds, 200 unmatched ear cases 1.00.
Reading: the strongest v2 models (exp3C, exp3D) learned a dense-block -> redundant heuristic that the v2 generator
rewards; they do not detect flexible joins even when 1-WL can tell the candidates apart. The pair-state model,
which failed v2 deep through size (1/n dilution, Experiment 5), detects flexibility inside blocks on graphs in its
size range, including 3-edge-connected body-bar joins that no 2-edge-cut rule decides. Learning to ignore
irrelevant context is not the same as learning rigidity; the two failures sit in different architectures.
Consequence for Experiment 6 (proposed, not yet pre-registered): arms A-D on the exp3C backbone test invariance
only; adding pair-state arms (exact block localization; padding augmentation) tests whether invariance plus pair
reasoning gives both. This is a new hypothesis (pair-state failure = size, not reasoning), so it is not a
continuation of the Experiment 4 tuning that the stopping rule ended.

## Experiment 6: invariance vs rigidity discrimination (pre-registered Dec 1, before any Experiment 6 training)
Question: can a model have BOTH strong rigidity discrimination (counterexamples) and robust size extrapolation?
So far they separate: MPNN/GIN extrapolate better on composed circuits but fail counterexamples (0.14-0.24 pair);
the pair-state model passes counterexamples (0.96, sizes 10-34) but fails size (1/n dilution).
All arms train on the same 19,980 graphs (exp3_C_train = mixed_masked_circ_train + auxiliary labels), 60 epochs,
batch 64, lr 1e-3, 5 seeds, best validation epoch on the arm's own validation split. Hyperparameters = baseline's.
  A   exp3C_mpnn (existing checkpoints; MPNN, sum readout, rigid-linkage auxiliary loss)        baseline
  A'  pairstate_circ (existing; pair-state, 8 rounds nominal, rounds 4-10 per batch)            baseline
  B   A + 1-sum padding augmentation (p = 0.5, U[4, 40] extra vertices, resampled each epoch)   control
  C   A + exact candidate-block localization (train and test)                                   negative control
  D   A + resistance-gated pool (gate = MLP of log effective resistances to u, v and R(u,v))    exploratory
  E   A' + exact candidate-block localization (train and test)                                  PRIMARY
  F   A' + 1-sum padding augmentation (same as B)                                               PRIMARY
Localization (src/localize.py) runs the network on G[B] for the block B containing u and v; if there is none the
prediction is "independent" by the localization lemma (that is a theorem applied outside the network, reported
as such; ~18% of training records, dropped from localized training). It injects a graph decomposition. E's
training is exactly the requested "pair-state trained on candidate blocks, no padding" control; the 2x2
(train full/block x test full/block) separates "smaller training graphs" from "localization at inference":
A' (full/full), A'-loc (full/block), E-full (block/full), E (block/block); same for A / C.
Implementation test (before results are read): for every D1 padded record and its unpadded source, the localized
inputs must be isomorphic with candidate marks preserved, and E's outputs must agree to 1e-5.
Evaluation sets (all used once; none used for selection): S = D1 padded shallow (n ~ 30-48, 3 padding families) and
1-sum metamorphic tests (rule_tests one_sum@8/@20); R = D4 (453 pairs) and D4L, a new larger counterexample suite
built before any Experiment 6 result is read: larger body / twin / bodybar graphs and two families never used
before (five-body body-bar with 11 bars; body-bar whose bodies are overbraced composed circuits), size bins
<= 34, 35-50, 51+ vertices; G = deep v2 (chain / tree pair), D1 deep, medium, chains, ood_chain, ood_large,
lattice, wheel/hinge. Pair-state rounds chosen per seed on the arm's validation split from {4,6,8,10,12,16}.
Criteria (per arm, mean over seeds; each reported separately, no aggregate score):
  S size invariance: padded D1 pair acc at n ~ 48 (mean of families) >= 0.90 and >= shallow - 0.05, and 1-sum@20
    violations <= 2%. For localized arms S holds by construction; their evidence is the implementation test.
  R rigidity discrimination: D4 pair acc >= 0.90, and D4L >= 0.85 in every size bin and on each new family.
  G general OOD: deep v2 chain and tree pair acc >= same-backbone baseline + 0.10 (A': 0.11 / 0.28; A: 0.77 / 0.88),
    and no drop > 0.05 vs the same-backbone baseline on medium, chains, ood_chain, lattice (ood_large reported).
Expected (written before results): E meets S by construction and keeps R on D4; its D4L large-size bins and
deep v2 are uncertain (dilution inside large blocks remains). F: partial S. C meets S but fails R (localization
does not supply the missing reasoning). B: partial S, fails R. D: unclear.
Explanation invariance (separate from faithfulness / validity, which are not measured here): edge-occlusion
attribution on 100 shallow D1 records and copies padded with ~20 vertices (original ids preserved): top-6 Jaccard on
original edges, and fraction of top-6 on attached edges. For localized arms attached edges get zero attribution by
construction; that is reported as design, not as evidence that a principle was learned.
Stopping rule: if no arm meets S and R (including the 51+ bin), the separation is the central result and no
further architectural modification is made in this experiment. Whatever passes, the claim is limited to the
tested families; "learned general rigidity" is not concluded from v2 or the counterexample suites.
Amendment (Dec 1, during training, before any Experiment 6 result was read): block-level leakage for localized
arms. Localization maps graphs that differ by 1-sum attachments to the same input, and 17,000 training records
localize to only 7133 distinct blocks. Block-level overlap with localized training inputs (WL hash, candidate
marked; results/check_block_overlap.md): D1 shallow 28.9%, D1 padded 29.7%, medium 42.7%; D1 deep, v2 deep, D4,
chains, ood_suite 0%. Graph-level overlap (all earlier gates) was 0, so this affects localized arms only.
Change: S is judged on the D1 pairs where NEITHER member's block occurs in training ("clean" subset), for every
arm (same subset for all arms); full-set values are also reported. medium is reported on full and clean subsets.
D4L is checked the same way once built. Also: localized MPNN (C) reached 1.000 validation accuracy; its validation
split shares blocks with training, so validation-based selection is optimistic for localized arms (test sets above
with 0% overlap are unaffected). The block-count rule scores 0.76 on localized validation records, so the model is
not merely counting.
D4L built (Dec 1, before any Experiment 6 result): diag_counterexamples_large.json, 404 pairs; G1 808/808 (PyRigi
200/200), G3 404/404, G4 0.500, 0 overlap with training or D4, block-count rule 0.50 / pair 0.00. Pairs per family
and size bin: body_L 35-50: 26, 51+: 3; twin_L 35-50: 50, 51+: 25; bodybar_L 35-50: 46, 51+: 28; bodybar5 (new)
<=34: 28, 35-50: 50, 51+: 28; circbar (new) <=34: 50, 35-50: 50, 51+: 20. Body-bar families require every cut between
bodies to cross >= 3 bars (no 2-edge cut with >= 2 vertices per side exists).

### Experiment 6 outcome (Dec 2; results/eval_experiment6.md, eval_e6_explanations.md, check_localization.md)
Implementation test passed on trained checkpoints (E and C, 5 seeds each): prediction agreement 1.0000, max logit
difference <= 2.5e-5 between padded graphs and their sources. D4L has 0% block overlap with training.
Pre-registered verdict: NO arm meets S and R. Per the stopping rule, the separation is the central result.
- F (pair-state + padding augmentation, PRIMARY) came closest; invariance was LEARNED, not imposed. S: clean padded
  n~48 0.90 vs clean shallow 0.97 (needed >= 0.92), 1-sum@20 3.7% (needed <= 2%): narrow miss. R: D4 0.98, D4L by
  size bin <= 34 0.94, 35-50 0.82, 51+ 0.66 (needed 0.85; new families: circbar 0.92-0.96, bodybar5 0.67-0.96). G:
  v2 tree 0.52 (+0.24 [0.12, 0.38] vs A'), v2 chain 0.10 (no gain), ood_large 0.50 (predicts independent on 98%;
  blocks average 34 vertices). Explanations: attribution mass on attached edges 0.07 (A' 0.19), top-6 Jaccard 0.40.
- E (pair-state + localization, PRIMARY) failed. S: clean padded 0.89 (invariant by construction, limited by its
  own small-graph accuracy 0.89); R: D4 0.84 (A' 0.96), D4L 0.58 / 0.16 / 0.01; v2 0.07 / 0.15. 2x2: localization
  at TEST time helps the original model (A'-loc: D4 0.98, clean padded 0.86, D4L 35-50 0.37), training on blocks
  HURTS (E vs A'-loc: v2 tree -0.19 [-0.32, -0.03], D4L 51+ -0.05). Likely cause, not tested: localized training
  drops the ~18% no-block examples and shifts the training distribution.
- C (MPNN + localization, negative control) behaved as predicted: S perfect (1.00) by construction, D4 0.13, D4L
  0.00-0.02 (no rigidity discrimination). Its v2 deep gain (0.92 / 0.96) is consistent with counting inside the
  block, which is exact on v2 and wrong on the counterexamples. Its wheel/hinge 1.00 (and A-loc 0.69) is the
  localization lemma, not learning: in the hinged graph the candidate's endpoints share no block.
- B (MPNN + padding augmentation): S improves (n~48 0.30 -> 0.86) but v2 deep collapses (0.77/0.88 -> 0.29/0.56),
  consistent with the v2 success of A depending on whole-graph aggregates that padding invalidates. R fails (D4
  0.13), although D4L body-bar families rise to 0.55-0.73.
- D (resistance gate, exploratory): partial S (0.51), R fails, v2 unchanged.
Reading. "Size" splits into two different problems. (1) Irrelevant context (1-sum attachments): solved exactly
by localization (A-loc, C, A'-loc) and largely learnable from data (F, B). (2) Growth of the relevant structure
(the candidate's block): unsolved. MPNN models handle large v2 blocks only by counting, which fails every
counterexample family; the pair-state model discriminates rigidity inside blocks up to ~30 vertices and degrades
as blocks grow (D4L 0.94 -> 0.82 -> 0.66; ood_large collapse). No model combines rigidity discrimination with
extrapolation in block size. Claims are limited to the tested families; no "general rigidity" claim is made.

## Experiment 7: mechanism, certificate bottleneck, research decision (pre-registered Dec 2, before any run)
No architecture search. Existing checkpoints for Task 1: exp3C_mpnn, exp3D_gin, pairstate_circ (A'), e6F_pairstate (F).

Task 1: mechanism. Matched interventions (labels re-verified by the oracle):
  I_dep  D4 pairs: same graph, the candidate changes; rigidity dependence flips, n, m, block, profiles fixed.
  I_ctx  1-sum padding with original ids preserved (+20, +40 vertices) on D4 and D1-shallow sources; label fixed.
  I_blk  growth INSIDE the candidate's block: t in {10, 20, 40} Henneberg-I vertices, each joined to two distinct
         block vertices. Exact: rank(E + wa + wb + X) = rank(E + X) + 2 for every X, so the label and every rigid-
         linkage relation among old vertices are unchanged; the block grows.
  Descriptive probes, per layer / round (MPNN/GIN: [h_i + h_j, h_i * h_j] per layer and all layers; pair-state:
  z_ij per round): R_ij (rigid linkage, non-edge pairs in the block), certificate membership (edge in the oracle
  certificate of a redundant candidate; edge features from the edge's endpoints), log n, log |block|, density m/n
  (ridge R^2 from mean-pooled states). Controls: untrained networks (same architecture, 5 seeds), shuffled-label
  probes, structural baseline [graph distance, common neighbours, degrees, n, block size, block slack, local edge
  connectivity capped at 4]. Transfer: leave-one-D4-family-out, D4 -> I_blk-grown, D4 -> D4L size bins.
  "Represents" = held-out AUROC >= structural baseline + 0.05 AND >= untrained + 0.05, shuffled within 0.45-0.55.
  Causal (activation interventions):
  (a) directional ablation at the head input: remove the R-probe direction (fit on the same feature space as the
      head's pair block) from the candidate's pair features; compare D4 pair accuracy with 10 random directions.
      "Uses" = drop >= 0.20 more than the random mean. Same for the log-n direction.
  (b) interchange patching under I_ctx / I_blk (ids preserved): pair-state, patch the old-vertex block of z from the
      source run into the modified run at round t and continue; MPNN, patch the pool / candidate terms. Restoration
      of the source prediction localizes where size information enters.
Task 2: certificate bottleneck (one prototype). Selector: MPNN edge scorer (hidden 64, 4 layers, candidate marks)
-> hard mask m_e = 1[s_e > 0] with straight-through gradient. Classifier: pair-state (hidden 32, rounds 4-10) on the
selected subgraph ONLY (vertices = endpoints of selected edges + candidate endpoints). Variants, 3 seeds, 40 epochs,
mixed_masked_circ_train, best validation epoch: BN-L label only (CE + 0.05 * mean sigmoid(s)); BN-C adds
1.0 * BCE(s_e, certificate membership) on redundant training examples (stored certificate = circuit minus candidate,
else one computed by oracle greedy pruning). No oracle output at inference.
Metrics (test sets: hard_eval test, D1 shallow, v2 deep, D4, D4L): accuracy / pair accuracy; for predicted-redundant
examples, uncorrected validity (candidate redundant in S alone, oracle) and minimality (|minimal certificate inside
S| / |S|; exact-minimal rate); selection recall (truth-redundant: S contains a certificate, independent of the
classifier); reasoning-from-evidence (classifier(S) == oracle(S)); faithfulness (pipeline on G restricted to S
reproduces prediction); necessity (prediction flips when S is deleted; oracle: label flips); invariance (S under
I_ctx padding: Jaccard on original edges and attached edges selected; under random relabeling). Independent
predictions: S reported, never read as proof of independence; their accuracy is reported separately.
Baselines: maskaug_mpnn (masked-trained) with EdgeGrad, GNNExplainer, PGExplainer, top-k at k = |oracle certificate|
and at the bottleneck's |S|, graded with the same oracle metrics on the same examples.
Task 3 decision mapping: stage 1 (cannot represent) if R is not decodable beyond controls; stage 2 (cannot use) if
decodable but ablation is inert or the head reads other directions; stage 3 (cannot select evidence) if selection
recall is low; stage 4 (cannot reason from evidence) if classifier(S) disagrees with oracle(S); stage 5 (does not
generalize with size) if a stage that holds at small size degrades under I_blk / larger D4L bins. Several may hold;
per model. No new architecture or supervision target until a stage is identified.
Pre-run decision (Dec 2, smoke tests only, before any full run): with random initialization the bottleneck did not
learn (constant output; a random half-graph gives the classifier no signal, the same start-up failure as pair-state in
D3). The selector's output bias is initialized to +3 (select every edge at the start), so training begins as plain
pair-state on whole graphs and the sparsity / certificate losses prune. Initialization only; no other change.
Certificate targets: 10,034 redundant training records, all verified valid and minimal.
Observation and supplementary runs (Dec 2, during training, before any test evaluation): BN-L (label only,
sparsity 0.05) collapsed to constant output in all 3 seeds (seed 0 after epoch 1 at val 0.79; seeds 1-2 from epoch 1),
while BN-C trains (epoch-1 val 0.82-0.89). To check that the collapse is not only the sparsity weight, supplementary
label-only runs with sparsity 0.01 and 0.002 (3 seeds each) are added; the sparsity level is chosen on validation
accuracy only ("BN-L sweep"). The pre-registered BN-L is still reported.
Audit (Dec 2, before any Experiment 7 result was read):
- LEAK FIXED in mech_probe.py: the "D4 -> blk40 / ctx40" transfer probes (rigid linkage, certificate membership, and
  the structural baseline) were fit on ALL D4 graphs and tested on grown / padded copies of the SAME graphs and pairs,
  so a probe could score by memorizing pairs. Now fit on the D4 training split and tested only on copies of held-out
  graphs. LOFO, D4L and D1 transfers already used disjoint graphs. The script was restarted; no output had been read.
- Both analysis scripts were thrashing (126 threads each on a loaded machine); restarted with 4 threads. No effect on
  results.
- Circular import (importing src.bottleneck before src.models failed) fixed with a local import; running jobs import
  src.models first and were unaffected; parameter names unchanged.
- New test: with the selection fixed, the bottleneck's output is unchanged when unselected edges are deleted and an
  isolated vertex is added (prediction depends only on S). 111 tests pass.
- Checked: the certificate training file equals the original except for cert_edges; no independent record carries a
  certificate; certificate targets are used only in the training loss (never at validation or test); hard_eval test
  has 0 graph overlap with training; D1 / D4 / D4L / v2 overlap gates were already 0. Certificate size used for the
  baselines' budget is an inclusion-minimal certificate from greedy pruning (labelled so), not necessarily the smallest.
- Interpretation note: in D4 the label is R_uv for the candidate, and the partner record's candidate can appear among
  probe pairs; both records of a pair always fall in the same split, so this is not a train/test leak.
Restart (Dec 2, 10:25, before any result was read): 9 bottleneck runs (e7bnC s1-2, e7bnL s1-2, sweep 0.01 s0-1, sweep 0.002 s0-2) restarted from scratch with 8 threads because CPU oversubscription had slowed them to ~20 min/epoch. Same seeds and settings; e7bnLs001_s2 (epoch 25) kept running.

## Discovery pipeline (pre-registered Dec 2, code built and smoke-tested on 60-graph subsets; no real results read)
Purpose: explain, not improve. Frozen checkpoints only: MPNN (exp3C), GIN (exp3D), recurrent MPNN, pair-state (A'),
pair-state + padding (F), MPNN + localization (C), certificate bottleneck (BN-C). No GraphTransformer exists in this
repo (none was trained). Code: analysis/ (pebble game validated against the oracle on 60 random graphs; tests).
Scope decision (deadline Dec 11): build and run A6, A3, A4 now. A1 / A2 / A5 extend Experiment 7 Task 1 (mech_probe,
mech_causal) rather than duplicating them; A7 is Experiment 7 Task 2. A8 (pebble-game alignment) and A9 (higher-order
WL frontier) deferred: A9's 1-WL part already exists (wheel/hinge proof, wl_collision_search.py).
Data: new sets each with a DISCOVERY seed (hypothesis generation) and a CONFIRM seed (held back; run only with
`run_analysis --confirm` after the discovery write-up is fixed). A6 witness sets: block size fixed (24/36/48), witness
(circuit) size small/medium/large; n, m and block size equal within a pair, degree profiles not matched. A4 surface:
matched counterexample pairs (degree rings 0-2) at block size 12-64 x attachment size 0-64 x topology path / tree /
cycle / dense. Every label checked by the oracle; 0 graph overlap with training.
Caveats fixed in advance: "witness size" is the smallest of 5 greedy minimal certificates, an upper bound on the
minimum (exact minimum is expensive); pebble work is averaged over 5 edge orders; witness quantities exist only for
redundant candidates, so redundant and independent records are analysed separately; across existing families witness
and block size are nearly collinear, which is why the controlled A6 sets exist.
Hypotheses and decision rules:
  H-A6 (witness complexity governs failure): supported if, for >= 2 of the 3 main architectures (MPNN, pair-state A',
    F), witness size or radius has held-out-family error AUROC >= log n + 0.05, AND in the controlled sets pair
    accuracy falls from small to large witness at fixed block size by >= 0.10 (mean over block sizes). Disconfirmed if
    log n or block size predicts errors as well (within 0.02) and the controlled drop is < 0.05.
  H-A3 (models learn cheap shortcuts): for a model, supported if a cheap-statistics surrogate reproduces its predictions
    (held-out fidelity) at least 0.10 better than the same surrogate reproduces the true label. "Rule changes with size":
    the root split of the n <= 34 and n > 34 trees uses different feature types (cheap vs rigidity).
  H-A4 (invariance and reasoning dissociate): supported if, for F, accuracy is stable along the attachment axis (drop
    <= 0.05 from a = 0 to 64 at fixed b) but falls along the block axis (>= 0.15 from b = 12 to 64 at a = 0); for MPNN
    the reverse pattern or both falling. I_context reported alongside.
Negative outcomes are reported with the same prominence.

## Discovery pipeline additions (pre-registered Dec 2, before ANY discovery result; separate from the section above)
Coverage check against Experiment 7 (to avoid duplication): causal patching under padding / block growth for MPNN, GIN,
A', F, the rigid-linkage (R_ij) probe + causal direction ablation, certificate-membership probes and bottleneck
selection invariance are already in Experiment 7 and are NOT repeated. Added only where Experiment 7 has a gap.
Statistics for everything below: clusters = base structures (pair / sequence / A4 base); bootstrap resamples clusters
and training seeds; Holm correction across the five primary tests (M1-M5) at alpha 0.05; VIFs reported for every
multivariable model; discovery and confirm splits share no graph (enforced in build_sets.py).

M1 Matroid consistency (decisive; matroid_sequences.py). Nested edge sequences, candidate fixed, exact transition k*.
  Hypothesis: a model that represents constraint redundancy respects closure monotonicity and switches at k*.
  Competing: (a) density / count heuristic -> premature "redundant" as edges accumulate, transition before k*,
  especially in circuit prefixes (redundant only at the last edge); (b) size-sensitive collapse -> late / no transition
  on larger n; (c) noisy reasoning -> non-monotone flips.
  Distinguishing: premature rate vs late rate vs violation rate per family; "jump at k*" rate.
  Primary test: per model, violation rate (cluster CI) and premature-minus-late difference on circuit prefixes.
  Cannot conclude: monotone outputs do not prove matroid reasoning (a monotone density rule is also monotone); only the
  transition location separates rules. Constructive Henneberg-I orders are a restricted graph class.
M2 Surrogate falsification (A3_falsify.py). Hypothesis: a cheap-statistics rule describes a model's decisions.
  Competing: the model computes something rigidity-specific that the cheap rule only approximates in-distribution.
  Distinguishing: on held-out records where the rule and the truth disagree, the model follows the rule (supports
  shortcut) or the truth (refutes it). Primary test: follows-rule > 0.5 with cluster CI excluding 0.5.
  Cannot conclude: following the rule is behavioural, not an internal mechanism; feature importances are not mechanisms.
M3 Witness confounds (A6_confounds.py + exact_witness.py). Hypothesis: certificate (witness) complexity explains
  errors beyond size. Competing: (architectural) witness radius beyond the receptive field; (distributional)
  neighbourhood novelty / n beyond training range; collinearity with block diameter.
  Distinguishing: unique held-out contribution of each group (drop-group AUROC loss, cluster CI); witness-only drop.
  Exact minimum witnesses on blocks <= 18 vertices measure the greedy estimate's bias (reported: exact-match rate, mean
  overestimate, rank correlation). Primary test: drop-witness CI excludes 0 for >= 2 of MPNN, A', F.
  Cannot conclude: unique predictive contribution is not causal; greedy witness is an upper bound; pebble work depends
  on edge order (averaged over 5 orders).
M4 Mechanistic localization of attachment failures (A4_drift.py; causal side = Experiment 7 patching).
  Hypothesis: for the MPNN, attachments corrupt the decision mainly through the global pool (readout / aggregation
  failure); for pair-state, they corrupt z_uv through 1/n-normalised messages (encoding failure); F reduces z_uv drift.
  Competing: corruption through local message passing into the candidate's own state.
  Distinguishing: final-stage drift of candidate features vs pool (MPNN), z_uv drift vs rounds (pair-state), and which
  drift predicts prediction flips (flip AUROC). Primary test: MPNN flip AUROC(pool) > AUROC(candidate pair) by >= 0.05.
  Cannot conclude: drift is descriptive; causal claims rest on Experiment 7's patching.
M5 Edge-independence state (state_probes.py). Hypothesis: pair-state represents whether an existing bar is independent
  (in no circuit), MPNN does not. Competing: the probe reads local structure (degrees, triangles, local surplus).
  Distinguishing: held-out and cross-family AUROC above the structural baseline AND the untrained network by >= 0.05.
  Primary test: pair-state (A') best layer on D4L >= baseline + 0.05. Cannot conclude: decodable is not used.
Confirmation (frozen now, applied only to the confirm splits after the discovery write-up is fixed): a discovery
finding is confirmed if the same direction holds on the confirm split with a cluster CI excluding the null, using
the identical script and settings (A6 controlled drop, A4 surface pattern, A4 drift flip AUROC). M1 is a single
pre-registered test with no discovery stage. Any hypothesis formed after reading discovery results goes in a new
section labelled "post-discovery", with its own confirmation criteria written before the confirm split is touched.
Dec 2 ~11:40: eval_bottleneck crashed in the baseline section (PyG: EdgeGrad masks stop reaching a model after GNNExplainer ran on it). Fixed with separate model copies per explainer; full evaluation re-run. No bottleneck numbers had been written or read.

### Experiment 7 outcome (Dec 2; results/mech_probe.md, mech_causal.md, eval_bottleneck.md, plus two supplements below)
Supplements, written after the main results were read (labelled; same checkpoints, no retraining, no new targets):
- results/eval_bottleneck_perclass.md (scripts/eval_bottleneck_perclass.py): accuracy on truth-independent records.
  Pre-registered ("their accuracy is reported separately") but omitted by eval_bottleneck.py. For an independent
  candidate oracle(S) = 0 for every S, so this is also reasoning-from-evidence on independents.
- results/mech_threshold.md (scripts/mech_threshold.py; POST-HOC, descriptive): AUROC of each model's own logit margin
  on D4 and its blk10/20/40 and ctx40 copies, to tell a threshold shift from a loss of ranking.
Task 1, descriptive ("represents" = AUROC >= structural baseline + 0.05 and >= untrained + 0.05, shuffled 0.45-0.55).
  Structural baseline R_ij: in-dist 0.96, LOFO 0.93, blk40 0.82, ctx40 0.95, v2type 0.74, D4L 0.79 / 0.77 / 0.78.
  MPNN, GIN (best = all layers): in-dist 0.95 / 0.95, LOFO 0.88 / 0.87, blk40 0.73 / 0.65, D4L 51+ 0.62 / 0.61. Above
  the untrained network in-distribution (MPNN 0.72, GIN 0.85) but never above the structural baseline: NOT represented
  beyond controls. Certificate membership 0.98 / 0.97 vs untrained 0.93 / 0.95 (no gain above +0.05 for GIN).
  Pair-state A' (chosen round): in-dist 1.00 (+0.04, the criterion is unattainable at a 0.96 baseline), LOFO 1.00
  (+0.07), blk40 0.89 (+0.07), v2type 0.97, D4L 0.99 / 0.87 / 0.68: represented, except at 51+ (below baseline) and
  under ctx40 (0.88 < 0.95). Pair-state F: 1.00, 1.00, blk40 0.99, ctx40 1.00, v2type 0.99, D4L 1.00 / 0.95 / 0.91:
  represented at every size. Deviation: shuffled-label AUROC for both pair-state models is 0.41-0.48 (chosen round
  0.43), slightly below the 0.45-0.55 band; read as probe variance on few graphs, not as signal (it is below chance).
  Size: log n is decodable from pooled states of every network, trained or untrained (R^2 >= 0.95); from the
  pair-state head input (z_uv) log n R^2 = 0.94 (A') / 0.88 (F) vs 0.98 untrained, i.e. size enters z_uv by
  construction (1/n mean messages), not by learning.
Task 1, causal.
  Directional ablation (D4 pair accuracy; "uses" = drop >= 0.20 beyond random): A' 0.96 -> 0.63 (random 0.96): USES.
  F 0.98 -> 0.92 (random 0.98): not met. MPNN 0.14 -> 0.14, GIN 0.16 -> 0.15: untestable (no behaviour to remove).
  log-n direction inert for all models on D4 (n is matched within D4 pairs, so this test cannot show size use) and on
  blk40 (A' 0.05 -> 0.03, F 0.88 -> 0.88).
  Patching under blk40 / ctx40: A' collapses to 0.05 on both; patching z_uv alone never restores (<= 0.30 at the last
  round); patching the whole old block restores only late (round 9: 0.73 / 0.68; round 11, seeds with >= 12 rounds:
  0.87 / 0.86). Growth corrupts A' through the block's pair states accumulating over rounds, not through z_uv or an
  early layer. F: 0.88 (blk40) / 0.95 (ctx40) unpatched; old-block patches at middle rounds LOWER accuracy (0.66-0.77,
  off-manifold mixing), round 9 restores 0.96. MPNN/GIN patch results move between 0.00 and 0.32 around a 0.14-0.16
  source accuracy: uninformative.
  Post-hoc (mech_threshold.md): A' margin AUROC 1.00 (none) -> 0.96 (blk10) -> 0.77 (blk20) -> 0.53 (blk40), predicting
  independent for 97% at blk40: the ranking is lost, not only the threshold. Yet a probe on A''s states still reads
  R_ij for the other block pairs on blk40 copies at 0.89. F: 1.00 -> 1.00 -> 0.99 -> 0.98 (accuracy 0.99 -> 0.94).
  MPNN / GIN 0.53-0.64 throughout.
Task 2 (BN-C = certificate-supervised; BN-L = label only; all oracle-graded, uncorrected).
  hard_eval test: BN-C accuracy 0.91 (acc|red 0.82, acc|ind 1.00), valid 0.86, exact minimal 0.84, minimality 0.93,
  selection recall 0.71, reasoning 0.89, faithful 0.88, necessity 0.91 (model = oracle), padding Jaccard 0.76 with
  0.01 of S on attached edges, relabel Jaccard 0.89, |S| 6.6 (0.97 x greedy certificate). Same-k baselines on the
  masked MPNN: EdgeGrad valid 0.54, GNNExplainer 0.03, PGExplainer 0.03. D1 shallow: BN-C 0.91, valid 0.88, exact
  minimal 0.95, relabel 1.00 (EdgeGrad 0.47, others 0.00).
  BN-L: collapse or near-collapse in every seed at 0.05; the validation-selected sweep (0.002) is bimodal across seeds
  (accuracy 0.83 ± 0.23) with exact minimal 0.00 everywhere and selection recall 0.00-0.54. Label-only training does
  not learn to select evidence.
  Where BN-C fails:
  - v2 deep (6+ components): accuracy 0.57 (acc|red 0.96, acc|ind 0.18), selection recall 0.15, valid 0.16: it says
    redundant almost always, without a certificate in S.
  - D4: accuracy 0.58, pair 0.26; selection recall 0.99, valid 0.99, but exact minimal 0.06 (|S| 20.5, about the
    candidate's block, which by the localization lemma is always sufficient); acc|ind 0.36 with |S| 23.7: on
    independent candidates the classifier says redundant from a subgraph that provably certifies nothing.
  - D4L: accuracy 0.47, pair 0.05; selection recall 0.86, valid 0.89, |S| 51; acc|ind 0.13.
Task 3 decision (pre-registered mapping, per model):
  MPNN (exp3C), GIN (exp3D): STAGE 1. Rigid linkage is not decodable beyond the structural baseline at any layer or
    transfer set, and the gap widens with size (blk40, D4L 51+). Stage 2 cannot be tested (no D4 behaviour).
  Pair-state A': stage 1 holds at small and medium size; stage 2 holds (ablation drop 0.33); FAILS AT STAGE 5 through
    stage 2: after in-block growth the pairwise representation is still decodable (0.89) but the decision's own
    ranking falls to chance (0.53), and only restoring the whole block's late-round states recovers it.
  Pair-state F: stages 1 and 5 for representation hold (decodable at every size); the pre-registered "uses" test is
    not met (drop 0.06), so by the mapping this is STAGE 2. The more likely reading (not proven) is a distributed code,
    since the decision ranking survives growth (margin AUROC 0.98 at blk40). Its remaining behavioural failure is
    the largest D4L bin (Experiment 6: pair accuracy 0.66 at 51+) while R stays decodable (0.91): stage 5 via use,
    milder than A'.
  BN-C: stage 3 holds with certificate supervision at small size and under counterexamples (selection recall 0.71-
    0.99), but selection degrades to the whole block (minimality 0.35-0.60 on D4 / D4L) and fails under deep
    composition (recall 0.15). STAGE 4 fails: the classifier on S says redundant for independent candidates
    (acc|ind 0.36 D4, 0.18 v2 deep, 0.13 D4L), and this worsens with size (stage 5).
  BN-L: STAGE 3 (label-only training does not find evidence).
  Overall: representing the dependency is not the bottleneck for the pair-state models; it is for message passing.
  For every model that represents it, the failure is in turning the representation, or selected evidence, into a
  correct decision as the relevant block grows (stages 2 and 4, each failing at stage 5). This is the same separation
  as Experiment 6 (irrelevant context handled, growth of the relevant block not), now located inside the models.
  Selecting evidence (stage 3) works only with certificate supervision; reducing it to block localization is
  sufficient for validity but not for minimality.
Limits: probes are linear and descriptive; ablation removes one direction (F's inert result cannot separate "unused"
from "distributed"); patching is intervention on in-distribution sources only; BN-C has 3 seeds and one architecture;
the threshold analysis is post-hoc. No new architecture or supervision target is proposed by this section.

### Discovery pipeline: discovery-stage outcome (fixed Dec 3, BEFORE the confirm split was run)
Results: results/discovery/*.md. Verdicts by the pre-registered rules; exploratory until confirmed.
- H-A6 (witness complexity governs failure): NOT supported by the rule. Observationally, witness size beats log n by
  >= 0.05 only for F (0.83 vs 0.67; radius 0.82); MPNN 0.42 vs 0.72, A' 0.84 vs 0.86. Controlled (block size fixed),
  large - small witness pair accuracy: F -0.81, A' -0.62, MPNN -0.13 (the drop half of the rule holds). Not
  disconfirmed (log n does not predict as well and the controlled drop is large). Greedy witness = exact minimum
  98.4%, rank correlation 0.991.
- M3 (unique witness contribution): NOT supported: drop-witness CI includes 0 for MPNN, A', F (VIF witness 5.3, log n 6.6).
  For MPNN / GIN / recurrent, block nullity predicts errors on independent candidates (AUROC 0.74-0.86, +0.31-0.46
  over log n): they err where the block is over-braced.
- H-A3 (cheap shortcuts): supported for MPNN (surrogate fidelity 0.84 vs truth 0.74, exactly +0.10), localized MPNN C
  (+0.15), recurrent MPNN (+0.13); not for GIN (+0.04), A' (+0.04), F (-0.02), BN-C (+0.06). "Rule changes with size"
  (root feature type differs, n <= 34 vs > 34): yes for A' (block dof -> n), F (block dof -> lam), BN-C (block slack
  -> block dof); no for MPNN, GIN, C, recurrent (block slack at both sizes). The truth's root is block dof at both.
- M2 (follows the rule where rule and truth disagree): supported only for BN-C (0.75 [0.74, 0.77]); all others follow
  the truth (0.63-0.80). Caveat: surrogates fit on n <= 34 reproduce MPNN / GIN / C / recurrent at chance on the test
  pool (fidelity 0.48-0.53), so the test is weak for them.
- H-A4 (invariance and reasoning dissociate, F): block axis supported (F at a = 0: 1.00 -> 0.00 from b = 12 to 64);
  attachment axis supported at b = 12 (1.00 -> 1.00) and b = 16 (0.99 -> 0.93, drop 0.06 just over 0.05) but not at
  b >= 24 (0.81 -> 0.27). Read: F's attachment invariance is conditional on a small block. MPNN fails both axes
  (0.00-0.13 everywhere); A' fails both.
- M4 (where attachments enter): MPNN supported (flip AUROC pool 0.70 vs candidate pair 0.59, +0.11); GIN +0.06;
  pair-state: z_uv drift predicts flips (A' 0.98, F 0.88) better than core-block drift (0.80 / 0.77); F drift 0.61 vs
  A' 1.04 at a = 64, flip rate 0.04 vs 0.24.
- M5 (pair-state represents edge independence, MPNN does not): REFUTED, reversed. D4L: MPNN 0.89, GIN 0.82 vs
  structural baseline 0.79; A' 0.77, F 0.80 (below baseline + 0.05).
- M1 (matroid consistency; single test, no discovery stage): circuit sequences, premature - late: MPNN +0.47, GIN
  +0.45 (density heuristic); A' -0.05, F -0.25 (late; size collapse); C perfect (the localization lemma decides
  circuit prefixes); BN-C highest violation rate 0.37. Over-braced: MPNN / GIN / recurrent premature 0.34-0.56,
  pair-states 0.00.
Confirmation (pre-registered): a6_confirm controlled drop, a4_confirm surface pattern, a4_confirm drift flip AUROC,
same scripts and settings. M1 / M2 / M3 / M5 have no confirm split and stay as reported.

## Representation geometry and matroid consistency, A10-A14 (pre-registered Dec 3, before any code or result)
Prompted by review. No training. Frozen checkpoints only. Data: discovery-side and Experiment 7 sets, plus a new
factorial set (seed 303). The held-back confirm splits (a6_confirm, a4_confirm) are NEVER read by A10-A14, and none of
their design or tuning looks at confirm results. Models: MPNN (exp3C), GIN (exp3D), pair-state A', pair-state F, plus
same-architecture untrained networks (5 seeds) as controls; A13 / A14 also use localized MPNN C and BN-C (behaviour only).
Representation per record: the head-space candidate vector (MPNN / GIN: [h_u + h_v, h_u * h_v] per layer and all layers;
pair-state: z_uv per round) and the mean-pooled state. All descriptive unless stated.

A10 RSA. Sets (<= 400 records each, D4 pairs kept whole): hard_eval test (small, mixed), D4 (counterexamples, n 10-34),
  ctx40 (D4 + 40 attached vertices), blk40 (D4 + 40 vertices grown in the block), D4L 51+ (large).
  D_neural(i, j) = 1 - cos(z_i, z_j). Mathematical RDMs: |d log n|, |d m| (edge count), |d m/n| (density), degree
  histogram L1, |d nullity|, |d dof|, |d block dof|, |d rigid components|, dependency label 1[y_i != y_j], |d witness|
  (redundant pairs only). Closure relations exist only within nested sequences, so they are tested in A12 / A13.
  Statistics: Spearman rho over upper triangles; partial rho controlling size + density + degree (rank residuals);
  matched rho over entries with |d log n| < 0.05 and |d m/n| < 0.05; Mantel permutation p (200 perms) for the label
  RDM; mean ± std over seeds; untrained-network rho as the floor.
  H-A10 (from the review): pair-state geometry follows rigidity on small graphs and reorganizes around simpler
  quantities as size grows. Supported for a model if partial rho(label) on D4 exceeds partial rho(label) on blk40 AND
  on D4L 51+ by >= 0.10, AND the largest structural rho (size / density / degree) on those sets is >= the label rho.
  Competing: (a) the geometry never followed rigidity (D4 partial label rho within 0.05 of untrained); (b) geometry is
  stable but the readout fails (label rho on blk40 / D4L within 0.05 of D4). MPNN / GIN expectation: structural rho >
  label rho on every set.
A11 CKA, A' vs F (same architecture). Linear CKA between round-t states of two runs on identical inputs. Primary unit:
  all pair states z_ij (i < j) of 60 graphs per input set; secondary: candidate z_uv only. Input sets: D4, ctx40,
  blk40. Rounds 1-10 for every run. Between-condition = 25 A' x F seed pairs; within = 10 A' pairs and 10 F pairs.
  Round t is "diverged" if the mean between-condition CKA(t, t) is below the smallest within-condition CKA(t, t).
  Decision: "early divergence" if diverged at any t <= 3; "late only" if not diverged at t <= 3 and diverged at some
  t >= 7; "none" otherwise. Reported per input set. Cannot conclude: similarity is not mechanism.
A12 trajectories under controlled edits (D4 / hard_eval sources; 40 trajectories per type; labels checked by oracle at
  every step). Types: T1 irrelevant attachment (one tree vertex per step at one original vertex, 40 steps, label fixed);
  T2 relevant growth (one Henneberg-I vertex in the block per step, 40 steps, label fixed); T3 independent edges added
  to truth-redundant records (oracle-checked independent edges, up to 10 steps, label fixed redundant by closure
  monotonicity); T4 circuit closing (discovery matroid sequences, families circuit and laman; label flips at k*);
  T5 certificate edges removed one at a time from truth-redundant records (up to 5 steps; label from the oracle).
  Directions fit on the D4 training split of head vectors: decision direction (logistic, label), density direction
  (ridge, m/n), size direction (ridge, log n); unit vectors. Per step: relative change ||z_t - z_{t-1}|| / ||z_0||
  and change of projection onto each direction, in units of the D4 class-mean separation along that direction.
  H-A12: (i) T4: the pair-state's decision projection jumps at k* (the change at k* exceeds the 90th percentile of
  the other steps' changes in >= 50% of sequences), MPNN's does not (rate lower by >= 0.20), and MPNN's decision
  projection crosses the class midpoint before k* (premature) more often than the pair-state's; (ii) T1 / T2 / T3:
  label-preserving edits move the decision projection; drift reported as cumulative change toward the wrong class at
  the last step; expectation: A' drifts on T1 and T2, F on T2 only; MPNN drifts with density on T3.
A13 matroid consistency (behaviour; models MPNN, GIN, A', F, C, BN-C).
  (1) closure monotonicity under additions: truth-redundant records (D4, hard_eval, D4L) predicted redundant; add
      k in {1, 2, 4, 8} random non-edges (truth stays redundant); flip rate to independent.
  (2) basis exchange: Laman graph B (n in {10, 20, 40}), random non-edge e (redundant: B spans). For f in B, f is
      redundant in B - f + e iff f is in the fundamental circuit C(e, B) (oracle). Accuracy for f in C and f not in C;
      consistency = agreement with C-membership among records where the model calls e redundant in B.
  (3) circuit elimination: circuits C1, C2 glued along a shared edge e; G = (C1 u C2) - e is a circuit (2-sum).
      Candidate f in C1 - e on G - f: redundant; candidate f on G - f - g, g in C2 - e: independent; candidate f in C1
      on C1 - f alone: redundant (single-circuit baseline). Elimination cost = baseline accuracy - 2-sum accuracy.
  (4) rank via a probe: ridge probe of dof = 2n - 3 - rank from the pooled state (fit on D4, D4L, hard_eval, D1, v2
      deep; held-out R^2 reported next to a structural-feature probe [n, m, degree statistics]). On matroid sequences:
      increment test = AUROC of -d(dof_pred) for whether the added edge is independent (the diagnostic test; a counting
      rule is monotone by construction, so monotonicity alone is not diagnostic); monotonicity violations (dof_pred
      rises by > 0.5); submodularity on triples (G, e1, e2): dof(G+e1) + dof(G+e2) <= dof(G) + dof(G+e1+e2) + 0.5.
      A probe whose held-out R^2 does not exceed the structural probe's is reported as a probe failure, not a model one.
      Rank increments for the classifier itself are the task; basis exchange and elimination are matroid-specific.
  Expectation committed: C is perfect on (3) because the localization lemma decides it. Nothing else is pre-committed
  for (1)-(4); this is a benchmark, reported per property.
A14 certificate x context factorial (new set, seed 303, oracle-checked; disjoint from training and all discovery
  sets by signature). A6 construction at fixed block size b in {24, 36, 48}, certificate small vs large, then one
  1-sum tree attachment at a random vertex of size a in {0, 16, 64}; 40 pairs per (b, certificate) cell, the same
  base pair under all three a. Models: MPNN, GIN, A', F, C, BN-C. Primary metric: margin AUROC (logit_red - logit_ind)
  per cell (not floored at 0 like pair accuracy); secondary: pair accuracy.
  H-A14: certificate size raises sensitivity to irrelevant context. Interaction = [AUROC(a=0) - AUROC(a=64)] at large
  certificate minus the same at small certificate, mean over b, cluster bootstrap over base pairs and seeds.
  Supported for F (primary model) if interaction >= 0.05 with 95% CI excluding 0. Reported for all models.

Claim wording for the paper (adopted Dec 3, from review; replaces stronger phrasings in earlier sections of this log):
  "MPNN has no rigidity representation" -> its rigidity probes do not outperform simple structural baselines.
  "pair-state learns the real rule" -> it learns and uses rigidity-related representations on the tested small graphs.
  "information is lost" -> the information is no longer recoverable from the tested logits or linear probes.
  "irrelevant context is solved" -> exact localization solves attachment invariance; learned invariance is conditional
  (A4: F holds only for small blocks).
  "certificate size drives failure" -> controlled sets show sensitivity to certificate size (no unique observational
  contribution).
  "decision trees reveal the learned rule" -> surrogates identify candidate rules consistent with model behaviour.

### A10-A14 outcome (Dec 3; results/discovery/A10_rsa.md, A11_cka.md, A12_trajectories.md, A13_matroid.md, A14_factorial.md)
Deviations: T3 trajectories have 1-3 steps, not up to 10 (D4 graphs have dof 1-3, so only 1-3 independent edges
exist); A14 overlap was checked against training and the discovery A6 set only (the confirm splits stay unread);
A12 "rel change", density and size drift for MPNN / GIN are not interpretable (standardization by near-zero D4
variances inflates them to 10^2-10^5); decision-direction metrics are unaffected and are the ones reported.
- A10 (partial label rho, decision layer; D4 -> blk40 -> D4L 51+): A' 0.84 -> 0.08 -> 0.04; F 0.85 -> 0.73 -> 0.44;
  MPNN 0.18 -> 0.05 -> 0.04; GIN 0.12 -> 0.01 -> 0.02; untrained ~0.00. Verdicts by the rule: MPNN, GIN "supported"
  (weak: their D4 alignment is small); A' "mixed": rigidity geometry collapses but structure does not take over
  (max structural rho 0.08 blk40, 0.19 D4L), i.e. disorganized rather than reorganized; F "mixed": graded loss.
  Untrained pair-state geometry follows size (rho log n 0.73); trained follows the label (0.84) and not size (0.05).
- A11: D4 inputs: no divergence at any round (all pair states, between 0.88-0.94 vs within 0.82-0.96). ctx40 and
  blk40: "early divergence" from round 2 (between 0.86 -> 0.70 and 0.79 -> 0.55 over rounds 2-10; within >= 0.80);
  candidate z_uv on blk40: "late only" (diverged from round 4). Padding training leaves the computation on ordinary
  graphs unchanged and changes how early rounds handle added vertices.
- A12 (i) supported. T4 circuit: decision projection jumps at k* in A' 0.83, F 0.88 vs MPNN 0.03, GIN 0.06; crosses
  to the redundant side before k*: MPNN 0.93, GIN 0.90 vs A' 0.14, F 0.10 (laman: jumps 0.91 / 0.97 vs 0.57 / 0.23;
  premature 0.01 / 0.03 vs 0.80 / 0.82). T5: jump at the label change A' 0.99, F 0.99, MPNN 0.37, GIN 0.18.
  (ii) label-preserving drift toward the wrong class (separations; share ending on the wrong side): T1 A' 0.52
  (0.57), F 0.11 (0.04), MPNN 0.14 (0.22); T2 A' 0.52 (0.57), F 0.17 (0.10), MPNN 0.25 (0.40); T3 MPNN 0.13 (0.16),
  GIN 0.13 (0.21), pair-states ~0.00. Matches the expectations (A' drifts on T1 and T2, F little, MPNN with density).
- A13: (1) closure monotonicity: all GNNs <= 0.04 flips (not diagnostic: a density rule is monotone); BN-C violates
  (0.16-0.53, rising with k). (2) basis exchange: pair-state consistency 0.98 at n = 10, predictions collapse to
  independent at n = 40 (acc f in C 0.00); MPNN at n = 10 calls 35% of f not in C redundant; BN-C most size-stable
  (0.73-0.80 at n = 40). (3) elimination, 12-vertex circuits: MPNN / GIN pass the 2-sum (0.99 / 0.89) but fail its
  independent control (0.55 / 0.47); pair-states pass the control (0.94 / 0.92) but fail the 2-sum (0.59 / 0.54;
  cost 0.31 / 0.46); C 0.96-1.00 (committed expectation met within 0.04). (4) rank probe: held-out R^2 0.52-0.77 vs
  structural 0.23; increment AUROC A' 0.79, F 0.79, MPNN 0.72, GIN 0.70 (structural 0.48); submodularity violations
  0.01-0.12. Probes beat the structural probe, so these are not probe failures.
- A14: H-A14 NOT supported for F: interaction +0.033 [-0.008, +0.071]. GIN +0.072 [+0.003, +0.146]; A' +0.109
  [-0.044, +0.251]; MPNN, BN-C negative; C 0 (exact). Main effect of certificate size replicates on fresh data for
  every model (F margin AUROC 1.00 in every small-certificate cell vs 0.65-0.81 large, at a = 0). Discrepancy: F is
  fully attachment-invariant here even at b = 24-48 (small certificate), unlike the A4 surface; the constructions
  differ, so "invariance conditional on small blocks" may instead be conditional on certificate size or construction.
Confirm split (run Dec 3 after the discovery verdicts were fixed): a6_confirm controlled drop F -0.83, A' -0.64,
  MPNN -0.07, GIN -0.26 (discovery -0.81, -0.62, -0.13, -0.32): CONFIRMED for the pair-state models. a4_confirm surface,
  F: block axis 1.00 -> 0.00 (a = 0), attachment axis b = 12 1.00 -> 1.00, b = 16 0.98 -> 0.81, b = 24 0.86 -> 0.40:
  same pattern as discovery, CONFIRMED (conditional invariance).
  a4_confirm drift: MPNN flip AUROC pool 0.65 vs candidate pair 0.55 (+0.10; discovery +0.11): CONFIRMED; GIN 0.57 vs
  0.51; A' z_uv 0.96 vs core block 0.79; F 0.88 vs 0.80, flip rate F 0.06 vs A' 0.27 (discovery 0.04 vs 0.24).
  All three pre-registered confirmation tests replicate.

## Experiment 8: mathematically motivated losses on F (pre-registered Dec 3, before any code or training)
Prompted by review, after A10-A14. Base: Experiment 6 F (pair-state, hidden 32, rounds 4-10 per batch, eval rounds
10, 60 epochs, lr 1e-3, batch 64, 1-sum padding augmentation p = 0.5 up to 40 vertices, best validation epoch).
Same architecture, data file (mixed_masked_circ_train; the _cert copy differs only by the cert_edges field), epochs,
optimizer and seeds 0-4 in every arm. No architecture change except arm C's extra linear head.
Arms:
  A  existing F checkpoints (e6F_pairstate_s0-4; identical code path, not retrained).
  B  F + certificate counterfactual loss. For each redundant training record with its verified minimal certificate C
     (10,034 certificates, all oracle-checked; C = circuit minus candidate): the certificate-only graph (vertices of C,
     relabelled) and C - {f} for one f drawn uniformly per epoch. By minimality, e is redundant on C and independent on
     C - {f} for every f, so no oracle call is needed. Loss: lambda * [softplus(m - s(C, e)) + softplus(m + s(C - f, e))],
     s = logit_red - logit_ind of the main head, m = 1, lambda = 1, averaged over these records.
  C  F + rank-increment subset supervision: a separate head (Linear-ReLU-Linear on the candidate pair state, like the
     main head) predicts d r(A, e) = r(A + e) - r(A) in {0, 1}, BCE, weight 1. A = random subsets of training graphs'
     edges (keep fraction uniform in [0.2, 1.0], all n vertices kept, so size and density vary); e = an edge of the
     graph not in A, or the candidate, or a random non-adjacent pair (half each); label by the exact oracle. A pool of
     2 x |redundant training records| subset examples per epoch, drawn from a precomputed oracle-labelled pool of 4 per
     record (all training records). Same number of extra examples per epoch as B (2 per redundant record).
     Rank increment equals edge independence, so any benefit must come from the subset supervision and the shared
     representation, not from the target's name.
  D  B + C, ONLY if B or C is "promising" (below) and the deadline allows (decided before any test-set evaluation of D).
  Not matched: A sees no extra examples; B's extra graphs are small (certificates, mean 8 edges, max 33 in training),
  C's are full-size subsets. B and C are matched in count. No training certificate is larger than 33 edges, so the
  large-certificate test cells (about 20-46 edges) are extrapolation in certificate size.
Selection: best validation epoch on the ordinary validation split, as in F. No test set is used for any choice.
Evaluation (new sets, seed 404, oracle-labelled, disjoint from training by signature; confirm splits not used):
  G-in  certificate grid, A6 construction (composed K4 / W4 / W5 chain core + Laman body; n, m and block size equal
        within a pair), block size b in {24, 36, 48} x certificate small / medium / large, 40 pairs per cell, no
        attachments.
  G-out the same grid with cores built from random non-K4 / non-wheel circuits (6-8 vertices each, chained by
        2-sums to the target size): a different circuit family under the same construction.
  Also: D4 (pair accuracy), hard_eval test (accuracy), D4L by size bin, ctx40 and blk40 (mech_sets), and certificate
  tests on truth-redundant G-out and D4L records: s(C) > 0 (sufficiency) and s(C - f) < 0 (necessity), C = greedy
  minimal certificate by the oracle, f random.
Primary metric: certificate degradation = pair accuracy(small) - pair accuracy(large), mean over b, on G-in; per arm,
  mean over 5 seeds; arm difference with 95% CI (bootstrap over base pairs within cells and over seeds).
Criteria (per arm vs A):
  1 degradation reduced by >= 0.10 on G-in, CI excluding 0;
  2 D4 pair accuracy within 0.03 of A and hard_eval accuracy within 0.02 of A;
  3 G-out degradation reduced by >= 0.05 (same direction) AND D4L 51+ pair accuracy not below A by more than 0.02;
  4 ctx40 pair accuracy within 0.05 of A (no oracle at inference);
  5 certificate sufficiency + necessity accuracy on G-out / D4L at least A's (reported; B is trained on this kind of
    input in-family, so only G-out / D4L count).
  "promising" = 1 and 2; "convincing" = 1-4 (5 reported). An improvement on G-in only is not algorithmic
  generalization. If neither B nor C is promising: more supervision of mathematical outcomes is insufficient for this
  architecture; no further loss variants in this project.
Caveat fixed in advance: certificate size co-varies with circuit topology, diameter and number of components; the
grids hold block size and family fixed, but certificate length itself is not claimed causal.
Amendment (Dec 3, before any Experiment 8 training): the pool as specified was 95% dr = 1 (61,714 vs 2,958), so the
rank head could be trivially accurate. Pool rebuilt class-balanced: up to 24 draws per training record (same
sampling of A and e), keeping at most 2 examples of each class; each epoch draws 2 x |redundant records| examples,
half dr = 0 and half dr = 1 (with replacement if a class is short). Nothing else changed.

### Experiment 8 outcome (Dec 4; results/eval_experiment8.md)
All 10 runs finished (B / C, 60 epochs, 5.6-7.3 h each). Validation (best epoch): A 0.991-0.997; B 0.953-0.997 (seed
0 peaked at epoch 14); C 0.997-0.999. Evaluation rounds 10 for all arms.
- A (existing F): G-in degradation +0.86 (small 0.99-1.00, large 0.09-0.24); G-out +0.88. Fourth independent set
  showing the certificate-size effect; it holds equally for non-K4 / non-wheel circuits.
- B (certificate counterfactual loss): criterion 1 met (G-in degradation reduced by +0.135 [+0.012, +0.255]), but
  criterion 2 fails: D4 pair accuracy 0.98 -> 0.73 (± 0.23), hard_eval -0.02; criterion 3 fails (G-out +0.09, D4L 51+
  0.66 -> 0.42); criterion 4 fails (ctx40 0.95 -> 0.79). Certificate sufficiency +0.05, necessity -0.03. Verdict:
  NEITHER. Descriptive per-seed check (post-hoc): the large-certificate gains come with losses on D4 (seed 3: large
  0.38, D4 0.52; seed 1: 0.24, 0.40); the one B seed that keeps D4 (seed 2: 0.98) has large-certificate accuracy 0.26,
  inside A's range (0.07-0.25). The reduction is partly a drop in small-certificate accuracy (b = 24: 0.99 -> 0.86).
  Read: a trade-off, not better reasoning.
- C (rank-increment head): no effect on any measure: G-in reduction +0.013 [-0.078, +0.102]; D4 -0.015; G-out +0.01;
  D4L 51+ +0.03; ctx40 +0.02; certificate tests +0.02 / +0.00. Verdict: NEITHER. The head learns its target (validation
  of the main task unchanged) without changing the main decision.
Pre-registered conclusion: neither arm is promising, so D is not run, and no further loss variants are tried in this
project. Supervising mathematical outcomes (certificate counterfactuals, rank increments) does not remove the
certificate-size failure of this architecture; the counterfactual loss moves accuracy between regimes rather than
extending reasoning to larger certificates.

## Experiment 9: frozen linear readout (Dec 4, written before generating data or scoring checkpoints)

Question: can an affine readout on the frozen Experiment 8 rank-supervised encoder turn its score ordering into
correct decisions on a circuit family held out from readout fitting and selection? Experiment 8 and the subsequent
diamond/wheel pilots motivate the hypothesis. Their data and scores are excluded from fitting and selection here.

- Fit on 96 fresh diamond-extension bases (seed 908101), select on 64 fresh wheel-extension bases (seed 908102),
  and test on 128 fresh bases with chained copies of the circuit obtained by deleting a two-edge matching from
  K4,4 (seed 908103). There are four records per base, the Cartesian product of extension placement (inside or
  outside the witness) and deletion type (breaks the candidate's dependency or leaves it redundant). All records
  have 32 vertices, 60 bars and one biconnected block. The four graphs must agree in full degree histogram, candidate
  endpoint degrees, common neighbors and distance. Replacement sites and deletion sites are separately matched by
  endpoint degree and distance to the candidate. Witness size grows exactly by 32, 36 and 36 bars, respectively.
  Node IDs are randomly permuted across bases with the same permutation for all four records within a base.
- Reject isomorphic parent or resulting graphs across splits and against available pre-existing datasets and the
  two pilot datasets (conservative unmarked WL-hash gate). Keep every eligible base in generator order until the
  fixed quota. Verify every base graph's independence, both candidate labels and both redundant witnesses with
  PyRigi, cross-check all labels by numerical rank and the project pebble game, and verify each witness plus its
  candidate is a circuit. An oracle disagreement stops the experiment. Report the number of attempts and audit
  coverage. This holds out a readout family and fresh inputs. Prior exposure of the frozen encoders to local motifs
  is possible. The existing D4 suite is a locked secondary guardrail on transfer to a different construction.
- Use all five validation-selected rank-supervised checkpoints (primary), and all five F checkpoints as a
  prespecified control. Freeze weights and use ten rounds with localization off. Model inputs contain the graph
  and marked candidate only. For each seed, standardize the 32 terminal pair-state coordinates using only fit data
  and fit one affine logistic classifier on both classes and placements using each penalty in {0.001, 0.01, 0.1, 1}.
  Choose one penalty per encoder across seeds on validation. Compare to the untouched classifier and its margin
  with one validation-selected shared threshold from {-6, -4, -2, -1, -0.5, 0, 0.5, 1, 2, 4, 6}.
  For both selections maximize mean long-witness pair accuracy subject to losses of at most 5 percentage points
  in short-witness pair accuracy and independent-candidate accuracy in each placement, against the untouched head.
  When no setting qualifies, minimize summed excess over those three allowances, then maximize long-witness pair
  accuracy. For ties choose the stronger penalty or threshold closest to zero (then lower threshold). Hold all
  settings and test metrics fixed before producing any test predictions. Do not refit on validation or test data.
- Primary success requires a gain of at least 10 percentage points over the untouched rank-supervised classifier
  in long-witness pair accuracy and a paired 95% bootstrap CI excluding zero (resample bases and encoder seeds).
  The three validation protections and D4 pair accuracy must each stay within 5 points of the untouched checkpoint
  on the evaluated sets. Report both members' accuracy, pair accuracy, and within-pair score ordering by placement.
  Compare with threshold calibration to assess whether a new readout adds value beyond a bias shift. Report the
  F control and explanation metrics descriptively. A shortcut-only classifier using the matched scalar and
  degree-profile features is limited to zero pair accuracy. Verify this by checking the inputs and the matched
  features directly, without fitting a classifier on test examples.
- Explanation diagnostic on the first 24 held-out bases fixed in generation order. For each redundant graph,
  evaluate all single-edge deletions with the original and selected readout on the same frozen rank-supervised
  encoder. Report AUC for pivotal edges and complete circuit-witness recovery at the true witness size, giving ties
  credit only when every tie-break recovers the witness. Verify every pivotal label with the pebble game. The
  oracle-sized budget is used for evaluation only. Include all redundant examples in this diagnostic regardless
  of prediction correctness.

## Matched truss test (written Dec 7, before any model is run on these files)
Evaluation only, frozen checkpoints, no fitting or selection. Data: Elijah's branch elijah/truss-benchmark at commit
5b3a83e, cross_panel_eval_matched.json (80 records, 40 pairs; primary) and panel_eval_matched.json (30 records, 15 pairs;
secondary, because a local K4 rule already scores 100% on it). Each pair shares a truss and all seven simple features.
Models (5 seeds each): maskaug_mpnn, maskaug_gin, exp3C_mpnn, exp3D_gin, e6C_mpnn (localized), pairstate_circ (A'),
e6F_pairstate (F, 10 rounds). Labels re-checked with the oracle; WL-hash overlap with training reported.
Report: pair accuracy with a 95% CI (bootstrap over pairs and seeds), accuracy on redundant and on independent bars,
and ordering within pairs. Expectation: F and A' beat every message-passing model on cross-panel pair accuracy, because
the trusses are small (10-18 joints). Falsified if any message-passing model is at or above F. With 40 pairs, differences
under about 0.15 are not interpreted.

### Matched truss test outcome (Dec 7; results/eval_truss_matched.md)
0 label disagreements, 0 training overlap. Cross-panel pair accuracy: A' 0.98 [0.94, 1.00], F 0.96 [0.86, 1.00]; best
message-passing model exp3C 0.91 [0.82, 0.97], then GIN exp3D 0.85, masked MPNN 0.85, localized MPNN 0.81, masked GIN
0.73. Expectation met nominally, but F minus exp3C is 0.05, under the 0.15 set in advance, so no ranking is claimed.
Every model ranks the pair correctly 0.98-1.00. Panel set (15 pairs): pair-states 1.00, message passing 0.63-0.97.
These trusses are small (10-18 joints) and mostly have proofs inside the training range.

### Experiment 9 outcome (run Dec 4, written Dec 7; results/frozen_readout/report.json)
Integrity re-checked Dec 7 before this was written: all 30 locked files and the test manifest match their hashes.
Rank-supervised encoder, held-out circuit family, 128 bases. Long-witness pair accuracy: original head 0.01, shifted
threshold 0.04, new linear readout 0.16 (gain +0.152 [+0.075, +0.230] over the original; +0.120 [+0.058, +0.183] over the
threshold). The gain condition is met, but the guardrails fail: short-witness pairs -0.05, short-witness independent
accuracy -0.14, D4 pairs 0.97 -> 0.79. VERDICT: criteria NOT met. F control: the same pattern (+0.119, D4 0.98 -> 0.88).
Ordering within long-witness pairs was already 0.83 (F 0.72) while redundant accuracy was 0.01 (F 0.04): the score
carries some signal that the decision does not use. Complete witness recovery on long cases by edge deletion: 0.00-0.01.

### Experiment 10 outcome (run Dec 4, written Dec 7; results/proof_recognition/; protocol in protocol.txt)
Data, protocol and script match the manifest hashes. Frozen checkpoints; 1,440 verified records; two-edge swaps that keep
every joint's degree, the bar count and (equal-rank regimes) the base rank. Ordering / both right, at 16, 32, 48 joints:
- equal rank (primary): F 0.94, 0.50, 0.45 / 0.67, 0.03, 0.00; rank-supervised F 0.98, 0.53, 0.52 / 0.85, 0.02, 0.01;
  MPNN (exp3C) 1.00, 0.98, 0.99 / 0.96, 0.72, 0.55. Repeatedly pruning degree-2 joints solves this regime exactly, so the
  MPNN's success does not show proof-following.
- equal rank with minimum degree 3 (pruning does nothing): F 1.00, 0.66, 0.58 / 0.91, 0.03, 0.02; MPNN 1.00, 0.95, 0.88 /
  0.88, 0.30, 0.19.
- spanning witness (rank not matched): every model orders near chance at 32 and 48 joints (0.45-0.58).
Reading: the pair-state advantage on D4 does not carry over to these edits beyond 16 joints, where the MPNN is better. No
architecture dominates. "The MPNN only counts bars" is withdrawn: with counts and degrees fixed it still ranks pairs.

### Errors by class as proofs lengthen (post-hoc, Dec 6-7; results/proof_length_range.md)
Found while reading a6_confirm, then checked on a6_discovery and the two Experiment 8 grids; not pre-registered.
At 24 joints, short -> long proofs (median 5 -> 37 bars; 9 -> 37 in G-out), redundant right / independent right:
F 1.00 / 0.94-0.99 -> 0.24-0.30 / 0.94-0.97; MPNN 0.73-0.90 / 0.66-0.91 -> 0.91-0.97 / 0.18-0.26, in all four sets. F still ranks
the redundant member higher in 0.93-0.96 of these pairs. At 36 and 48 joints F's ordering on long proofs falls to
0.57-0.80, and the MPNN calls short-proof redundant bars independent (0.08-0.29 right), so its bias depends on size as well.
Limit: the longest training proof has 33 bars and only 4.5% have 20 or more, so length and novelty are confounded. The
pairs match joints and bars but not degree profiles. Earlier wording that the model "cannot check long proofs", or that
the architecture cannot reuse a dependency operation, is withdrawn.

### Circuit closing split by size (post-hoc, Dec 9; from the discovery matroid-sequence logits)
The pooled M1 result (MPNN premature 0.48) comes entirely from the 20-joint circuits. At 10 joints neither network passes 0.5
before closure in any sequence, and both reach 1.00 at closure. At 20 joints the MPNN passes 0.5 early in 0.975 of sequences
(mean P(redundant) 0.60-0.78 over the last 8 steps), and F reaches only 0.30 at closure. Same direction as the opposite failures.
