# Report outline (draft 2, Dec 7; report due Fri Dec 11; about 2,500 words / 5 pages)

**Working title:** Opposite Ways to Be Wrong: Auditing Graph Neural Networks Against Exact Rigidity Proofs

**The question (from our proposal):** can enforcing graph symmetry make GNN explanations match the true rigidity
dependency without losing faithfulness to the model?

**The lead finding:** on the same graphs, two architectures with near-perfect in-distribution accuracy fail in *opposite*
directions as the proof gets longer. The pair-state model stops seeing the proof and answers "independent"; the message-passing
model answers "redundant" even when no proof exists.

**How we get there.**
1. The proposal's question first: with mirror-image proofs no single explanation is both symmetric and minimal, so the
   right object is a *set* of proofs.
2. Checking explanations against exact proofs then exposed the models: near-perfect accuracy hid decisions that did not
   rest on a proof.
3. Removing the shortcuts flips the ranking of models, and lengthening the proof shows the opposite failures.

**Why this is interesting:** explanation papers usually have no ground truth. Rigidity has an exact one, so we can ask
separately "is this what the model used?" (faithful) and "is this actually a proof?" (valid).

---

## 1. Motivation and background (about 450 words, 1 page)
- Hook: a bridge inspector asks whether a new bar adds stiffness. A model says "redundant" and highlights some bars.
  Are those bars a proof?
- Rigidity in four sentences: joints, bars, redundant vs independent, rigidity circuit. Certificate = the circuit minus
  the proposed bar; remove any bar of it and the proof fails.
- The asymmetry that drives the paper: a redundant bar has a small checkable proof; for an independent bar, no subset
  of bars is a proof. Failing to find a proof does not show that none exists.
- Two words used throughout: **faithful** (the model keeps its answer on the highlighted bars alone) and **valid** (the
  exact checker says those bars prove it).
- **Figure 1:** `figures/paper/fig_symmetry`: the task, a certificate, and two mirror-image proofs.

## 2. Methods (about 600 words, 1-1.5 pages)
| What | Choice | Why |
|---|---|---|
| Exact checker | rank of the rigidity matrix at random positions | 0 mismatches with PyRigi's pebble game on 160 graphs up to 100 joints |
| Models | feature baseline, GCN, MPNN, GIN, DS-GIN, then a pair-state (2-FWL-style) model | a ladder of expressive power; pair-state was added when the ladder failed |
| Explainers | GNNExplainer, PGExplainer, EdgeGrad; raw, orbit-averaged, whole-orbit selection | the proposal's three conditions |
| Training changes | larger and harder graphs; then oracle-labelled masked subgraphs; then irrelevant attachments | each targets a measured failure |

- Theoretical justification (two short results, one paragraph each):
  - **Symmetry vs minimality.** If a symmetry that fixes the proposed bar moves certificate C to a different C', any
    symmetric selection containing C also contains bars outside C, so it is not minimal. If the base graph has no spare
    bars, the circuit is unique and is a union of orbits (checked: 100%).
  - **Block localization lemma.** Only the 2-connected block containing both endpoints can matter (checked on
    4,652/4,652 records). Everything hanging off a cut vertex can be deleted exactly.
- Empirical justification: from Nov 23 on, hypotheses and pass/fail rules were written before the main runs, choices
  were made on validation data, and the main late findings were repeated on a held-back split. Later checks are labelled.
- Rejected, one line each: deeper recurrence, other readouts, rigid-component supervision, certificate and
  rank losses. Each moved the failure or did nothing.

## 3. Datasets (about 250 words, 2 paragraphs)
- Training: 19,980 generated graphs including validation and test, 6-31 joints (95% of training graphs have at most 20).
  Longest training proof: 33 bars; 95% have at most 19.
- Tests, each built to remove one excuse:
  - hard families (decoy, several proofs, symmetric), where counts and simple features score 50%;
  - composed circuits, where degree profiles are also matched. Version 1 leaked a degree shortcut (0.69), so we rebuilt
    it. Say so: it shows the care taken;
  - **same-graph counterexamples:** 453 pairs, one graph with two proposed bars and opposite answers;
  - fixed-size graphs with short, medium or long proofs, with a held-back confirmation split.
- Elijah: Laman chains, feature-matched pairs, and the truss benchmark (cross-panel matched set: 80 examples; the
  simple-feature and K4 rules both score 50%). Our frozen models transfer to it without truss
  training: pair-state 96-98% of pairs fully right, best message-passing model 91% (40 pairs, so no ranking is claimed).
- With more time: larger real structures with measured geometry, and 3D rigidity, where no such simple theory exists.

## 4. Results (about 850 words, 1.5-2 pages)

### 4.1 Symmetry: the proposal's question, answered
**Table 1**, masked-trained MPNN on the symmetric family (accuracy 100%): % of explanations that are faithful and valid
proofs. The budget is the proof's own size; whole orbits may add a bar.

| | raw | orbit-averaged | whole-orbit | set of certificates |
|---|---|---|---|---|
| GNNExplainer | 0 | 0 | 0 | 100 |
| PGExplainer | 0 | 0 | 0 | 100 |
| EdgeGrad | 0 | 0 | 1.7 | 100 |

- The last column uses the exact checker, and a random ranking also reaches 100%. Validity comes from the checker, not
  the explainer. The explainer's contribution is search: EdgeGrad needs 153 checker calls vs 184 for random order.
- On graphs with a unique circuit, whole-orbit selection removes orbit splitting (GNNExplainer 56-75% to 0%, by
  construction) but changes circuit precision by at most about 0.05.

### 4.2 Accurate is not the same as relying on the proof
- After training on harder graphs GIN is about 100% accurate on the decoy family, yet shown only the true certificate
  it keeps its answer 21% of the time.
- Training on masked subgraphs raises that to 99%, and drives MPNN's "faithful but proves nothing" rate on random
  subsets from 40% (original training) to 0%.

### 4.3 Remove the shortcuts and the ranking of models flips
**Figure 2** (`figures/paper/fig_shortcut_vs_reasoning`):

| pairs fully correct | deep composed circuits | same-graph counterexamples |
|---|---|---|
| MPNN | 77% | 14% |
| MPNN + exact localization | 92% | 13% |
| pair-state | 11% | 96% |
| pair-state + attachment training (F) | 10% | 98% |

- "Bigger" is two problems. Irrelevant attachments: exact localization removes them. Growth of the part that matters: F
  falls 94% to 82% to 66% as counterexamples grow.

### 4.4 The lead result: opposite failures on the same graphs
**Figure 3** (`figures/paper/fig_opposite_failures`), 24 joints, held-back split:

| proof length (median bars) | F: redundant / independent right | MPNN: redundant / independent right |
|---|---|---|
| 5 | 100% / 99% | 82% / 82% |
| 21 | 97% / 82% | 99% / 46% |
| 37 (longest in training: 33) | **30%** / 96% | 96% / **18%** |

- The same pattern appears at 24 joints on four graph sets, one built from different circuit types.
- F still ranks the redundant graph higher in 96% of the longest-proof pairs. At this size much of its failure is where the
  decision line sits; at 36 and 48 joints the ranking itself fades (80%, 67%).
- Interpretation to offer, marked as ours: F acts as if not finding a proof means there is none. The MPNN acts as if
  dense structure were a proof. Accuracy alone hides this, because averaging the two classes makes both look like a drop.
- The strictest control (Experiment 10: degrees, bar count and rank matched) keeps us honest. F ranks pairs at 94% at 16
  joints and at chance at 32 and 48; MPNN ranks them at 98-100%, though a simple pruning rule also solves that set.
  **Neither architecture dominates.**
- State plainly: this analysis is post-hoc, and proof length is confounded with being unlike the training proofs.

### 4.5 What did not fix it (one paragraph)
- Certificate loss: proof-length gap shrinks 0.14, but counterexamples fall 98% to 73%.
- Rank-increment head: no effect. New linear readout on a frozen encoder (Experiment 9): long-proof pairs 1% to 16%,
  counterexamples 97% to 79%; fails its preset rule.

## 5. Conclusions (about 200 words) and how well each is supported
| Conclusion | Support |
|---|---|
| The two architectures fail in opposite directions as proofs lengthen | four graph sets at 24 joints, 5 seeds; post-hoc, and the longest proofs exceed training length |
| With mirror-image proofs, no single explanation is both symmetric and minimal; report a set | proved, and measured on 60 redundant symmetric graphs x 5 seeds |
| High accuracy can hide decisions that do not rest on a proof | measured by exact checker, 5 seeds; fixed by masked training on tested families |
| Benchmark rank does not predict rigidity discrimination | large effect, 5 seeds, one counterexample suite plus a larger one |
| *Not claimed:* the pair-state model learned rigidity; proof length is the cause; GNNs cannot do this in principle | |

Closing line: *an explanation can be faithful to a model that is wrong about why; only a domain with exact proofs lets you
see the difference.*

## 6. Future work: what a publishable paper needs (about 150 words)
1. **Separate length from novelty:** train with long proofs held at small graph size, then test beyond them. This is the
   missing experiment: our data cannot tell "cannot follow long proofs" from "never saw proofs this long".
2. **GNN proposes, exact checker decides.** Correctness then comes from the checker, so the GNN must earn its place by
   finding proofs faster or smaller than the pebble game alone.
3. Other domains with exact certificates, to show the audit is general.
4. Code is on GitHub; generated data is not, so release the files or the seeds.

---

## Done before writing (Dec 7)
Figures corrected; Experiments 9 and 10 have written outcomes and are committed; the matched truss test was registered
and run. **Still to do:** check each citation against the paper itself (Laman; pebble game; GNNExplainer; PGExplainer; GIN;
2-FWL-style networks; biconnectivity and GNN expressivity).

## Source for every number
| Section | File |
|---|---|
| 2, 3 | notes/edge_task_design.md (validity audit), notes/preregistration.md (lemma, v1 to v2), results/proof_length_range.md |
| 4.1 | results/oracle_maskaug_features.md (symmetric family), results/tables.md (sections 4-5) |
| 4.2 | results/comparison.md |
| 4.3 | results/eval_experiment6.md, results/diag_d4.md |
| 4.4 | results/proof_length_range.md, results/diag_d4.md, results/proof_recognition/report.json and peeling_baseline.json |
| 3 (trusses) | results/eval_truss_matched.md |
| 4.5 | results/eval_experiment8.md, results/frozen_readout/report.json |
