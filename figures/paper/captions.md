# Paper figures and draft captions (Dec 9)

Main text: Figures 1-4, plus Table 1 (symmetry) and Table 2 (accuracy vs reliance on the proof) from the outline.
Appendix: A1-A5. The GIFs are for the talk and the README, not the PDF. Numbers in the captions come from the files named
in each figure's footnote. In LaTeX, drop the in-image titles; the caption does that job.

## Main text

**Figure 1** (`fig_symmetry`). *With mirror-image proofs, no single explanation is both symmetric and minimal.* Either of
two mirror-image groups of five bars holds the dashed bar in place. One group is minimal but not symmetric; both together
are symmetric but not minimal; splitting tied scores proves nothing. On 60 symmetric graphs, single explanations from a
masked-trained MPNN are faithful and valid proofs in 0-1.7% of cases; reporting the set of proofs gives 100%. The exact
checker builds that set, so it is valid by construction.

**Figure 2** (`fig_shortcut_vs_reasoning`). *Benchmark rank does not predict rigidity discrimination.* Pair accuracy on
deep composed circuits and on same-graph counterexamples (one graph, two candidate bars with opposite answers and matched
counts and degrees). The message-passing models that lead the benchmark (77-92%) score 13-14% on the counterexamples; the
pair-state models show the reverse (10-11% vs 96-98%). 5 seeds.

**Figure 3** (`fig_opposite_failures`), **lead result.** *On the same graphs, the two networks fail in opposite directions
as the proof gets longer.* Graphs fixed at 24 joints (held-back split, 40 pairs per point, 5 seeds). As the median proof
grows from 5 to 37 bars, the pair-state model gets only 30% of redundant bars right but still gets 96% of independent bars
right. The MPNN does the reverse: 96% of redundant bars right, only 18% of independent ones. The pair-state model still
ranks the redundant graph higher in 96% of pairs. The same pattern appears on three other graph sets. Post-hoc analysis;
the longest training proof has 33 bars, so proof length is confounded with being unlike the training proofs.

**Figure 4** (`failure_growth`). *Irrelevant growth and relevant growth are different problems.* Held-back data. (1)
Bars hung off one joint of a 12-joint block: padding training keeps the pair-state model at 100%, while the original
model falls to 0%. (2) The block itself grows from 12 to 64 joints: both pair-state models collapse. (3) Fixed block
size, longer certificate: 99% to 17%. The MPNN is near 0 in panels 1-2 because these are same-graph counterexamples.

## Appendix

**A1** (`fig_circuit_closing`). Bars of a circuit added one at a time. On 10-joint circuits both networks switch exactly
when the circuit closes. On 20-joint circuits the MPNN passes 50% before closure in 98% of sequences, and the pair-state
model reaches only 30% even after closure: the opposite failures of Figure 3, seen step by step.

**A2** (`fig_knows_vs_decides`). As the relevant block grows by 40 joints, the original pair-state model's decision
ranking falls to 0.53, while a linear probe still reads rigid linkage at 0.89; simple graph features give 0.82.

**A3** (`fig_explanations`). A model trained to show its proof gives valid proofs in 86% of cases on held-out graphs
(post-hoc explainers 3-54% at the same size). On counterexamples its valid evidence is almost never minimal (2-6%), and it
gets independent bars right only 13-36% of the time.

**A4** (`fig_training_signals`). Certificate-counterfactual and rank-increment losses did not fix long proofs; the
certificate loss traded accuracy elsewhere (counterexamples 98% to 73%).

**A5** (`../fig6_wl_family`). A proved limit: 1-WL networks cannot separate a wheel from two wheels hinged at a hub, at
any size.

## GIFs (`figures/gifs/`)

| File | Shows | Data |
|---|---|---|
| gif_symmetry.gif | two mirror proofs, their symmetric union, a tie-split selection that proves nothing, then the set | exact checker |
| gif_proof_length.gif | the dashed bar moves farther away in one frame; its exact proof grows; measured class accuracies appear | proof_length_range.json |
| gif_circuit_closing.gif | a typical 20-joint circuit assembled bar by bar, with each network's live probability | cached model outputs, 5 seeds |
| gif_clutter.gif | bars hung off one joint of a typical counterexample; original vs padding-trained pair-state | model outputs, 5 seeds |

"Typical" means the example closest to the average over all 40, not the most dramatic one. Regenerate with
`python scripts/make_gifs.py` (or `--only symmetry proof_length circuit_closing clutter`).
