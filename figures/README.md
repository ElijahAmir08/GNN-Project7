# Figure index

Status of every figure and visualization in the repository (updated Dec 4). **Current** = use in the paper or a
presentation; **early** = valid for what it measured but predates the controlled benchmarks; **diagnostic** = an
analysis plot, kept for the record. Older and diagnostic PNGs carry a coloured status banner
(`scripts/stamp_figure_status.py`); regenerating them from their script removes the banner, so re-run the stamper.

## Current: start here

| Figure | Takeaway | Made by |
|---|---|---|
| [presentation_main.png](presentation_main.png) | The model can check short proofs of rigidity, but not long ones (one-slide summary for a general audience) | `scripts/make_presentation_figure.py` |
| [failure_growth.png](failure_growth.png) | Failures grow with relevant size, not irrelevant size: three kinds of "bigger" (held-back data) | `scripts/make_failure_growth.py` |
| [paper/fig_shortcut_vs_reasoning.png](paper/fig_shortcut_vs_reasoning.png) | The best benchmark models fail the look-alike counterexamples, and vice versa | `scripts/make_paper_figures.py` |
| [paper/fig_circuit_closing.png](paper/fig_circuit_closing.png) | MPNN drifts toward "redundant" bar by bar; the pair-state model waits for the circuit to close | `scripts/make_paper_figures.py` |
| [paper/fig_knows_vs_decides.png](paper/fig_knows_vs_decides.png) | After the relevant block grows, the original pair-state model still encodes rigidity but decides at chance | `scripts/make_paper_figures.py` |
| [paper/fig_explanations.png](paper/fig_explanations.png) | Post-hoc explanations are rarely valid proofs; a model trained to show its proof is usually valid but still misjudges harder graphs | `scripts/make_paper_figures.py` |
| [paper/fig_training_signals.png](paper/fig_training_signals.png) | Certificate-counterfactual and rank-increment losses did not fix long proofs (Experiment 8) | `scripts/make_paper_figures.py` |
| [fig6_wl_family.png](fig6_wl_family.png) | Proved: 1-WL GNNs cannot separate wheel vs hinged wheels at any size (Nov 19, still current) | `scripts/make_figures.py` |

Suggested order for a talk: presentation_main → shortcut_vs_reasoning → failure_growth → circuit_closing →
knows_vs_decides → explanations → training_signals.

## Early results (Nov 19), banner: amber

Valid numbers, but measured before the controlled benchmarks (v2, counterexamples, certificate grids), so they do not
show the later conclusions. Shown in the main README under "Early results".

| Figure | What it showed | Superseded or extended by |
|---|---|---|
| [fig1_accuracy.png](fig1_accuracy.png) | Mixed / masked training fix familiar families, not large graphs or lattices | failure_growth, fig_shortcut_vs_reasoning |
| [fig2_certificate_acceptance.png](fig2_certificate_acceptance.png) | Accuracy is not reliance on the proof; masked training fixes acceptance | fig_explanations |
| [fig3_explainers.png](fig3_explainers.png) | EdgeGrad reaches certificates; soft-mask explainers do not (slack score) | fig_explanations (validity at matched budget) |
| [fig4_rule_tests.png](fig4_rule_tests.png) | Monotonicity learned; 1-sum law not | the 1-sum law is solved exactly by block localization (Exp 6) |
| [fig5_reach_and_size.png](fig5_reach_and_size.png) | Accuracy falls inside the receptive field; sum readout hurts large graphs | Exp 5: size, not depth, is the main factor; failure_growth |

## Analysis diagnostics (Dec 2-3), `results/discovery/figures/`

Banner grey = exploratory (discovery split); green = confirmed on the held-back split.

| Figure | Status | Clean version |
|---|---|---|
| A6_controlled_witness_a6_confirm.png | confirmed | failure_growth.png (panel 3) |
| A6_controlled_witness_a6_discovery.png | exploratory (confirmed later) | same |
| A4_surface_a4_confirm.png | confirmed | failure_growth.png (panels 1-2) |
| A4_surface_a4_discovery.png | exploratory (confirmed later) | same |
| A4_drift_a4_confirm.png | confirmed | – |
| A4_drift_a4_discovery.png | exploratory (confirmed later) | – |
| matroid_transition.png | descriptive | paper/fig_circuit_closing.png |
| A6_predictors.png | exploratory; witness size has no unique contribution (collinear) | – |
| A3_coefficients.png | exploratory; candidate rules, not mechanisms | – |
| A3_falsification.png | exploratory; weak for MPNN / GIN | – |

## Interactive pages, `visualizations/`

| Page | Status |
|---|---|
| rigidity-findings.html | Current (Dec 4): sectioned walkthrough of the findings, written in another session |
| rigidity-walkthrough-preview.html | Current (Dec 4): preview build of the same walkthrough |
