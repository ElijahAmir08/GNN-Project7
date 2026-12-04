"""Paper / presentation figure set (Dec 4). Writes figures/paper/*.png and .pdf.

Every figure: a title stating the takeaway, a plain-language subtitle saying what is measured, labelled axes, direct
labels, and a source footnote. Numbers are copied from the results files named in each footnote (means over seeds);
fig_circuit_closing is computed from cached predictions. Companion figures made by other scripts:
figures/presentation_main.png (scripts/make_presentation_figure.py), figures/failure_growth.png
(scripts/make_failure_growth.py).

Usage: python scripts/make_paper_figures.py
"""

from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "figures/paper"
TEXT, TEXT2, GRID, GREY = "#191919", "#666666", "#e6e6e6", "#9a9a9a"
S1, S2, S3 = "#257de0", "#f47230", "#00b894"  # reference categorical slots 1-3 (all-pairs CVD-safe)


def frame(title, subtitle, footnote, size=(11, 5.6)):
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": GRID, "xtick.color": TEXT2,
                         "ytick.color": TEXT2, "axes.labelcolor": TEXT2})
    fig = plt.figure(figsize=size)
    fig.text(0.04, 0.95, title, fontsize=16, fontweight="bold", color=TEXT, va="top")
    fig.text(0.04, 0.885, subtitle, fontsize=11, color=TEXT2, va="top")
    import textwrap
    fig.text(0.04, 0.012, "\n".join(textwrap.wrap(footnote, int(size[0] * 15.5))), fontsize=8.5, color=TEXT2,
             va="bottom")
    return fig


def tidy(ax, ylabel=None, pct=True):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color=GRID, lw=1)
    ax.set_axisbelow(True)
    if pct:
        ax.set_ylim(0, 1.08)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=10.5)
    ax.tick_params(labelsize=10)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=200)
    plt.close(fig)
    print("wrote", OUT / f"{name}.png")


def fig_shortcut_vs_reasoning():
    # results/eval_experiment6.md: G table (v2 chain pair acc) and R table (D4 all)
    models = [("MPNN", 0.77, 0.14), ("MPNN + exact\nlocalization", 0.92, 0.13),
              ("pair-state", 0.11, 0.96), ("pair-state +\npadding training", 0.10, 0.98)]
    fig = frame("The best benchmark models fail the look-alike test, and vice versa",
                "Each model scored on two tests (fraction of matched pairs with both answers right)",
                "Benchmark: deep composed circuits (chains, 6+ parts). Look-alike test: one graph, two candidate bars "
                "with opposite answers but identical counts and degrees. 5 seeds. Source: results/eval_experiment6.md")
    ax = fig.add_axes([0.08, 0.17, 0.62, 0.62])
    x = np.arange(len(models))
    w = 0.36
    b1 = ax.bar(x - w / 2, [m[1] for m in models], w, color=GREY, label="standard benchmark")
    b2 = ax.bar(x + w / 2, [m[2] for m in models], w, color=S1, label="look-alike counterexamples")
    for bars in (b1, b2):
        for r in bars:
            ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.02, f"{r.get_height():.0%}", ha="center",
                    fontsize=10, color=TEXT)
    ax.set_xticks(x, [m[0] for m in models], fontsize=10)
    tidy(ax, "pairs fully correct")
    ax.legend(loc="upper center", ncol=2, frameon=False, fontsize=10, bbox_to_anchor=(0.5, 1.1))
    fig.text(0.74, 0.70, "Message-passing models", fontsize=11, fontweight="bold", color=TEXT)
    fig.text(0.74, 0.58, "do well on the benchmark by\ncounting bars, so they fail\nwhen counts are matched.",
             fontsize=10, color=TEXT)
    fig.text(0.74, 0.43, "The pair-state model", fontsize=11, fontweight="bold", color=TEXT)
    fig.text(0.74, 0.31, "tracks real rigidity on small\ngraphs, but loses the deep\n(larger) benchmark graphs.",
             fontsize=10, color=TEXT)
    save(fig, "fig_shortcut_vs_reasoning")


def fig_knows_vs_decides():
    # results/mech_threshold.md (decision ranking) and results/mech_probe.md (probe, R blk40, chosen round)
    grow = [0, 10, 20, 40]
    dec = {"pair-state": [1.00, 0.96, 0.77, 0.53], "pair-state + padding training": [1.00, 1.00, 0.99, 0.98]}
    probe40 = {"pair-state": 0.89, "pair-state + padding training": 0.99}
    fig = frame("The original pair-state model still encodes rigidity, but its decision falls to chance",
                "Look-alike counterexamples while the relevant part of the graph grows (answer provably unchanged)",
                "Decision = ranking quality (AUROC) of the model's own score; 0.5 = coin flip. Encoded = a linear probe "
                "reading which joint pairs are rigidly linked, on the +40 graphs. 5 seeds. Sources: "
                "results/mech_threshold.md, mech_probe.md")
    ax = fig.add_axes([0.08, 0.17, 0.60, 0.62])
    for (lab, ys), col in zip(dec.items(), (S2, S3)):
        ax.plot(grow, ys, color=col, lw=2.5, marker="o", ms=8, mec="white", mew=1.5, zorder=3)
        ax.plot([40], [probe40[lab]], marker="D", ms=10, mfc="white", mec=col, mew=2.2, zorder=4)
    ax.axhline(0.5, color=GREY, lw=1.2, ls=(0, (4, 3)))
    ax.text(25, 0.475, "coin flip", fontsize=9, color=TEXT2)
    ax.annotate("encoded: 0.89", (40, 0.89), xytext=(-95, -2), textcoords="offset points", fontsize=10,
                color=TEXT, va="center")
    ax.annotate("decision: 0.53", (40, 0.53), xytext=(-100, 3), textcoords="offset points", fontsize=10,
                color=TEXT, va="center")
    ax.annotate("encoded: 0.99", (40, 0.99), xytext=(-95, -16), textcoords="offset points", fontsize=10,
                color=TEXT, va="center")
    ax.set_xticks(grow, ["original", "+10", "+20", "+40"])
    ax.set_xlabel("joints added inside the relevant part of the graph", fontsize=10.5)
    tidy(ax, "ranking quality (AUROC)", pct=False)
    ax.set_ylim(0.4, 1.05)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=S2, lw=2.5, marker="o", label="pair-state: decision"),
               Line2D([], [], color=S3, lw=2.5, marker="o", label="+ padding training: decision"),
               Line2D([], [], color=TEXT2, lw=0, marker="D", mfc="white", mec=TEXT2, label="what a probe can read")]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, 0.33), frameon=False, fontsize=9.5)
    fig.text(0.72, 0.66, "Knowing is not deciding", fontsize=11, fontweight="bold", color=TEXT)
    fig.text(0.72, 0.42, "After growth, a probe still reads\nrigidity from the original model's\ninternal state "
             "(0.89), but the\nmodel's own decision is at chance.\nPadding training keeps both intact.",
             fontsize=10, color=TEXT)
    save(fig, "fig_knows_vs_decides")


def fig_circuit_closing():
    from scripts.diag_common import records
    recs = records("discovery_matroid_sequences.json")
    P = json.loads((ROOT / "results/discovery/logits/matroid_sequences.json").read_text())
    use = {"MPNN": "MPNN (exp3C)", "pair-state + padding training": "pair-state + padding (F)"}
    curves = {}
    for lab, key in use.items():
        p = np.mean(np.array(P[key]), axis=0)
        acc = collections.defaultdict(list)
        for r, v in zip(recs, p):
            if r["family"] == "circuit" and r["kstar"] is not None:
                d = r["k"] - r["kstar"]
                if -12 <= d <= 0:
                    acc[d].append(v)
        curves[lab] = sorted((d, float(np.mean(v))) for d, v in acc.items())
    fig = frame("MPNN drifts toward 'redundant' bar by bar; the pair-state model waits for the proof",
                "Bars of a rigidity circuit added one at a time; the dashed bar becomes redundant only when the last one lands",
                "80 circuit sequences (10- and 20-joint circuits), mean model probability over 5 seeds. "
                "Source: results/discovery/logits/matroid_sequences.json, data_new/generated/discovery_matroid_sequences.json")
    ax = fig.add_axes([0.08, 0.17, 0.60, 0.62])
    xs = [d for d, _ in curves["MPNN"]]
    ax.step(xs, [0 if d < 0 else 1 for d in xs], where="post", color=TEXT, lw=1.5, ls=(0, (4, 3)), zorder=2)
    ax.text(-11.8, 0.105, "true answer: independent", fontsize=9.5, color=TEXT2)
    ax.text(-0.15, 1.03, "redundant", fontsize=9.5, color=TEXT2, ha="right")
    for c, col in zip(curves.values(), (S1, S3)):
        ax.plot([d for d, _ in c], [v for _, v in c], color=col, lw=2.5, marker="o", ms=6, mec="white", zorder=3)
    ax.text(-6, 0.43, "MPNN", fontsize=10.5, color=TEXT, fontweight="bold")
    ax.text(-6, 0.10, "pair-state + padding training", fontsize=10.5, color=TEXT, fontweight="bold")
    ax.set_xlabel("bars still missing before the circuit closes", fontsize=10.5)
    ax.set_xticks(range(-12, 1, 2), [str(-d) if d else "closed" for d in range(-12, 1, 2)])
    tidy(ax, "model's probability of 'redundant'")
    fig.text(0.72, 0.66, "Counting vs proving", fontsize=11, fontweight="bold", color=TEXT)
    fig.text(0.72, 0.40, "MPNN's confidence rises with\nevery bar, a density heuristic,\nso it calls 'redundant' too early\n"
             "(48% of sequences). The pair-\nstate model switches only when\nthe circuit closes, though often\nnot all the way (late in 35%).",
             fontsize=10, color=TEXT)
    save(fig, "fig_circuit_closing")


def fig_explanations():
    # results/eval_bottleneck.md (hard_eval: valid at the bottleneck's |S|), eval_bottleneck_perclass.md
    fig = frame("Trained to show its proof, the model's evidence is usually valid, but that is not enough",
                "Every highlighted subgraph checked by the exact rigidity checker",
                "Left: held-out test set, same number of highlighted bars for every method, checked by the exact rank "
                "oracle (3-5 seeds). Right: certificate-supervised bottleneck, 3 seeds. Sources: results/eval_bottleneck.md, "
                "eval_bottleneck_perclass.md", size=(12, 5.6))
    ax = fig.add_axes([0.07, 0.17, 0.38, 0.52])  # explanations: left panel
    meth = [("GNNExplainer", 0.03), ("PGExplainer", 0.03), ("EdgeGrad", 0.54), ("trained to show\nits proof", 0.86)]
    bars = ax.bar(range(4), [v for _, v in meth], 0.6, color=[GREY, GREY, GREY, S1])
    for r in bars:
        ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.02, f"{r.get_height():.0%}", ha="center",
                fontsize=10.5, color=TEXT)
    ax.set_xticks(range(4), [m for m, _ in meth], fontsize=9.5)
    tidy(ax, "explanations that are valid proofs")
    ax.set_title("Is the highlighted evidence a real proof?", loc="left", fontsize=11, color=TEXT, pad=30)
    ax2 = fig.add_axes([0.56, 0.17, 0.40, 0.52])
    ax2.set_title("...but the self-explaining model still misjudges harder graphs", loc="left", fontsize=11,
                  color=TEXT, pad=30)
    sets = ["small test\ngraphs", "look-alike\ncounterexamples", "larger look-alike\ncounterexamples"]
    rec, ind = [0.71, 0.99, 0.86], [1.00, 0.36, 0.13]
    x = np.arange(3)
    w = 0.36
    b1 = ax2.bar(x - w / 2, rec, w, color=S1, label="its evidence contains a valid proof")
    b2 = ax2.bar(x + w / 2, ind, w, color=S2, label="answers 'independent' bars correctly")
    for bb in (b1, b2):
        for r in bb:
            ax2.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.02, f"{r.get_height():.0%}", ha="center",
                     fontsize=10, color=TEXT)
    ax2.set_xticks(x, sets, fontsize=9.5)
    tidy(ax2)
    ax2.legend(loc="upper center", frameon=False, fontsize=9, ncol=2, bbox_to_anchor=(0.5, 1.08))
    save(fig, "fig_explanations")


def fig_training_signals():
    # results/eval_experiment8.md; long / short proofs = G-in large / small cells, mean over blocks 24 / 36 / 48
    groups = ["short proofs", "long proofs", "look-alike\ncounterexamples", "largest look-alike\ncounterexamples"]
    arms = {"pair-state + padding (baseline)": [1.00, 0.14, 0.98, 0.66],
            "+ certificate counterfactual loss": [0.95, 0.23, 0.73, 0.42],
            "+ rank-increment head": [1.00, 0.15, 0.97, 0.69]}
    fig = frame("Extra mathematical training signals did not fix long proofs",
                "Fraction of look-alike pairs with both answers right; same architecture, data and seeds in every arm",
                "Proofs: matched pairs at fixed frame size (24, 36, 48 joints), small vs large certificate. "
                "5 seeds per arm. Pre-registered; neither loss met its criteria. Source: results/eval_experiment8.md")
    ax = fig.add_axes([0.08, 0.17, 0.88, 0.58])
    x = np.arange(len(groups))
    w = 0.26
    for i, ((lab, ys), col) in enumerate(zip(arms.items(), (GREY, S2, S1))):
        bars = ax.bar(x + (i - 1) * w, ys, w * 0.92, color=col, label=lab)
        for r in bars:
            ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.02, f"{r.get_height():.0%}", ha="center",
                    fontsize=9, color=TEXT)
    ax.set_xticks(x, groups, fontsize=10)
    tidy(ax)
    ax.legend(loc="upper center", ncol=3, frameon=False, fontsize=10, bbox_to_anchor=(0.5, 1.13))
    save(fig, "fig_training_signals")


def main() -> None:
    fig_shortcut_vs_reasoning()
    fig_knows_vs_decides()
    fig_circuit_closing()
    fig_explanations()
    fig_training_signals()


if __name__ == "__main__":
    main()
