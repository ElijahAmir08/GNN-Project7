"""Radar: the learned pebble-search model on the eight model-card tests, against the best of the seven earlier models
on each test, two representative earlier models, and the same decoder with an "every joint reachable" network.

Inputs: results/model_card_metrics.json (seven earlier models), results/rigidity_pebble_scorecard.json (learned search,
3 seeds), results/rigidity_pebble_allopen_scorecard.json (control). Same test files and score definitions for all.

Usage: python -m scripts.plot_learned_search_radar
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

R = Path("results")
AXES = [("familiar", "familiar\ngraphs"), ("d4", "same-graph\npairs"), ("d4l", "larger\nsame-graph"),
        ("v2", "deep\ncircuits"), ("clutter", "ignores\nclutter"), ("long_red", "long proof:\nredundant"),
        ("long_ind", "long proof:\nindependent"), ("truss", "matched\ntrusses")]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def main():
    cards = json.loads((R / "model_card_metrics.json").read_text())
    seeds = json.loads((R / "rigidity_pebble_scorecard.json").read_text())
    ctrl = json.loads((R / "rigidity_pebble_allopen_scorecard.json").read_text())
    keys = [k for k, _ in AXES]
    learned = np.array([[s[k] for k in keys] for s in seeds.values()])
    best = [max(m[k] for m in cards.values()) for k in keys]
    who = [max(cards, key=lambda m: cards[m][k]) for k in keys]
    series = [("best earlier model on each test", best, "#9a9a9a", (0, (4, 3)), 1.6, None),
              ("MPNN (message passing)", [cards["MPNN (exp3C)"][k] for k in keys], "#257de0", "-", 1.6, None),
              ("pair-state F", [cards["pair-state + padding (F)"][k] for k in keys], "#00b894", "-", 1.6, None),
              ("decoder with 'every joint reachable'", [ctrl[k] for k in keys], "#ec4647", (0, (1, 2)), 1.8, None),
              (f"learned pebble search ({len(seeds)} seeds)", learned.mean(0), "#18233c", "-", 3.2, 0.10)]
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig = plt.figure(figsize=(14, 7.875))
    fig.text(0.04, 0.93, "A GNN that learns one step of the pebble game scores 100% on every test", fontsize=22,
             fontweight="bold", color=TEXT)
    fig.text(0.04, 0.88, "Same eight tests and score definitions as the model cards. Seven earlier models never reached "
             "the full circle on any combination.", fontsize=12, color=TEXT2)
    ax = fig.add_axes([0.06, 0.13, 0.38, 0.64], projection="polar")
    ang = np.linspace(0, 2 * np.pi, len(AXES), endpoint=False)
    a2 = np.r_[ang, ang[:1]]
    for lab, vals, col, ls, lw, fill in series:
        v = np.r_[vals, vals[:1]]
        ax.plot(a2, v, color=col, ls=ls, lw=lw, label=lab, zorder=3 if lw > 3 else 2)
        if fill:
            ax.fill(a2, v, color=col, alpha=fill)
    ax.set_xticks(ang, [lab for _, lab in AXES], fontsize=10, color=TEXT)
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0], ["25%", "50%", "75%", "100%"], fontsize=8, color=TEXT2)
    ax.grid(color=GRID)
    ax.spines["polar"].set_visible(False)
    ax.tick_params(axis="x", pad=10)
    fig.legend(*ax.get_legend_handles_labels(), loc="lower left", bbox_to_anchor=(0.5, 0.6), frameon=False,
               fontsize=10.5)
    rows = [("Test", "Learned search", "Best earlier", "Decoder only")]
    for k, (key, lab) in enumerate(AXES):
        rows.append((lab.replace("\n", " "), f"{learned[:, k].mean():.0%}", f"{best[k]:.0%}  ({who[k].split(' (')[0]})",
                     f"{ctrl[key]:.0%}"))
    y = 0.56
    for i, r in enumerate(rows):
        for x, cell in zip((0.50, 0.645, 0.735, 0.905), r):
            fig.text(x, y, cell, fontsize=9.2 if i else 9.4, color=TEXT if i else TEXT2,
                     fontweight="bold" if (i == 0 or x == 0.645) else "normal")
        y -= 0.036
    fig.text(0.50, y - 0.01, "The learned part is small: one message-passing step that predicts which joints the search\n"
             "can reach, repeated each round. Pebble counts, path reversal and the accept rule are exact code, and\n"
             "there is no fallback search. With the network replaced by 'every joint reachable', the same code\n"
             "fails (red), so the learned step is doing the work.", fontsize=9.4, color=TEXT2, va="top")
    fig.text(0.04, 0.025, "Trained on 20-joint pebble-game states, checkpoints chosen on 24-joint graphs; the eight tests are "
             "the same held-out files used for the model cards. Learned search: 3 seeds, identical scores in each.\n"
             "Best earlier 'ignores clutter' (100%) is the localized MPNN, exact by construction.",
             fontsize=9, color=TEXT2)
    for out in (Path("figures/paper/fig_learned_search_radar"),
                Path("presentation_package/Visuals/learned_search_radar")):
        for ext in ("png", "pdf"):
            fig.savefig(f"{out}.{ext}", dpi=200)
    print("seed spread:", learned.min(0), learned.max(0))


if __name__ == "__main__":
    main()
