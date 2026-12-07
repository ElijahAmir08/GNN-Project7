"""Figure: how failures grow along three different kinds of "size" (held-back confirmation data).

Panels (pair accuracy = both graphs of a matched pair correct; a model giving both the same answer scores 0):
  1 irrelevant attachments: block of 12 vertices, 0-64 attached vertices (results/discovery/A4_surface_a4_confirm.md)
  2 relevant block growth: no attachments, block of 12-64 vertices (same file)
  3 certificate length at fixed block size: small / medium / large certificate, mean over blocks of 24 / 36 / 48
    (results/discovery/A6_complexity_a6_confirm.md)
Palette: reference categorical slots 1-3 (documented to pass all-pairs CVD checks); direct labels on every line.

Usage: python scripts/make_failure_growth.py
"""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DISC = ROOT / "results/discovery"
MODELS = {"MPNN (exp3C)": ("MPNN", "#257de0"), "pair-state (A')": ("pair-state A'", "#f47230"),
          "pair-state + padding (F)": ("pair-state F (padding-trained)", "#00b894")}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def surface(model):
    """Pair-accuracy grid {block: [a=0, 8, 16, 32, 64]} from the A4 confirm surface table."""
    txt = (DISC / "A4_surface_a4_confirm.md").read_text()
    sec = txt.split(f"## {model}\n", 1)[1].split("\n## ", 1)[0]
    out = {}
    for line in sec.splitlines():
        m = re.match(r"\| (\d+) \| (.*) \|$", line)
        if m:
            out[int(m.group(1))] = [float(x.split()[0]) for x in m.group(2).split(" | ")]
    return out


def certificate(model):
    txt = (DISC / "A6_complexity_a6_confirm.md").read_text().split("## Controlled", 1)[1]
    row = next(line for line in txt.splitlines() if line.startswith(f"| {model} |"))
    v = [float(x) for x in row.strip("| ").split(" | ")[1:10]]
    return [sum(v[i::3]) / 3 for i in range(3)]  # small, medium, large, mean over b = 24 / 36 / 48


def main() -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID,
                         "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2})
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), sharey=True)
    panels = [("1  Irrelevant attachments", "attached vertices (block of 12)", [0, 8, 16, 32, 64]),
              ("2  Relevant block grows", "block size, vertices (no attachments)", [12, 16, 24, 32, 48, 64]),
              ("3  Certificate gets longer", "certificate size (block size fixed)", [0, 1, 2])]
    for ax, (title, xl, xs) in zip(axes, panels):
        for model, (lab, col) in MODELS.items():
            if title.startswith("1"):
                ys = surface(model)[12]
            elif title.startswith("2"):
                g = surface(model)
                ys = [g[b][0] for b in xs]
            else:
                ys = certificate(model)
            ax.plot(xs, ys, color=col, lw=2, marker="o", ms=6, mec="white", mew=1.5, zorder=3, label=lab)
            dy = 0
            if title.startswith("3"):  # A' and F end at the same value (0.17): label it once, below MPNN's
                if model == "pair-state + padding (F)":
                    continue
                dy = {"MPNN (exp3C)": 8, "pair-state (A')": -9}[model]
            ax.annotate(f"{ys[-1]:.2f}", (xs[-1], ys[-1]), xytext=(6, dy), textcoords="offset points",
                        va="center", fontsize=9, color=TEXT)
        ax.set_title(title, loc="left", fontsize=12, color=TEXT, fontweight="bold")
        ax.set_xlabel(xl)
        ax.grid(axis="y", color=GRID, lw=1)
        ax.set_ylim(-0.04, 1.08)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        if title.startswith("3"):
            ax.set_xticks(xs, ["small", "medium", "large"])
            ax.set_xlim(-0.3, 2.45)
        else:
            ax.set_xticks(xs)
            ax.set_xlim(xs[0] - 0.06 * (xs[-1] - xs[0]), xs[-1] + 0.14 * (xs[-1] - xs[0]))
    axes[0].set_ylabel("pair accuracy")
    # direct labels in panel 1, where the three lines are well separated (text only, beside each line)
    ax = axes[0]
    ax.text(40, 1.03, "pair-state F", color=TEXT, fontsize=9, ha="center", va="bottom")
    ax.text(40, 0.50, "pair-state A'", color=TEXT, fontsize=9, ha="left", va="center")
    ax.text(40, 0.09, "MPNN", color=TEXT, fontsize=9, ha="center", va="bottom")
    fig.legend(*axes[2].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, -0.02), labelcolor=TEXT)
    fig.suptitle("Padding training handles irrelevant growth, not relevant growth  (held-back data)",
                 x=0.01, ha="left", fontsize=13, color=TEXT)
    fig.text(0.01, 0.905, "Pair accuracy = both graphs of a matched pair right. Panels 1-2: same-graph counterexamples, which the MPNN "
             "fails at every size. Panel 3: most long proofs exceed the longest in training (33 bars).", fontsize=9, color=TEXT2)
    fig.tight_layout(rect=(0, 0.06, 1, 0.9))
    for ext in ("png", "pdf"):
        fig.savefig(ROOT / f"figures/failure_growth.{ext}", dpi=200, bbox_inches="tight")
    print("wrote figures/failure_growth.png / .pdf")


if __name__ == "__main__":
    main()
