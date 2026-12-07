"""One-slide presentation figure for a general audience (16:9).

Left: three small frames drawn from one real 12-joint braced strip; the orange bars are the exact minimal proof
(certificate) that the dashed bar is already held in place, computed with the rank oracle (not hand-drawn).
  - short proof: dashed bar (0, 2), 7 bars;  - extra bars hung off one joint (irrelevant: the answer cannot change);
  - long proof: dashed bar (0, 5), 19 bars, same frame.
Right: the best model (pair-state F) on the held-back confirmation data:
  extra bars  = block of 12, 0 / 32 / 64 attached joints  (results/discovery/A4_surface_a4_confirm.md)
  longer proof = small / medium / large certificate at fixed block size, mean over 24 / 36 / 48 joints
                 (results/discovery/A6_complexity_a6_confirm.md)
Score = look-alike pairs (same frame size and bar count, opposite answers) with BOTH answers right.

Usage: python scripts/make_presentation_figure.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.build_cert_targets import greedy_certificate  # noqa: E402
from scripts.make_failure_growth import certificate, surface  # noqa: E402
from src.oracle import is_redundant  # noqa: E402

TEXT, TEXT2, GREY, GRID = "#191919", "#666666", "#b8b8b8", "#e6e6e6"
ORANGE, AQUA, BLUE = "#f47230", "#00b894", "#257de0"


def strip(k=6):
    T, B = list(range(k)), list(range(k, 2 * k))
    E = ([(T[i], T[i + 1]) for i in range(k - 1)] + [(B[i], B[i + 1]) for i in range(k - 1)]
         + [(T[i], B[i]) for i in range(k)] + [(T[i], B[i + 1]) for i in range(k - 1)])
    pos = {**{T[i]: (i, 1.0) for i in range(k)}, **{B[i]: (i + 0.5, 0.0) for i in range(k)}}
    return 2 * k, E, pos


def draw_frame(ax, cand, extra=False, label=""):
    n, E, pos = strip()
    assert is_redundant(n, E, cand)
    cert = {tuple(sorted(e)) for e in greedy_certificate(n, E, cand)}
    if extra:  # a small tree of irrelevant bars hung off joint 11 (one joint: the answer cannot change)
        P = dict(pos)
        add = {12: (6.3, -0.55), 13: (6.0, -1.1), 14: (7.0, -0.85), 15: (7.6, -0.45)}
        P.update(add)
        for a, b in ((11, 12), (12, 13), (12, 14), (14, 15)):
            ax.plot(*zip(P[a], P[b]), color=AQUA, lw=3, solid_capstyle="round", zorder=1)
        for xy in add.values():
            ax.plot(*xy, "o", ms=6, color="white", mec=AQUA, mew=2, zorder=3)
    for e in E:
        on = tuple(sorted(e)) in cert
        ax.plot(*zip(pos[e[0]], pos[e[1]]), color=ORANGE if on else GREY, lw=3.2 if on else 2,
                solid_capstyle="round", zorder=2 if on else 1)
    (x0, y0), (x1, y1) = pos[cand[0]], pos[cand[1]]
    bow = min(0.55 + 0.08 * abs(x1 - x0), 0.75)
    xs = [x0 + (x1 - x0) * t / 40 for t in range(41)]
    ys = [y0 + (y1 - y0) * t / 40 + bow * 4 * (t / 40) * (1 - t / 40) for t in range(41)]
    ax.plot(xs, ys, color=TEXT, lw=2, ls=(0, (4, 3)), zorder=2)
    for x, y in pos.values():
        ax.plot(x, y, "o", ms=6.5, color="white", mec=TEXT, mew=1.6, zorder=3)
    ax.set_xlim(-0.5, 7.9)
    ax.set_ylim(-1.8, 2.7)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.text(-0.5, 2.7, label, fontsize=12.5, color=TEXT, fontweight="bold", va="top")
    return len(cert)


def main() -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": GRID, "xtick.color": TEXT2,
                         "ytick.color": TEXT2})
    fig = plt.figure(figsize=(13.33, 7.5))
    fig.text(0.035, 0.945, "Our best model ignores clutter but misses long proofs",
             fontsize=22, color=TEXT, fontweight="bold", va="top")
    fig.text(0.035, 0.885, "Task: is the dashed bar already held in place by the others (redundant), or would it add stiffness?\n"
             "The orange bars are the proof that it is held; in this frame each dashed bar has exactly one.", fontsize=12.5, color=TEXT2, va="top")

    # left: three frames
    k1 = draw_frame(fig.add_axes([0.03, 0.535, 0.30, 0.265]), (0, 2), label="Asking about nearby joints")
    draw_frame(fig.add_axes([0.03, 0.29, 0.30, 0.265]), (0, 2), extra=True, label="Same question + irrelevant extra bars")
    k3 = draw_frame(fig.add_axes([0.03, 0.045, 0.30, 0.265]), (0, 5), label="Asking about far-apart joints, same frame")
    fig.text(0.315, 0.68, f"short proof:\n{k1} orange bars\nfix that distance", fontsize=10.5, color=TEXT2, va="center")
    fig.text(0.315, 0.43, "hung off one joint:\ncannot change\nthe answer", fontsize=10.5, color=TEXT2, va="center")
    fig.text(0.315, 0.18, f"long proof:\nall {k3} orange bars\nare needed (no\nshorter proof exists)",
             fontsize=10.5, color=TEXT2, va="center")

    # right: the result
    ax = fig.add_axes([0.53, 0.35, 0.30, 0.38])
    extras = [surface("pair-state + padding (F)")[12][i] for i in (0, 3, 4)]  # 0 / 32 / 64 attached joints
    proof = certificate("pair-state + padding (F)")                         # small / medium / large
    xs = [0, 1, 2]
    for ys, col, lab in ((extras, AQUA, "irrelevant\nextra bars"), (proof, ORANGE, "longer\nproof")):
        ax.plot(xs, [100 * y for y in ys], color=col, lw=3, marker="o", ms=9, mec="white", mew=2, zorder=3)
        ax.text(2.1, 100 * ys[-1], f"{100 * ys[-1]:.0f}%", color=TEXT, fontsize=13, va="center", fontweight="bold")
        ax.text(2.42, 100 * ys[-1], lab, color=TEXT, fontsize=11, va="center")
    ax.set_xticks(xs, ["least", "middle", "most"])
    ax.set_xlim(-0.15, 2.05)
    ax.set_ylim(-3, 106)
    ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.grid(axis="y", color=GRID, lw=1)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=11)
    ax.set_xlabel("amount of clutter, or length of proof", fontsize=11.5, color=TEXT2)
    fig.text(0.53, 0.80, "Best model, held-back test data", fontsize=13.5, color=TEXT, fontweight="bold")
    fig.text(0.53, 0.765, "score = same-size frame pairs with both answers right", fontsize=10.5, color=TEXT2)

    # bottom: takeaways
    tk = [("A standard GNN is fooled by look-alike questions:", "it scores 14% on same-graph pairs; our best model 98%."),
          ("When the proof is long, our best model says 'not redundant':", "pairs fully right fall from 99% to 17%."),
          ("Clutter can be removed exactly by math;", "extra training signals did not fix long proofs.")]
    for i, (a, b) in enumerate(tk):
        y = 0.245 - 0.068 * i
        fig.text(0.53, y, "\u25CF", color=[BLUE, ORANGE, AQUA][i], fontsize=11, va="top")
        fig.text(0.55, y, a, fontsize=11, color=TEXT, fontweight="bold", va="top")
        fig.text(0.55, y - 0.028, b, fontsize=10.5, color=TEXT, va="top")
    fig.text(0.035, 0.015, "Data: clutter = 0, 32, 64 joints added to a 12-joint frame (larger frames are harder). Proofs: frame size fixed at 24, 36 "
             "or 48 joints; most long proofs exceed the longest in training (33 bars).", fontsize=9, color=TEXT2)
    for ext in ("png", "pdf"):
        fig.savefig(ROOT / f"figures/presentation_main.{ext}", dpi=200)
    print("wrote figures/presentation_main.png / .pdf", extras, proof)


if __name__ == "__main__":
    main()
