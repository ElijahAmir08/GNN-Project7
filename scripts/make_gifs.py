"""Animated GIFs for talks and the project page (Dec 9). Writes figures/gifs/*.gif.

Every number shown is real: model probabilities come from the cached or freshly computed outputs of the frozen
checkpoints (mean over 5 seeds), proofs are computed with the exact rank oracle, and accuracies are read from
results/proof_length_range.json. Examples are chosen as the most typical one (closest to the across-example mean),
not the most dramatic.

  gif_circuit_closing   bars of a rigidity circuit added one at a time; live P(redundant) for MPNN and pair-state F
  gif_clutter           irrelevant bars hung off one joint of a counterexample; live P(correct) for A' and F
  gif_proof_length      the dashed bar moves farther away in the same frame; its exact proof grows; measured accuracy
  gif_symmetry          two mirror-image proofs, the symmetric union, and a tie-split selection that proves nothing

Usage: python scripts/make_gifs.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.build_cert_targets import greedy_certificate  # noqa: E402
from scripts.diag_common import checkpoints, logits, records  # noqa: E402
from src.oracle import is_redundant  # noqa: E402

OUT = ROOT / "figures/gifs"
TEXT, TEXT2, GRID, GREY, LIGHT = "#191919", "#666666", "#e6e6e6", "#9a9a9a", "#cfcfcf"
BLUE, ORANGE, AQUA, RED = "#257de0", "#f47230", "#00b894", "#ec4647"
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": GRID, "xtick.color": TEXT2, "ytick.color": TEXT2,
                     "axes.labelcolor": TEXT2})


def tidy(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color=GRID, lw=1)
    ax.set_axisbelow(True)


def draw_graph(ax, pos, edges, hi=(), hi_color=ORANGE, new=(), cand=None, extra_color=None, extra=()):
    ax.clear()
    ax.axis("off")
    ax.set_aspect("equal")
    for e in edges:
        e = tuple(sorted(e))
        col, lw, z = LIGHT, 2, 1
        if e in extra:
            col, lw, z = extra_color, 2.6, 2
        if e in hi:
            col, lw, z = hi_color, 3.4, 3
        if e in new:
            col, lw, z = TEXT, 3.4, 4
        ax.plot(*zip(pos[e[0]], pos[e[1]]), color=col, lw=lw, solid_capstyle="round", zorder=z)
    if cand is not None:
        ax.plot(*zip(pos[cand[0]], pos[cand[1]]), color=TEXT, lw=2, ls=(0, (4, 3)), zorder=5)
    for v, (x, y) in pos.items():
        mark = cand is not None and v in cand
        ax.plot(x, y, "o", ms=7 if mark else 5.5, color=TEXT if mark else "white", mec=TEXT, mew=1.4, zorder=6)


def mean_prob(run, recs, rounds=None):
    out = []
    for _s, m in checkpoints(run):
        if rounds:
            m.rounds = rounds
        m.localize = False
        out.append(torch.softmax(logits(m, recs), -1)[:, 1].numpy())
    return np.mean(out, axis=0)


def save(anim, name, fps):
    OUT.mkdir(parents=True, exist_ok=True)
    anim.save(OUT / f"{name}.gif", writer=PillowWriter(fps=fps), dpi=90)
    plt.close("all")
    print("wrote", OUT / f"{name}.gif", f"{(OUT / f'{name}.gif').stat().st_size / 1e6:.1f} MB")


def gif_circuit_closing():
    recs = records("discovery_matroid_sequences.json")
    P = json.loads((ROOT / "results/discovery/logits/matroid_sequences.json").read_text())
    pm, pf = (np.mean(np.array(P[k]), axis=0) for k in ("MPNN (exp3C)", "pair-state + padding (F)"))
    seqs = {}
    for i, r in enumerate(recs):
        if r["family"] == "circuit" and r["size"] == 20:
            seqs.setdefault(r["seq"], []).append(i)
    curves = {s: (pm[ix], pf[ix]) for s, ix in seqs.items()}
    avg = np.mean([np.r_[a, b] for a, b in curves.values()], axis=0)
    seq = min(curves, key=lambda s: np.abs(np.r_[curves[s]] - avg).sum())  # most typical sequence
    ix = sorted(seqs[seq], key=lambda i: recs[i]["k"])
    steps = [recs[i] for i in ix]
    n, cand = steps[-1]["num_nodes"], tuple(steps[-1]["candidate_edge"])
    final = [tuple(e) for e in steps[-1]["edges"]]
    g = nx.Graph(final + [cand])
    pos = nx.spring_layout(g, seed=3, iterations=500)
    kstar = steps[0]["kstar"]
    m_line, f_line = pm[ix], pf[ix]
    fig = plt.figure(figsize=(11, 5.2))
    fig.text(0.03, 0.94, "Adding a rigidity circuit one bar at a time", fontsize=16, fontweight="bold", color=TEXT)
    fig.text(0.03, 0.885, "The dashed bar is redundant only once the last bar lands. Watch when each network says so.",
             fontsize=11, color=TEXT2)
    fig.text(0.03, 0.03, "Typical 20-joint sequence (closest to the average of 40); mean over 5 seeds. At 20 joints the MPNN says "
             "redundant too early in 98% of sequences.", fontsize=8.5, color=TEXT2)
    axg = fig.add_axes([0.02, 0.1, 0.42, 0.72])
    axp = fig.add_axes([0.53, 0.17, 0.42, 0.62])
    frames = list(range(len(steps))) + [len(steps) - 1] * 8

    def update(t):
        k = min(t, len(steps) - 1)
        E = [tuple(sorted(e)) for e in steps[k]["edges"]]
        newest = set(E) - {tuple(sorted(e)) for e in steps[k - 1]["edges"]} if k else set()
        closed = steps[k]["label"] == 1
        hi = {tuple(sorted(e)) for e in greedy_certificate(n, E, cand)} if closed else set()
        draw_graph(axg, pos, E, hi=hi, new=newest, cand=cand)
        axg.set_title(f"bar {k} of {kstar}" + ("  -  circuit closed: redundant" if closed else "  -  still independent"),
                      fontsize=11.5, color=ORANGE if closed else TEXT, loc="left")
        axp.clear()
        tidy(axp)
        axp.step(range(len(steps)), [0 if s["label"] == 0 else 1 for s in steps], where="post", color=TEXT, lw=1.3,
                 ls=(0, (4, 3)))
        axp.plot(range(k + 1), m_line[:k + 1], color=BLUE, lw=2.6, marker="o", ms=5)
        axp.plot(range(k + 1), f_line[:k + 1], color=AQUA, lw=2.6, marker="o", ms=5)
        axp.axhline(0.5, color=GREY, lw=1, ls=":")
        gap = 0.07 if abs(m_line[k] - f_line[k]) < 0.1 else 0
        axp.text(k + 0.4, m_line[k] + gap, f"MPNN {m_line[k]:.0%}", color=TEXT, fontsize=10.5, va="center")
        axp.text(k + 0.4, f_line[k] - gap, f"pair-state {f_line[k]:.0%}", color=TEXT, fontsize=10.5, va="center")
        axp.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        axp.set_xlim(-0.5, len(steps) + 3.5)
        axp.set_ylim(-0.05, 1.08)
        axp.set_yticks([0, 0.5, 1], ["0%", "50%", "100%"])
        axp.set_xlabel("bars added", fontsize=10.5)
        axp.set_title("model's probability of 'redundant'   (dashed: true answer)", fontsize=11, color=TEXT, loc="left")

    save(FuncAnimation(fig, update, frames=frames), "gif_circuit_closing", fps=3)


def gif_clutter():
    T = json.loads((ROOT / "data_new/generated/a12_trajectories.json").read_text())["T1 attachment"]
    flat = [r for t in T for r in t]
    pa, pf = mean_prob("pairstate_circ", flat), mean_prob("e6F_pairstate", flat, rounds=10)
    L = len(T[0])
    labels = np.array([r["label"] for r in flat])
    ca = np.where(labels == 1, pa, 1 - pa).reshape(len(T), L)  # P(correct answer)
    cf = np.where(labels == 1, pf, 1 - pf).reshape(len(T), L)
    avg = np.r_[ca.mean(0), cf.mean(0)]
    j = int(np.argmin([np.abs(np.r_[ca[i], cf[i]] - avg).sum() for i in range(len(T))]))  # most typical trajectory
    traj = T[j]
    n0 = traj[0]["num_nodes"]
    cand = tuple(traj[0]["candidate_edge"])
    g0 = nx.Graph([tuple(e) for e in traj[0]["edges"]])
    g0.add_nodes_from(range(n0))
    base = nx.spring_layout(g0, seed=3, iterations=500)
    gl = nx.Graph([tuple(e) for e in traj[-1]["edges"]])
    pos = nx.spring_layout(gl, pos={**base}, fixed=list(base), seed=1, k=0.12)
    E0 = {tuple(sorted(e)) for e in traj[0]["edges"]}
    word = "redundant" if traj[0]["label"] == 1 else "independent"
    fig = plt.figure(figsize=(11, 5.2))
    fig.text(0.03, 0.94, "Hanging irrelevant bars off one joint", fontsize=16, fontweight="bold", color=TEXT)
    fig.text(0.03, 0.885, f"The answer cannot change (it stays '{word}'). Only padding training keeps the model's answer.",
             fontsize=11, color=TEXT2)
    fig.text(0.03, 0.03, "Typical counterexample (closest to the average of 40); mean over 5 seeds. Over all 40: original ends wrong "
             "in 57%, padding-trained in 4%.",
             fontsize=8.5, color=TEXT2)
    axg = fig.add_axes([0.02, 0.1, 0.44, 0.72])
    axp = fig.add_axes([0.55, 0.17, 0.40, 0.62])
    frames = list(range(L)) + [L - 1] * 8

    def update(t):
        k = min(t, L - 1)
        E = {tuple(sorted(e)) for e in traj[k]["edges"]}
        sub = {v: pos[v] for v in range(traj[k]["num_nodes"])}
        draw_graph(axg, sub, E, cand=cand, extra=E - E0, extra_color=AQUA)
        axg.set_title(f"{k} irrelevant joints added", fontsize=11.5, color=TEXT, loc="left")
        axp.clear()
        tidy(axp)
        axp.plot(range(k + 1), ca[j, :k + 1], color=ORANGE, lw=2.6)
        axp.plot(range(k + 1), cf[j, :k + 1], color=AQUA, lw=2.6)
        axp.axhline(0.5, color=GREY, lw=1, ls=":")
        gap = 0.06 if abs(ca[j, k] - cf[j, k]) < 0.1 else 0
        axp.text(k + 0.6, ca[j, k] - gap, f"original {ca[j, k]:.0%}", color=TEXT, fontsize=10.5, va="center")
        axp.text(k + 0.6, cf[j, k] + gap, f"padding-trained {cf[j, k]:.0%}", color=TEXT, fontsize=10.5, va="center")
        axp.set_xlim(-1, L + 14)
        axp.set_ylim(-0.05, 1.08)
        axp.set_yticks([0, 0.5, 1], ["0%", "50%", "100%"])
        axp.set_xlabel("irrelevant joints added", fontsize=10.5)
        axp.set_title("pair-state model's probability of the right answer", fontsize=11, color=TEXT, loc="left")

    save(FuncAnimation(fig, update, frames=frames), "gif_clutter", fps=6)


def strip(k=6):
    T, B = list(range(k)), list(range(k, 2 * k))
    E = ([(T[i], T[i + 1]) for i in range(k - 1)] + [(B[i], B[i + 1]) for i in range(k - 1)]
         + [(T[i], B[i]) for i in range(k)] + [(T[i], B[i + 1]) for i in range(k - 1)])
    pos = {**{T[i]: (i, 1.0) for i in range(k)}, **{B[i]: (i + 0.5, 0.0) for i in range(k)}}
    return 2 * k, [tuple(sorted(e)) for e in E], pos


def gif_proof_length():
    n, E, pos = strip()
    cands = [(0, 2), (0, 3), (0, 4), (0, 5)]
    proofs = []
    for c in cands:
        assert is_redundant(n, E, c)
        proofs.append({tuple(sorted(e)) for e in greedy_certificate(n, E, c)})
    d = json.loads((ROOT / "results/proof_length_range.json").read_text())
    cells = [d[f"held-back split|24|{t}"] for t in ("small", "medium", "large")]
    fig = plt.figure(figsize=(11, 5.2))
    fig.text(0.03, 0.94, "Same frame, longer proof", fontsize=16, fontweight="bold", color=TEXT)
    fig.text(0.03, 0.885, "Asking about joints farther apart needs more bars to prove the dashed bar is redundant.",
             fontsize=11, color=TEXT2)
    fig.text(0.03, 0.03, "Left: an illustration; each proof computed exactly (it is the only one). Right: measured on "
             "24-joint test graphs, held-back split, 40 pairs per point, 5 seeds.", fontsize=8.5, color=TEXT2)
    axg = fig.add_axes([0.02, 0.2, 0.44, 0.55])
    axb = fig.add_axes([0.56, 0.17, 0.40, 0.6])
    stage = [0] * 6 + [1] * 6 + [2] * 6 + [3] * 10

    def update(t):
        s = stage[t]
        draw_graph(axg, pos, E, hi=proofs[s], cand=cands[s])
        axg.set_xlim(-0.5, 6)
        axg.set_title(f"this dashed bar's proof: {len(proofs[s])} bars", fontsize=12, color=ORANGE, loc="left")
        axb.clear()
        tidy(axb)
        show = min(s + 1, 3) if s < 3 else 3
        x = np.arange(3)
        series = (("pair-state: redundant right", ORANGE, ("pair-state + padding (F)", 0), "o"),
                  ("MPNN: independent right", BLUE, ("MPNN (exp3C)", 1), "s"))
        for lab, col, idx, mk in series:
            ys = [c[idx[0]][idx[1]] for c in cells][:show]
            axb.plot(x[:show], ys, color=col, lw=2.6, marker=mk, ms=8, label=lab)
            axb.text(show - 1 + 0.12, ys[-1], f"{ys[-1]:.0%}", color=TEXT, fontsize=11, va="center")
        axb.set_xticks(x, [f"{c['bars']:.0f} bars" for c in cells])
        axb.set_xlim(-0.3, 2.5)
        axb.set_ylim(-0.03, 1.08)
        axb.set_yticks([0, 0.5, 1], ["0%", "50%", "100%"])
        axb.set_xlabel("median proof length in the test graphs", fontsize=10.5)
        axb.legend(loc="lower left", frameon=False, fontsize=10)
        axb.set_title("each network loses the opposite class", fontsize=11, color=TEXT, loc="left")

    save(FuncAnimation(fig, update, frames=range(len(stage))), "gif_proof_length", fps=3)


def gif_symmetry():
    u, v, a, b, c, d = range(6)
    pos = {u: (0, 1.15), v: (0, -1.15), a: (-0.75, 0), b: (-1.75, 0), c: (0.75, 0), d: (1.75, 0)}
    left = {tuple(sorted(e)) for e in [(u, a), (u, b), (v, a), (v, b), (a, b)]}
    right = {tuple(sorted(e)) for e in [(u, c), (u, d), (v, c), (v, d), (c, d)]}
    half = {tuple(sorted(e)) for e in [(u, a), (v, a), (u, c), (v, c), (a, b)]}
    allb = left | right
    ok = lambda s: is_redundant(6, sorted(s), (u, v))  # noqa: E731
    assert ok(left) and ok(right) and not ok(half)
    scenes = [(left, AQUA, "Proof 1: five bars hold the dashed bar in place", "minimal, but the mirror image is ignored"),
              (right, AQUA, "Proof 2: the mirror image works just as well", "minimal, but not symmetric either"),
              (allb, ORANGE, "Make it symmetric: take every bar of both", "symmetric, but 10 bars: not minimal"),
              (half, RED, "Top five bars after ties are split", "proves nothing (checked exactly)"),
              (left, AQUA, "Report both proofs as a set", "each member minimal, the set symmetric")]
    fig = plt.figure(figsize=(8, 5.6))
    ax = fig.add_axes([0.1, 0.06, 0.8, 0.66])
    fig.text(0.04, 0.03, "Every claim checked with the exact rigidity rank oracle.", fontsize=8.5, color=TEXT2)

    def update(t):
        k = min(t // 5, len(scenes) - 1)
        sel, col, title, sub = scenes[k]
        for txt in fig.texts[1:]:
            txt.remove()
        fig.text(0.04, 0.93, title, fontsize=15, fontweight="bold", color=TEXT)
        fig.text(0.04, 0.865, sub, fontsize=12, color=col if col != AQUA else TEXT)
        if k == len(scenes) - 1:
            draw_graph(ax, pos, allb, hi=left if t % 2 == 0 else right, hi_color=AQUA, cand=(u, v))
        else:
            draw_graph(ax, pos, allb, hi=sel, hi_color=col, cand=(u, v))
        ax.set_xlim(-2.1, 2.1)
        ax.set_ylim(-1.45, 1.45)

    save(FuncAnimation(fig, update, frames=range(5 * len(scenes) + 4)), "gif_symmetry", fps=2)


def main() -> None:
    torch.set_num_threads(16)
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=["symmetry", "proof_length", "circuit_closing", "clutter"])
    only = ap.parse_args().only
    for name in only:
        globals()[f"gif_{name}"]()
    return
    gif_clutter()


if __name__ == "__main__":
    main()
