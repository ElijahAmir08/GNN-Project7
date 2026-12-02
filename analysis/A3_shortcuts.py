"""A3: reverse-engineer each model's decision rule (see notes/preregistration.md, discovery pipeline).

Target = the model's own prediction (seed majority), NOT the true label. Feature banks: CHEAP graph statistics (no
rigidity computation) and CHEAP + RIGIDITY quantities (exact rank / nullity / rigid components / pebble work).
Interpretable surrogates (depth-3 tree, L1 logistic) are fit on all but one family group and scored by fidelity
(agreement with the model) on the held-out group. The same surrogates fit to the TRUE label give the reference: how
much of rigidity the bank itself can express. Separate fits on small (n <= 34) and large (n > 34) graphs test whether
the rule changes with size. Writes results/discovery/A3_shortcuts.md and figures/A3_coefficients.png.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.A6_complexity import GROUPS, load  # noqa: E402
from analysis.simple_models import Tree, l1_logistic, l1_predict  # noqa: E402

D = ROOT / "results/discovery"
CHEAP = ["n", "m", "density", "block", "block_edges", "block_slack", "articulation_points", "deg_mean", "deg_max",
         "tri_endpoints", "cand_dist", "kappa", "lam", "block_diam", "wl_novel_frac"]
RIGID = ["rank", "nullity", "dof", "block_rank", "block_nullity", "block_dof", "rigid_comps", "pebble_total_work"]


def mat(rows, cols):
    return np.array([[np.nan if f.get(c) is None else float(f[c]) for c in cols] for _, f, _ in rows])


def fidelity(X, y, grp, kind):
    acc = []
    for g in sorted(set(grp)):
        tr, te = grp != g, grp == g
        if te.sum() < 10 or len(set(y[tr])) < 2:
            continue
        if kind == "tree":
            p = Tree(3, 20).fit(X[tr], y[tr], None).predict_proba(X[te])
        else:
            p = l1_predict(l1_logistic(X[tr], y[tr], lam=0.02), X[te])
        acc.append(np.mean((p > 0.5) == (y[te] == 1)))
    return float(np.mean(acc)) if acc else float("nan")


def main() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = load(list(GROUPS))
    models = sorted({m for _, _, lg in rows for m in lg})
    grp = np.array([GROUPS[s] for s, _, _ in rows])
    truth = np.array([f["label"] for _, f, _ in rows])
    banks = {"cheap": CHEAP, "cheap + rigidity": CHEAP + RIGID}
    L = ["# A3: what rule did each model learn?\n",
         "Fidelity = agreement of an interpretable surrogate with the MODEL's prediction on held-out family groups. "
         "'truth' rows fit the true label (what the bank can express). A model whose predictions a cheap-statistics "
         "surrogate reproduces much better than it reproduces the truth is using cheap statistics.\n",
         "| target | tree (cheap) | L1 (cheap) | tree (cheap + rigidity) | L1 (cheap + rigidity) | model accuracy |",
         "|---|---|---|---|---|---|"]
    coefs, trees = {}, {}
    targets = {"truth": truth}
    for m in models:
        P = np.array([np.mean(lg[m]) if lg.get(m) else np.nan for _, _, lg in rows])
        targets[m] = (P > 0.5).astype(int)
    for name, y in targets.items():
        cells = []
        for bank in banks.values():
            X = mat(rows, bank)
            cells += [fidelity(X, y, grp, "tree"), fidelity(X, y, grp, "l1")]
        acc = "–" if name == "truth" else f"{np.mean(y == truth):.2f}"
        L.append(f"| {name} | " + " | ".join(f"{c:.2f}" for c in cells) + f" | {acc} |")
        X = mat(rows, CHEAP + RIGID)
        w, *_ = l1_logistic(X, y, lam=0.02)
        coefs[name] = w
        trees[name] = Tree(3, 20).fit(X, y, CHEAP + RIGID)
    L += ["\n## Does the rule change with size? Depth-3 tree on cheap + rigidity features, small vs large graphs\n"]
    for name, y in targets.items():
        for lab, sel in (("n <= 34", np.array([f["n"] <= 34 for _, f, _ in rows])),
                         ("n > 34", np.array([f["n"] > 34 for _, f, _ in rows]))):
            if sel.sum() < 60 or len(set(y[sel])) < 2:
                continue
            t = Tree(3, 20).fit(mat([r for r, s in zip(rows, sel) if s], CHEAP + RIGID), y[sel], CHEAP + RIGID)
            L += [f"\n**{name}, {lab}** (n={int(sel.sum())})\n", "```"] + t.rules() + ["```"]
    L += ["\n## Full-data trees (all graphs)\n"]
    for name, t in trees.items():
        L += [f"\n**{name}**\n", "```"] + t.rules() + ["```"]
    feats = CHEAP + RIGID
    M = np.array([np.abs(coefs[n]) for n in targets])
    fig, ax = plt.subplots(figsize=(13, 0.5 * len(targets) + 1.5))
    im = ax.imshow(M, aspect="auto", cmap="Blues")
    ax.set_xticks(range(len(feats)))
    ax.set_xticklabels(feats, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(targets)))
    ax.set_yticklabels(list(targets), fontsize=8)
    ax.set_title("Shortcut fingerprint: |L1 logistic coefficient| for predicting each model's decision")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    (D / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(D / "figures/A3_coefficients.png", dpi=150)
    (D / "A3_shortcuts.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
