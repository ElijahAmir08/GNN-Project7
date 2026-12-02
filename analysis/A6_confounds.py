"""A6 confound analysis: mathematical vs architectural vs distributional difficulty (see notes/preregistration.md,
"Discovery pipeline additions"). Redundant candidates only (witness measures exist only there).

Groups of predictors of a model's error:
  mathematical    witness size (greedy upper bound), block nullity, rigid components of the block
  architectural   witness radius beyond the model's receptive field (MPNN / GIN: 4 layers; recurrent: chosen rounds;
                  pair-state: rounds), candidate distance, block diameter
  distributional  WL neighbourhood novelty, n beyond the training maximum (31), log n
Held-out-family AUROC of the full logistic model and of the model with one group (or witness alone) dropped; the drop
is that group's unique predictive contribution. 95% CI over seeds and base structures (records of a held-out family
predicted once; bootstrap of the AUROC difference). VIFs reported. On the subset with an exact minimum witness, the
witness-only AUROC is recomputed with exact values to check the greedy estimate.
Cannot conclude: unique contribution is predictive, not causal; collinear groups can share credit.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.A6_complexity import GROUPS, load  # noqa: E402
from analysis.simple_models import auroc, l1_logistic, l1_predict  # noqa: E402
from analysis.stats import vif  # noqa: E402

D = ROOT / "results/discovery"
RECEPTIVE = {"MPNN (exp3C)": 4, "GIN (exp3D)": 4, "MPNN + localization (C)": 4, "recurrent MPNN": 10,
             "pair-state (A')": 11, "pair-state + padding (F)": 10, "certificate bottleneck (BN-C)": 4}
GROUPS_X = {"mathematical": ["witness", "block_nullity", "rigid_comps"],
            "architectural": ["radius_excess", "cand_dist", "block_diam"],
            "distributional": ["wl_novel_frac", "beyond_train_n", "log_n"]}


def design(rows, model):
    cols = [c for g in GROUPS_X.values() for c in g]
    X = []
    for _, f, _ in rows:
        v = {"witness": f["witness"], "block_nullity": f["block_nullity"], "rigid_comps": f["rigid_comps"],
             "radius_excess": (f["witness_radius"] or 0) - RECEPTIVE.get(model, 4), "cand_dist": f["cand_dist"],
             "block_diam": f["block_diam"], "wl_novel_frac": f.get("wl_novel_frac"), "beyond_train_n": float(f["n"] > 31),
             "log_n": np.log(f["n"])}
        X.append([np.nan if v[c] is None else float(v[c]) for c in cols])
    return np.array(X), cols


def heldout_scores(X, err, grp, cols_idx):
    """Out-of-family predicted error probability for every record (one fit per held-out family)."""
    s = np.full(len(err), np.nan)
    for g in sorted(set(grp)):
        tr, te = grp != g, grp == g
        ok = ~np.isnan(X[:, cols_idx]).any(1)
        if (tr & ok).sum() < 30 or len(set(err[tr & ok])) < 2:
            continue
        mdl = l1_logistic(X[tr & ok][:, cols_idx], err[tr & ok], lam=0.0, steps=1500)
        s[te & ok] = l1_predict(mdl, X[te & ok][:, cols_idx])
    return s


def fam_auc(s, err, grp):
    a = [auroc(s[(grp == g) & ~np.isnan(s)], err[(grp == g) & ~np.isnan(s)]) for g in sorted(set(grp))]
    return float(np.nanmean(a))


def main() -> None:
    rows = [x for x in load(list(GROUPS)) if x[1]["label"] == 1]
    grp = np.array([GROUPS[s] for s, _, _ in rows])
    clus = np.array([f"{s}:{f['graph_id'].rsplit('_', 1)[0]}" for s, f, _ in rows])
    models = sorted({m for _, _, lg in rows for m in lg})
    L = ["# A6 confounds: unique predictive contribution of each group to held-out-family error prediction\n",
         "Redundant candidates. 'full' = all groups; 'drop X' = AUROC lost when group X is removed (positive = X carries "
         "information the others do not). 95% CI over seeds and base structures.\n",
         "| model | full AUROC | drop mathematical | drop architectural | drop distributional | drop witness only |",
         "|---|---|---|---|---|---|"]
    rng = np.random.default_rng(0)
    for m in models:
        X, cols = design(rows, m)
        allidx = list(range(len(cols)))
        seeds = len(rows[0][2].get(m, []))
        if not seeds:
            continue
        drops = {k: [] for k in ("mathematical", "architectural", "distributional", "witness")}
        full_auc = []
        boot = {k: [] for k in drops}
        for sd in range(seeds):
            err = np.array([int(lg[m][sd] <= 0.5) for _, _, lg in rows])  # truth is redundant: error = predicted independent
            s_full = heldout_scores(X, err, grp, allidx)
            full_auc.append(fam_auc(s_full, err, grp))
            for k in drops:
                keep = [i for i, c in enumerate(cols) if (c != "witness" if k == "witness" else c not in GROUPS_X[k])]
                s_k = heldout_scores(X, err, grp, keep)
                drops[k].append(full_auc[-1] - fam_auc(s_k, err, grp))
                uc = np.unique(clus)
                idx = {c: np.where(clus == c)[0] for c in uc}
                for _ in range(200):
                    pick = np.concatenate([idx[c] for c in rng.choice(uc, len(uc))])
                    boot[k].append(fam_auc(s_full[pick], err[pick], grp[pick]) - fam_auc(s_k[pick], err[pick], grp[pick]))
        cells = [f"{np.mean(full_auc):.2f}"] + [f"{np.mean(drops[k]):+.3f} [{np.nanpercentile(boot[k], 2.5):+.3f}, "
                                                 f"{np.nanpercentile(boot[k], 97.5):+.3f}]" for k in drops]
        L.append(f"| {m} | " + " | ".join(cells) + " |")
    X, cols = design(rows, "MPNN (exp3C)")
    L += ["\n## Collinearity (variance inflation factors, MPNN receptive field)\n", "| " + " | ".join(cols) + " |",
          "|" + "---|" * len(cols), "| " + " | ".join(f"{v:.1f}" for v in vif(X)) + " |"]
    ex = D / "exact_witness.json"
    if ex.exists():
        exact = {g: e for g, _, e in json.loads(ex.read_text())}
        sub = [(i, exact[f["graph_id"]]) for i, (_, f, _) in enumerate(rows) if f["graph_id"] in exact]
        if len(sub) > 30:
            L += [f"\n## Greedy vs exact witness as a predictor ({len(sub)} records with an exact minimum)\n",
                  "| model | witness-only AUROC (greedy) | (exact) |", "|---|---|---|"]
            ii = np.array([i for i, _ in sub])
            ev = np.array([e for _, e in sub], float)
            gv = np.array([rows[i][1]["witness"] for i in ii], float)
            for m in models:
                if not rows[0][2].get(m):
                    continue
                err = np.array([np.mean([p <= 0.5 for p in rows[i][2][m]]) > 0.5 for i in ii]).astype(int)
                L.append(f"| {m} | {auroc(gv, err):.2f} | {auroc(ev, err):.2f} |")
    (D / "A6_confounds.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
