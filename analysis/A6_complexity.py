"""A6: which structural quantity predicts model failure? (see notes/preregistration.md, discovery pipeline)

(1) Observational, across benchmark families: for each model and seed, error = wrong prediction. Univariate logistic
    error ~ measure, fit on all but one family group and scored by AUROC on the held-out group (leave-one-family-out),
    averaged over held-out groups and seeds. Also the gain of [log n + measure] over log n alone. Redundant and
    independent records are analysed separately (witness measures exist only for redundant candidates).
(2) Controlled (A6 witness sets): block size fixed by design, witness size varied; pair accuracy per cell, and the
    accuracy change from small to large witness at fixed block size (bootstrap CI over pairs and seeds).
Writes results/discovery/A6_complexity.md and figures/A6_*.png.
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.simple_models import auroc, l1_logistic, l1_predict  # noqa: E402

D = ROOT / "results/discovery"
GROUPS = {"d4": "D4", "d4l": "D4L", "d1_shallow": "D1", "d1_deep": "D1", "v2_deep": "v2", "hard_eval": "hard_eval",
          "ood_suite": "ood_suite"}
MEASURES = {"log n": lambda f: np.log(f["n"]), "log block": lambda f: np.log(max(f["block"], 1)),
            "witness size": lambda f: f["witness"], "witness radius": lambda f: f["witness_radius"],
            "block nullity": lambda f: f["block_nullity"], "rigid components": lambda f: f["rigid_comps"],
            "log pebble work": lambda f: np.log1p(f["pebble_cand_work"]), "WL novelty": lambda f: f.get("wl_novel_frac"),
            "u-v connectivity": lambda f: f["kappa"], "block diameter": lambda f: f["block_diam"],
            "candidate distance": lambda f: f["cand_dist"]}


def val(fn, f):
    try:
        v = fn(f)
        return np.nan if v is None else float(v)
    except (TypeError, KeyError, ValueError):
        return np.nan


def load(sets):
    rows = []
    for s in sets:
        fp, lp = D / "oracle_features" / f"{s}.json", D / "logits" / f"{s}.json"
        if not (fp.exists() and lp.exists()):
            continue
        feats, logits = json.loads(fp.read_text()), json.loads(lp.read_text())
        for i, f in enumerate(feats):
            rows.append((s, f, {m: [ps[i] for ps in v] for m, v in logits.items()}))
    return rows


def heldout_auc(X, err, grp, cols):
    aucs = []
    for g in sorted(set(grp)):
        tr, te = grp != g, grp == g
        Xtr, Xte = X[tr][:, cols], X[te][:, cols]
        ok_tr = ~np.isnan(Xtr).any(1)
        ok_te = ~np.isnan(Xte).any(1)
        if ok_tr.sum() < 30 or ok_te.sum() < 10 or len(set(err[te][ok_te])) < 2 or len(set(err[tr][ok_tr])) < 2:
            continue
        mdl = l1_logistic(Xtr[ok_tr], err[tr][ok_tr], lam=0.0, steps=1500)
        aucs.append(auroc(l1_predict(mdl, Xte[ok_te]), err[te][ok_te]))
    return float(np.nanmean(aucs)) if aucs else float("nan")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--controlled", default="a6_discovery")
    args = p.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    (D / "figures").mkdir(parents=True, exist_ok=True)
    rows = load(list(GROUPS))
    models = sorted({m for _, _, lg in rows for m in lg})
    names = list(MEASURES)
    L = ["# A6: which structural quantity predicts failure?\n",
         "Held-out-family AUROC of a univariate logistic model of the error (0.5 = no information; below 0.5 = the "
         "relationship learned on the other families REVERSES on the held-out family); "
         "'gain over log n' = AUROC of [log n + measure] minus AUROC of log n alone. Mean over seeds.\n"]
    table = {}
    for subset, lab in (("redundant", 1), ("independent", 0)):
        sub = [(s, f, lg) for s, f, lg in rows if f["label"] == lab]
        if not sub:
            continue
        X = np.array([[val(MEASURES[k], f) for k in names] for _, f, _ in sub])
        grp = np.array([GROUPS[s] for s, _, _ in sub])
        L += [f"\n## {subset} candidates ({len(sub)} records)\n", "| model | " + " | ".join(names) + " |",
              "|---|" + "---|" * len(names)]
        for m in models:
            seeds = len(sub[0][2].get(m, []))
            if not seeds:
                continue
            per = collections.defaultdict(list)
            gain = collections.defaultdict(list)
            for sd in range(seeds):
                err = np.array([int((lg[m][sd] > 0.5) != (f["label"] == 1)) for _, f, lg in sub])
                base = heldout_auc(X, err, grp, [0])
                for j, k in enumerate(names):
                    per[k].append(heldout_auc(X, err, grp, [j]))
                    if j:
                        gain[k].append(heldout_auc(X, err, grp, [0, j]) - base)
            table[(subset, m)] = {k: float(np.nanmean(v)) for k, v in per.items()}
            L.append(f"| {m} | " + " | ".join(f"{np.nanmean(per[k]):.2f}" + (f" ({np.nanmean(gain[k]):+.2f})" if k in gain else "")
                                              for k in names) + " |")
    # controlled witness sets
    cp = D / "logits" / f"{args.controlled}.json"
    if cp.exists():
        from analysis.sets import load_set
        recs = load_set(args.controlled)
        lg = json.loads(cp.read_text())
        L += [f"\n## Controlled: {args.controlled} (block size fixed, witness size varied); pair accuracy\n"]
        cells = sorted({(r["block_target"], r["size_tag"]) for r in recs}, key=lambda c: (c[0], ["small", "medium", "large"].index(c[1])))
        L += ["| model | " + " | ".join(f"b={b} {t}" for b, t in cells) + " | large - small at fixed b (mean) |",
              "|---|" + "---|" * (len(cells) + 1)]
        fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
        for m, ps in lg.items():
            accs = {}
            for c in cells:
                idx = [i for i, r in enumerate(recs) if (r["block_target"], r["size_tag"]) == c]
                pairs = collections.defaultdict(list)
                for i in idx:
                    pairs[recs[i]["pair_id"]].append(i)
                accs[c] = float(np.mean([np.mean([all((ps[s][i] > 0.5) == (recs[i]["label"] == 1) for i in v)
                                                  for v in pairs.values()]) for s in range(len(ps))]))
            diff = np.mean([accs[(b, "large")] - accs[(b, "small")] for b in sorted({c[0] for c in cells})
                            if (b, "large") in accs and (b, "small") in accs])
            L.append(f"| {m} | " + " | ".join(f"{accs[c]:.2f}" for c in cells) + f" | {diff:+.2f} |")
            for ax, b in zip(axes, sorted({c[0] for c in cells})):
                ax.plot(["small", "medium", "large"], [accs.get((b, t), np.nan) for t in ("small", "medium", "large")],
                        marker="o", label=m)
                ax.set_title(f"block size {b}")
                ax.set_xlabel("witness (circuit) size")
        axes[0].set_ylabel("pair accuracy")
        axes[-1].legend(fontsize=7, loc="lower left")
        fig.tight_layout()
        fig.savefig(D / f"figures/A6_controlled_witness_{args.controlled}.png", dpi=150)
    if table:
        fig, ax = plt.subplots(figsize=(12, 4))
        ms = [m for (s, m) in table if s == "redundant"]
        w = 0.8 / max(len(ms), 1)
        for i, m in enumerate(ms):
            ax.bar(np.arange(len(names)) + i * w, [table[("redundant", m)][k] for k in names], w, label=m)
        ax.axhline(0.5, color="gray", lw=0.8)
        ax.set_xticks(np.arange(len(names)) + 0.4)
        ax.set_xticklabels(names, rotation=30, ha="right")
        ax.set_ylabel("held-out-family AUROC of error")
        ax.set_title("Which quantity predicts failure? (redundant candidates)")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(D / "figures/A6_predictors.png", dpi=150)
    (D / f"A6_complexity_{args.controlled}.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
