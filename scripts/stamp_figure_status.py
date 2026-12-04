"""Add a status banner to the top of older or diagnostic figures, so their status is visible wherever they are seen.

Idempotent: a stamped file's hash is recorded in figures/status_stamps.json and it is not stamped twice. Regenerating
a figure from its script gives the clean version; re-run this script afterwards. Current figures (figures/paper/,
figures/presentation_main.png, figures/failure_growth.png) are not stamped. The full index is figures/README.md.

Usage: python scripts/stamp_figure_status.py
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REC = ROOT / "figures/status_stamps.json"
EARLY = ("EARLY RESULT, Nov 19 (before the controlled benchmarks, Experiments 2-8). Numbers are valid for what was "
         "measured; current findings: figures/README.md")
D = "results/discovery/figures/"
STATUS = {
    "figures/fig1_accuracy.png": ("#f2a600", EARLY),
    "figures/fig2_certificate_acceptance.png": ("#f2a600", EARLY),
    "figures/fig3_explainers.png": ("#f2a600", EARLY),
    "figures/fig4_rule_tests.png": ("#f2a600", EARLY + ". The 1-sum law was later solved exactly by block localization"),
    "figures/fig5_reach_and_size.png": ("#f2a600", EARLY + ". Size was later shown to be the main factor (Exp 5)"),
    "figures/fig6_wl_family.png": ("#00b894", "Nov 19, STILL CURRENT: a proved result (1-WL limitation)"),
    D + "A3_coefficients.png": ("#9a9a9a", "ANALYSIS DIAGNOSTIC, Dec 2, exploratory: surrogate rules consistent with "
                                           "behaviour, not the model's mechanism"),
    D + "A3_falsification.png": ("#9a9a9a", "ANALYSIS DIAGNOSTIC, Dec 2, exploratory (weak test for MPNN/GIN: "
                                            "surrogate fidelity at chance on large graphs)"),
    D + "A4_drift_a4_discovery.png": ("#9a9a9a", "ANALYSIS DIAGNOSTIC, Dec 2, discovery split (confirmed: see the "
                                                 "a4_confirm version)"),
    D + "A4_drift_a4_confirm.png": ("#00b894", "ANALYSIS DIAGNOSTIC, Dec 3, CONFIRMED on the held-back split"),
    D + "A4_surface_a4_discovery.png": ("#9a9a9a", "ANALYSIS DIAGNOSTIC, Dec 2, discovery split (confirmed: see the "
                                                   "a4_confirm version)"),
    D + "A4_surface_a4_confirm.png": ("#00b894", "ANALYSIS DIAGNOSTIC, Dec 3, CONFIRMED on the held-back split. Clean "
                                                 "version: figures/failure_growth.png"),
    D + "A6_controlled_witness_a6_discovery.png": ("#9a9a9a", "ANALYSIS DIAGNOSTIC, Dec 2, discovery split (confirmed: "
                                                              "see the a6_confirm version)"),
    D + "A6_controlled_witness_a6_confirm.png": ("#00b894", "ANALYSIS DIAGNOSTIC, Dec 3, CONFIRMED on the held-back "
                                                            "split. Clean version: figures/failure_growth.png panel 3"),
    D + "A6_predictors.png": ("#9a9a9a", "ANALYSIS DIAGNOSTIC, Dec 2, exploratory: no unique contribution of witness "
                                         "size (collinear predictors)"),
    D + "matroid_transition.png": ("#9a9a9a", "ANALYSIS DIAGNOSTIC, Dec 2. Clean version: "
                                              "figures/paper/fig_circuit_closing.png"),
}


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def stamp(path, color, text):
    img = mpimg.imread(path)
    h, w = img.shape[:2]
    band = max(46, int(0.055 * h))
    dpi = 100
    fig = plt.figure(figsize=(w / dpi, (h + band) / dpi), dpi=dpi)
    ax = fig.add_axes([0, 0, 1, h / (h + band)])
    ax.imshow(img)
    ax.axis("off")
    bx = fig.add_axes([0, h / (h + band), 1, band / (h + band)])
    bx.set_facecolor(color)
    bx.set_xticks([])
    bx.set_yticks([])
    for s in bx.spines.values():
        s.set_visible(False)
    size = min(14, max(9, band * 0.32))
    bx.text(0.01, 0.5, text, transform=bx.transAxes, va="center", ha="left", fontsize=size,
            color="#191919" if color != "#9a9a9a" else "white", fontweight="bold", wrap=True)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def main() -> None:
    rec = json.loads(REC.read_text()) if REC.exists() else {}
    for rel, (color, text) in STATUS.items():
        p = ROOT / rel
        if not p.exists():
            print("missing", rel)
            continue
        if rec.get(rel) == sha(p):
            print("already stamped", rel)
            continue
        stamp(p, color, text)
        rec[rel] = sha(p)
        print("stamped", rel)
    REC.write_text(json.dumps(rec, indent=1) + "\n")


if __name__ == "__main__":
    main()
