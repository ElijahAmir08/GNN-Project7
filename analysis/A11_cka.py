"""A11: linear CKA between pair-state A' and pair-state F, round by round (pre-registered Dec 3).

Identical inputs (60 graphs each from D4, ctx40, blk40; same base pairs). Primary unit: every pair state z_ij (i < j)
of every graph, concatenated; secondary: the candidate z_uv. Rounds 1-10 for every run. Between-condition = A' x F
seed pairs (25); within = A' pairs and F pairs (10 each). Round t is "diverged" if the mean between-condition CKA(t, t)
is below the smallest within-condition CKA(t, t).

Usage: python -m analysis.A11_cka
"""

from __future__ import annotations

import collections
import itertools
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.A10_rsa import pick_pairs  # noqa: E402
from analysis.reps import load_models  # noqa: E402
from scripts.diag_common import records  # noqa: E402
from scripts.mech_probe import pair_state_rounds  # noqa: E402
from src.data import record_to_data  # noqa: E402

OUT = ROOT / "results/discovery/A11_cka.md"
ROUNDS = list(range(1, 11))


def cka(X, Y):
    X = X - X.mean(0)
    Y = Y - Y.mean(0)
    return float(np.linalg.norm(Y.T @ X) ** 2 / (np.linalg.norm(X.T @ X) * np.linalg.norm(Y.T @ Y)))


@torch.no_grad()
def states(m, recs):
    """round -> (all pair states [P, d], candidate states [n_recs, d])."""
    allp = {t: [] for t in ROUNDS}
    cand = {t: [] for t in ROUNDS}
    for r in recs:
        d = record_to_data(r)
        zs = pair_state_rounds(m, d, ROUNDS)
        n = r["num_nodes"]
        iu = torch.triu_indices(n, n, 1)
        u, v = r["candidate_edge"]
        for t in ROUNDS:
            allp[t].append(zs[t][iu[0], iu[1]].numpy())
            cand[t].append(zs[t][u, v].numpy())
    return {t: (np.concatenate(allp[t]), np.array(cand[t])) for t in ROUNDS}


def main() -> None:
    torch.set_num_threads(8)
    mech = records("mech_sets.json")
    fam = ("cx_body", "cx_twin", "cx_bodybar", "cx_ear")
    d4 = pick_pairs([r for r in mech if r["mech_family"] in fam and r["intervention"] == "none"], 60, 5)
    keep = {r["mech_source"] for r in d4}
    sets = {"D4": d4}
    for k in ("ctx40", "blk40"):
        by = {r["mech_source"]: r for r in mech if r["mech_family"] in fam and r["intervention"] == k}
        sets[k] = [by[s] for s in sorted(keep, key=lambda s: [x["mech_source"] for x in d4].index(s)) if s in by]
    lines = ["# A11: linear CKA, pair-state A' vs F (descriptive; same inputs, rounds 1-10)", "",
             "between = mean over 25 A' x F seed pairs; within A' / within F = mean (min) over 10 seed pairs. "
             "'diverged' = between < min(within A', within F). Similarity is not mechanism.", ""]
    for name, rs in sets.items():
        S = {"A'": [states(m, rs) for _, m in load_models("pairstate_circ")],
             "F": [states(m, rs) for _, m in load_models("e6F_pairstate")]}
        for unit, ui in (("all pair states", 0), ("candidate z_uv", 1)):
            res = collections.defaultdict(list)
            for t in ROUNDS:
                for a, b in itertools.product(S["A'"], S["F"]):
                    res[("between", t)].append(cka(a[t][ui], b[t][ui]))
                for c in ("A'", "F"):
                    for a, b in itertools.combinations(S[c], 2):
                        res[(f"within {c}", t)].append(cka(a[t][ui], b[t][ui]))
            lines += [f"## {name} ({len(rs)} graphs), {unit}", "",
                      "| round | between | within A' (min) | within F (min) | diverged |", "|---|---|---|---|---|"]
            div = {}
            for t in ROUNDS:
                bt = np.mean(res[("between", t)])
                wa, wf = res[("within A'", t)], res[("within F", t)]
                div[t] = bt < min(min(wa), min(wf))
                lines.append(f"| {t} | {bt:.3f} | {np.mean(wa):.3f} ({min(wa):.3f}) | {np.mean(wf):.3f} ({min(wf):.3f}) "
                             f"| {'yes' if div[t] else 'no'} |")
            if any(div[t] for t in ROUNDS if t <= 3):
                v = "early divergence"
            elif any(div[t] for t in ROUNDS if t >= 7):
                v = "late only"
            else:
                v = "none"
            lines += ["", f"Decision ({name}, {unit}): **{v}**", ""]
            print(name, unit, v, flush=True)
    OUT.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
