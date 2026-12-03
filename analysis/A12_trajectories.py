"""A12: representation trajectories under controlled graph edits (pre-registered Dec 3).

T1 irrelevant attachment (one tree vertex per step at one original vertex; label fixed), T2 relevant growth (one
Henneberg-I vertex in the candidate's block per step; label fixed), T3 independent edges added to truth-redundant
records (label stays redundant), T4 circuit closing (discovery matroid sequences; label flips at k*), T5 certificate
edges removed one at a time (label from the oracle). 40 trajectories per type (T4: 40 circuit + 40 laman).
Directions (fit on the D4 training split of decision-layer head vectors): decision (logistic on the label), density
(ridge on m/n), size (ridge on log n). Decision-direction changes are in units of the D4 class-mean separation;
density / size changes in units of the D4 standard deviation of that projection (the class-mean separation is ~0 for
them by D4's matching). Never reads the confirm splits.

Usage: python -m analysis.A12_trajectories
"""

from __future__ import annotations

import collections
import json
import random
import sys
import zlib
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.reps import MODELS, decision_key, load_models, reps  # noqa: E402
from scripts.build_cert_targets import greedy_certificate  # noqa: E402
from scripts.build_mech_sets import grow_block  # noqa: E402
from scripts.diag_common import fit_logistic, ms, records  # noqa: E402
from src.oracle import is_redundant, rigidity_rank  # noqa: E402

OUT = ROOT / "results/discovery/A12_trajectories.md"
DATA = ROOT / "data_new/generated/a12_trajectories.json"
FAM = ("cx_body", "cx_twin", "cx_bodybar", "cx_ear")


def step(r, k, edges, n=None, label=None):
    return dict(r, graph_id=f"{r['graph_id']}~{k}", num_nodes=n or r["num_nodes"],
                edges=[list(e) for e in sorted(edges)], label=r["label"] if label is None else label)


def t1(r, rng, steps=40):
    E, n = {tuple(e) for e in r["edges"]}, r["num_nodes"]
    anchor = rng.randrange(n)
    att, out = [anchor], [step(r, 0, E)]
    for k in range(1, steps + 1):
        E.add((rng.choice(att), n))
        att.append(n)
        n += 1
        out.append(step(r, k, E, n))
    return out


def t2(r, rng, steps=40):
    out, cur = [step(r, 0, {tuple(e) for e in r["edges"]})], r
    for k in range(1, steps + 1):
        cur = grow_block(cur, rng, 1)
        out.append(step(r, k, {tuple(e) for e in cur["edges"]}, cur["num_nodes"]))
    return out


def t3(r, rng, steps=10):
    n, E, c = r["num_nodes"], {tuple(e) for e in r["edges"]}, tuple(r["candidate_edge"])
    out = [step(r, 0, E)]
    non = [(a, b) for a in range(n) for b in range(a + 1, n) if (a, b) not in E and (a, b) != c]
    rng.shuffle(non)
    rank = rigidity_rank(n, sorted(E))
    for e in non:
        if len(out) > steps:
            break
        r2 = rigidity_rank(n, sorted(E | {e}))
        if r2 > rank:
            E.add(e)
            rank = r2
            out.append(step(r, len(out), E))
    assert all(is_redundant(n, x["edges"], c) for x in out[-1:])
    return out


def t5(r, rng, steps=5):
    n, E, c = r["num_nodes"], {tuple(e) for e in r["edges"]}, tuple(r["candidate_edge"])
    cert = list(greedy_certificate(n, sorted(E), c))
    rng.shuffle(cert)
    out = [step(r, 0, E, label=1)]
    for k, e in enumerate(cert[:steps], 1):
        E.discard(tuple(e))
        out.append(step(r, k, E, label=int(is_redundant(n, sorted(E), c))))
    return out


def build():
    if DATA.exists():
        return json.loads(DATA.read_text())
    mech = records("mech_sets.json")
    d4 = [r for r in mech if r["mech_family"] in FAM and r["intervention"] == "none"]
    rng = random.Random(12)
    src = rng.sample(d4, 40)
    red = rng.sample([r for r in d4 if r["label"] == 1], 40)
    T = {"T1 attachment": [t1(r, random.Random(i)) for i, r in enumerate(src)],
         "T2 block growth": [t2(r, random.Random(100 + i)) for i, r in enumerate(src)],
         "T3 independent edges": [t3(r, random.Random(200 + i)) for i, r in enumerate(red)],
         "T5 certificate removal": [t5(r, random.Random(300 + i)) for i, r in enumerate(red)]}
    seqs = collections.defaultdict(list)
    for r in records("discovery_matroid_sequences.json"):
        seqs[(r["family"], r["seq"])].append(r)
    for fam in ("circuit", "laman"):
        keys = sorted(k for k in seqs if k[0] == fam)
        pick = random.Random(13).sample(keys, 40)
        T[f"T4 closing ({fam})"] = [sorted(seqs[k], key=lambda x: x["k"]) for k in pick]
    DATA.write_text(json.dumps(T))
    return T


def main() -> None:
    torch.set_num_threads(8)
    T = build()
    mech = records("mech_sets.json")
    d4 = [r for r in mech if r["mech_family"] in FAM and r["intervention"] == "none"]
    tr = [r for r in d4 if zlib.crc32(r["pair_id"].encode()) % 10 < 7]
    res = collections.defaultdict(lambda: collections.defaultdict(list))
    for run, label in MODELS.items():
        for seed, m in load_models(run):
            key = decision_key(m)
            Z = reps(m, tr)[key][0]
            y = np.array([r["label"] for r in tr])
            dens = np.array([len(r["edges"]) / r["num_nodes"] for r in tr])
            logn = np.log([r["num_nodes"] for r in tr])
            mu, sd = Z.mean(0), Z.std(0) + 1e-6
            A = (Z - mu) / sd
            w, b = fit_logistic(A, y, l2=1e-2)
            dirs = {"decision": w / np.linalg.norm(w)}
            for nm, t in (("density", dens), ("size", logn)):
                v = np.linalg.solve(A.T @ A + np.eye(A.shape[1]), A.T @ (t - t.mean()))
                dirs[nm] = v / np.linalg.norm(v)
            pj = {k: A @ v for k, v in dirs.items()}
            sep = pj["decision"][y == 1].mean() - pj["decision"][y == 0].mean()
            mid = 0.5 * (pj["decision"][y == 1].mean() + pj["decision"][y == 0].mean())
            unit = {"decision": abs(sep), "density": pj["density"].std(), "size": pj["size"].std()}
            orient = np.sign(sep)  # positive = toward redundant
            for tname, trajs in T.items():
                R = collections.defaultdict(list)
                for traj in trajs:
                    Zt = (reps(m, traj)[key][0] - mu) / sd
                    p = {k: Zt @ v for k, v in dirs.items()}
                    dec = orient * (p["decision"] - mid) / unit["decision"]  # > 0: redundant side
                    labs = [x["label"] for x in traj]
                    R["rel change"].append(np.linalg.norm(Zt[-1] - Zt[0]) / (np.linalg.norm(Zt[0]) + 1e-9))
                    R["density drift (SD)"].append((p["density"][-1] - p["density"][0]) / unit["density"])
                    R["size drift (SD)"].append((p["size"][-1] - p["size"][0]) / unit["size"])
                    if tname.startswith(("T1", "T2", "T3")):
                        wrong = -1 if labs[0] == 1 else 1
                        R["decision drift to wrong class (sep)"].append(wrong * (dec[-1] - dec[0]))
                        R["ends on wrong side"].append(float(np.sign(dec[-1]) == wrong))
                    else:
                        flip = next((k for k in range(1, len(labs)) if labs[k] != labs[0]), None)
                        if flip is None:
                            continue
                        dd = np.diff(dec) * (1 if labs[flip] == 1 else -1)  # change toward the new label
                        others = np.delete(dd, flip - 1)
                        R["jump at label change"].append(float(len(others) > 0 and dd[flip - 1] > np.percentile(others, 90)))
                        R["share of decision change at label change"].append(
                            abs(dd[flip - 1]) / (np.abs(dd).sum() + 1e-9))
                        if tname.startswith("T4"):
                            first = next((k for k in range(len(dec)) if dec[k] > 0), None)
                            R["crosses midpoint before k*"].append(float(first is not None and first < flip))
                for c, v in R.items():  # one value per seed: the mean over trajectories
                    res[(tname, label)][c].append(float(np.mean(v)))
            print(label, seed, flush=True)
    cols = ["rel change", "decision drift to wrong class (sep)", "ends on wrong side", "jump at label change",
            "share of decision change at label change", "crosses midpoint before k*", "density drift (SD)",
            "size drift (SD)"]
    lines = ["# A12: representation trajectories under controlled edits (descriptive; mean ± std over 5 seeds)", "",
             "Decision-layer head vector. 'decision drift' = change along the decision direction toward the wrong class, "
             "in D4 class-mean separations (label-preserving edits: T1-T3); 'jump at label change' = the step where the "
             "oracle label changes moves the decision projection more than the 90th percentile of the other steps "
             "(T4, T5); 'crosses midpoint before k*' = the projection reaches the redundant side before the circuit "
             "closes. Density / size drift in D4 standard deviations.", ""]
    for tname in T:
        lines += [f"## {tname} ({len(T[tname])} trajectories)", "", "| model | " + " | ".join(cols) + " |",
                  "|---|" + "---|" * len(cols)]
        for label in MODELS.values():
            R = res[(tname, label)]
            lines.append(f"| {label} | " + " | ".join(ms(R[c]) if R.get(c) else "–" for c in cols) + " |")
        lines.append("")
    # per-seed rates for the pre-registered T4 test are the means above; decision
    lines += ["## H-A12 (i) decision, T4", ""]
    for fam in ("circuit", "laman"):
        jr = {lab: np.mean(res[(f"T4 closing ({fam})", lab)]["jump at label change"]) for lab in MODELS.values()}
        pm = {lab: np.mean(res[(f"T4 closing ({fam})", lab)]["crosses midpoint before k*"]) for lab in MODELS.values()}
        lines.append(f"- {fam}: jump rate " + ", ".join(f"{k} {v:.2f}" for k, v in jr.items())
                     + "; premature crossing " + ", ".join(f"{k} {v:.2f}" for k, v in pm.items()))
    OUT.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
