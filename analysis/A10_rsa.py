"""A10: representational similarity analysis (pre-registered Dec 3; see notes/preregistration.md).

Neural RDM 1 - cos(z_i, z_j) per model / seed / layer vs mathematical RDMs, on hard_eval (small), D4, ctx40, blk40 and
D4L 51+. Spearman over upper triangles; partial (controlling |d log n|, |d density|, degree-histogram L1, on ranks);
matched (entries with |d log n| < 0.05 and |d m/n| < 0.05); Mantel permutation p for the label RDM. Untrained
networks give the floor. Never reads the confirm splits.

Usage: python -m analysis.A10_rsa
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

import collections  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import sys  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.reps import MODELS, light_features, load_models, rank_avg, reps  # noqa: E402
from scripts.diag_common import ms, records  # noqa: E402

OUT = ROOT / "results/discovery/A10_rsa.md"
CACHE = ROOT / "results/discovery/A10_features.json"
MATH = ["logn", "m", "density", "deg", "nullity", "dof", "block_dof", "rigid_comps", "label", "witness"]
STRUCT = ["logn", "m", "density", "deg"]
RIGID = ["nullity", "dof", "block_dof", "rigid_comps", "label", "witness"]


def pick_pairs(rs, k, seed):
    by = collections.defaultdict(list)
    for r in rs:
        by[r["pair_id"]].append(r)
    ids = sorted(by)
    random.Random(seed).shuffle(ids)
    out = []
    for i in ids:
        if len(out) + len(by[i]) > k:
            break
        out += by[i]
    return out


def build_sets():
    mech = records("mech_sets.json")
    fam = ("cx_body", "cx_twin", "cx_bodybar", "cx_ear")
    d4 = [r for r in mech if r["mech_family"] in fam and r["intervention"] == "none"]
    d4s = pick_pairs(d4, 400, 0)
    keep = {r["mech_source"] for r in d4s}
    var = {k: [r for r in mech if r["mech_family"] in fam and r["intervention"] == k and r["mech_source"] in keep]
           for k in ("ctx40", "blk40")}
    he = records("hard_eval.json", "test")
    he = random.Random(1).sample(he, min(400, len(he)))
    large = [r for r in mech if r["mech_family"] == "D4L 51+" and r["intervention"] == "none"]
    return {"hard_eval (small)": he, "D4": d4s, "ctx40": var["ctx40"], "blk40": var["blk40"], "D4L 51+": large}


def math_rdms(feats):
    """Upper-triangle vectors per mathematical quantity (NaN where undefined)."""
    n = len(feats)
    iu = np.triu_indices(n, 1)
    out = {}
    for k in MATH:
        if k == "deg":
            D = np.array([f["deg"] for f in feats])
            M = np.abs(D[:, None, :] - D[None, :, :]).sum(-1)
        else:
            x = np.array([np.nan if f[k] is None else f[k] for f in feats], float)
            M = (x[:, None] != x[None, :]).astype(float) if k == "label" else np.abs(x[:, None] - x[None, :])
        out[k] = M[iu]
    return out


def neural_rdm(Z):
    Zn = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12)
    D = 1 - Zn @ Zn.T
    return D[np.triu_indices(len(Z), 1)]


def partial(rx, ry, C):
    """Pearson correlation of rank vectors rx, ry after regressing out control rank columns C."""
    A = np.c_[C, np.ones(len(C))]
    ex = rx - A @ np.linalg.lstsq(A, rx, rcond=None)[0]
    ey = ry - A @ np.linalg.lstsq(A, ry, rcond=None)[0]
    return float(np.corrcoef(ex, ey)[0, 1])


def analyse(Z, M, R, ctrl, matched, perms=0, seed=0):
    d = neural_rdm(Z)
    rd = rank_avg(d)
    res = {}
    for k in MATH:
        ok = ~np.isnan(M[k])
        if ok.sum() < 50 or np.nanstd(M[k][ok]) == 0:
            res[k] = np.nan
            continue
        res[k] = float(np.corrcoef(rank_avg(d[ok]), rank_avg(M[k][ok]))[0, 1]) if not ok.all() else \
            float(np.corrcoef(rd, R[k])[0, 1])
    res["partial label"] = partial(rd, R["label"], ctrl) if np.std(R["label"]) > 0 else np.nan
    ok_m = matched.sum() >= 50 and np.std(M["label"][matched]) > 0
    res["matched label"] = float(np.corrcoef(rank_avg(d[matched]), rank_avg(M["label"][matched]))[0, 1]) \
        if ok_m else np.nan
    if perms:
        n = Z.shape[0]
        rng = np.random.default_rng(seed)
        obs, hits = res["label"], 0
        for _ in range(perms):
            p = rng.permutation(n)
            dp = neural_rdm(Z[p])
            hits += np.corrcoef(rank_avg(dp), R["label"])[0, 1] >= obs
        res["mantel p"] = (hits + 1) / (perms + 1)
    return res


def main() -> None:
    torch.set_num_threads(4)
    sets = build_sets()
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    with Pool(48) as pool:
        for name, rs in sets.items():
            todo = [r for r in rs if r["graph_id"] not in cache]
            for r, f in zip(todo, pool.map(light_features, todo, chunksize=2)):
                cache[r["graph_id"]] = f
            print(name, len(rs), "records, features ready", flush=True)
    CACHE.write_text(json.dumps(cache))
    table = collections.defaultdict(lambda: collections.defaultdict(list))
    for name, rs in sets.items():
        feats = [cache[r["graph_id"]] for r in rs]
        M = math_rdms(feats)
        R = {k: rank_avg(v) for k, v in M.items() if not np.isnan(v).any()}
        ctrl = np.c_[R["logn"], R["density"], R["deg"]]
        matched = (M["logn"] < 0.05) & (M["density"] < 0.05)
        for run, label in MODELS.items():
            for untrained in (False, True):
                tag = "untrained" if untrained else "trained"
                for seed, m in load_models(run, untrained):
                    H = reps(m, rs)
                    for key, (Hh, _P) in H.items():
                        perms = 200 if (key in ("all", "chosen") and not untrained) else 0
                        r_ = analyse(Hh, M, R, ctrl, matched, perms=perms, seed=seed)
                        for k, v in r_.items():
                            table[(name, label, tag, str(key))][k].append(v)
                print(name, label, tag, flush=True)
    cols = MATH + ["partial label", "matched label", "mantel p"]
    lines = ["# A10: representational similarity analysis (descriptive; mean ± std over 5 seeds)", "",
             "Spearman rho between the neural RDM (1 - cos of the candidate head vector) and each mathematical RDM. "
             "partial label = label rho controlling size, density and degree histogram; matched label = label rho on "
             "entries matched in size and density (|d log n| < 0.05, |d m/n| < 0.05); mantel p = permutation p for the "
             "label RDM (decision layer, 200 permutations, max over seeds). witness = redundant pairs only.", ""]
    for name in sets:
        lines += [f"## {name} ({len(sets[name])} records)", "",
                  "| model | state | layer | " + " | ".join(cols) + " |", "|---|---|---|" + "---|" * len(cols)]
        for (s, label, tag, key), d in table.items():
            if s != name:
                continue
            cells = []
            for c in cols:
                if c == "mantel p":
                    cells.append(f"{np.nanmax(d[c]):.3f}" if d.get(c) else "–")
                else:
                    cells.append(ms(d.get(c, [])))
            lines.append(f"| {label} | {tag} | {key} | " + " | ".join(cells) + " |")
        lines.append("")
    # pre-registered decision summary (decision layer)
    lines += ["## H-A10 decision (decision layer: 'all' for MPNN/GIN, 'chosen' for pair-state)", "",
              "| model | partial label D4 | blk40 | D4L 51+ | max structural rho blk40 | D4L 51+ | untrained D4 | verdict |",
              "|---|---|---|---|---|---|---|---|"]
    for label in MODELS.values():
        key = "chosen" if "pair" in label else "all"
        g = lambda s, k, tag="trained", label=label, key=key: np.nanmean(  # noqa: E731
            table[(s, label, tag, key)].get(k, [np.nan]))
        pl = {s: g(s, "partial label") for s in ("D4", "blk40", "D4L 51+")}
        st = {s: max(abs(g(s, k)) for k in STRUCT) for s in ("blk40", "D4L 51+")}
        lab = {s: g(s, "label") for s in ("blk40", "D4L 51+")}
        un = g("D4", "partial label", "untrained")
        if pl["D4"] - un < 0.05:
            v = "competing (a): never followed rigidity beyond untrained"
        elif pl["D4"] - pl["blk40"] >= 0.10 and pl["D4"] - pl["D4L 51+"] >= 0.10 and \
                all(st[s] >= lab[s] for s in st):
            v = "supported: reorganizes around structure with size"
        elif abs(pl["D4"] - pl["blk40"]) < 0.05 and abs(pl["D4"] - pl["D4L 51+"]) < 0.05:
            v = "competing (b): geometry stable with size"
        else:
            v = "mixed"
        lines.append(f"| {label} | {pl['D4']:.2f} | {pl['blk40']:.2f} | {pl['D4L 51+']:.2f} | {st['blk40']:.2f} | "
                     f"{st['D4L 51+']:.2f} | {un:.2f} | {v} |")
    OUT.write_text("\n".join(lines) + "\n")
    print("\n".join(lines[-8:]))


if __name__ == "__main__":
    main()
