"""Experiment 6 evaluation (see notes/preregistration.md). Every test set is evaluated once.

Arms: A exp3C_mpnn, B/C/D e6{B,C,D}_mpnn, A' pairstate_circ, E/F e6{E,F}_pairstate (primary).
2x2 controls (train full/block x test full/block): A-loc, C-full, A'-loc, E-full.
Pair-state rounds: A' uses the Experiment 4 validation choice; E/F choose per seed on their own validation split
(mixed_masked_circ_train val; localized for E) from {4,6,8,10,12,16}.
  S  size invariance: D1 padded shallow (pair acc by n), prediction agreement padded vs source, 1-sum@8/@20 violations
  R  rigidity discrimination: D4 (per family), D4L (per family, per size bin)
  G  general OOD: deep v2 chain/tree pair acc, medium, chains, ood_chain, ood_large, lattice, wheel/hinge held-out
Bootstrap 95% CIs (seeds and pairs resampled) for E and F vs A' on the key pair metrics.

Usage: python scripts/eval_experiment6.py
"""

from __future__ import annotations

import argparse
import collections
import json
import statistics as st
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.diag_common import checkpoints, ms, predict, records  # noqa: E402
from scripts.rule_tests import build_cases  # noqa: E402
from src.wl_family import pair_records  # noqa: E402

ARMS = {"A exp3C": ("exp3C_mpnn", None), "A-loc (test-time loc.)": ("exp3C_mpnn", True),
        "B +padding aug": ("e6B_mpnn", None), "C +localization": ("e6C_mpnn", None),
        "C-full (no loc. at test)": ("e6C_mpnn", False), "D +resistance gate": ("e6D_mpnn", None),
        "A' pairstate": ("pairstate_circ", None), "A'-loc (test-time loc.)": ("pairstate_circ", True),
        "E +localization": ("e6E_pairstate", None), "E-full (no loc. at test)": ("e6E_pairstate", False),
        "F +padding aug": ("e6F_pairstate", None)}
ROUNDS = [4, 6, 8, 10, 12, 16]
STRESS = {"medium": ("../../data/generated/edge_medium.json", "test", None),
          "chains": ("chain_matched_eval.json", None, None), "ood_chain": ("ood_suite.json", None, "ood_chain"),
          "ood_large": ("ood_suite.json", None, "ood_large"), "lattice": ("ood_suite.json", None, "lattice")}


def pair_vec(recs, pred):
    pairs = collections.defaultdict(dict)
    for i, r in enumerate(recs):
        pairs[r["pair_id"]][r["label"]] = i
    keys = sorted(pairs)
    return keys, np.array([pred[pairs[k].get(0, -1)] == 0 and pred[pairs[k].get(1, -1)] == 1
                           if 0 in pairs[k] and 1 in pairs[k] else False for k in keys], float)


def boot(a, b, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(B):
        sa, sb = a[rng.integers(0, len(a), len(a))], b[rng.integers(0, len(b), len(b))]
        idx = rng.integers(0, a.shape[1], a.shape[1])
        d.append(sa[:, idx].mean() - sb[:, idx].mean())
    return float(a.mean() - b.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=ROOT / "results/eval_experiment6.md")
    args = p.parse_args()
    torch.set_num_threads(48)
    val = records("mixed_masked_circ_train.json", "val")
    d1 = records("diag_size_depth.json")
    by_gid = {r["graph_id"]: r for r in d1}
    sk = lambda r: f"{r['source_pair']}_{'pos' if r['intended_label'] else 'neg'}"  # noqa: E731
    padded = [r for r in d1 if r["condition"] == "padded" and sk(r) in by_gid]
    shallow = [r for r in d1 if r["condition"] == "shallow"]
    d4 = records("diag_counterexamples.json")
    d4l = records("diag_counterexamples_large.json")
    v2 = [r for r in records("circuit_bench_v2.json") if r["n_components"] >= 6]
    wl = [r for k in range(7, 16) for r in pair_records(k)]
    stress = {k: [r for r in records(f) if (s is None or r.get("split") == s) and (fam is None or r.get("family") == fam)]
              for k, (f, s, fam) in STRESS.items()}
    srcs = [r for f in ("hard_eval.json", "chain_matched_eval.json", "ood_suite.json") for r in records(f, "test")]
    cases = [c for c in build_cases(srcs, 2, 0) if c[0] == "one_sum"]
    # amendment: "clean" = pairs whose blocks never occur among localized training inputs (check_block_overlap.py)
    ov = json.loads((ROOT / "results/block_overlap_ids.json").read_text())
    bad = set(ov.get("D1 padded", [])) | set(ov.get("D1 shallow", [])) | set(ov.get("medium", []))
    bad_pairs = {r["pair_id"] for r in d1 if r["graph_id"] in bad}
    clean_src = {r["pair_id"] for r in shallow if r["pair_id"] not in bad_pairs}

    res = collections.defaultdict(lambda: collections.defaultdict(list))
    vecs = collections.defaultdict(lambda: collections.defaultdict(list))
    chosen = collections.defaultdict(list)
    for arm, (run, loc) in ARMS.items():
        for _, m in checkpoints(run):
            if run.startswith("e6") and hasattr(m, "rounds"):  # rounds on the arm's own validation split, as trained
                acc = {}
                for rr in ROUNDS:
                    m.rounds = rr
                    pv = predict(m, val)
                    acc[rr] = st.mean(int(a == r["label"]) for a, r in zip(pv, val))
                m.rounds = max(acc, key=lambda k: (acc[k], -k))
                chosen[arm].append(m.rounds)
            if loc is not None:  # 2x2 controls: override test-time localization only
                m.localize = loc
            # S
            pp, ps = predict(m, padded), predict(m, [by_gid[sk(r)] for r in padded])
            for t in (30, 36, 42, 48):
                idx = [j for j, r in enumerate(padded) if r["pad_target"] == t]
                _, v = pair_vec([padded[j] for j in idx], [pp[j] for j in idx])
                res[arm][f"pad{t}"].append(v.mean())
                idx = [j for j in idx if padded[j]["pair_id"] not in bad_pairs and padded[j]["source_pair"] in clean_src]
                _, v = pair_vec([padded[j] for j in idx], [pp[j] for j in idx])
                res[arm][f"pad{t} clean"].append(v.mean())
                if t == 48:
                    vecs[arm]["pad48"].append(v)
            res[arm]["pad agree"].append(np.mean([a == b for a, b in zip(pp, ps)]))
            psh = predict(m, shallow)
            _, v = pair_vec(shallow, psh)
            res[arm]["shallow"].append(v.mean())
            idx = [j for j, r in enumerate(shallow) if r["pair_id"] in clean_src]
            _, v = pair_vec([shallow[j] for j in idx], [psh[j] for j in idx])
            res[arm]["shallow clean"].append(v.mean())
            base = predict(m, srcs)
            pert = predict(m, [c[3] for c in cases])
            for size in (8, 20):
                ch = [int(y != base[c[2]]) for c, y in zip(cases, pert) if c[1] == size]
                res[arm][f"1sum{size}"].append(100 * np.mean(ch))
            # R
            pr = predict(m, d4)
            for fam in sorted({r["family"] for r in d4}) + ["all"]:
                idx = [j for j, r in enumerate(d4) if fam in ("all", r["family"])]
                _, v = pair_vec([d4[j] for j in idx], [pr[j] for j in idx])
                res[arm][f"d4 {fam}"].append(v.mean())
            pr = predict(m, d4l)
            for key in sorted({(r["family"], r["size_bin"]) for r in d4l}) + [("all", b) for b in ("<=34", "35-50", "51+")]:
                idx = [j for j, r in enumerate(d4l) if key[0] in ("all", r["family"]) and r["size_bin"] == key[1]]
                if not idx:
                    continue
                _, v = pair_vec([d4l[j] for j in idx], [pr[j] for j in idx])
                res[arm][f"d4l {key[0]} {key[1]}"].append(v.mean())
                if key == ("all", "51+"):
                    vecs[arm]["d4l51"].append(v)
            # G
            pv2 = predict(m, v2)
            for shape in ("chain", "tree"):
                idx = [j for j, r in enumerate(v2) if shape in r["family"]]
                _, v = pair_vec([v2[j] for j in idx], [pv2[j] for j in idx])
                res[arm][f"v2 {shape}"].append(v.mean())
                vecs[arm][f"v2 {shape}"].append(v)
            for name, rs in stress.items():
                ps_ = predict(m, rs)
                res[arm][name].append(np.mean([a == r["label"] for a, r in zip(ps_, rs)]))
                if name == "medium":
                    res[arm]["medium clean"].append(np.mean([a == r["label"] for a, r in zip(ps_, rs)
                                                             if r["graph_id"] not in bad]))
            _, v = pair_vec(wl, predict(m, wl))
            res[arm]["wl"].append(v.mean())

    def row(arm, keys):
        return f"| {arm} | " + " | ".join(ms(res[arm][k]) for k in keys) + " |"

    L = ["# Experiment 6: invariance vs rigidity discrimination (mean ± std over 5 seeds; pair accuracy unless noted)\n",
         "Rounds chosen on validation (per seed): " + "; ".join(f"{a}: {chosen[a]}" for a in chosen) + "\n",
         "## S: size invariance (D1 padded shallow twins; 1-sum metamorphic violations %)\n",
         "clean = pairs whose candidate blocks never occur among localized training inputs (amendment).\n",
         "| arm | shallow (clean) | n~30 (clean) | n~36 (clean) | n~42 (clean) | n~48 (clean) | n~48 (all) | "
         "padded vs source prediction agreement | 1-sum@8 % | 1-sum@20 % |", "|---|---|---|---|---|---|---|---|---|---|"]
    kS = ["shallow clean", "pad30 clean", "pad36 clean", "pad42 clean", "pad48 clean", "pad48", "pad agree", "1sum8", "1sum20"]
    L += [row(a, kS) for a in ARMS]
    f4 = sorted({r["family"] for r in d4})
    L += ["\n## R: counterexamples D4 (sizes 10-34; block-count rule 0.00)\n", "| arm | " + " | ".join(f4) + " | all |",
          "|---|" + "---|" * (len(f4) + 1)]
    L += [row(a, [f"d4 {f}" for f in f4] + ["d4 all"]) for a in ARMS]
    k4l = sorted({k for a in ARMS for k in res[a] if k.startswith("d4l ") and not k.startswith("d4l all")})
    L += ["\n## R: held-out larger counterexamples D4L (family, size bin)\n",
          "| arm | " + " | ".join(k[4:] for k in k4l) + " | all <=34 | all 35-50 | all 51+ |", "|---|" + "---|" * (len(k4l) + 3)]
    L += [row(a, k4l + ["d4l all <=34", "d4l all 35-50", "d4l all 51+"]) for a in ARMS]
    kG = ["v2 chain", "v2 tree", "medium", "medium clean", "chains", "ood_chain", "ood_large", "lattice", "wl"]
    L += ["\n## G: general OOD (v2 deep pair acc; stress sets accuracy; wheel/hinge k>=7 pair acc)\n",
          "| arm | " + " | ".join(kG) + " |", "|---|" + "---|" * len(kG)]
    L += [row(a, kG) for a in ARMS]
    L += ["\n## Bootstrap 95% CI of differences (seeds and pairs resampled)\n", "| comparison | metric | diff [CI] |",
          "|---|---|---|"]
    for a, b in (("E +localization", "A' pairstate"), ("F +padding aug", "A' pairstate"),
                 ("E +localization", "E-full (no loc. at test)"), ("E +localization", "A'-loc (test-time loc.)"),
                 ("C +localization", "A exp3C")):
        for met in ("pad48", "d4l51", "v2 chain", "v2 tree"):
            if vecs[a][met] and vecs[b][met]:
                dm, lo, hi = boot(np.stack(vecs[a][met]), np.stack(vecs[b][met]))
                L.append(f"| {a} vs {b} | {met} | {dm:+.2f} [{lo:+.2f}, {hi:+.2f}] |")
    # pre-registered criteria
    L += ["\n## Pre-registered criteria\n", "| arm | S | R | G | S and R |", "|---|---|---|---|---|"]
    verdict = {}
    for arm, (run, _) in ARMS.items():
        m = {k: np.mean(v) for k, v in res[arm].items()}
        S = m["pad48 clean"] >= 0.90 and m["pad48 clean"] >= m["shallow clean"] - 0.05 and m["1sum20"] <= 2.0
        bins = [k for k in m if k.startswith("d4l ") and not k.startswith("d4l all")]
        newf = [k for k in bins if k.split()[1] in ("bodybar5", "circbar")]
        R = m["d4 all"] >= 0.90 and all(m[f"d4l all {b}"] >= 0.85 for b in ("<=34", "35-50", "51+")
                                         if f"d4l all {b}" in m) and all(m[k] >= 0.85 for k in newf)
        basename = "A exp3C" if "mpnn" in run else "A' pairstate"
        bm = {k: np.mean(v) for k, v in res[basename].items()}
        G = (m["v2 chain"] >= bm["v2 chain"] + 0.10 and m["v2 tree"] >= bm["v2 tree"] + 0.10
             and all(m[k] >= bm[k] - 0.05 for k in ("medium", "chains", "ood_chain", "lattice")))
        verdict[arm] = {"S": bool(S), "R": bool(R), "G": bool(G)}
        L.append(f"| {arm} | {S} | {R} | {G} | {S and R} |")
    text = "\n".join(L) + "\n"
    args.out.write_text(text, encoding="utf-8")
    (ROOT / "results/eval_experiment6_summary.json").write_text(json.dumps(
        {"verdict": verdict, "res": {a: {k: list(map(float, v)) for k, v in d.items()} for a, d in res.items()},
         "rounds": chosen}, indent=1))
    print(text)


if __name__ == "__main__":
    main()
