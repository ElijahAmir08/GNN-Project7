"""Experiment 5: build and gate the diagnostic sets (see notes/preregistration.md).

  d1  diag_size_depth.json   fresh shallow twins (k = 2..4) unpadded and 1-sum padded (3 families x 4 sizes),
                             fresh deep twins (k = 6..12) with decisive-edge location metadata
  d3  diag_onestep.json      one-step composition: splits train / val / test_id (A, B in K4, W4, W5)
      diag_onestep_transfer.json   test_type (unseen circuits, 6-8 vertices; K_{3,4}) and test_size
                             (W7..W10, random circuits with 9-12 vertices)

Gates (nothing saved if one fails): G1 oracle label == intended label on every record, and == PyRigi on a
random 200; G3 7 shortcut features and full degree profile identical within every pair; G4 degree-profile
classifier (5-fold CV by pair) <= 0.55; L WL-hash overlap with every training file = 0 and no duplicate
graphs across records or splits. Also reports the block-count rule accuracy (structural reference).

Usage: python scripts/build_diagnostics.py d1   |   python scripts/build_diagnostics.py d3
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import collections  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import sys  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch  # noqa: E402

from scripts.build_circuit_benchmark import pyrigi_redundant  # noqa: E402
from scripts.build_hard_dataset import signature  # noqa: E402
from scripts.probe_by_depth import cv_probe  # noqa: E402
from src.circuit_generator import degree_profile, wheel_circuit  # noqa: E402
from src.diagnostic_generator import (  # noqa: E402
    PAD_FAMILIES, TRAIN_TYPES, k34, make_pair_meta, pad_pair, random_circuit, to_records)
from src.laman_diagnostics import candidate_features  # noqa: E402

GEN = ROOT / "data_new/generated"
TRAIN_FILES = ["mixed_masked_circ_train.json", "circuit_shallow_train_v2.json", "exp3_B_train.json",
               "exp3_C_train.json", "exp3_D_train.json"]
PAD_TARGETS = (30, 36, 42, 48)
TYPES = list(TRAIN_TYPES.values())


def _train_type(rng):
    return TYPES[rng.randrange(3)]()


# ----------------------------------------------------------------------------- D1
def d1_task(args):
    k, idx, seed = args
    rng = random.Random(seed)
    comps = [_train_type(rng) for _ in range(k)]
    decoys = [_train_type(rng) for _ in range(rng.randint(2, 3))]
    out = []
    for shape in ("chain", "tree"):
        pm = make_pair_meta(rng, comps, shape, decoys)
        if pm is None:
            return []
        bid = f"d1k{k}_{idx}_{shape}"
        out += to_records(pm, bid, f"circuit_{shape}", rng, {"condition": "deep" if k >= 6 else "shallow"})
        if k < 6:
            for fam in PAD_FAMILIES:
                for t in PAD_TARGETS:
                    pp = pad_pair(pm, fam, t, rng)
                    if pp is not None:
                        out += to_records(pp, f"{bid}_{fam}{t}", f"circuit_{shape}", rng,
                                          {"condition": "padded", "source_pair": bid})
    return out


# ----------------------------------------------------------------------------- D3
def _b_circuit(split, rng):
    if split in ("train", "val", "test_id"):
        name = rng.choice(list(TRAIN_TYPES))
        return name, TRAIN_TYPES[name]()
    if split == "test_type":
        if rng.random() < 0.2:
            return "K34", k34()
        nt = rng.randint(6, 8)  # no non-wheel circuit has 5 vertices (W4 is the only one)
        return f"rand{nt}", random_circuit(nt, rng)
    if rng.random() < 0.5:
        m = rng.randint(7, 10)
        return f"W{m}", wheel_circuit(m)
    nt = rng.randint(9, 12)
    return f"rand{nt}", random_circuit(nt, rng)


def d3_task(args):
    split, idx, seed = args
    rng = random.Random(seed)
    a_name = rng.choice(list(TRAIN_TYPES))
    try:
        b_name, b = _b_circuit(split, rng)
    except RuntimeError:
        return []
    decoys = [b] + ([_train_type(rng)] if rng.random() < 0.5 else [])
    pm = make_pair_meta(rng, [TRAIN_TYPES[a_name](), b], "chain", decoys, tries=80, f_min_comp_dist=1)
    if pm is None:
        return []
    return to_records(pm, f"d3{split}_{idx}", "onestep", rng, {"split": split, "A": a_name, "B": b_name})


# ----------------------------------------------------------------------------- D4
def d4_task(args):
    fam, idx, seed = args
    from src.counterexample_generator import make_cx_pair, to_cx_records
    rng = random.Random(seed)
    try:
        got = make_cx_pair(fam, rng)
    except RuntimeError:
        return []
    if got is None:
        return []
    out = to_cx_records(*got, f"d4{fam}_{idx}", fam, rng)
    for r in out:  # the gate expects these fields
        r.setdefault("condition", "counterexample")
    return out


# ----------------------------------------------------------------------------- gates
def _train_sigs():
    sigs = set()
    for f in TRAIN_FILES:
        path = GEN / f
        if path.exists():
            with Pool(48) as pool:
                sigs |= set(pool.map(signature, json.loads(path.read_text())["records"], chunksize=256))
    return sigs


def _gate_one(r):
    n, cand, edges = r["num_nodes"], tuple(r["candidate_edge"]), [tuple(e) for e in r["edges"]]
    return (candidate_features(n, edges, cand), degree_profile(n, edges, cand))


def gate_and_dedupe(groups, train_sigs, seed=0):
    """groups: list of record lists (one task each, pairs stay together). Drops tasks with any graph already
    seen (or in training); returns kept records and a gate report; exits if a gate fails."""
    seen, kept = set(), []
    dropped_train = dropped_dup = 0
    for grp in groups:
        if not grp:
            continue
        sigs = [signature(r) for r in grp]
        if any(s in train_sigs for s in sigs):
            dropped_train += 1
            continue
        if any(s in seen for s in sigs) or len(set(sigs)) < len(sigs):
            dropped_dup += 1
            continue
        seen.update(sigs)
        kept += grp
    g1 = sum(r["label"] == r["intended_label"] for r in kept)
    rng = random.Random(seed)
    sample = rng.sample(kept, min(200, len(kept)))
    with Pool(48) as pool:
        py = pool.starmap(pyrigi_redundant, [(r["num_nodes"], [tuple(e) for e in r["edges"]],
                                              tuple(r["candidate_edge"])) for r in sample])
        feats = pool.map(_gate_one, kept, chunksize=16)
    g1p = sum(int(p) == r["label"] for p, r in zip(py, sample))
    pairs = collections.defaultdict(list)
    for r, f in zip(kept, feats):
        pairs[r["pair_id"]].append(f)
    g3 = sum(len(v) == 2 and v[0] == v[1] for v in pairs.values())
    prof = torch.tensor([f[1] for f in feats], dtype=torch.float)
    g4 = cv_probe(prof, torch.tensor([float(r["label"]) for r in kept]), [r["pair_id"] for r in kept])
    rule = sum((r["block_slack"] == 0) == (r["label"] == 1) for r in kept)
    rep = {"records": len(kept), "pairs": len(pairs), "G1_oracle_eq_intended": f"{g1}/{len(kept)}",
           "G1_pyrigi_sample": f"{g1p}/{len(sample)}", "G3_features_and_profiles_identical": f"{g3}/{len(pairs)}",
           "G4_degree_profile_cv_acc": round(g4, 3), "L_dropped_overlap_with_training": dropped_train,
           "L_dropped_duplicates": dropped_dup, "block_count_rule_acc": round(rule / max(len(kept), 1), 4)}
    print(json.dumps(rep, indent=1))
    if g1 != len(kept) or g1p != len(sample) or g3 != len(pairs) or g4 > 0.55:
        sys.exit("GATE FAILED: nothing saved")
    return kept, rep


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("which", choices=["d1", "d3", "d4", "d4l"])
    p.add_argument("--seed", type=int, default=5)
    p.add_argument("--twins", type=int, default=40, help="d1: twins per k")
    p.add_argument("--workers", type=int, default=48)
    args = p.parse_args()
    train_sigs = _train_sigs()
    print(f"training-set signatures: {len(train_sigs)}")
    base = args.seed * 10_000_019

    if args.which == "d1":
        tasks, i = [], 0
        for k in (2, 3, 4, 6, 8, 10, 12):
            for _ in range(2 * args.twins):
                tasks.append((k, i, base + i))
                i += 1
        with Pool(args.workers) as pool:
            groups = pool.map(d1_task, tasks, chunksize=1)
        per_k, chosen = collections.Counter(), []
        for (k, _, _), g in zip(tasks, groups):
            if g and per_k[k] < args.twins:
                per_k[k] += 1
                chosen.append(g)
        # dedupe at the level of padded variants: each padded pair is its own group, sources first
        flat = []
        for g in chosen:
            by_pair = collections.defaultdict(list)
            for r in g:
                by_pair[r["pair_id"]].append(r)
            flat += list(by_pair.values())
        kept, rep = gate_and_dedupe(flat, train_sigs)
        rep["twins_per_k"] = dict(per_k)
        cnt = collections.Counter((r["condition"], r["padding"], r["pad_target"]) for r in kept)
        print({f"{a}/{b}/{c}": v for (a, b, c), v in sorted(cnt.items(), key=str)})
        out = GEN / "diag_size_depth.json"
        out.write_text(json.dumps({"meta": {"purpose": "Experiment 5 D1 (evaluation only)", "gates": rep},
                                   "records": kept}) + "\n", encoding="utf-8")
        print(f"saved {len(kept)} records to {out}")
        return

    if args.which == "d4l":
        fams = ("body_L", "twin_L", "bodybar_L", "bodybar5", "circbar")
        bins = lambda n: "<=34" if n <= 34 else ("35-50" if n <= 50 else "51+")  # noqa: E731
        cap = 50
        tasks = [(fam, i, base + 31 + 100_000 * j + i) for j, fam in enumerate(fams) for i in range(500)]
        with Pool(args.workers) as pool:
            groups = pool.map(d4_task, tasks, chunksize=2)
        per, chosen = collections.Counter(), []
        for (fam, _, _), g in zip(tasks, groups):
            if not g:
                continue
            key = (fam, bins(g[0]["num_nodes"]))
            if key[1] == "<=34" and fam in ("body_L", "twin_L", "bodybar_L"):
                continue  # small sizes of the old families are already covered by D4
            if per[key] < cap:
                per[key] += 1
                for r in g:
                    r["size_bin"] = key[1]
                chosen.append(g)
        kept, rep = gate_and_dedupe(chosen, train_sigs)
        old = {signature(r) for r in json.loads((GEN / "diag_counterexamples.json").read_text())["records"]}
        rep["overlap_with_D4"] = sum(signature(r) in old for r in kept)
        rep["pairs_per_family_bin"] = {f"{a}/{b}": v for (a, b), v in sorted(collections.Counter(
            (r["family"], r["size_bin"]) for r in kept[::2]).items())}
        rep["block_slack_identical_in_pair"] = all(a["block_slack"] == b["block_slack"] for a, b in zip(kept[::2], kept[1::2]))
        print(json.dumps(rep, indent=1))
        if rep["overlap_with_D4"]:
            sys.exit("GATE FAILED: overlap with D4")
        out = GEN / "diag_counterexamples_large.json"
        out.write_text(json.dumps({"meta": {"purpose": "Experiment 6 held-out counterexamples (test only)", "gates": rep},
                                   "records": kept}) + "\n", encoding="utf-8")
        print(f"saved {len(kept)} records to {out}")
        return

    if args.which == "d4":
        per_fam = 150
        tasks = [(fam, i, base + 7 + 1000 * j + i) for j, fam in enumerate(("body", "twin", "ear", "bodybar"))
                 for i in range(int(per_fam * 1.8))]
        with Pool(args.workers) as pool:
            groups = pool.map(d4_task, tasks, chunksize=2)
        per, chosen = collections.Counter(), []
        for (fam, _, _), g in zip(tasks, groups):
            if g and per[fam] < per_fam:
                per[fam] += 1
                chosen.append(g)
        kept, rep = gate_and_dedupe(chosen, train_sigs)
        rep["pairs_per_family"] = dict(collections.Counter(r["family"] for r in kept[::2]))
        rep["block_slack_identical_in_pair"] = all(a["block_slack"] == b["block_slack"] for a, b in zip(kept[::2], kept[1::2]))
        rep["slack_values"] = dict(collections.Counter((r["family"], r["block_slack"]) for r in kept[::2]).most_common())
        rep["slack_values"] = {f"{a}/{b}": v for (a, b), v in rep["slack_values"].items()}
        print(json.dumps(rep, indent=1))
        out = GEN / "diag_counterexamples.json"
        out.write_text(json.dumps({"meta": {"purpose": "Block-count counterexamples (evaluation only)", "gates": rep},
                                   "records": kept}) + "\n", encoding="utf-8")
        print(f"saved {len(kept)} records to {out}")
        return

    sizes = {"train": 1000, "val": 200, "test_id": 200, "test_type": 200, "test_size": 200}
    tasks, i = [], 0
    for split, nn in sizes.items():
        for _ in range(int(nn * 1.6)):
            tasks.append((split, i, base + i))
            i += 1
    with Pool(args.workers) as pool:
        groups = pool.map(d3_task, tasks, chunksize=2)
    per, chosen = collections.Counter(), []
    for (split, _, _), g in zip(tasks, groups):  # tasks are ordered train -> val -> tests: later duplicates drop
        if g and per[split] < sizes[split]:
            per[split] += 1
            chosen.append(g)
    kept, rep = gate_and_dedupe(chosen, train_sigs)
    rep["pairs_per_split"] = dict(collections.Counter(r["split"] for r in kept[::2]))
    ins = [r for r in kept if r["split"] in ("train", "val", "test_id")]
    for r in ins:
        if r["split"] == "test_id":
            r["split"] = "test"
    trans = [r for r in kept if r["split"] in ("test_type", "test_size")]
    meta = {"purpose": "Experiment 5 D3 one-step composition", "gates": rep}
    (GEN / "diag_onestep.json").write_text(json.dumps({"meta": meta, "records": ins}) + "\n", encoding="utf-8")
    (GEN / "diag_onestep_transfer.json").write_text(json.dumps({"meta": meta, "records": trans}) + "\n",
                                                    encoding="utf-8")
    print(f"saved {len(ins)} in-type records (train/val/test) and {len(trans)} transfer records")


if __name__ == "__main__":
    main()
