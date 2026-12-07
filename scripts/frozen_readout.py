"""Experiment 9. Run prepare, fit, prepare-test, then test in that order.

Use `python -m scripts.frozen_readout STAGE` from the project root. The fit stage
locks the weights and input digests before the held-out data can be prepared.
"""

from __future__ import annotations

import os

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random

import networkx as nx
import numpy as np
import torch
from torch_geometric.loader import DataLoader

from analysis.pebble import PebbleGame
from scripts.build_hard_dataset import signature
from scripts.diag_common import auroc, checkpoints, fit_logistic, records
from scripts.frozen_readout_data import SPECS, archive_index, audit_base, build_split, checked_label
from src.data import record_to_data
from src.oracle import is_redundant, rigidity_rank
from src.rigidity_labels import make_graph


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/frozen_readout"
GEN = ROOT / "data_new/generated"
RUNS = {"rank": "e8C_rank", "baseline_f": "e6F_pairstate"}
TRAINING_FILES = ("mixed_masked_circ_train.json", "mixed_masked_circ_train_cert.json", "rank_pool_train.json")
PENALTIES = (0.001, 0.01, 0.1, 1.0)
THRESHOLDS = (-6, -4, -2, -1, -0.5, 0, 0.5, 1, 2, 4, 6)
PROTECTED = ("short_pair", "long_independent", "short_independent")
TOL = 1e-10


def read_json(path):
    return json.loads(path.read_text())


def save_json(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def flatten(split):
    assert len(split["bases"]) == SPECS[split["split"]].quota
    return [r for base in split["bases"] for r in base["records"]]


def identity():
    paths = [Path(__file__), Path(__file__).with_name("frozen_readout_data.py"),
             ROOT / "notes/preregistration.md", OUT / "fit.json", OUT / "validation.json",
             GEN / "diag_counterexamples.json", *(GEN / name for name in TRAINING_FILES)]
    paths.extend(ROOT / p for p in ("src/data.py", "src/models.py", "src/pairstate.py", "src/oracle.py",
                                    "src/rigidity_labels.py", "src/circuit_generator.py", "src/laman.py",
                                    "scripts/diag_common.py", "scripts/build_hard_dataset.py",
                                    "scripts/build_cert_targets.py", "analysis/pebble.py"))
    for run in RUNS.values():
        paths.extend(OUT.parent / f"{run}_s{i}/seed{i}/model.pt" for i in range(5))
    return {str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p in paths}


def prepare(splits, existing=()):
    seen, counts = archive_index(ROOT, existing)
    print(f"Indexed {len(counts)} sources, {sum(counts.values())} prior records and {len(seen)} signatures", flush=True)
    for name in splits:
        split = build_split(name, seen, counts)
        save_json(OUT / f"{name}.json", split)
        print(f"{name}: {len(split['bases'])} bases from {split['attempts']} attempts", flush=True)


@torch.inference_mode()
def embeddings(model, rows, batch_size=48):
    # The encoder receives only ordinary graph inputs. Even PyG's unused label is constant.
    allowed = ("graph_id", "num_nodes", "edges", "candidate_edge")
    samples = [record_to_data({**{k: r[k] for k in allowed}, "label": 0}) for r in rows]
    model.requires_grad_(False)
    model.eval()
    model.rounds = 10
    model.localize = False
    state, margins = [], []
    for batch in DataLoader(samples, batch_size=batch_size, shuffle=False):
        z, _, cand = model.pair_states(batch.x, batch.edge_index, batch.batch, batch.candidate)
        features = z[torch.arange(cand.shape[0]), cand[:, 0], cand[:, 1]]
        logits = model.head(features)
        state.append(features.numpy())
        margins.append((logits[:, 1] - logits[:, 0]).numpy())
    x = np.concatenate(state)
    margin = np.concatenate(margins)
    assert x.shape == (len(rows), 32) and margin.shape == (len(rows),)
    assert np.isfinite(x).all() and np.isfinite(margin).all()
    return x, margin


def check_relabel_and_batch(model, rows, x, margin):
    rng = random.Random(332)
    changed = []
    for r in rows[:4]:
        order = rng.sample(range(r["num_nodes"]), r["num_nodes"])
        edges = sorted(tuple(sorted(order[v] for v in e)) for e in r["edges"])
        cand = sorted(order[v] for v in r["candidate_edge"])
        changed.append(dict(r, edges=edges, candidate_edge=cand, label=1 - r["label"], witness=[]))
    other_x, other_margin = embeddings(model, changed, batch_size=1)
    np.testing.assert_allclose(other_x, x[:4], atol=1e-4, rtol=0)
    np.testing.assert_allclose(other_margin, margin[:4], atol=1e-4, rtol=0)


def score_linear(x, params):
    return ((x - np.asarray(params["mean"])) / np.asarray(params["scale"])) @ params["weight"] + params["bias"]


def by_base(margins):
    m = np.asarray(margins)
    return m.reshape(m.shape[0], -1, 2, 2)


def outcomes(margins):
    pos, neg = np.moveaxis(by_base(margins), -1, 0)
    return {"pair": (pos > 0) & (neg <= 0), "redundant": pos > 0, "independent": neg <= 0,
            "order": (pos > neg) + 0.5 * (pos == neg)}


def metrics(margins):
    return {f"{placement}_{key}": float(np.mean(values[:, :, i]))
            for key, values in outcomes(margins).items() for i, placement in enumerate(("long", "short"))}


def select(scores, original, tie_break):
    reference = metrics(original)

    def key(setting):
        candidate = metrics(scores[setting])
        excess = sum(max(0, reference[p] - candidate[p] - 0.05 - TOL) for p in PROTECTED)
        return (round(excess, 12), -candidate["long_pair"], *tie_break(setting))

    setting = min(scores, key=key)
    return setting, key(setting)[0] == 0


def fit(development):
    fit_rows, val_rows = map(flatten, development)
    labels = np.array([r["label"] for r in fit_rows])
    locked = {"identity": identity(), "runs": {}}
    print("Fitting frozen-state heads on diamond; selecting on wheel", flush=True)
    for arm, run in RUNS.items():
        params, scores = defaultdict(list), defaultdict(list)
        original = []
        for seed, model in checkpoints(run):
            x, old_fit = embeddings(model, fit_rows)
            check_relabel_and_batch(model, fit_rows, x, old_fit)
            v, old_val = embeddings(model, val_rows)
            mean, scale = x.mean(axis=0), np.maximum(x.std(axis=0), 1e-6)
            standardized = (x - mean) / scale
            original.append(old_val)
            for penalty in PENALTIES:
                w, b = fit_logistic(standardized, labels, l2=penalty)
                params[penalty].append({"mean": mean.tolist(), "scale": scale.tolist(),
                                        "weight": w.tolist(), "bias": b})
                scores[penalty].append(score_linear(v, params[penalty][-1]))
            print(f"  {arm}, seed {seed}: fitted", flush=True)
        assert len(original) == 5
        baselines = {threshold: np.asarray(original) - threshold for threshold in THRESHOLDS}
        penalty, p_pass = select(scores, original, lambda p: (-p,))
        threshold, t_pass = select(baselines, original, lambda t: (abs(t), t))
        locked["runs"][arm] = {
            "penalty": penalty, "linear_validation_qualified": p_pass, "linear": params[penalty],
            "threshold": threshold, "threshold_validation_qualified": t_pass,
            "validation": {"original": metrics(original), "linear": metrics(scores[penalty]),
                           "calibrated": metrics(baselines[threshold])},
            "validation_grid": {"linear": {p: metrics(s) for p, s in scores.items()},
                                "calibrated": {t: metrics(s) for t, s in baselines.items()}},
        }
        print(f"  {arm}: penalty {penalty}, validation qualified {p_pass}; "
              f"threshold {threshold}, validation qualified {t_pass}", flush=True)
    assert locked["identity"] == identity(), "Inputs changed during fit"
    save_json(OUT / "locked_readouts.json", locked)


def legacy_d4():
    data = records("diag_counterexamples.json")
    groups = defaultdict(list)
    sizes = {r["num_nodes"] for r in data}
    training_hashes = {signature(r) for name in TRAINING_FILES for r in records(name) if r["num_nodes"] in sizes}
    for r in data:
        n, e, c = r["num_nodes"], [tuple(e) for e in r["edges"]], tuple(r["candidate_edge"])
        assert c not in e and signature(r) not in training_hashes, "D4 candidate-marked overlap"
        game = PebbleGame(n)
        for edge in e:
            game.insert(*edge)
        basis = list(game.accepted)
        assert len(basis) == rigidity_rank(n, e)
        assert make_graph(n, basis).is_Rd_independent(dim=2)
        truth = int(not make_graph(n, basis + [c]).is_Rd_independent(dim=2))
        assert truth == r["label"] == int(is_redundant(n, e, c)) == int(not game.insert(*c))
        groups[r["pair_id"]].append(r)
    assert len(groups) == 453 and all(sorted(r["label"] for r in pair) == [0, 1] for pair in groups.values())
    return [r for pair in groups.values() for r in sorted(pair, key=lambda x: -x["label"])]


def deletion_samples(test):
    edits, masks = [], []
    for base in test["bases"][:24]:
        for r in base["records"]:
            if r["label"] == 0:
                continue
            e, c = [tuple(e) for e in r["edges"]], tuple(r["candidate_edge"])
            witness = {tuple(e) for e in r["witness"]}
            labels = []
            for i, edge in enumerate(e):
                reduced = e[:i] + e[i+1:]
                pivotal = checked_label(r["num_nodes"], reduced, c) == 0
                assert pivotal == (edge in witness), "Pivotal-edge/circuit mismatch"
                labels.append(pivotal)
                edits.append(dict(r, edges=reduced))
            assert any(labels) and not all(labels)
            masks.append(labels)
    return edits, np.asarray(masks).reshape(24, 2, 60)


def deletion_metrics(scores, labels):
    # Higher redundancy scores after deletion indicate less pivotal edges.
    scores = -np.asarray(scores).reshape(labels.shape)
    output = {}
    for i, placement in enumerate(("long", "short")):
        scored = zip(scores[:, i], labels[:, i])
        values = [(auroc(s, y), float(np.min(s[y]) > np.max(s[~y]))) for s, y in scored]
        output[placement] = dict(zip(("auc", "complete"), np.mean(values, axis=0).tolist()))
    return output


def paired_interval(a, b):
    difference = a.astype(float) - b.astype(float)
    rng = np.random.default_rng(908104)
    seed_idx = rng.integers(0, difference.shape[0], (5000, difference.shape[0]))
    base_idx = rng.integers(0, difference.shape[1], (5000, difference.shape[1]))
    sample = difference[seed_idx[:, :, None], base_idx[:, None, :]].mean(axis=(1, 2))
    return {"gain": float(difference.mean()), "ci95": np.quantile(sample, (0.025, 0.975)).tolist()}


def summarize_test(scores, d4):
    result = {name: metrics(values) for name, values in scores.items()}
    for name, values in d4.items():
        p, q = np.moveaxis(np.asarray(values).reshape(5, -1, 2), -1, 0)
        result[name]["d4_pair"] = float(np.mean((p > 0) & (q <= 0)))
    original = outcomes(scores["original"])["pair"][:, :, 0]
    calibration = outcomes(scores["calibrated"])["pair"][:, :, 0]
    linear = outcomes(scores["linear"])["pair"][:, :, 0]
    ci = paired_interval(linear, original)
    changes = {name: result["linear"][name] - result["original"][name] for name in (*PROTECTED, "d4_pair")}
    verdict = ci["gain"] >= 0.10 - TOL and ci["ci95"][0] > 0 and all(d >= -0.05 - TOL for d in changes.values())
    return {"metrics": result, "long_gain_vs_original": ci, "long_gain_vs_calibrated": paired_interval(linear, calibration),
            "guardrail_changes": changes, "meets_criteria": verdict}


def evaluate(test, locked):
    test_rows = flatten(test)
    for base in test["bases"]:
        audit_base(base, SPECS["test"])
    d4_rows = legacy_d4()
    edits, masks = deletion_samples(test)
    print(f"Verified {len(test_rows)} fresh records, {len(d4_rows)} D4 records, and {len(edits)} pivotal-edge labels",
          flush=True)
    save_json(OUT / "test_started.json", {"test": sha256((OUT / "test.json").read_bytes()).hexdigest(),
                                         "lock": sha256((OUT / "locked_readouts.json").read_bytes()).hexdigest()})
    report, all_margins = {}, {}
    for arm, run in RUNS.items():
        settings = locked["runs"][arm]
        scores, d4, explain = defaultdict(list), defaultdict(list), defaultdict(list)
        for seed, model in checkpoints(run):
            x, old = embeddings(model, test_rows)
            check_relabel_and_batch(model, test_rows, x, old)
            x_d4, old_d4 = embeddings(model, d4_rows)
            parameters = settings["linear"][seed]
            for latent, margin, dest in ((x, old, scores), (x_d4, old_d4, d4)):
                dest["original"].append(margin.tolist())
                dest["calibrated"].append((margin - settings["threshold"]).tolist())
                dest["linear"].append(score_linear(latent, parameters).tolist())
            if arm == "rank":
                x_edits, old_edits = embeddings(model, edits)
                explain["original"].append(deletion_metrics(old_edits, masks))
                explain["linear"].append(deletion_metrics(score_linear(x_edits, parameters), masks))
            print(f"Held out: {arm}, seed {seed} scored", flush=True)
        assert all(len(v) == 5 for v in scores.values())
        report[arm] = summarize_test(scores, d4)
        all_margins[arm] = {"held_out": scores, "d4": d4}
        if explain:
            report[arm]["explanations"] = {name: {placement: {key: float(np.mean([v[placement][key] for v in seeds]))
                                                              for key in ("auc", "complete")}
                                                   for placement in ("long", "short")} for name, seeds in explain.items()}
    save_json(OUT / "heldout_margins.json", all_margins)
    save_json(OUT / "report.json", report)
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "fit", "prepare-test", "test"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    if args.stage == "prepare":
        assert not any((OUT / f"{name}.json").exists() for name in ("fit", "validation"))
        prepare(("fit", "validation"))
        return
    if args.stage == "fit":
        assert not any((OUT / name).exists() for name in ("locked_readouts.json", "test.json", "test_started.json"))
        fit([read_json(OUT / f"{name}.json") for name in ("fit", "validation")])
        return
    locked = read_json(OUT / "locked_readouts.json")
    assert locked["identity"] == identity(), "Code, protocol, checkpoints or fit inputs changed after lock"
    assert not (OUT / "test_started.json").exists(), "Held-out inference has already started"
    if args.stage == "prepare-test":
        assert not (OUT / "test.json").exists()
        prepare(("test",), [read_json(OUT / f"{name}.json") for name in ("fit", "validation")])
        save_json(OUT / "test_manifest.json", {"sha256": sha256((OUT / "test.json").read_bytes()).hexdigest()})
    else:
        assert read_json(OUT / "test_manifest.json")["sha256"] == sha256((OUT / "test.json").read_bytes()).hexdigest()
        evaluate(read_json(OUT / "test.json"), locked)


if __name__ == "__main__":
    main()
