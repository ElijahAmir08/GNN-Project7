"""A13: matroid-consistency benchmark (pre-registered Dec 3). Behaviour of MPNN, GIN, A', F, C, BN-C, plus a rank probe.

(1) closure monotonicity under additions: truth-redundant records predicted redundant, k random non-edges added (truth
    stays redundant); flip rate to independent.
(2) basis exchange: Laman B, non-edge e (redundant: B spans); f in B is redundant in B - f + e iff f is in the
    fundamental circuit C(e, B) (oracle).
(3) circuit elimination: circuits C1, C2 glued along a shared edge s; G = (C1 u C2) - s is a circuit (2-sum).
    Types: f in C1 - s on G - f (redundant); f on G - f - g, g in C2 - s (independent); f on C1 - f (single-circuit
    baseline, redundant); s on G (redundant).
(4) rank via a probe: ridge of dof = 2n - 3 - rank from the decision-layer pooled state (MPNN, GIN, A', F) vs a
    structural probe [n, m, degree mean / max / std]; on matroid sequences: increment AUROC, monotonicity and
    submodularity violations (tolerance 0.5 dof).
All labels from the exact oracle. Never reads the confirm splits.

Usage: python -m analysis.A13_matroid
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import collections  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import sys  # noqa: E402
import zlib  # noqa: E402
from itertools import combinations  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.A14_factorial import MODELS as BEH  # noqa: E402
from analysis.build_sets import circuit_of_size  # noqa: E402
from analysis.reps import MODELS as REP, decision_key, load_models, reps  # noqa: E402
from analysis.sets import load_set  # noqa: E402
from scripts.diag_common import auroc, checkpoints, logits, ms, records  # noqa: E402
from src.laman import random_laman_graph  # noqa: E402
from src.oracle import is_redundant, rigidity_rank  # noqa: E402

DATA = ROOT / "data_new/generated/a13_sets.json"
OUT = ROOT / "results/discovery/A13_matroid.md"
FEAT = ROOT / "results/discovery/oracle_features"


def rec(gid, n, E, c, label, **kw):
    return {"graph_id": gid, "pair_id": gid, "num_nodes": n, "edges": [list(e) for e in sorted(set(map(tuple, E)))],
            "candidate_edge": list(c), "label": int(label), "circuit_edges": None, "certificates": None,
            "split": "test", **kw}


def t_closure(args):
    r, i = args
    rng = random.Random(1000 + i)
    n, E, c = r["num_nodes"], {tuple(e) for e in r["edges"]}, tuple(r["candidate_edge"])
    non = [p for p in combinations(range(n), 2) if p not in E and p != c]
    rng.shuffle(non)
    return [rec(f"a13c_{r['graph_id']}_k{k}", n, E | set(non[:k]), c, 1, test="closure", src=r["graph_id"],
                src_set=r["_set"], k=k) for k in (0, 1, 2, 4, 8)]


def t_basis(args):
    n, i = args
    rng = random.Random(2000 + 97 * n + i)
    B = [tuple(sorted(e)) for e in random_laman_graph(n, rng)]
    e = rng.choice([p for p in combinations(range(n), 2) if p not in set(B)])
    out = [rec(f"a13b_{n}_{i}_e", n, B, e, int(is_redundant(n, B, e)), test="basis", role="e in B", size=n, base=f"{n}_{i}")]
    inC, outC = [], []
    for f in B:
        G = [x for x in B if x != f] + [e]
        (inC if is_redundant(n, G, f) else outC).append((f, G))
    for tag, group in (("f in C", inC), ("f not in C", outC)):
        for j, (f, G) in enumerate(rng.sample(group, min(6, len(group)))):
            out.append(rec(f"a13b_{n}_{i}_{tag[:3]}{j}", n, G, f, int(tag == "f in C"), test="basis", role=tag,
                           size=n, base=f"{n}_{i}"))
    return out


def t_elim(args):
    size, i = args
    rng = random.Random(3000 + 31 * size + i)
    n1, E1, _ = circuit_of_size(rng, size)
    n2, E2, _ = circuit_of_size(rng, size)
    s1, s2 = rng.choice(E1), rng.choice(E2)
    mp = {s2[0]: s1[0], s2[1]: s1[1]}
    k = n1
    for w in range(n2):
        if w not in mp:
            mp[w] = k
            k += 1
    n = n1 + n2 - 2
    E2m = [tuple(sorted((mp[a], mp[b]))) for a, b in E2]
    G = [x for x in set(map(tuple, E1)) | set(E2m) if x != tuple(sorted(s1))]
    f = rng.choice([x for x in E1 if tuple(sorted(x)) != tuple(sorted(s1))])
    g = rng.choice([x for x in E2m if x != tuple(sorted(s1))])
    f = tuple(sorted(f))
    base = f"{size}_{i}"
    items = [("2-sum: f on G - f", n, [x for x in G if x != f], f),
             ("2-sum minus g: f on G - f - g", n, [x for x in G if x not in (f, g)], f),
             ("single circuit: f on C1 - f", n1, [tuple(sorted(x)) for x in E1 if tuple(sorted(x)) != f], f),
             ("shared edge s on G", n, G, tuple(sorted(s1)))]
    return [rec(f"a13e_{base}_{j}", nn, EE, cc, int(is_redundant(nn, EE, cc)), test="elim", role=role, size=size, base=base)
            for j, (role, nn, EE, cc) in enumerate(items)]


def build():
    if DATA.exists():
        return json.loads(DATA.read_text())["records"]
    srcs = []
    for name, fn in (("D4", "diag_counterexamples.json"), ("D4L", "diag_counterexamples_large.json")):
        red = [dict(r, _set=name) for r in records(fn) if r["label"] == 1]
        srcs += random.Random(4).sample(red, min(150, len(red)))
    he = [dict(r, _set="hard_eval") for r in records("hard_eval.json", "test") if r["label"] == 1]
    srcs += random.Random(4).sample(he, min(150, len(he)))
    with Pool(64) as pool:
        out = [x for g in pool.map(t_closure, [(r, i) for i, r in enumerate(srcs)]) for x in g]
        out += [x for g in pool.map(t_basis, [(n, i) for n in (10, 20, 40) for i in range(40)]) for x in g]
        out += [x for g in pool.map(t_elim, [(s, i) for s in (6, 12) for i in range(60)]) for x in g]
    DATA.write_text(json.dumps({"records": out}) + "\n")
    return out


def predict_all(recs):
    """model -> array [seeds, records] of predictions (1 = redundant)."""
    P = {}
    for name, (run, rounds) in BEH.items():
        per = []
        for i, m in checkpoints(run):
            if rounds is not None:
                m.rounds = rounds[i]
            per.append(logits(m, recs).argmax(-1).numpy())
        P[name] = np.array(per)
        print("predicted", name, flush=True)
    return P


def struct_x(r):
    n, E = r["num_nodes"], r["edges"]
    deg = np.bincount(np.array(E).ravel(), minlength=n) if E else np.zeros(n)
    return [n, len(E), deg.mean(), deg.max(), deg.std()]


def ridge(Xtr, ytr, lam=1.0):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    A = (Xtr - mu) / sd
    w = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ (ytr - ytr.mean()))
    return lambda X: ((X - mu) / sd) @ w + ytr.mean()


def r2(y, p):
    return float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def _dof(r):
    return 2 * r["num_nodes"] - 3 - rigidity_rank(r["num_nodes"], [tuple(e) for e in r["edges"]])


def rank_probe_section():
    fit = []
    for s in ("d4", "d4l", "hard_eval", "d1_shallow", "v2_deep"):
        feats = {f["graph_id"]: f for f in json.loads((FEAT / f"{s}.json").read_text())}
        fit += [dict(r, _dof=feats[r["graph_id"]]["dof"]) for r in load_set(s) if r["graph_id"] in feats]
    fit = random.Random(5).sample(fit, min(1500, len(fit)))
    tr = np.array([zlib.crc32(r["pair_id"].encode()) % 10 < 7 for r in fit])
    yfit = np.array([r["_dof"] for r in fit], float)
    seqs = collections.defaultdict(list)
    for r in records("discovery_matroid_sequences.json"):
        seqs[(r["family"], r["seq"])].append(r)
    pick = []
    for fam in ("laman", "laman_random", "circuit", "overbraced"):
        keys = sorted(k for k in seqs if k[0] == fam)
        pick += random.Random(6).sample(keys, min(20, len(keys)))
    seq_recs, triples = [], []
    for key in pick:
        s = sorted(seqs[key], key=lambda x: x["k"])
        base = len(seq_recs)
        seq_recs += s
        for k in range(len(s) - 2):
            E0 = {tuple(e) for e in s[k]["edges"]}
            e2 = ({tuple(e) for e in s[k + 2]["edges"]} - {tuple(e) for e in s[k + 1]["edges"]}).pop()
            extra = dict(s[k], graph_id=s[k]["graph_id"] + "+e2", edges=[list(e) for e in sorted(E0 | {e2})])
            triples.append((base + k, base + k + 1, len(triples), base + k + 2, extra))
    extras = [t[4] for t in triples]
    with Pool(64) as pool:
        dseq = np.array(pool.map(_dof, seq_recs, chunksize=4), float)
    seq_index, pos = [], 0
    for key in pick:
        L = len(seqs[key])
        seq_index += [(pos + k, pos + k + 1) for k in range(L - 1)]
        pos += L
    inc_true = np.array([dseq[a] - dseq[b] for a, b in seq_index])  # 1 if the added edge was independent

    def tests(pred_seq, pred_extra):
        d = np.array([pred_seq[b] - pred_seq[a] for a, b in seq_index])
        out = {"increment AUROC": auroc(-d, inc_true), "monotonicity violations": float(np.mean(d > 0.5))}
        sub = [pred_seq[t[1]] + pred_extra[t[2]] - pred_seq[t[0]] - pred_seq[t[3]] for t in triples]
        out["submodularity violations"] = float(np.mean(np.array(sub) > 0.5))
        return out

    lines = ["## (4) Rank via a probe (dof = 2n - 3 - rank, decision-layer pooled state)", "",
             f"Probe fit on {int(tr.sum())} records (D4, D4L, hard_eval, D1 shallow, v2 deep), held-out R^2 on "
             f"{int((~tr).sum())}; tested on {len(pick)} matroid sequences ({len(seq_index)} steps, {len(triples)} "
             "submodularity triples). Truth: increment AUROC 1, 0 violations. A counting rule is monotone by "
             "construction, so the increment test is the diagnostic one.", "",
             "| representation | held-out R^2 | increment AUROC | monotonicity violations | submodularity violations |",
             "|---|---|---|---|---|"]
    Xs = np.array([struct_x(r) for r in fit])
    f = ridge(Xs[tr], yfit[tr])
    t = tests(f(np.array([struct_x(r) for r in seq_recs])), f(np.array([struct_x(r) for r in extras])))
    lines.append(f"| structural probe [n, m, degrees] | {r2(yfit[~tr], f(Xs[~tr])):.2f} | {t['increment AUROC']:.2f} | "
                 f"{t['monotonicity violations']:.2f} | {t['submodularity violations']:.2f} |")
    for run, label in REP.items():
        acc = collections.defaultdict(list)
        for _seed, m in load_models(run):
            key = decision_key(m)
            P = reps(m, fit)[key][1]
            f = ridge(P[tr], yfit[tr])
            acc["R2"].append(r2(yfit[~tr], f(P[~tr])))
            t = tests(f(reps(m, seq_recs)[key][1]), f(reps(m, extras)[key][1]))
            for k, v in t.items():
                acc[k].append(v)
        lines.append(f"| {label} | {ms(acc['R2'])} | {ms(acc['increment AUROC'])} | {ms(acc['monotonicity violations'])} | "
                     f"{ms(acc['submodularity violations'])} |")
        print("rank probe", label, flush=True)
    return lines


def main() -> None:
    torch.set_num_threads(8)
    recs = build()
    P = predict_all(recs)
    y = np.array([r["label"] for r in recs])
    idx = collections.defaultdict(list)
    for i, r in enumerate(recs):
        idx[r["test"]].append(i)
    lines = ["# A13: matroid-consistency benchmark (behaviour; mean ± std over seeds; labels from the exact oracle)", ""]
    # (1) closure
    lines += ["## (1) Closure monotonicity under edge additions", "",
              "Truth-redundant records the model predicts redundant at k = 0; k random non-edges added (truth stays "
              "redundant). Cell = flip rate to independent.", "",
              "| model | set | k=1 | k=2 | k=4 | k=8 |", "|---|---|---|---|---|---|"]
    cl = [recs[i] for i in idx["closure"]]
    pos = {(r["src"], r["k"]): i for i, r in zip(idx["closure"], cl)}
    for name, Pm in P.items():
        for sset in ("D4", "D4L", "hard_eval"):
            srcs = sorted({r["src"] for r in cl if r["src_set"] == sset})
            cells = []
            for k in (1, 2, 4, 8):
                rates = []
                for s in range(len(Pm)):
                    ok = [x for x in srcs if Pm[s, pos[(x, 0)]] == 1]
                    rates.append(np.mean([Pm[s, pos[(x, k)]] == 0 for x in ok]) if ok else np.nan)
                cells.append(ms(rates))
            lines.append(f"| {name} | {sset} | " + " | ".join(cells) + " |")
    # (2) basis exchange
    lines += ["", "## (2) Basis exchange", "",
              "Laman B, non-edge e; f in B is redundant in B - f + e iff f is in the fundamental circuit C(e, B). "
              "consistency = agreement with C-membership on records whose (B, e) the model calls redundant.", "",
              "| model | n | acc e in B | acc f in C | acc f not in C | consistency |", "|---|---|---|---|---|---|"]
    bs = idx["basis"]
    for name, Pm in P.items():
        for n in (10, 20, 40):
            sel = [i for i in bs if recs[i]["size"] == n]
            cell = collections.defaultdict(list)
            for s in range(len(Pm)):
                ecall = {recs[i]["base"]: Pm[s, i] for i in sel if recs[i]["role"] == "e in B"}
                for role in ("e in B", "f in C", "f not in C"):
                    ii = [i for i in sel if recs[i]["role"] == role]
                    cell[role].append(np.mean(Pm[s, ii] == y[ii]))
                ii = [i for i in sel if recs[i]["role"] != "e in B" and ecall[recs[i]["base"]] == 1]
                cell["cons"].append(np.mean(Pm[s, ii] == y[ii]) if ii else np.nan)
            lines.append(f"| {name} | {n} | {ms(cell['e in B'])} | {ms(cell['f in C'])} | {ms(cell['f not in C'])} | "
                         f"{ms(cell['cons'])} |")
    # (3) elimination
    roles = ["single circuit: f on C1 - f", "2-sum: f on G - f", "2-sum minus g: f on G - f - g", "shared edge s on G"]
    lines += ["", "## (3) Circuit elimination (2-sum of two circuits)", "",
              "Accuracy per item type; elimination cost = single-circuit accuracy - 2-sum accuracy.", "",
              "| model | circuit size | " + " | ".join(roles) + " | elimination cost |", "|---|---|" + "---|" * (len(roles) + 1)]
    es = idx["elim"]
    for name, Pm in P.items():
        for size in (6, 12):
            acc = {ro: [np.mean(Pm[s, ii] == y[ii]) for s in range(len(Pm))]
                   for ro in roles for ii in [[i for i in es if recs[i]["size"] == size and recs[i]["role"] == ro]]}
            cost = [a - b for a, b in zip(acc[roles[0]], acc[roles[1]])]
            lines.append(f"| {name} | {size} | " + " | ".join(ms(acc[ro]) for ro in roles) + f" | {ms(cost)} |")
    wrong = sum(1 for i in es if recs[i]["label"] != (0 if recs[i]["role"].startswith("2-sum minus") else 1))
    lines += ["", f"Oracle check of the 2-sum construction: {wrong} of {len(es)} items differ from the theoretical label.", ""]
    lines += rank_probe_section()
    OUT.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
