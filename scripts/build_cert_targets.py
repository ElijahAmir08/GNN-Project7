"""Experiment 7 Task 2: certificate-membership targets for training the certificate bottleneck (BN-C).
For each redundant record: stored circuit minus the candidate if present, else one minimal certificate found by
oracle greedy pruning (delete an edge whenever the candidate stays redundant; the result is a circuit minus the
candidate). Each target is re-verified (valid and minimal). Training-time supervision only; never an input.

Usage: python scripts/build_cert_targets.py
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import json  # noqa: E402
import random  # noqa: E402
import sys  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.oracle import is_redundant  # noqa: E402


def greedy_certificate(n, edges, cand, seed=0):
    S = list(edges)
    random.Random(seed).shuffle(S)
    i = 0
    while i < len(S):
        trial = S[:i] + S[i + 1:]
        if is_redundant(n, trial, cand):
            S = trial
        else:
            i += 1
    return sorted(S)


def minimal(n, S, cand):
    return is_redundant(n, S, cand) and all(not is_redundant(n, [e for e in S if e != d], cand) for d in S)


def task(r):
    if r["label"] != 1:
        return None
    n, cand, E = r["num_nodes"], tuple(r["candidate_edge"]), [tuple(e) for e in r["edges"]]
    if r.get("circuit_edges"):
        S = sorted(tuple(e) for e in r["circuit_edges"] if tuple(e) != cand)
        if not (set(S) <= set(E) and minimal(n, S, cand)):
            S = greedy_certificate(n, E, cand)
    else:
        S = greedy_certificate(n, E, cand)
    assert minimal(n, S, cand), r["graph_id"]
    return [list(e) for e in S]


def main() -> None:
    src = ROOT / "data_new/generated/mixed_masked_circ_train.json"
    blob = json.loads(src.read_text())
    with Pool(64) as pool:
        certs = pool.map(task, blob["records"], chunksize=16)
    for r, c in zip(blob["records"], certs):
        if c is not None:
            r["cert_edges"] = c
        else:
            r["cert_edges"] = []  # independent: no certificate (every record carries the field for batching)
    blob["meta"]["cert_targets"] = "Experiment 7: cert_edges = minimal certificate (verified) for redundant records"
    out = ROOT / "data_new/generated/mixed_masked_circ_train_cert.json"
    out.write_text(json.dumps(blob) + "\n", encoding="utf-8")
    print(f"{sum(c is not None for c in certs)} certificates written to {out}")


if __name__ == "__main__":
    main()
