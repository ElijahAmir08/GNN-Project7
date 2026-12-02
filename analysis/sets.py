"""Registry of evaluation sets for the discovery pipeline (existing benchmarks + discovery_* sets)."""

from __future__ import annotations

from scripts.diag_common import records

SETS = {
    "d4": lambda: records("diag_counterexamples.json"),
    "d4l": lambda: records("diag_counterexamples_large.json"),
    "d1_shallow": lambda: [r for r in records("diag_size_depth.json") if r["condition"] == "shallow"],
    "d1_deep": lambda: [r for r in records("diag_size_depth.json") if r["condition"] == "deep"],
    "v2_deep": lambda: [r for r in records("circuit_bench_v2.json") if r["n_components"] >= 6],
    "hard_eval": lambda: records("hard_eval.json", "test"),
    "ood_suite": lambda: records("ood_suite.json"),
    "a6_discovery": lambda: records("discovery_a6_discovery.json"),
    "a6_confirm": lambda: records("discovery_a6_confirm.json"),
    "a4_discovery": lambda: records("discovery_a4_discovery.json"),
    "a4_confirm": lambda: records("discovery_a4_confirm.json"),
}
# sets whose records get oracle features (A4 needs only model outputs)
FEATURE_SETS = ["d4", "d4l", "d1_shallow", "d1_deep", "v2_deep", "hard_eval", "ood_suite", "a6_discovery", "a6_confirm"]


def load_set(name):
    return SETS[name]()
