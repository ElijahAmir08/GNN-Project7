"""Discovery pipeline orchestrator (see notes/preregistration.md, "Discovery pipeline").

  python -m analysis.run_analysis              # discovery stage: build sets, features, logits, A6 / A3 / A4
  python -m analysis.run_analysis --confirm    # confirmatory stage: A6 / A4 on the held-back confirm sets only
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = str(ROOT / ".venv/bin/python")


def run(*args):
    print(">>", " ".join(args), flush=True)
    subprocess.run([PY, "-m", *args], cwd=ROOT, check=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--confirm", action="store_true")
    a = p.parse_args()
    if not a.confirm:
        run("analysis.build_sets", "--which", "a6", "a4")
        run("analysis.oracle_features", "--sets", "d4", "d4l", "d1_shallow", "d1_deep", "v2_deep", "hard_eval",
            "ood_suite", "a6_discovery", "a6_confirm")
        run("analysis.cache_logits", "--sets", "d4", "d4l", "d1_shallow", "d1_deep", "v2_deep", "hard_eval", "ood_suite",
            "a6_discovery", "a4_discovery")
        run("analysis.exact_witness")
        run("analysis.matroid_sequences")          # decisive test; also feeds A3 falsification
        run("analysis.A6_complexity", "--controlled", "a6_discovery")
        run("analysis.A6_confounds")
        run("analysis.A3_shortcuts")
        run("analysis.A3_falsify")
        run("analysis.A4_surface", "--set", "a4_discovery")
        run("analysis.A4_drift", "--set", "a4_discovery")
        run("analysis.state_probes")
    else:
        run("analysis.cache_logits", "--sets", "a6_confirm", "a4_confirm")
        for s in ("a6_confirm",):
            run("analysis.A6_complexity", "--controlled", s)
        run("analysis.A4_surface", "--set", "a4_confirm")
        run("analysis.A4_drift", "--set", "a4_confirm")


if __name__ == "__main__":
    sys.exit(main())
