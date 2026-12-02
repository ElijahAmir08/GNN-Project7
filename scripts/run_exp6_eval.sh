#!/bin/bash
# Experiment 6 evaluation pipeline: waits for training (results/log_e6_done.txt) and D4L, then evaluates.
cd "$(dirname "$0")/.."
while [ ! -f results/log_e6_done.txt ] || [ ! -f data_new/generated/diag_counterexamples_large.json ]; do sleep 60; done
.venv/bin/python scripts/check_block_overlap.py > results/log_e6_eval.txt 2>&1
.venv/bin/python scripts/check_localization.py --runs e6E_pairstate e6C_mpnn >> results/log_e6_eval.txt 2>&1
.venv/bin/python scripts/eval_experiment6.py >> results/log_e6_eval.txt 2>&1
.venv/bin/python scripts/eval_e6_explanations.py >> results/log_e6_eval.txt 2>&1
echo "e6 eval done" >> results/log_e6_eval.txt
