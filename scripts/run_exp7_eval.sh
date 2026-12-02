#!/bin/bash
# Experiment 7: when all bottleneck runs (BN-C, BN-L, BN-L sweep; 12 checkpoints) exist, evaluate Task 2.
cd "$(dirname "$0")/.."
while [ $(ls results/e7bn*_s*/seed*/model.pt 2>/dev/null | wc -l) -lt 12 ]; do sleep 60; done
.venv/bin/python -u scripts/eval_bottleneck.py > results/log_eval_bottleneck.txt 2>&1
echo "bn eval done" >> results/log_eval_bottleneck.txt
