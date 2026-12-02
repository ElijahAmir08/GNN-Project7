#!/bin/bash
# Experiment 7 Task 2: certificate bottleneck, label-only (BN-L) and certificate-supervised (BN-C), 3 seeds.
cd "$(dirname "$0")/.."
D=data_new/generated/mixed_masked_circ_train_cert.json
A="--model bottleneck --hidden 64 --layers 4 --dropout 0.1 --rounds-min 4 --rounds-max 10 --epochs 40 --threads 30 --log-every 5 --sparsity 0.05"
for s in 0 1 2; do
  .venv/bin/python -u scripts/train.py --data $D $A --cert-weight 0.0 --seeds $s --name e7bnL_s$s > results/log_e7bnL_s$s.txt 2>&1 &
  .venv/bin/python -u scripts/train.py --data $D $A --cert-weight 1.0 --seeds $s --name e7bnC_s$s > results/log_e7bnC_s$s.txt 2>&1 &
done
wait
echo "bn training done" > results/log_e7bn_done.txt
