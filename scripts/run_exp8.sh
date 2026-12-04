#!/bin/bash
# Experiment 8 (see notes/preregistration.md): F + certificate counterfactual loss (B), F + rank-increment head (C).
cd "$(dirname "$0")/.."
D=data_new/generated/mixed_masked_circ_train_cert.json
PS="--model pairstate --hidden 32 --layers 8 --dropout 0.0 --rounds-min 4 --rounds-max 10 --epochs 60 --log-every 5 --pad-aug 0.5 --pad-max 40 --threads 16"
for s in 0 1 2 3 4; do
  .venv/bin/python scripts/train.py --data $D $PS --cf-weight 1 --cf-margin 1 --seeds $s --name e8B_cert_s$s > results/log_e8B_s$s.txt 2>&1 &
  .venv/bin/python scripts/train.py --data $D $PS --rank-weight 1 --rank-pool data_new/generated/rank_pool_train.json --seeds $s --name e8C_rank_s$s > results/log_e8C_s$s.txt 2>&1 &
done
wait
