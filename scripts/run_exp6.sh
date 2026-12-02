#!/bin/bash
# Experiment 6 (notes/preregistration.md): arms B-F, 5 seeds each, matched budgets. A / A' are existing checkpoints.
cd "$(dirname "$0")/.."
C=data_new/generated/exp3_C_train.json
M=data_new/generated/mixed_masked_circ_train.json
MP="--model mpnn --hidden 64 --layers 4 --dropout 0.1 --aux-weight 1.0 --epochs 60 --threads 2 --log-every 10"
PS="--model pairstate --hidden 32 --layers 8 --dropout 0.0 --rounds-min 4 --rounds-max 10 --epochs 60 --log-every 5"
for s in 0 1 2 3 4; do
  .venv/bin/python scripts/train.py --data $M $PS --threads 24 --pad-aug 0.5 --pad-max 40 --seeds $s --name e6F_pairstate_s$s > results/log_e6F_s$s.txt 2>&1 &
  .venv/bin/python scripts/train.py --data $M $PS --threads 10 --localize --seeds $s --name e6E_pairstate_s$s > results/log_e6E_s$s.txt 2>&1 &
  .venv/bin/python scripts/train.py --data $C $MP --pad-aug 0.5 --pad-max 40 --seeds $s --name e6B_mpnn_s$s > results/log_e6B_s$s.txt 2>&1 &
  .venv/bin/python scripts/train.py --data $C $MP --localize --seeds $s --name e6C_mpnn_s$s > results/log_e6C_s$s.txt 2>&1 &
  .venv/bin/python scripts/train.py --data $C $MP --readout rgate --seeds $s --name e6D_mpnn_s$s > results/log_e6D_s$s.txt 2>&1 &
done
wait
echo "e6 training done" > results/log_e6_done.txt
