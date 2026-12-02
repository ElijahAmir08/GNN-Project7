#!/bin/bash
# Experiment 5 D3: train on the one-step composition set (final label only), 3 seeds, best-val checkpoint.
cd "$(dirname "$0")/.."
D=data_new/generated/diag_onestep.json
for s in 0 1 2; do
  .venv/bin/python scripts/train.py --data $D --model mpnn --hidden 64 --layers 4 --dropout 0.1 --readout sum \
    --epochs 40 --seeds $s --threads 4 --log-every 10 --name d3_mpnn_s$s > results/log_d3_mpnn_s$s.txt 2>&1 &
  .venv/bin/python scripts/train.py --data $D --model gin --hidden 64 --layers 4 --dropout 0.1 --readout sum \
    --epochs 40 --seeds $s --threads 4 --log-every 10 --name d3_gin_s$s > results/log_d3_gin_s$s.txt 2>&1 &
  .venv/bin/python scripts/train.py --data $D --model pairstate --hidden 32 --layers 8 --dropout 0.0 \
    --rounds-min 4 --rounds-max 10 --epochs 40 --seeds $s --threads 6 --log-every 10 --name d3_pairstate_s$s \
    > results/log_d3_pairstate_s$s.txt 2>&1 &
done
wait
echo "d3 training done" > results/log_d3_done.txt
