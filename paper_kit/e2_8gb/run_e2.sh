#!/usr/bin/env bash
# E2: does whole-paper inference fit an 8 GB laptop GPU? On Kaggle T4 the logged peak was 4.54 GB allocated (fp16)
# for 12k-token prompts, and whole-paper TRAINING peaked at 7.90 GB (gradient checkpointing) - too close to 8 GB.
# This runs reader B2 (seed 0) on 100 dev questions on the laptop and writes peak_gb and secs into done_dev_0of1.json.
# Needs the B2 adapter folder (tr_w_ea, about 127 MB, from the Kaggle session-1 output). About 30-45 minutes.
set -e
cd experiments/whole_paper/kaggle
PY=${PY:-python}
GQA_DTYPE=bf16 $PY -m gqa.infer --split dev --n 100 --ctx W --fmt EA --cap 12000 \
  --adapter "$(cd ../results/s1/tr_w_ea && pwd)" --out ../results/e2_laptop_b2
cat ../results/e2_laptop_b2/done_dev_0of1.json
nvidia-smi --query-gpu=name,memory.total --format=csv
