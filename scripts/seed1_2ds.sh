#!/bin/bash
# Second training seed of the RAFT-style two-dataset adapter (approved by the user 2026-12-02), with checkpoints
# after 300 and 600 examples per dataset for the data-size curve, then its test runs.
# Log: results/logs/seed1_2ds.log
set -e
cd "$(dirname "$0")/.."
PY=${PY:-python}                 # Python with requirements.txt installed
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_SYMLINKS_WARNING=1 PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8
A=${GQA_ROOT:-work}/adapters
T=qlora_raft_2ds_s1
LOG=results/logs/seed1_2ds.log
say() { echo "=== $(date +%H:%M:%S) $*" | tee -a $LOG; }

say "1. train $T (seed 1, checkpoints at 300/600 per dataset)"
$PY src/train_qlora.py --tag $T --mode raft --ret bge+opt rerank rerank --datasets obqa qasper --seed 1 \
  --save_at_per_ds 300 600 >> $LOG 2>&1
say "2. test runs, $T"
$PY src/evaluate.py --tag $T --adapter "$A/$T" --ctx none best@3 oracle:best@3 w3best@3 \
  --split test --bs 16 --datasets obqa qasper >> $LOG 2>&1
for N in 300 600; do
  say "3. test runs, checkpoint ${T}_n$N"
  $PY src/evaluate.py --tag ${T}_n$N --adapter "$A/${T}_n$N" --ctx best@3 --split test --bs 16 --datasets obqa qasper >> $LOG 2>&1
done
say "4. threshold run (test, my retriever), $T"
$PY src/abstain.py run --tag $T --adapter "$A/$T" --splits test --ctx w3best@3 --bs 16 >> $LOG 2>&1
say "done"
