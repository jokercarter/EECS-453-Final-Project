#!/bin/bash
# Inference-only runs needed to rewrite the report for the two-dataset models (2026-12-01).
# Adds, for qlora_ret_2ds / qlora_raft_2ds: k=1/5 and BM25 passages (k curves), gold passages for the
# retrieved-context adapter, and the "Unanswerable" threshold runs (all 1,005 dev questions + test, k=3).
# No training. Log: results/logs/report_2ds.log
set -e
cd "$(dirname "$0")/.."
PY=${PY:-python}                 # Python with requirements.txt installed
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_SYMLINKS_WARNING=1 PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8
A=${GQA_ROOT:-work}/adapters
LOG=results/logs/report_2ds.log
say() { echo "=== $(date +%H:%M:%S) $*" | tee -a $LOG; }

say "1. test runs, retrieved-context adapter"
$PY src/evaluate.py --tag qlora_ret_2ds --adapter "$A/qlora_ret_2ds" --ctx best@1 best@5 bm25@3 oracle:best@3 \
  --split test --bs 16 --datasets obqa qasper >> $LOG 2>&1
say "2. test runs, RAFT adapter"
$PY src/evaluate.py --tag qlora_raft_2ds --adapter "$A/qlora_raft_2ds" --ctx best@1 best@5 bm25@3 \
  --split test --bs 16 --datasets obqa qasper >> $LOG 2>&1
for T in qlora_ret_2ds qlora_raft_2ds; do
  say "3. threshold runs, $T"
  $PY src/abstain.py run --tag $T --adapter "$A/$T" --splits dev --n 1005 --ctx best@3 --bs 16 >> $LOG 2>&1
  $PY src/abstain.py run --tag $T --adapter "$A/$T" --splits test --ctx best@3 --bs 16 >> $LOG 2>&1
done
say "done"
