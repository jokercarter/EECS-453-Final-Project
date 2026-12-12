#!/usr/bin/env bash
# Two-dataset retrain (2026-12-01, approved by the user): everything trained on OpenBookQA + QASPER only.
#   1. retriever models (bi_small_2ds, bi_base_2ds, ce_2ds) from the same mined negatives, filtered to the two datasets
#   2. stage-2 retrieval with those models (RV_TAG=w3), LLM judge for the new candidates, choice on dev, test once
#   3. QLoRA adapters qlora_raft_2ds (my system's reader) and qlora_ret_2ds (baselines C/D), same settings as before
#   4. test runs, and the "Unanswerable" threshold re-chosen on the 1,005 dev questions
# Original models, adapters and result files are not touched (new names everywhere).
set -e
cd "$(dirname "$0")/.."
# WSL path of scripts/vllm_server.sh (the LLM judge runs in a vLLM server inside WSL Ubuntu)
VLLM_SH=${VLLM_SH:-$(MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu -- wslpath -a "$(pwd -W)/scripts/vllm_server.sh" | tr -d '\r')}
PY=${PY:-python}                 # Python with requirements.txt installed
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_SYMLINKS_WARNING=1 PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8
A=${GQA_ROOT:-work}/adapters
LOG=results/logs/two_ds.log
say() { echo "=== $(date +%H:%M:%S) $*" | tee -a $LOG; }

say "1. retriever models on obqa + qasper"
$PY src/retrieval_ft.py bi ce --datasets obqa qasper --suffix _2ds >> $LOG 2>&1

export RV_TAG=w3 FT_SUFFIX=_2ds RV_DATASETS="obqa qasper"
for SPLIT in dev test; do
  say "2. stage-2 retrieval GPU steps, $SPLIT"
  $PY src/retrieval_v2.py dense pool ce --stage 2 --split $SPLIT --device cuda >> $LOG 2>&1
done

say "2. start vLLM for the LLM judge"
ok=0
for try in 1 2; do
  MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu -- env VLLM_BIN="${VLLM_BIN:-}" QWEN_DIR="${QWEN_DIR:-}" VLLM_EAGER=0 VLLM_KV=500000000 VLLM_SEQS=48 VLLM_UTIL=0.85 \
    bash "$VLLM_SH" \
    >> results/logs/vllm_server.log 2>&1 &
  VPID=$!
  for i in $(seq 1 60); do
    if curl -sf http://127.0.0.1:8000/health > /dev/null; then ok=1; break; fi
    sleep 5
  done
  if [ $ok = 1 ]; then break; fi
  wsl.exe -d Ubuntu -- pkill -f "vllm serve" 2>/dev/null || true; wait $VPID 2>/dev/null || true; sleep 10
done
if [ $ok != 1 ]; then say "FAILED: vLLM did not start"; exit 1; fi
for SPLIT in dev test; do
  say "2. LLM judge, $SPLIT"
  $PY src/retrieval_v2.py llm --stage 2 --split $SPLIT --device cpu >> $LOG 2>&1
done
wsl.exe -d Ubuntu -- pkill -f "vllm serve" 2>/dev/null || true; wait $VPID 2>/dev/null || true; sleep 15

say "2. dev recall and choice (before any test recall)"
$PY src/retrieval_v2.py eval --stage 2 --split dev >> $LOG 2>&1
$PY scripts/choose_w3.py >> $LOG 2>&1
say "2. test recall"
$PY src/retrieval_v2.py eval --stage 2 --split test >> $LOG 2>&1

say "3. QLoRA adapters on obqa + qasper"
$PY src/train_qlora.py --tag qlora_raft_2ds --mode raft --ret bge+opt rerank rerank --datasets obqa qasper >> $LOG 2>&1
$PY src/train_qlora.py --tag qlora_ret_2ds --mode retrieved --ret bge+opt rerank rerank --datasets obqa qasper >> $LOG 2>&1

say "4. test runs"
$PY src/evaluate.py --tag qlora_raft_2ds --adapter "$A/qlora_raft_2ds" --ctx none best@3 oracle:best@3 w3best@3 \
  --split test --bs 16 --datasets obqa qasper >> $LOG 2>&1
$PY src/evaluate.py --tag qlora_ret_2ds --adapter "$A/qlora_ret_2ds" --ctx none best@3 w3best@3 \
  --split test --bs 16 --datasets obqa qasper >> $LOG 2>&1
$PY src/evaluate.py --tag base --ctx w3best@3 --split test --bs 16 --datasets obqa qasper >> $LOG 2>&1

say "4. threshold: dev 1005 + test, then fit"
$PY src/abstain.py run --tag qlora_raft_2ds --adapter "$A/qlora_raft_2ds" --splits dev --n 1005 --ctx w3best@3 --bs 16 >> $LOG 2>&1
$PY src/abstain.py run --tag qlora_raft_2ds --adapter "$A/qlora_raft_2ds" --splits test --ctx w3best@3 --bs 16 >> $LOG 2>&1
$PY src/abstain.py fit --dev dev1005 --ctx w3best@3 --tags qlora_raft_2ds --out abstain_2ds >> $LOG 2>&1
say "done"
