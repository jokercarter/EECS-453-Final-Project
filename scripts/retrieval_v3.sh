#!/usr/bin/env bash
# Stage-2 retrieval (2026-11-30): first-stage lists of the fine-tuned bi-encoders and the fine-tuned cross-encoder
# scores (GPU, vLLM off), then Qwen3-4B scores only the candidates the fine-tuned retrievers added to the pool
# (vLLM), then the recall table. Needs src/retrieval_ft.py (mine, bi, ce) and stage 1 for the same split.
# Usage: bash scripts/retrieval_v3.sh dev|test
cd "$(dirname "$0")/.."
# WSL path of scripts/vllm_server.sh (the LLM judge runs in a vLLM server inside WSL Ubuntu)
VLLM_SH=${VLLM_SH:-$(MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu -- wslpath -a "$(pwd -W)/scripts/vllm_server.sh" | tr -d '\r')}
PY=${PY:-python}                 # Python with requirements.txt installed
export PYTHONIOENCODING=utf-8 HF_HUB_OFFLINE=1
SPLIT=${1:-dev}
LOG=results/logs/retrieval_v3_$SPLIT.log
echo "=== $(date +%H:%M:%S) stage-2 retrieval, split $SPLIT" > $LOG
$PY src/retrieval_v2.py dense pool ce --stage 2 --split $SPLIT --device cuda >> $LOG 2>&1
echo "=== $(date +%H:%M:%S) GPU steps exit $?" >> $LOG
for try in 1 2; do
  echo "=== $(date +%H:%M:%S) start vLLM server (try $try)" >> $LOG
  MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu -- env VLLM_BIN="${VLLM_BIN:-}" QWEN_DIR="${QWEN_DIR:-}" VLLM_EAGER=0 VLLM_KV=500000000 VLLM_SEQS=48 VLLM_UTIL=0.85 \
    bash "$VLLM_SH" \
    >> results/logs/vllm_server.log 2>&1 &
  VPID=$!
  ok=0
  for i in $(seq 1 60); do
    curl -sf http://127.0.0.1:8000/health > /dev/null && { ok=1; break; }
    sleep 5
  done
  [ $ok = 1 ] && break
  wsl.exe -d Ubuntu -- pkill -f "vllm serve" 2>/dev/null; wait $VPID 2>/dev/null; sleep 10
done
if [ $ok = 1 ]; then
  echo "=== $(date +%H:%M:%S) vLLM ready" >> $LOG
  $PY src/retrieval_v2.py llm --stage 2 --split $SPLIT --device cpu >> $LOG 2>&1
  echo "=== $(date +%H:%M:%S) LLM step exit $?" >> $LOG
else
  echo "=== $(date +%H:%M:%S) FAILED: vLLM did not start; LLM variants will be missing" >> $LOG
fi
wsl.exe -d Ubuntu -- pkill -f "vllm serve" 2>/dev/null; wait $VPID 2>/dev/null; sleep 10
$PY src/retrieval_v2.py eval --stage 2 --split $SPLIT >> $LOG 2>&1
echo "=== $(date +%H:%M:%S) done, exit $?" >> $LOG
