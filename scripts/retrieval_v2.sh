#!/usr/bin/env bash
# Stage-1 retrieval improvements (inference only, 2026-11-30): with the vLLM server, Qwen3-4B writes MD2D query
# rewrites and OBQA hypothetical facts and scores every candidate passage; then the server stops and the MiniLM
# cross-encoder scores the same candidates on the GPU. Run `src/retrieval_v2.py dense docs` first (vLLM off).
# Usage: bash scripts/retrieval_v2.sh dev|test
cd "$(dirname "$0")/.."
# WSL path of scripts/vllm_server.sh (the LLM runs in a vLLM server inside WSL Ubuntu)
VLLM_SH=${VLLM_SH:-$(MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu -- wslpath -a "$(pwd -W)/scripts/vllm_server.sh" | tr -d '\r')}
PY=${PY:-python}                 # Python with requirements.txt installed
export PYTHONIOENCODING=utf-8 HF_HUB_OFFLINE=1
SPLIT=${1:-dev}
LOG=results/logs/retrieval_v2_$SPLIT.log
echo "=== $(date +%H:%M:%S) stage-1 retrieval, split $SPLIT" > $LOG
start_vllm() {
  for try in 1 2; do
    echo "=== $(date +%H:%M:%S) start vLLM server (try $try)" >> $LOG
    # KV cache 0.5 GB: the prompts are short (one candidate passage each), and Windows apps currently hold ~2 GB of
    # the card, so a larger cache risks spilling into system memory (generation then slows ~10x).
    MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu -- env VLLM_BIN="${VLLM_BIN:-}" QWEN_DIR="${QWEN_DIR:-}" VLLM_EAGER=0 VLLM_KV=${VLLM_KV:-500000000} VLLM_SEQS=48 VLLM_UTIL=0.85 \
      bash "$VLLM_SH" \
      >> results/logs/vllm_server.log 2>&1 &
    VPID=$!
    for i in $(seq 1 60); do
      curl -sf http://127.0.0.1:8000/health > /dev/null && { echo "=== $(date +%H:%M:%S) vLLM ready" >> $LOG; return 0; }
      sleep 5
    done
    stop_vllm
  done
  echo "=== $(date +%H:%M:%S) FAILED: vLLM server did not start" >> $LOG; exit 1
}
stop_vllm() {
  wsl.exe -d Ubuntu -- pkill -f "vllm serve" 2>/dev/null
  [ -n "$VPID" ] && wait $VPID 2>/dev/null
  sleep 10
}
start_vllm
$PY src/retrieval_v2.py gen pool llm --split $SPLIT --device cpu >> $LOG 2>&1
echo "=== $(date +%H:%M:%S) LLM steps exit $?" >> $LOG
stop_vllm
$PY src/retrieval_v2.py ce eval --split $SPLIT --device cuda >> $LOG 2>&1
echo "=== $(date +%H:%M:%S) done, exit $?" >> $LOG
