#!/usr/bin/env bash
# vLLM server for Qwen3-4B, run INSIDE WSL (Ubuntu): wsl.exe -d Ubuntu -- bash scripts/vllm_server.sh
# Same checkpoint as the in-process model, quantized on load to FP8 (vLLM 0.34 has no bitsandbytes NF4 path; FP8 runs
# natively on this Ada GPU). The KV cache is FP8 too, so more answers fit on the 8 GB card at once. Attention runs on
# the Triton backend (FlashInfer would need a local CUDA compiler to build its kernels).
# Memory: Windows keeps ~1.1 GB of the 8 GB, the FP8 weights take 4.4 GB, so the KV cache size is set by hand
# (1.6 GB = 21,700 tokens; 0.8 GB = 10,800 tokens in an earlier run, because whenever
# the card reached ~7.9 of 8 GB, part of the server's memory went to system memory and generation slowed ~10x). CUDA graphs (default) make decoding ~4x faster than eager mode (578 vs 137 tokens/s on
# SuperGPQA step-by-step answers); the greedy answers differ between the two modes (59 of 96 same letter), so every
# system in one comparison must be evaluated with the same mode.
# LoRA adapters (trained on the NF4 model) are loaded at run time through /v1/load_lora_adapter (src/vllm_client.py).
# Environment: VLLM_BIN (vllm executable), QWEN_DIR (local Qwen3-4B folder), VLLM_KV (KV cache bytes), VLLM_SEQS (max answers generated at once), VLLM_EAGER (1 = no CUDA graphs, slower),
# VLLM_EXTRA (more flags).
export VLLM_ALLOW_RUNTIME_LORA_UPDATING=True
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1
if [ "${VLLM_EAGER:-0}" = "1" ]; then
  GRAPHS="--enforce-eager"
else
  # CUDA graphs for the decode step only, at a few batch sizes (each size costs memory)
  GRAPHS="--compilation-config {\"cudagraph_capture_sizes\":[1,2,4,8,16,24,32,40,48]}"
fi
exec "${VLLM_BIN:-$HOME/vllm-env/bin/vllm}" serve "${QWEN_DIR:-$HOME/models/Qwen3-4B}" --served-model-name qwen3-4b \
  --quantization fp8_per_tensor --kv-cache-dtype fp8 --dtype bfloat16 --max-model-len 4096 \
  --gpu-memory-utilization "${VLLM_UTIL:-0.85}" --kv-cache-memory-bytes "${VLLM_KV:-1600000000}" \
  --max-num-seqs "${VLLM_SEQS:-48}" --max-num-batched-tokens 4096 \
  --enable-lora --max-lora-rank 16 --max-loras 1 \
  --attention-backend "${VLLM_ATTN:-TRITON_ATTN}" \
  $GRAPHS --enable-prefix-caching --seed 0 --host 127.0.0.1 --port 8000 ${VLLM_EXTRA}
