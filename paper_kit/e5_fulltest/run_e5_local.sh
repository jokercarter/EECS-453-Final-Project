#!/usr/bin/env bash
# E5 local part: the tuned RAG system (and standard RAG) on ALL 1,451 QASPER test questions, on the laptop (~3-4 h).
# The decision layer of WPR uses the tuned-RAG outputs as features, so these are needed before WPR can be scored.
set -e
PY=${PY:-python}; A="${GQA_ROOT:-work}/adapters"
$PY src/abstain.py run --tag qlora_raft_2ds --adapter "$A/qlora_raft_2ds" --splits test --n 1451 --ctx w3best@3 --bs 16
$PY src/abstain.py run --tag qlora_raft_2ds_s1 --adapter "$A/qlora_raft_2ds_s1" --splits test --n 1451 --ctx w3best@3 --bs 16
$PY src/evaluate.py --tag base_full1451 --ctx best@3 --split test --n 1451 --bs 16 --datasets qasper
# abstain.py writes ..._test1451_... files, and the standard-RAG run uses its own tag, so the 500-question files stay unchanged.
