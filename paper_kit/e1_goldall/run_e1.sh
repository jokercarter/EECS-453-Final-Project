#!/usr/bin/env bash
# E1 full-evidence oracle, on the 8 GB laptop. Run from the repository root (Git Bash), GQA_ROOT as for the other runs.
# About 2-3 hours in total. Each line is independent; rerunning a line overwrites its own output only.
set -e
PY=${PY:-python}; A="${GQA_ROOT:-work}/adapters"; E1="$(dirname "$0")/run_goldall.py"
for tag in base qlora_ret_2ds qlora_raft_2ds qlora_raft_2ds_s1; do
  ad=""; if [ "$tag" != base ]; then [ -d "$A/$tag" ] || { echo "skip $tag: no adapter at $A/$tag"; continue; }; ad="--adapter $A/$tag"; fi
  # all gold passages, still cut to 150 words (isolates "more than 3 passages")
  $PY "$E1" --tag $tag $ad --ctx goldall:best@3 --split test --bs 4 --datasets qasper
  # all gold passages, uncut (isolates the 150-word cap as well); tag gets the suffix _nocut
  $PY "$E1" --nocut --tag $tag $ad --ctx goldall:best@3 --split test --bs 2 --datasets qasper
done
# then copy work/runs/*/qasper_test_goldall* into the shared folder and ask Claude to score them (score_new.py e1)
