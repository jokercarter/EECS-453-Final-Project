# paper_kit: follow-up experiments for the paper draft

Branch `paper-kit` only. Do not merge into `main`. Nothing here changes existing code or result files;
the one side effect is that `src/evaluate.py` appends lines to `results/runs.jsonl` as usual
(revert with `git checkout results/runs.jsonl` before committing).

Run everything from the repository root (Git Bash on Windows), with the same environment as the December runs
(`PY`, `GQA_ROOT`, Hugging Face cache with Qwen3-4B, `$GQA_ROOT/adapters/` holding the RAG adapters).

| ID | What | Where | Time |
|---|---|---|---|
| E1 | Full-evidence oracle: all gold paragraphs, cut to 150 words and uncut | 8 GB laptop | 2-3 h |
| E2 | Whole-paper reader B2 on 100 dev questions: peak memory and speed on 8 GB | 8 GB laptop | 30-45 min |
| E3 | Matched control: RAG reader (3 passages -> answer) trained with the Kaggle code on the same 1,200 QASPER questions, 2 seeds | Kaggle 2xT4 (free) | ~4-6 h (estimate) |
| E5 | Full test set (1,451 questions) | laptop + Kaggle | large; not started yet |

## If the adapters are not on the laptop (status Dec 25)

The December adapters are no longer under `D:\project`, but copies are on Kaggle:

```bash
# the two RAFT readers (E1) are inside the Kaggle dataset used by every session
kaggle datasets download <user>/gqa-wholepaper -p kaggle_ds --unzip
mkdir -p "${GQA_ROOT:-work}/adapters"
cp -r kaggle_ds/adapters/qlora_raft_2ds kaggle_ds/adapters/qlora_raft_2ds_s1 "${GQA_ROOT:-work}/adapters/"
# reader B2 (E2) is in the output of Kaggle session 1
kaggle kernels output <user>/gqa-s1 -p K_OUT1
mkdir -p experiments/whole_paper/results/s1/tr_w_ea && cp -r K_OUT1/out/tr_w_ea/. experiments/whole_paper/results/s1/tr_w_ea/
```

`qlora_ret_2ds` is not on Kaggle; `run_e1.sh` skips any reader whose adapter folder is missing, and the paper's
main E1 comparison only needs `base` and the two RAFT readers.

E3 already finished on Kaggle (notebook `gqa-e3`, Dec 25 01:47 UTC). Fetch it with
`kaggle kernels output <user>/gqa-e3 -p experiments/whole_paper/K_OUT3`, then do steps 4 and 5 for E3 first.

## Steps for the automation session

1. **E1** (laptop): `bash paper_kit/e1_goldall/run_e1.sh`
   Needs `$GQA_ROOT/adapters/{qlora_ret_2ds,qlora_raft_2ds,qlora_raft_2ds_s1}`.
   Writes `work/runs/<tag>/qasper_test_goldall-best_3.jsonl` and `work/runs/<tag>_nocut/...`.
2. **E2** (laptop): `bash paper_kit/e2_8gb/run_e2.sh`
   Needs the B2 adapter folder `experiments/whole_paper/results/s1/tr_w_ea` (Kaggle session-1 output, `adapter_model.safetensors`).
   If it runs out of memory, record the error message: that is a result too.
   Writes `experiments/whole_paper/results/e2_laptop_b2/`.
3. **E3** (Kaggle, needs `~/.kaggle/kaggle.json` and the existing `gqa-wholepaper` dataset):
   ```bash
   cd experiments/whole_paper
   python kaggle/make_kernel.py kernel K_E3 e3 ../../paper_kit/e3_matched/jobs_matched.json --hours 11.6
   kaggle kernels push -p K_E3
   # poll with: kaggle kernels status <user>/gqa-e3   (until complete)
   kaggle kernels output <user>/gqa-e3 -p K_OUT3
   cd ../..
   ```
   The job list trains two readers first; inference jobs wait for them (`after`).
4. **Score** (CPU): `python paper_kit/score_new.py e1` and `python paper_kit/score_new.py e3 experiments/whole_paper/K_OUT3/out`
   (writes `new_results/scores_e1.json`, `new_results/scores_e3.json`).
5. **Commit results back to this branch** (predictions and logs only, never adapter weights or `.safetensors`):
   ```bash
   mkdir -p new_results/e1 new_results/e2 new_results/e3
   for f in work/runs/*/qasper_test_goldall-best_3.jsonl; do d=new_results/e1/$(basename $(dirname "$f")); mkdir -p "$d"; cp "$f" "$d/"; done
   cp -r experiments/whole_paper/results/e2_laptop_b2/. new_results/e2/
   for d in ev_r_a_s0 ev_r_a_s1 te_r_a_s0 te_r_a_s1; do cp -r "experiments/whole_paper/K_OUT3/out/$d" new_results/e3/; done
   cp experiments/whole_paper/K_OUT3/out/status.json new_results/e3/ 2>/dev/null || true
   find new_results -name "*.safetensors" -delete
   git checkout results/runs.jsonl
   git add new_results && git commit -m "paper_kit: E1/E2/E3 results" && git push origin paper-kit
   ```
   Commit E1+E2 as soon as they finish (before the Kaggle run ends), then E3 in a second commit.
