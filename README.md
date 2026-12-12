# EECS 453 Final Project: Evidence-Grounded Question Answering with a 4B Model

A small language model (Qwen3-4B, loaded in 4 bit) answers questions from evidence: a book of science facts
(OpenBookQA) or a research paper (QASPER). The project asks three research questions:

- **RQ1, better retriever:** can a fine-tuned retriever put a gold passage in the top 3 more often?
- **RQ2, tuned reader:** can a QLoRA-tuned 4B reader beat standard RAG on both datasets?
- **RQ3, whole-paper reading:** on QASPER, can the reader read the whole paper instead of retrieved passages, cite
  its evidence, and decide when to answer "Unanswerable"?

## Presentation

- Video: [`presentation/Chen_Yuhe_Final_Project.mp4`](presentation/Chen_Yuhe_Final_Project.mp4) (324 MB, stored
  with Git LFS: open it on GitHub and use the download button, or clone with Git LFS installed).
- Slides: [`slides_umich/EECS453_grounded_QA_UMich.pdf`](slides_umich/EECS453_grounded_QA_UMich.pdf)
  (also as `.pptx`); speaker notes in [`slides_umich/storyline.md`](slides_umich/storyline.md).

## Results

Test sets: all 500 OpenBookQA test questions, and a fixed sample of 500 QASPER test questions (293 papers, sampled
with seed 0). Brackets are 95% bootstrap intervals (10,000 resamples; OpenBookQA resampled by question, QASPER by
paper; differences between systems use the paired bootstrap).

| System | OpenBookQA accuracy (%) | QASPER token F1 |
|---|---|---|
| Standard RAG: untrained Qwen3-4B + standard retriever, top 3 passages | 84.0 [80.8, 87.2] | 42.6 [39.1, 46.2] |
| My tuned RAG: better retriever + QLoRA reader¹ | **91.3** [89.0, 93.5] | 54.4 [50.8, 58.0] |
| Whole-paper reading: two whole-paper QLoRA readers + a decision layer² | n/a | **59.6** [56.4, 63.0] |

¹ The retriever was trained once; the reader with 2 training seeds, and the score is the mean over the two seeds,
each with its own "Unanswerable" threshold chosen on dev.
² Readers trained with 2 seeds (mean shown). For each question the decision layer picks reader B2's answer, reader
B4's answer, or "Unanswerable"; the tuned-RAG system's outputs (seed 0) serve as extra input features.

- **RQ1:** Recall@3 of a gold passage rises from 70.4 to 83.0 on OpenBookQA (500 questions) and from 63.0 to 80.7 on
  QASPER (the 467 sampled test questions with annotated evidence); McNemar p < 10⁻¹¹ on both.
- **RQ2:** +7.3 accuracy points on OpenBookQA [4.4, 10.2] and +11.8 F1 on QASPER [8.3, 15.3] over standard RAG.
- **RQ3:** +17.0 F1 over standard RAG [13.6, 20.4] and +5.3 over my tuned RAG [2.2, 8.3]. 72.7% of its answers
  cite a gold paragraph, against 60.0% for my retriever given the same number of paragraphs.

Protocol: training on train only; every choice (retriever variant, prompt, abstention threshold, decision layer) made
on dev and saved before the test run; each test setting run once per seed. Every number above is read from the result
files in this repository (`slides_umich/figures/deck_data.json`,
`experiments/whole_paper/results/final_numbers.json`), which section 1 below regenerates.

## Repository layout

```
presentation/                 the recorded presentation (Git LFS)
slides_umich/                 slides (.pptx, .pdf), speaker notes (storyline.md), deck builder (build_deck.py)
  figures/                    deck_data.py: every slide number from the result files; make_figs.py: charts;
                              make_eqs.py: equations (XeLaTeX)
src/                          RQ1 + RQ2 (local GPU)
  prepare_data.py             raw OpenBookQA / QASPER (/ MultiDoc2Dial) -> common JSONL; gold passage IDs
  common.py, llm.py           paths, data loading, the 4-bit Qwen3-4B reader
  retrieval.py                standard retrievers: BM25, bge-small, MiniLM, hybrids, cross-encoder reranking
  retrieval_v2.py             better retriever: candidate pool -> cross-encoder + LLM judge -> fused top 3
  retrieval_ft.py             fine-tunes the bi-encoders and the cross-encoder on mined hard negatives
  build_sft.py, train_qlora.py   RAFT-style training data and the QLoRA reader
  evaluate.py, abstain.py     test runs; the "Unanswerable" threshold chosen on dev
  metrics.py, stats.py        accuracy, token F1 (official QASPER rule), Recall@k, paired bootstrap, McNemar
  analyze_2ds.py, data_stats.py, classic_baselines.py   analyses read by the slides
scripts/
  download_data.py            raw datasets (pinned revisions) and models from the Hugging Face Hub
  retrieval_v2.sh             better retriever, stage 1 (inference only; LLM steps on a vLLM server)
  two_ds.sh                   main run: retriever fine-tuning, stage 2, dev choice, QLoRA reader, test runs
  seed1_2ds.sh, report_2ds.sh second training seed; extra test runs
  vllm_server.sh              vLLM server for Qwen3-4B (inside WSL)
  choose_w3.py, summary_2ds.py, recall_test_sample.py   dev choice of the retriever; summaries
experiments/whole_paper/      RQ3 (Kaggle, 2 x T4)
  PLAN.md                     plan written before the runs: candidates and the dev selection rule
  kaggle/                     training + inference package (gqa/), job runner, kernel builder, job lists
  fuse.py                     decision layer: one ridge regression per action, 5-fold CV grouped by paper
  analyze.py, summarize_test.py, final_numbers.py, bootstrap.py   scoring and statistics
  evidence_analysis.py, single_ref.py, error_sample.py            post-hoc analyses
  make_report_tables.py       report tables
  results/                    every Kaggle prediction file (dev and test) and the analysis outputs
results/                      result files of RQ1 + RQ2 (JSON); runs.jsonl = metrics of every evaluation run
work/                         default data folder ($GQA_ROOT): ships the saved test rankings (index/) and
                              per-question predictions (runs/) that the analyses read
tests/                        unit tests for metrics and statistics (plain assert scripts)
```

## Reproducing the results

There are two levels:

1. **Check every reported number (CPU only, no model needed).** Rebuild the data from the public datasets, then
   rerun the threshold fits, the decision layer, and all scoring, statistics and figure scripts on the saved
   predictions in this repository. Their output files are committed, so `git status` shows whether they match.
2. **Rerun the experiments (GPU).** Retrain the retrievers and the readers and rerun inference. This is the order in
   which the experiments were run; it takes many GPU hours and the outputs of a retrained model will differ slightly
   from the saved ones.

### Setup

```bash
git lfs install                 # only needed to download the video
git clone https://github.com/jokercarter/EECS-453-Final-Project.git
cd EECS-453-Final-Project
pip install -r requirements.txt  # Python 3.13; for the GPU part, install the CUDA build of torch first (pytorch.org)
```

Large files go under `$GQA_ROOT`, which defaults to `work/` inside the repository; set `GQA_ROOT` to use another
folder (then copy `work/index` and `work/runs` there).

### 1. Check every reported number (no GPU)

Run from the repository root (Git Bash on Windows, or any Linux/macOS shell). On a laptop this took about
5 minutes, including the download:

```bash
python scripts/download_data.py     # 9 parquet files of OpenBookQA, QASPER, MultiDoc2Dial -> work/raw (43 MB)
python src/prepare_data.py          # -> work/data (common JSONL format)
python tests/test_metrics.py && python tests/test_stats.py

# RQ1 + RQ2: retriever recall, reader scores, significance tests (read work/index and work/runs)
python src/data_stats.py
python src/classic_baselines.py
python scripts/choose_w3.py         # the dev choice of the retriever variant
python src/abstain.py fit --dev dev1005 --ctx w3best@3 --tags qlora_raft_2ds --out abstain_2ds
python src/abstain.py fit --dev dev1005 --ctx w3best@3 --tags qlora_raft_2ds qlora_raft_2ds_s1 --out abstain_2ds_seeds
python src/abstain.py fit --dev dev1005 --ctx best@3 --tags base qlora_ret_2ds qlora_raft_2ds --out abstain_2ds_k3
python scripts/recall_test_sample.py
python scripts/summary_2ds.py
python src/analyze_2ds.py

# RQ3: decision layer on the saved Kaggle predictions (4 candidates x 2 seeds), then the final QASPER comparison
cd experiments/whole_paper
CUR=../../work/runs/qlora_raft_2ds
for s in 0 1; do
  if [ $s = 0 ]; then B2=results/s1/ev_w_ea; B4=results/s1/ev_wh_tea; else B2=results/s2/ev_w_ea_s1; B4=results/s2/ev_wh_tea_s1; fi
  T2=results/s2/te_w_ea_s$s; T4=results/s2/te_wh_tea_s$s
  python fuse.py --new $B2 --cur $CUR --test --new_test $T2 --out results/test/s${s}_c1.json
  python fuse.py --new $B4 --cur $CUR --test --new_test $T4 --out results/test/s${s}_c2.json
  python fuse.py --new $B2 $B4 --cur $CUR --test --new_test $T2 $T4 --out results/test/s${s}_c3.json
  python fuse.py --new $B2 $B4 --cur $CUR --no_cur --test --new_test $T2 $T4 --out results/test/s${s}_c4.json
done
python summarize_test.py --selected 4
python final_numbers.py
python evidence_analysis.py
python single_ref.py
python error_sample.py
cd ../..

# every number and chart on the slides
cd slides_umich/figures
python deck_data.py ../.. deck_data.json
python make_figs.py deck_data.json .
cd ../..

git status    # see the note below
```

`abstain.py fit` chooses each reader's "Unanswerable" threshold on the 1,005 QASPER dev questions. Each `fuse.py`
command fits one decision-layer candidate of `PLAN.md` on one seed's dev predictions (5-fold cross-validation
grouped by paper) and applies it once to that seed's test predictions. Candidate 4 ("Unanswerable" / B2 / B4, with
the tuned-RAG system's outputs as features only) was selected on dev before any test score was read; it gives
59.5 and 59.7 F1 (mean 59.6). Both seeds use the seed-0 tuned-RAG outputs (`$CUR`), as in the original runs.

Checked on a clean copy of this repository: all files above are regenerated identically, except that one p-value in
`results/analysis_2ds.json` and `deck_data.json` may differ in its 16th significant digit. `src/analyze_2ds.py`
also writes report tables and PDF figures to `report/` and `figures/`, which are not tracked.

Saved inputs that no script in this repository recreates: the dev choices of the standard and stage-1 retrievers
(`results/best_retriever.json`, `best_retriever_v2.json`, made from the dev recall files by the rule in step B),
the tuned-RAG system's seed-1 QASPER outputs converted to the decision layer's input format
(`experiments/whole_paper/results/control_cur2seeds/`), and the outputs of a few early side runs (latency
measurements, a few-shot base model, single-dataset readers) that the analyses still read.

Known inconsistency: `results/analysis_2ds.json` (`seed1.final_s1_qasper`, 48.4 F1) scores seed 1 of the tuned RAG
with seed 0's threshold. The numbers reported above use each seed's own dev threshold
(`results/abstain_2ds_seeds.json`; seed 1: 55.0 F1).

### 2. Rerun the experiments (GPU)

The runs used Windows 11 with Git Bash and a laptop GPU with 8 GB (RQ1 + RQ2; the 4-bit reader peaks at about
4.4 GB during inference), and Kaggle notebooks with 2 x T4 (RQ3). The LLM steps of the retriever (query
rewriting, hypothetical facts, and the LLM judge) call Qwen3-4B on a vLLM server inside WSL Ubuntu. Keep `GQA_ROOT` free of spaces. The shell
scripts read these variables:

| Variable | Meaning | Default |
|---|---|---|
| `PY` | Python with `requirements.txt` installed | `python` |
| `GQA_ROOT` | data, rankings, predictions, models, adapters | `work` |
| `VLLM_SH` | WSL path of `scripts/vllm_server.sh` | found with `wslpath` |
| `VLLM_BIN`, `QWEN_DIR` | `vllm` executable and local Qwen3-4B folder inside WSL (passed on to WSL by the scripts) | `~/vllm-env/bin/vllm`, `~/models/Qwen3-4B` |

Models (downloaded by `python scripts/download_data.py --models`; the scripts then run with `HF_HUB_OFFLINE=1`):
Qwen/Qwen3-4B, BAAI/bge-small-en-v1.5, BAAI/bge-base-en-v1.5, sentence-transformers/all-MiniLM-L6-v2,
cross-encoder/ms-marco-MiniLM-L-6-v2. For the vLLM server, install vLLM in `~/vllm-env` inside WSL and download
Qwen3-4B there (`hf download Qwen/Qwen3-4B --local-dir ~/models/Qwen3-4B`).

**Step A: data and standard retrievers (standard RAG).**

```bash
python scripts/download_data.py --models
python src/prepare_data.py
python src/retrieval.py embed
python src/retrieval.py run --splits dev test
python src/retrieval.py run --splits train --max_n 2500       # retrieved passages for the reader's training data
python src/evaluate.py --tag base --ctx none best@1 best@3 best@5 oracle:best@3 bm25@3 --bs 16 --datasets obqa qasper
```

`best@3` is the standard retriever chosen on dev (`results/best_retriever.json`: bge-small with one query per answer
option for OpenBookQA, hybrid + cross-encoder reranking for QASPER), so `base` with `best@3` is standard RAG.

**Step B: better retriever, stage 1 (inference only).**

```bash
for s in dev test; do python src/retrieval_v2.py dense docs --split $s; bash scripts/retrieval_v2.sh $s; done
```

The variant chosen on dev (highest Recall@3, ties broken by Recall@1) is saved in `results/best_retriever_v2.json`.

**Step C: better retriever (stage 2), tuned reader, test runs.**

```bash
python src/retrieval_ft.py mine     # hard negatives for the training queries
bash scripts/two_ds.sh              # fine-tune retrievers on OpenBookQA + QASPER, stage 2 on dev and test, choose on
                                    # dev (scripts/choose_w3.py), train the QLoRA readers, test runs, dev threshold
bash scripts/seed1_2ds.sh           # second training seed of the reader
bash scripts/report_2ds.sh          # extra test runs used by the analyses
# threshold runs that the scripts above do not cover (inputs of the abstain.py fits in section 1)
python src/abstain.py run --tag qlora_raft_2ds_s1 --adapter "${GQA_ROOT:-work}/adapters/qlora_raft_2ds_s1" \
  --splits dev --n 1005 --ctx w3best@3 --bs 16
python src/abstain.py run --tag base --splits dev --n 1005 --ctx best@3 --bs 16
python src/abstain.py run --tag base --splits test --ctx best@3 --bs 16
```

Then rerun the analysis commands of section 1.

**Step D: whole-paper reading on Kaggle (RQ3).** Run from `experiments/whole_paper/`, with the Kaggle CLI set up
(`~/.kaggle/kaggle.json`, not part of this repository). `make_kernel.py dataset` packs the QASPER data, the
retrieval lists and the step-C reader adapters from `$GQA_ROOT`, so run step C first. The decision layer also reads
the step-C system's saved QASPER outputs (`work/runs/qlora_raft_2ds*/abstain_qasper_*`).

```bash
python kaggle/make_kernel.py dataset KAGGLE_DATA     # QASPER data, retrieval lists, step-C adapters
kaggle datasets create -p KAGGLE_DATA
python kaggle/make_kernel.py kernel K_S1 s1 kaggle/jobs/s1.json
kaggle kernels push -p K_S1                          # session 1: zero-shot runs, readers B2 and B4 (seed 0), dev
kaggle kernels output <user>/gqa-s1 -p K_OUT1     # put the contents of K_OUT1/out/ into results/s1
python kaggle/jobs/make_s2.py results/s1/status.json # session 2: seed 1, test inference, dev inference of seed 1
python kaggle/make_kernel.py kernel K_S2 s2 kaggle/jobs/s2.json --sources <user>/gqa-s1
kaggle kernels push -p K_S2
kaggle kernels output <user>/gqa-s2 -p K_OUT2     # put the contents of K_OUT2/out/ into results/s2
python analyze.py results/s1/ev_w_ea results/s1/ev_wh_tea   # dev scores of the readers
```

Then choose the decision layer on dev with `fuse.py` (without `--test`), following the selection rule in `PLAN.md`,
and run the RQ3 part of section 1. In the original runs the test predictions were scored only after the choice was
fixed.

**Slides.** The deck is built on the University of Michigan PowerPoint template, which is not redistributed here; save
it as `slides_umich/template/MCOMMONS_V5.pptx`. `make_eqs.py` needs XeLaTeX.

```bash
cd slides_umich/figures && python make_eqs.py . && cd ..
python build_deck.py template/MCOMMONS_V5.pptx EECS453_grounded_QA_UMich.pptx storyline.md figures
```

## Not included

- Model weights: the fine-tuned retrievers, the QLoRA readers, and the four whole-paper LoRA adapters (about 516 MB),
  and the intermediate retrieval caches; they are regenerated by section 2.
- The raw and prepared datasets: `scripts/download_data.py` and `src/prepare_data.py` rebuild them (checked to be
  byte-identical to the files used in the runs).
- Logs other than `results/logs/two_ds.log` (read by `scripts/summary_2ds.py`), and early exploratory code
  (MultiDoc2Dial-only and harder-benchmark experiments that are not part of the final systems).

## Data and models

OpenBookQA (Mihaylov et al., 2018), QASPER (Dasigi et al., 2021; CC BY 4.0), and MultiDoc2Dial (Feng et al., 2021;
Apache 2.0), from the Hugging Face Hub. Qwen3-4B (Apache 2.0), BGE (MIT), and the sentence-transformers MiniLM models
(Apache 2.0).
