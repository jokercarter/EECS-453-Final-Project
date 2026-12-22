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
`experiments/whole_paper/results/final_numbers.json`), which section 1 below regenerates. The numbers in the report's
figures are in `figures/fig_data.json`.

## Repository structure

```
EECS-453-Final-Project/
├── README.md
├── requirements.txt                 pinned Python packages
├── src/                             RQ1 + RQ2: retrievers, tuned reader, analyses
│   ├── prepare_data.py              raw datasets -> common JSONL; gold passage IDs
│   ├── common.py                    paths ($GQA_ROOT), data loading, fixed test sample
│   ├── llm.py, vllm_client.py       4-bit Qwen3-4B reader; client for the vLLM server (LLM judge)
│   ├── retrieval.py                 standard retrievers: BM25, bge-small, MiniLM, hybrids, reranking
│   ├── retrieval_v2.py              better retriever: candidate pool -> cross-encoder + LLM judge -> RRF
│   ├── retrieval_ft.py              hard negatives; fine-tunes the two encoders and the cross-encoder
│   ├── build_sft.py                 training examples of the readers (retrieved or RAFT-style contexts)
│   ├── train_qlora.py               QLoRA training of the reader
│   ├── evaluate.py                  test runs of a reader with a given retriever
│   ├── abstain.py                   p("Unanswerable") and the threshold chosen on val
│   ├── metrics.py, stats.py         accuracy, token F1 (official QASPER rule), Recall@k; bootstrap, McNemar
│   ├── data_stats.py                dataset statistics
│   ├── analyze_2ds.py, analyze.py, classic_baselines.py, eval_hard.py   analyses and shared helpers
│   ├── report_figures.py            Figures 1 and 6-11 and Table 3 of the report
│   └── report_text_numbers.py       numbers that the report states only in its text
├── scripts/
│   ├── download_data.py             datasets and models from the Hugging Face Hub (pinned versions)
│   ├── retrieval_v2.sh              better retriever, stage 1 (no training)
│   ├── two_ds.sh                    main run: fine-tuned retriever (stage 2), QLoRA readers, test runs
│   ├── seed1_2ds.sh, report_2ds.sh  second training seed; extra test runs
│   ├── vllm_server.sh, retrieval_v3.sh   vLLM server for Qwen3-4B; earlier retriever run
│   └── choose_w3.py, summary_2ds.py, recall_test_sample.py   choice of the retriever on val; summaries
├── experiments/whole_paper/         RQ3: whole-paper reading (WPR)
│   ├── PLAN.md                      plan written before the runs: candidates and selection rule
│   ├── kaggle/
│   │   ├── gqa/                     training and inference package (prompts, model, train, infer, metrics)
│   │   ├── jobs/                    job lists of the two sessions
│   │   └── make_kernel.py, run_jobs.py   kernel builder; job runner
│   ├── fuse.py                      decision layer: one ridge regression per action
│   ├── analyze.py, summarize_test.py, final_numbers.py, bootstrap.py   scoring and statistics
│   ├── evidence_analysis.py, single_ref.py, error_sample.py            post-hoc analyses
│   ├── make_report_tables.py        result tables (LaTeX)
│   └── results/                     saved predictions (s1/, s2/), decision layers, test scores, post-hoc outputs
├── results/                         result files of RQ1 + RQ2 (JSON)
├── figures/fig_data.json            every number plotted in the report's figures
├── work/                            default $GQA_ROOT
│   ├── index/                       saved test rankings of the retrievers
│   └── runs/                        saved per-question predictions of the readers
├── tests/                           unit tests for metrics and statistics
├── slides_umich/                    slides, speaker notes, and the scripts that build them
└── presentation/                    recorded presentation (Git LFS)
```

In file names and code, "dev" is the validation split ("val" in the report), `w3` is the final better retriever,
`ea` is reader B2, and `tea` is reader B4.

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

# the two decision-layer files behind the val score of WPR, and the post-hoc controls (two seeds of one reader)
python fuse.py --new results/s1/ev_w_ea results/s1/ev_wh_tea --cur $CUR --no_cur --out results/fuse_dev_both_nocur.json
python fuse.py --new results/s2/ev_w_ea_s1 results/s2/ev_wh_tea_s1 --cur $CUR --no_cur --out results/fuse_dev_s1_both_nocur.json
python fuse.py --new results/s1/ev_w_ea results/s2/ev_w_ea_s1 --cur $CUR --no_cur --test \
  --new_test results/s2/te_w_ea_s0 results/s2/te_w_ea_s1 --out results/posthoc/same_b2.json
python fuse.py --new results/s1/ev_wh_tea results/s2/ev_wh_tea_s1 --cur $CUR --no_cur --test \
  --new_test results/s2/te_wh_tea_s0 results/s2/te_wh_tea_s1 --out results/posthoc/same_b4.json
for b in b2 b4; do
  python bootstrap.py results/test/c4_seedmean.json:fused results/posthoc/same_$b.json:fused \
    --out results/posthoc/boot_seedmean_c4_vs_same_$b.json
done
for b in B cur_mean_tau reader1_tau; do
  python bootstrap.py results/posthoc/single_ref.json:fused results/posthoc/single_ref.json:$b \
    --out results/posthoc/boot_singleref_fused_vs_$b.json
done
cd ../..

# every number and chart on the slides
cd slides_umich/figures
python deck_data.py ../.. deck_data.json
python make_figs.py deck_data.json .
cd ../..

# every figure of the report with data, Table 3, and the numbers stated only in the text
python experiments/whole_paper/make_report_tables.py
python src/report_figures.py        # -> figures/fig_*.pdf, figures/fig_data.json; ends with a PASS/FAIL list
python src/report_text_numbers.py   # -> results/report_text_numbers.json

git status    # see the note below
```

`abstain.py fit` chooses each reader's "Unanswerable" threshold on the 1,005 QASPER dev questions. Each `fuse.py`
command fits one decision-layer candidate of `PLAN.md` on one seed's dev predictions (5-fold cross-validation
grouped by paper) and applies it once to that seed's test predictions. Candidate 4 ("Unanswerable" / B2 / B4, with
the tuned-RAG system's outputs as features only) was selected on dev before any test score was read; it gives
59.5 and 59.7 F1 (mean 59.6). Both seeds use the seed-0 tuned-RAG outputs (`$CUR`), as in the original runs.

Checked on a clean copy of this repository: the RQ1 + RQ2 and RQ3 commands regenerate the result files in `results/` and
`experiments/whole_paper/results/` byte for byte. The three report scripts at the end were added later and have not
been rerun on a clean copy; `figures/fig_data.json` comes from the run that produced the report's figures. LaTeX tables
and PDF figures are written to `report/` and `figures/` and are not tracked.

Saved inputs that no script in this repository recreates: the dev choices of the standard and stage-1 retrievers
(`results/best_retriever.json`, `best_retriever_v2.json`, made from the dev recall files by the rule in step B),
the tuned-RAG system's seed-1 QASPER outputs converted to the decision layer's input format
(`experiments/whole_paper/results/control_cur2seeds/`), and the outputs of a few early side runs (latency
measurements, a few-shot base model, single-dataset readers) that the analyses still read.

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

Models (links and versions under [Downloads](#downloads); `python scripts/download_data.py --models` downloads them, and
the scripts then run with `HF_HUB_OFFLINE=1`):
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

## Downloads

Everything the code needs from outside this repository is public. Download it from the original sources below; the
links point to the exact versions used in the runs. `python scripts/download_data.py` fetches the dataset files and
`python scripts/download_data.py --models` the models, at these versions.

**Datasets**

| Dataset | Paper | Files used | Download (version used) | License |
|---|---|---|---|---|
| OpenBookQA | [Mihaylov et al., 2018](https://aclanthology.org/D18-1260/) | config `additional`: train, validation, test | [allenai/openbookqa @ 388097e](https://huggingface.co/datasets/allenai/openbookqa/tree/388097ea7776314e93a529163e0fea805b8a6454/additional) | Apache 2.0 ([original repository](https://github.com/allenai/OpenBookQA)) |
| QASPER | [Dasigi et al., 2021](https://aclanthology.org/2021.naacl-main.365/) | train, validation, test | [allenai/qasper @ 06806e4](https://huggingface.co/datasets/allenai/qasper/tree/06806e4608976fc2fac0a090ac425d5b2b29caf4/qasper) (parquet) | CC BY 4.0 |
| MultiDoc2Dial | [Feng et al., 2021](https://aclanthology.org/2021.emnlp-main.498/) | `document_domain` train; `multidoc2dial` train, validation | [IBM/multidoc2dial @ d79fa05](https://huggingface.co/datasets/IBM/multidoc2dial/tree/d79fa05a7bc89f2fae00b8ac6d82593771b74c96) (parquet) | Apache 2.0 |

MultiDoc2Dial was used only in early experiments, but `src/prepare_data.py` and the hard-negative mining still read
it. If you download the files by hand, save them under `work/raw/` with the names listed in
`scripts/download_data.py` (for example `qasper/qasper__train__0000.parquet`).

**Models**

| Model | Role | Download (version used) | License |
|---|---|---|---|
| Qwen3-4B | reader (loaded in 4 bit); LLM judge and query rewriting through vLLM | [Qwen/Qwen3-4B @ 1cfa9a7](https://huggingface.co/Qwen/Qwen3-4B/tree/1cfa9a7208912126459214e8b04321603b3df60c) | Apache 2.0 |
| bge-small-en-v1.5 | standard dense retriever; base of a fine-tuned bi-encoder | [BAAI/bge-small-en-v1.5 @ 5c38ec7](https://huggingface.co/BAAI/bge-small-en-v1.5/tree/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a) | MIT |
| bge-base-en-v1.5 | stage-1 dense retriever and hard-negative filter; base of a fine-tuned bi-encoder | [BAAI/bge-base-en-v1.5 @ a5beb1e](https://huggingface.co/BAAI/bge-base-en-v1.5/tree/a5beb1e3e68b9ab74eb54cfd186867f64f240e1a) | MIT |
| all-MiniLM-L6-v2 | dense retriever in the standard-retriever comparison | [sentence-transformers/all-MiniLM-L6-v2 @ 1110a24](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41) | Apache 2.0 |
| ms-marco-MiniLM-L-6-v2 | cross-encoder reranker; base of the fine-tuned cross-encoder | [cross-encoder/ms-marco-MiniLM-L-6-v2 @ 233902d](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2/tree/233902d25c440f23af6f7d6e94d2946bac0bee0a) | Apache 2.0 |

On Kaggle (step D), the kernel attaches Qwen3-4B from [Kaggle Models](https://www.kaggle.com/models/qwen-lm/qwen-3)
(`qwen-lm/qwen-3`, Transformers, 4b, version 1).

## Not in this repository

The files produced by training and retrieval have no public download; section 2 regenerates them:

| Files (under `$GQA_ROOT` unless noted) | Size | Regenerated by |
|---|---|---|
| Fine-tuned retrievers: `models/bi_small_2ds`, `bi_base_2ds`, `ce_2ds` | about 635 MB | step C (`scripts/two_ds.sh`) |
| QLoRA readers: `adapters/qlora_raft_2ds`, `qlora_raft_2ds_s1`, `qlora_ret_2ds` | about 127 MB each | step C (`two_ds.sh`, `seed1_2ds.sh`) |
| Whole-paper LoRA adapters B2 and B4, seeds 0 and 1 (`experiments/whole_paper/results/s*/tr_*/adapter_model.safetensors`) | about 127 MB each | step D (Kaggle) |
| Retrieval rankings for train and dev, stage caches, embeddings: `index/` | about 2 GB | steps A to C |
| Prepared data: `data/` | about 100 MB | `src/prepare_data.py` (byte-identical to the files used in the runs) |

Also left out: logs other than `results/logs/two_ds.log` (read by `scripts/summary_2ds.py`), and early exploratory
code (MultiDoc2Dial-only and harder-benchmark experiments that are not part of the final systems).
