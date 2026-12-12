# Plan: fused readers for QASPER (whole paper + retrieval hints + evidence + self-assessment)

Status: approved by the user on 2026-12-09 ("try several methods, fuse them, run everything on Kaggle").
Constraints added the same day: final model about 4 GB; up to 3 jobs per T4, 6 at once on 2× T4.

## Goal and hypothesis
Beat the current system (QASPER test F1 53.7 / 55.0, seeds 0 / 1) by changing how the reader sees the paper and
how it decides, not only by retrieving better. Mechanisms, each tested on its own:
1. Whole paper in the prompt: no retrieval misses (19% of test questions have no gold paragraph in my top 3).
2. Retrieval as a hint, not a filter: the whole paper plus a line naming the retriever's top paragraphs.
3. Evidence before answer: the reader cites paragraph IDs, then answers.
4. Self-assessment: the reader first states the answer type (yes/no, extractive, abstractive, none); its
   probabilities, sample agreement and the evidence decide whether to abstain and which answer to trust.
5. Fusion of systems: a dev-trained policy picks, per question, between the retrieval reader and the
   whole-paper reader using their confidence signals (Adaptive-RAG-style routing).
6. Parametric memory (pilot): a tiny per-paper LoRA, added on top of in-context reading.
Refuted if the best fused system does not beat the current system on dev with 3 seeds. (Deviation: 2 seeds, the
third dropped for budget; see findings.md.)

## Size budget (final system about 4 GB)
Qwen3-4B NF4 about 2.7 GB + reader adapter(s) (about 0.07 GB each in fp16) + retriever models used for hints
(standard retriever: about 0.2 GB; my retriever: about 0.7 GB, the judge is the same Qwen3-4B) = 3.0–3.5 GB.
Excluded: Qwen3-8B (about 5.5 GB in NF4). Parametric pilot only with LoRAs of rank 1 on q/v (about 1.5 MB per
paper, under 1 GB for all dev and test papers).

## Metric, data, splits (unchanged)
- QASPER answer F1 (token F1, max over annotators, `src/metrics.py`); by answer type; abstention rate; evidence F1.
- Train: the same 1,200 QASPER training questions as the current reader (`sample(train, 1200, seed)`); all 2,593 in
  a scaling run. Selection (prompts, checkpoints, thresholds, routing policy): the 1,005 dev questions, with 5-fold
  cross-validation inside dev for learned policies. Test: the same 500 questions, once per final configuration.
- Hints for training come from the standard retriever (hybrid + off-the-shelf reranker), which never saw training
  labels, so training-split hints are not optimistic. Dev compares standard-retriever hints with my retriever's.

## Runs
Context: R = my retriever's top 3 (current), W = whole paper, WH = whole paper + hint line.
Target: A = answer, EA = evidence + answer, TEA = type + evidence + answer.

The current system is not re-run (user, 2026-12-10): all Kaggle compute goes to the new approaches. Its numbers come
from the files already on disk (test 53.7 / 55.0 for seeds 0 / 1; per-question dev and test outputs in
`runs/qlora_raft_2ds*/abstain_qasper_*`), which also feed the routing step. Caveat: those ran in bf16 locally, the new
runs in fp16 on T4; on 30 dev questions the two precisions gave 26/30 identical answers (smoke test).

**Budget (user, 2026-12-10): everything within one week = 30 Kaggle GPU hours (session hours).** Runs that do not
fit are dropped, not shortened into something weaker: S1 sampling (8 samples at ~0.4 s per generated token on a 12k
prompt would cost more than a whole session), P1 parametric pilot, C2 full training set, E RL, and the B1 / B3
ablations. Self-knowledge signals come from the single greedy pass instead (P(abstain), type probabilities, whether
constrained decoding changed the answer, overlap of cited evidence with the retrieval hint).

| ID | Run | Session | Notes |
|---|---|---|---|
| A1 | base model zero-shot, dev: W → EA, WH → TEA, W → A, WH → A | s1 (done) | does training help; does citing help zero-shot |
| B2 | train W → EA, seed 0; dev evaluation | s1 (done) | whole paper + evidence |
| B4 | train WH → TEA, seed 0; dev evaluation | s1 (done) | + retrieval hint + self-assessed type |
| B2/B4 seed 1 | train both again with seed 1; test inference of seeds 0 and 1; dev inference of seed 1 (lowest priority) | s2 (done, 9.27 h) | 2 seeds per reader |
| ~~winner seed 2~~ | dropped: the best dev configuration uses both readers (below), and a third seed of both does not fit the budget | – | – |
| S2 | decision layer on dev (fuse.py): ridge model per action predicting its F1, argmax policy, 5-fold CV by paper; fitted per seed on that seed's dev predictions (seed 0's policy if seed 1's dev run is cut by the budget) | local | no GPU |
| D1 | test once: the selected fused system (seeds 0 and 1) vs the current system's saved test outputs (seeds 0 / 1: 53.7 / 55.0) and vs the two-seed control (55.6), paired bootstrap over papers | local (done 2026-12-11; `results/test`, `results/bootstrap`, findings.md) | no GPU |

**Final-system selection (fixed 2026-12-10, before any test prediction is scored).**
- Candidates: the decision layer with actions
  1. Unanswerable / B2 / current system;
  2. Unanswerable / B4 / current system;
  3. Unanswerable / B2 / B4 / current system;
  4. Unanswerable / B2 / B4, with the current system's signals as features only.
- Rule: pick the candidate with the highest dev 5-fold CV F1, averaged over seeds 0 and 1 (seed 0 alone if seed 1's
  dev run is missing). Ties within 0.2 points go to the candidate with fewer actions.
- Seed-0 dev CV: 49.3 / 48.8 / 50.3 / 50.4.
- Test is then run once for the selected candidate, per seed (seed-k readers with the seed-k policy). Every other
  candidate's test number is reported too, labelled as not selected.
- **Applied 2026-12-11 UTC (2026-12-10 local file times), before any test score was aggregated or read** (the
  Kaggle test prediction files already held per-item F1, unread) (`results/fuse_dev_*.json`, `results/fuse_dev_s1_*.json`):
  seed 0 / seed 1 / mean dev CV F1 = (1) 49.32 / 50.00 / 49.66; (2) 48.81 / 48.60 / 48.70;
  (3) 50.30 / 51.32 / 50.81; (4) 50.43 / 51.26 / 50.84. Highest mean is (4); (3) is within 0.2 and has more
  actions, so the tie rule also gives (4). **Selected: candidate 4** (unanswerable / B2 / B4, current system as
  features only).

Session budget:
- smoke + diagnosis 0.5 h (used);
- s1 11.18 h of jobs (used);
- s2 9.27 h (pushed 2026-12-10 17:21 UTC, ran 18:42–04:00 UTC; all 18 jobs done);
- s3 not needed for leftovers. About 9 h of the 30 h remain.

Each session's kernel gets its length cap (`make_kernel.py --hours`); jobs pause and checkpoint before the cap.

Training copies the current reader's recipe (QLoRA r 16, α 32, all attention and MLP projections, NF4,
AdamW 2×10⁻⁴, effective batch 16, 1 epoch, loss on target tokens only) so that only the listed change differs.

## Kaggle execution
- One kernel session = 2× T4. A scheduler starts jobs as subprocesses, each pinned to one GPU with a memory cap,
  packing them by measured memory (up to 3 per GPU; whole-paper training may need 6–9 GB, i.e. 1–2 per GPU).
- Every job writes config, seed, package versions, code hash and outputs to its own folder; training checkpoints
  every 10 optimizer steps, pauses before the session cap and resumes, because sessions end after 12 h.
- Private dataset: QASPER train/dev/test, corpus, titles, retriever lists (standard: train/dev/test; mine:
  dev/test), current adapters, code. Model: Kaggle Models `qwen-lm/qwen-3/Transformers/4b/1`.
- T4 has no bf16: compute in fp16 (LoRA weights in fp32). The smoke test checks finite losses and logits.

## Smoke test (first kernel)
Model load from Kaggle Models; package versions; peak memory and speed for inference at 4k/8k/12k/16k tokens and
for one training step at 2k/4k/8k/12k tokens; finite loss in fp16; A0 on 20 dev questions vs local outputs.
Its numbers set the job packing and the context cap.

## Compute estimate (session hours; refined after the smoke test)
Superseded by the 30-hour budget above (2026-12-10). Measured: one 1,200-item training ≈ 6.4 h alone on a T4 at a 12k cap.
