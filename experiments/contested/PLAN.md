# When annotators disagree about answerability: what does abstention measure?

Status: **frozen on 2026-12-24, before any result of the runs listed under "Runs" was seen.** (Corrected: the first
version said before any run was started; see Deviations, item 1.) Later changes go in "Deviations"
at the end, with the date and what was already known. The commit that adds this file is the time stamp.

## Question

Document-QA benchmarks give a system credit for replying "Unanswerable". Annotators often disagree about whether the
document answers the question, and each benchmark settles this silently: QASPER takes the best match over annotators,
Natural Questions (NQ) calls a question answerable when at least 2 of 5 annotators found an answer, others publish one
merged label. We ask what abstention scores measure on these *contested* questions, for small open models that read
the whole document (4-bit, one 16 GB GPU).

Definitions. `u` = share of a question's annotators who said "unanswerable". *Contested*: 0 < u < 1.
`P(un)` = the model's probability of the abstaining output given the prompt (`exp(lp_abstain)`).

| | Hypothesis | Data |
|---|---|---|
| H1 | Label rules change which system looks better at abstaining, more than random label changes of the same size do. | NQ, QASPER |
| H2 | P(un) follows disagreement: it rises from uncontested answerable to contested to unanimously unanswerable, and rises with `u` inside the contested group. | NQ, QASPER |
| H3 | A large part of the QASPER gain from abstaining comes from contested questions. | QASPER |
| H4 | Answers depend on the paragraphs the model cites. | QASPER dev; NQ secondary |

H2 is the main hypothesis.

## Why this, and what was dropped

- Closest work, read for this plan: 2611.01967 (Qwen3-4B on QASPER, evidence deletion and abstention), 2407.07799
  (attribute-or-abstain on long documents; merges annotators), 2506.09038 (AbstentionBench; keeps only QASPER questions
  whose annotators agree), 2610.40966 (sufficiency labels derived from retrieval judgments distort abstention scores), 1911.00841
  (PrivacyQA). In our limited search none analyses abstention by annotator disagreement; that is not proof that none does.
- Dropped as a headline: whether citations are causally used. 2611.17161, 2611.21940, 2610.12361 and 2610.35295 already
  test this in other settings, so it stays as H4.
- Dropped after pilots: using a retriever to verify citations (no AUROC gain), combining two readers (no better than two
  seeds of one), whole paper against retrieval as the main question (the older study in `../whole_paper` covers it).

## Data

- **QASPER dev** (1,005 questions): H4, thresholds. **QASPER test, 951 questions never run before**: H1-H3, once.
  The other 500 test questions shaped this plan and are not used for confirmation.
- **NQ dev** (reported as 5 annotators per question; each file is checked before use): 1,000 questions, uniform sample
  with seed 0 among questions whose whole document fits the prompt cap for every tokenizer in the panel. The share of
  questions excluded is reported. 200 other questions are set aside for debugging. "Unanswerable" for one annotator =
  no long answer, no short answer and no yes/no answer.
- **Entry rule**, applied to labels only, before any model runs: a dataset takes part in H1 and H2 if its evaluation
  sample has at least 3 annotators per question and at least 100 contested questions. If NQ fails, TyDi QA (English)
  replaces it under the same rule. QASPER is kept whatever its count (about 105 contested expected, often only 2 annotators).
- **PrivacyQA test** (400 questions, 8 policies, 65 contested) is a supplement without confirmatory status: its authors
  removed questions' minority abstentions (section 3.3 of the paper), so only one side of the disagreement is visible, and
  8 documents are too few for document-level resampling.

## Systems

- Zero-shot panel, same prompt and decoding: Qwen3-1.7B, Qwen3-4B, Qwen3-8B, Phi-4-mini-instruct, SmolLM3-3B,
  Granite-3.3-8B-instruct. A model that cannot run on a T4 or follows the format on fewer than 90% of the 200 debugging
  questions is replaced or removed before it sees evaluation data, and this is reported.
- Tuned on 1,200 QASPER training questions (existing adapters, seeds 0 and 1): B2 (whole paper, cites, answers) and, on
  QASPER only, B4 (retrieval hint, question type, cites, answers). On NQ the B2 readers are out of domain.
- Greedy decoding, 12,000-token cap, `infer_doc.py` (B4: `infer.py`). Abstained = the greedy answer is "Unanswerable".
- Frozen thresholds for H3, fitted on dev: B2 seed 0 .30, seed 1 .38; B4 seed 0 .40, seed 1 .34.

## Analysis

`analyze.py`, frozen with this file. 95% percentile intervals, 10,000 resamples of documents. Seeds of a tuned reader
are averaged question by question. Questions with one annotator are left out of H1 and H2.

**H1** (`rules`). Abstention F1 under three label rules: unanswerable if *any*, the *majority* (ties: answerable), or
*all* annotators say so. A system pair counts as changed if the sign or the significance of its difference is not the
same under all three. Reference: the same number of label changes, made to randomly chosen unanimous questions, 50 draws.
Supported on a dataset if the changed share is above the 97.5th percentile of the reference. Falsified if it is not.
Also reported: pairs whose significant sign reverses, scores without contested questions, and soft accuracy.

**H2** (`track`). Primary system: B2 on QASPER, zero-shot Qwen3-4B on NQ. Supported if, on both datasets, the intervals of
mean P(un) *contested - none* and *all - contested* are above 0, and on NQ the Spearman correlation of P(un) with `u`
among contested questions has an interval above 0. Falsified if any of these intervals includes 0 or lies below it; we
then say which part failed. The other systems are secondary, and the count that shows the same pattern is reported.

**H3** (`credit`). B2, frozen thresholds, max-over-annotators answer F1. Gain = thresholded system - always answering.
Supported if contested questions give at least 25% of the gain and the lower bound of that share is above their share of
all questions. Falsified otherwise. Part of this is mechanical: with max scoring, abstaining on a contested question always
earns full credit, while on an answerable one it earns none. The size of the share is the finding, not its sign.

**H4** (`delete`). Delete the cited paragraphs, or matched uncited non-gold ones (same number, kind and closest length);
paragraph numbers stay. Truncated documents and abstentions are left out. D = change after deleting cited - change after
deleting controls, where change = 100 x (1 - token F1 between the answers before and after). Primary: B2 on QASPER dev.
Supported if D is at least 10 points and its interval is above 0. Falsified otherwise. Gold-paragraph deletion, abstention
after deletion, zero-shot Qwen3-4B (which cites more paragraphs, so its D is not directly comparable) and NQ are secondary.

**Matched controls** (secondary, no pass mark): the same 1,200 questions, seeds and recipe with retrieved passages
(E3, `../whole_paper` follow-up) and with the whole paper but no citations (`ctx W, fmt A`). They show whether training
to cite changes answer F1 and P(un) on dev.

**Contested questions by hand**: up to 100 contested questions are sorted by reason (evidence missed by an annotator,
partial answer, unclear question, other). If a language model does the sorting, the paper says so and does not call it human.

## Known before freezing (exploratory)

From saved predictions on the 500 used test questions and on dev:
- H2, test 500, B2: mean P(un) .135 / .242 / .449; both differences exclude 0.
- H3, test 500, B2: contested share of the gain .40 [.20, .71], prevalence .11.
- H1, dev, 6 readers (15 pairs): 47% of pairs change, but the random reference is 43% [27, 67], and no significant
  sign reverses. **On this evidence H1 would fail.** It is kept because NQ has more annotators and more systems.
- H4 has not been run. No model has been run on NQ, PrivacyQA or the 951 questions for this study.

## Runs

| Run | Script | Needs |
|---|---|---|
| Whole paper without citations, train + dev, seeds 0, 1 | `jobs/no_citation.json` | - |
| Deletion on QASPER dev, B2 seeds 0, 1 and zero-shot | `jobs/deletion_dev.json` | earlier `gqa-s1`, `gqa-s2` outputs |
| QASPER 951, tuned readers and panel | `jobs/holdout_*.json` | debugging of the panel on other data |
| NQ and PrivacyQA, panel and B2 | `jobs/other_*.json` | unified files from the data thread |

## Limits

Two confirmatory datasets, small quantised models, English only. NQ and QASPER are old enough to be in pretraining data.
Disagreement mixes real ambiguity with annotation mistakes; the hand sorting only partly separates them.

## Deviations

Entered 2026-12-24, 23:56 UTC. No result of any run in this plan had been seen. H1-H4 and their pass marks are unchanged.

1. **Training without citations and E3 were already running when this plan was committed** (23:43 UTC; the experiment log
   shows both running at 23:41). They belong to the secondary "matched controls", which have no pass mark. No run for
   H1-H4 had started.
2. The readers trained without citations are also run on the 500 used test questions. Those numbers are exploratory: they
   are reported as such, and are never pooled with the 951 questions or used to choose anything.
3. E3 has two recipes, two seeds each: the original one, where half of the training questions come without passages, and
   one where every question comes with passages. The comparison with whole-paper training uses the **second** as the main
   one, because the whole-paper readers always see text in training. The original is reported beside it, whichever is better.
4. Novelty search extended (231 titles, 32 abstracts, one local index that starts around December 2021, plus three
   searches elsewhere). No paper that groups document-QA questions by answerability disagreement to analyse abstention.
   Closest: 2010.11915 compares answerability prediction on NQ and TyDi QA with annotator agreement, using one aggregated
   label per question; 2104.00640 models annotators' disagreement, including neutral votes, with soft labels in
   fact-checking. So neither "models against annotator agreement on answerability" nor "keeping every annotator's
   insufficient-evidence vote" is new. The claim is limited to how abstention behaves and is scored across disagreement levels.
5. Limit added: NQ annotators could also mark a question unanswerable when its answer is spread over several paragraphs
   (2010.11915, section 2), so an NQ "unanswerable" vote does not always mean that the document lacks the answer.

Entered 2026-12-24, 23:58 UTC, from points raised while the draft was being written. Still no result of these runs seen.

6. **H2 alone cannot show that a model represents ambiguity.** If every question were simply answerable or not, and
   annotators erred at random, a model that only tracks the true state would also give ordered group means and a positive
   correlation inside the contested group. A supported H2 therefore means "P(un) carries information about the votes".
   Added, secondary, no pass mark: `two_state` in `track`. It asks whether more contested questions have P(un) between .2
   and .8 than a mix of the two unanimous groups with the same mean predicts. An excess speaks against the two-state
   account but does not rule it out (contested questions may also just be harder). The test says little when unanimous
   questions are themselves mostly in that range. On the 500 used questions, B2: 51% observed, 39% predicted, excess 12
   points [1, 24]; but 80% of the 25 unanimously unanswerable questions are in the range too, so this is weak evidence.
   The range was fixed before this was computed, and the frozen outputs of `track` and `credit` were checked to be unchanged.
7. The 951 questions are new, but 624 of them belong to papers that also occur among the 500 used ones (count by the
   writing thread). H2 and H3 are therefore also reported without those papers (`--exclude_docs`), as a secondary check.
8. Of the 951, 109 are contested, and 50 of these have at least 3 annotators (same source). The correlation inside the
   contested group stays a test on NQ only; on QASPER it is descriptive.
9. Two source details corrected in the text above: where PrivacyQA describes its filtering, and that AbstentionBench drops
   QASPER questions with disagreement (checked in its code) instead of merging labels. Dropping them is one more way in
   which benchmarks settle the question silently.

Entered 2026-12-25, 00:23 UTC. No model has been run on NQ or on the 951 questions.

10. **Entry rule applied: NQ takes part in H1 and H2**, so TyDi QA is not used. All 7,830 dev questions have 5 annotators and
    3,393 (43%) are contested. The evaluation sample has 1,000 questions on 984 pages: 294 unanimously answerable, 424
    contested (116 / 90 / 106 / 112 with 1 / 2 / 3 / 4 "unanswerable" votes) and 282 unanimously unanswerable. The 200
    debugging questions (79 contested) share no question or page version with it (but see item 12). Counts, evidence indices and overlap were rechecked on the files.
    Source revision `e8103d566bef4154c2c12b17c6095ec5275840cc`; SHA-256 of `nq_eval.jsonl` starts `6b197a9bab2ceaf4`,
    of `nq_debug.jsonl` `e11052ed921f030f`.
11. Limit added: 2,779 dev questions (35%) are excluded because the page does not fit the 12,000-token cap for every tokenizer.
    45% of them are contested, against 42% of those kept, so the exclusion hardly changes the mix of labels, but the NQ
    results hold for shorter pages only.
12. Pages are identified by URL, which includes the revision. The 984 evaluation pages have 979 titles, so five articles
    occur in two versions, and three articles have one version in the evaluation sample and another in the debugging one.
    Resampling stays by page version, as frozen. Debugging is used only to check output format, never to choose thresholds.
    In 26% of the answerable annotations (662 of 2,528) the reference answer is longer than 40 words, so token F1 against NQ references is low by
    construction and is not used for any hypothesis.
