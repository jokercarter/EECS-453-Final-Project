# EECS 453 talk: storyline (U-M template)

Logic: three research questions are posed on slide 2; slides 3-8 build what is needed to answer them (data, an end-to-end data-flow map, the three improvements, the test protocol); slide 9 answers RQ1; slide 10 answers RQ2 and RQ3 by comparing my best system on each dataset (my tuned RAG on OpenBookQA, whole-paper reading on QASPER) with the two basic baselines only; slide 11 checks the whole-paper reader's evidence; slide 12 sums up every piece of work, with challenges, limits and next steps; slide 13 lists the references. Each speaker note ends with a bridge to the next slide. The charts are 300-dpi images drawn by figures/make_figs.py from figures/deck_data.json (built by figures/deck_data.py from the project's result files and experiments/whole_paper/results/final_numbers.json).

| # | Section | Title | One message | Visual | Notes (words) |
|---|---|---|---|---|---|
| 1 | - | Evidence-Grounded Question Answering with a 4B Model | What the project is and the order of the talk. | U-M title slide; repository link; four topic chips. | 56 |
| 2 | Problem | Where standard RAG loses points | Finding (gold passage missed for 30% / 37%) and using (59% / 53% of lost points come with the passage in view) are the two gaps; RQ1, RQ2, and RQ3: skip retrieval by reading the whole paper. | Slim RAG pipeline; mosaic of found/missed × earned/lost score for each dataset; three RQ cards; goal banner. | 132 |
| 3 | Problem | Two datasets with labeled evidence | Both datasets label the gold passage, so the retriever (RQ1) and the reader (RQ2) can be scored apart; a QASPER paper (median 5.0k tokens) fits in the reader's context (RQ3). | Dataset table; passage-length distributions and QASPER answer-type bars; preprocessing flow. | 93 |
| 4 | Method | Overview: three improvements, end to end | A better retriever and a tuned reader (together: my tuned RAG, best on OpenBookQA); whole-paper reading (best on QASPER); each learns on train, is set on val and runs once on test. | End-to-end data flow: one lane per improvement, columns train → val → test → score (with the RQ each score answers); blue arrows for what one part passes to the next on val and at test. | 95 |
| 5 | Method | Better retriever (RQ1): find the evidence | Fast scorers build the candidate pool, slow ones rerank it; RRF fuses the rerankers. | Two stage headers over four scorer cards with a schematic and the loss/score; RRF formula and what it fuses per dataset. | 101 |
| 6 | Method | Tuned reader (RQ2): use the evidence | Only a rank-16 update (0.8% of weights) is trained; answers follow two decoding rules plus a val-set threshold. | LoRA diagram (frozen W0 + B×A); trainable-share bar; val F1 against the threshold τ. | 99 |
| 7 | Method | Whole-paper reading (RQ3): skip retrieval | Two QLoRA readers see the whole paper (≤ 12k tokens) and cite evidence; a ridge-regression decision layer picks Unanswerable, B2's or B4's answer. | Prompt mock-up; two reader cards with real test outputs; decision-layer card with signals and formula. | 95 |
| 8 | Testing | Testing: train, choose on val, test once | Every model learns only from training data, tuning and final choices are made on val (decision layer: by a rule fixed before test), and the test set is run once per seed against two basic baselines with paired tests. | Train card (negative-sampling chips, RAFT mix bar, training-cost tiles) → val → test flow; scoring card. | 86 |
| 9 | Results | RQ1: my retriever finds more evidence | Recall@3 +12.6 / +17.7 (McNemar p < 10^-11); the untrained LLM judge matters most on QASPER, the fine-tuned models on OpenBookQA. | Recall@k curves: five untrained retrievers, both stages and the no-judge ablation; inset table of gains. | 89 |
| 10 | Results | RQ2 + RQ3: my best systems beat standard RAG | OpenBookQA 91.3 vs 84.0 (+7.3) and QASPER 59.6 vs 42.6 (+17.0), both p < 0.001; on QASPER the gain is +30 F1 where standard retrieval missed the gold passage. | Forest plot of the basic baselines and my best system per dataset with 95% CIs and gains; QASPER gains by retrieval hit/miss and answer type. | 113 |
| 11 | Results | Whole-paper reading cites the right evidence | Whole-paper reading's citations include a gold paragraph for 72.7% of answers vs 60.0% for my retriever with as many paragraphs (+12.4 / +12.9, p < 0.001); right evidence goes with better answers (65.2 vs 48.9 F1); half of 30 failures are right or defensible answers. | Dot plots with 95% CIs (citation hit rate vs retrievers; F1 by citation correctness); bar chart of 30 hand-labelled failures. | 88 |
| 12 | Discussion | Summary: what each improvement achieved | One result per piece of work: better retriever +12.6 / +17.7 Recall@3 (RQ1), tuned reader 91.3% on OpenBookQA (RQ2), whole-paper reading 59.6 QASPER F1 (RQ3), and its citations hit gold more often than my retriever; method-level challenges (noisy labels, abstention, scoring), limitations (scope, test reuse, leakage) and next steps. | Four result tiles (one per improvement plus the evidence check); challenges, limitations and next-steps cards; no closing banner. | 124 |
| 13 | After the talk | References | Sources of datasets, models and methods. | Reference list. | 16 |

Speaker notes (talk, slides 1-12): 1171 words, about 9.8 min at 120 words per minute. Slide 13 (references) is not presented.

## Speaker notes

**1. Evidence-Grounded Question Answering with a 4B Model**

Hi everyone, I’m Yuhe Chen. My EECS 453 project answers questions from evidence, a book of science facts or a research paper, with a small 4-billion-parameter model that needs little GPU memory. I’ll show where standard retrieval-augmented generation, or RAG, loses points, three improvements that target those losses, how I tested them, and what they achieved.

**2. Where standard RAG loses points**

Why this problem? As students, we ask AI about papers and science facts, so we need answers we can check, from a model that needs little GPU memory. The usual approach is standard RAG: a retriever finds passages, a reader answers from them, and both steps lose points. Width is the share of test questions; orange is the points lost. The retriever misses the gold passage for 30 percent of OpenBookQA and 37 percent of QASPER questions, yet over half of the lost points happen with the right passage in view. So I ask three questions: can a fine-tuned retriever find the evidence more often; can a QLoRA-tuned reader use it better; and, for papers, can the reader skip retrieval, read the whole paper, and decide when to answer? First, the data.

**3. Two datasets with labeled evidence**

OpenBookQA is four-option science multiple choice over a book of 1,326 short facts, scored by accuracy. QASPER asks about NLP papers, scored by token F1. Its passages are six times longer, but a whole paper is only about 5,000 tokens at the median, short enough to read at once; that makes question three possible. Matching 96 percent of the annotated evidence to passages gives me gold passage IDs. They let me score the retriever alone, give the reader an upper bound, and teach the whole-paper reader to cite. Now, how the pieces fit.

**4. Overview: three improvements, end to end**

This map shows the whole project: one row per improvement, data moving left to right, each ending in the score for one question. The better retriever is fine-tuned, reranks with an LLM judge, and passes its top 3 to the reader. The tuned reader adds a QLoRA adapter to Qwen3-4B. Together they form my tuned RAG, my best system on OpenBookQA. Whole-paper reading trains two readers on full papers, plus a decision layer fitted on the validation set that also uses my tuned RAG’s signals. That’s my best on QASPER. Let’s go row by row.

**5. Better retriever (RQ1): find the evidence**

Question one is about finding the evidence, and my retriever works in two stages. First, fast scorers collect candidates: BM25 matches words, and a bi-encoder embeds question and passage separately; a contrastive loss trains it to score the gold passage above a hard negative and the rest of the batch. Each returns its top 20. Then slower scorers rerank them: a cross-encoder reads both together, trained as a yes-or-no classifier, and an untrained LLM judge, Qwen3-4B itself, says whether the passage helps. Reciprocal rank fusion merges their rankings into the top 3. But finding the passage is only half the problem.

**6. Tuned reader (RQ2): use the evidence**

Over half of the lost points happen with the right passage in view, so question two tunes the reader with QLoRA. The 4B weights stay frozen in 4-bit; in every attention and MLP layer I train only a low-rank update of rank 16: 33 million weights, 0.8 percent of the model. It learns from 2,400 RAFT-style examples that mix the gold passage with distractors. Open answers are greedy, but “Unanswerable” wins only if its probability passes a threshold τ, chosen on the validation set as the chart shows. Still, on QASPER this reader only sees what retrieval gives it.

**7. Whole-paper reading (RQ3): skip retrieval**

So question three skips retrieval and gives the reader the whole paper: one numbered paragraph per line, up to 12,000 tokens. Two readers share the QLoRA recipe. B2 cites paragraphs, then answers. B4 also gets the standard retriever’s top paragraphs as a hint and names the answer type first. Neither is always right, so a decision layer picks “Unanswerable”, B2’s answer or B4’s: for each option, a ridge regression predicts its F1 from 29 features of one pass, none using gold labels, and I take the highest. That’s the method; now, how I tested it.

**8. Testing: train, choose on val, test once**

To keep the test honest, I used three splits. Every model learns only from the training split. Every choice, including τ and the decision layer, was made on the validation set; for whole-paper reading, I fixed four candidate decision layers and the selection rule before any test score, though earlier test analyses did motivate it. Each test setting ran once per seed, and I compare with two baselines, the base model alone and standard RAG, using paired bootstrap tests. Now, the results, starting with question one.

**9. RQ1: my retriever finds more evidence**

Can a fine-tuned retriever find the evidence more often? Yes. Thin gray lines are untrained retrievers; the thick gray one, the best, is my standard baseline. Blue adds the untrained LLM judge, and navy adds the fine-tuned models: my final retriever. At k equals 3, what the reader sees, recall rises from 70 to 83 on OpenBookQA and from 63 to 81 on QASPER. On QASPER most of that gain comes from the judge: without it, the orange dashed line, recall drops. But does better retrieval mean better answers?

**10. RQ2 + RQ3: my best systems beat standard RAG**

This chart answers questions two and three. On OpenBookQA, the base model gets 78.8 percent and standard RAG 84.0; my retriever plus the QLoRA reader reaches 91.3, averaged over two seeds, 7.3 points higher. To be honest, that gain comes from the tuned reader: with it, my retriever adds nothing over the standard one, in seed 0. On QASPER, the base model gets only 21.2 F1 and standard RAG 42.6; whole-paper reading reaches 59.6, 17 points higher and 5.3 above my tuned RAG. Panel b shows where: the gain is 10 points where standard retrieval found the gold passage, but 30 where it missed. But are the answers based on the right evidence?

**11. Whole-paper reading cites the right evidence**

Every whole-paper answer cites paragraphs, so I can check them. Its citations, 1.3 paragraphs on average, include a gold paragraph 73 percent of the time; given as many paragraphs, my retriever finds one 60 percent of the time and the standard retriever 44. And right evidence goes with better answers: 65 versus 49 F1. I also read 30 random failures by hand: half are right or defensible answers that token F1 underrates, and the most common real error picks the wrong span or paragraph. Let me wrap up.

**12. Summary: what each improvement achieved**

So, my three answers. One: my retriever, with the LLM judge, finds the gold passage 13 to 18 points more often. Two: the tuned reader brings OpenBookQA to 91.3 percent, 7.3 above standard RAG. Three: whole-paper reading gets 59.6 F1 on QASPER, 17 above standard RAG and 5.3 above my tuned RAG, and with as many paragraphs, its citations hit a gold paragraph more often than my retriever. The hard parts were noisy evidence labels, deciding when to abstain, and scoring answers fairly. The main limits: whole-paper reading needs the right paper in hand, my test questions also guided the design, and OpenBookQA test facts overlap with training. Next, I’d confirm on the 951 unused QASPER questions. Thank you; I’m happy to take questions.

**13. References**

References for the datasets, models and methods used (after “Thank you”; not part of the talk).

