"""Stage 2 of the retrieval work: fine-tune the small retrievers on our own TRAINING labels (see notes/retrieval_lit.md).
No dev or test data is used here; dev is used afterwards (retrieval_v2.py --stage 2) to choose, test once.

  mine   hard negatives for every training query: the fused top 20 of BM25 + bge-small (the old first stage), minus
         gold passages, near-copies of a gold passage (>= 80% of its words, or containing the annotated MD2D
         grounding span), and passages the off-the-shelf bge-base teacher scores above 95% of the positive
         (the positive-aware filter of NV-Retriever, against relevant passages that were never labelled)
  bi     fine-tune bge-small and bge-base: MultipleNegativesRankingLoss with in-batch negatives plus one mined
         hard negative per query (as in DPR / NV-Retriever); no duplicate texts inside a batch
  ce     fine-tune the MiniLM cross-encoder: binary cross-entropy, 1 positive and 7 mined negatives per query

Training queries: OBQA "stem + option" for each of the 4 options (the test-time first-stage queries; the gold fact
is the one needed to decide between options); QASPER the question; MD2D the current turn plus the 2 previous ones.
The cross-encoder sees OBQA as "stem + all options", the others as above. MD2D is capped at 10,000 turns so it does
not swamp the two smaller datasets; QASPER (2,237 questions with evidence) is shown twice.
Models: $GQA_ROOT/models/{bi_small,bi_base,ce}.
"""
import argparse, json, os, random, re, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import *
import retrieval as R

MODELS = f"{ROOT}/models"
MINED = f"{INDEX}/v2/mined_train.json"
BGE_BASE = os.environ.get("BGE_BASE", "BAAI/bge-base-en-v1.5")   # the runs used revision a5beb1e3e68b9ab74eb54cfd186867f64f240e1a
R.DENSE["bgeb"] = BGE_BASE
R.QUERY_PREFIX["bgeb"] = R.QUERY_PREFIX["bge"]
PREFIX = R.QUERY_PREFIX["bge"]
CAP = {"obqa": None, "qasper": None, "md2d": 10000}
# --datasets / --suffix (2026-12-01, two-dataset retrain): train only on these datasets' labels and save the models as
# bi_small{suffix}, bi_base{suffix}, ce{suffix}; the defaults reproduce the original run and folders.
TRAIN_DS = list(DATASETS)
SUFFIX = ""


def bi_queries(ds, ex):
    if ds == "obqa":
        return [f"{ex['question']} {o}" for o in ex["options"]]
    return [R.queries(ds, ex, 2)[0]]


def ce_query(ds, ex):
    if ds == "obqa":
        return f"{ex['question']} Options: " + " | ".join(ex["options"])
    return R.queries(ds, ex, 2)[0]


def words(s):
    return set(re.findall(r"[a-z0-9]+", s.lower()))


def norm(s):
    return " ".join(re.findall(r"[a-z0-9]+", s.lower()))


def train_rows(ds):
    rows = [ex for ex in load_split(ds, "train") if ex["gold_pids"]]
    return sample(rows, CAP[ds], seed=0) if CAP[ds] else rows


# ------------------------------------------------------------------ mining
def step_mine():
    from rank_bm25 import BM25Okapi
    from sentence_transformers import SentenceTransformer
    small = SentenceTransformer(R.DENSE["bge"], device="cuda")
    teach = SentenceTransformer(BGE_BASE, device="cuda")
    out = []
    for ds in DATASETS:
        t = time.time()
        rows = train_rows(ds)
        corpus = load_corpus(ds)
        pids, Es = R.embed_corpus(ds, "bge")
        _, Et = R.embed_corpus(ds, "bgeb")
        pidx = {p: i for i, p in enumerate(pids)}
        # first-stage queries: per-option for OBQA (fused), the test-time query otherwise
        qtexts = [q for ex in rows for q in bi_queries(ds, ex)]
        Qs = small.encode([PREFIX + q for q in qtexts], batch_size=128, normalize_embeddings=True, convert_to_numpy=True,
                          show_progress_bar=False)
        Qt = teach.encode([PREFIX + ce_query(ds, ex) for ex in rows], batch_size=128, normalize_embeddings=True,
                          convert_to_numpy=True, show_progress_bar=False)
        groups = {}
        for p, v in corpus.items():
            groups.setdefault(v["corpus"], []).append(p)
        bms = {}
        k = 0
        n_drop = {"gold": 0, "copy": 0, "teacher": 0}
        for ex, qt in zip(rows, Qt):
            cand_pids = groups[ex["corpus"]]
            if ex["corpus"] not in bms:
                bms[ex["corpus"]] = BM25Okapi([R.tok(R.passage_str(corpus[p])) or ["_"] for p in cand_pids])
            bm = bms[ex["corpus"]]
            sub = np.array([pidx[p] for p in cand_pids])
            lists = []
            for q in bi_queries(ds, ex):
                sd = Es[sub] @ Qs[k]; k += 1
                sb = bm.get_scores(R.tok(q) or ["_"])
                lists.append([[cand_pids[j], 0] for j in np.argsort(-sd)[:30]])
                lists.append([[cand_pids[j], 0] for j in np.argsort(-sb)[:30]])
            ranked = [p for p, _ in R.rrf(lists)]          # fused top 20
            gold = set(ex["gold_pids"])
            gwords = [words(corpus[g]["text"]) for g in gold]
            span = norm(ex.get("grounding") or "")[:120]
            pos_t = max(float(Et[pidx[g]] @ qt) for g in gold)
            negs = []
            for p in ranked:
                if p in gold:
                    n_drop["gold"] += 1; continue
                w = words(corpus[p]["text"])
                if any(len(w & g) / max(1, len(g)) >= 0.8 for g in gwords) or (span and span in norm(corpus[p]["text"])):
                    n_drop["copy"] += 1; continue
                if float(Et[pidx[p]] @ qt) > 0.95 * pos_t:
                    n_drop["teacher"] += 1; continue
                negs.append(p)
            out.append({"ds": ds, "id": ex["id"], "bi_queries": bi_queries(ds, ex), "ce_query": ce_query(ds, ex),
                        "pos": sorted(gold), "negs": negs[:10]})
        print(f"[mine] {ds}: {len(rows)} queries, {time.time() - t:.0f}s, removed from the top 20: {n_drop}, "
              f"mean negatives kept {np.mean([len(o['negs']) for o in out if o['ds'] == ds]):.1f}", flush=True)
    save_json(out, MINED)


# ------------------------------------------------------------------ training
def step_bi(which=("small", "base")):
    from datasets import Dataset
    from sentence_transformers import SentenceTransformer, SentenceTransformerTrainer, SentenceTransformerTrainingArguments
    from sentence_transformers.losses import CachedMultipleNegativesRankingLoss, MultipleNegativesRankingLoss
    from sentence_transformers.training_args import BatchSamplers
    mined = [m for m in load_json(MINED) if m["ds"] in TRAIN_DS]
    corpora = {ds: load_corpus(ds) for ds in TRAIN_DS}
    rng = random.Random(0)
    rows = {"anchor": [], "positive": [], "negative": []}
    for m in mined:
        C = corpora[m["ds"]]
        allp = list(C)
        for rep in range(2 if m["ds"] == "qasper" else 1):
            for q in m["bi_queries"]:
                neg = rng.choice(m["negs"][:5]) if m["negs"] else rng.choice(allp)
                rows["anchor"].append(PREFIX + q)
                rows["positive"].append(R.passage_str(C[rng.choice(m["pos"])]))
                rows["negative"].append(R.passage_str(C[neg]))
    data = Dataset.from_dict(rows).shuffle(seed=0)
    print(f"[bi] {len(data)} training triplets", flush=True)
    for name in which:
        t = time.time()
        model = SentenceTransformer(R.DENSE["bge"] if name == "small" else BGE_BASE, device="cuda")
        model.max_seq_length = 256
        args = SentenceTransformerTrainingArguments(
            output_dir=f"{MODELS}/tmp_bi_{name}{SUFFIX}", num_train_epochs=1, per_device_train_batch_size=32,
            learning_rate=2e-5, warmup_ratio=0.1, lr_scheduler_type="linear", fp16=True,
            batch_sampler=BatchSamplers.NO_DUPLICATES, logging_steps=100, save_strategy="no", report_to="none", seed=0)
        # bge-base with batch 32 x 3 texts x 256 tokens does not fit next to Windows on the 8 GB card (it spilled into
        # shared memory: ~10 s/step); the cached version (GradCache) gives the same loss and gradients for the same
        # batch of 32 while running the encoder on 8 texts at a time
        loss = (MultipleNegativesRankingLoss(model) if name == "small"
                else CachedMultipleNegativesRankingLoss(model, mini_batch_size=8))
        tr = SentenceTransformerTrainer(model=model, args=args, train_dataset=data, loss=loss)
        tr.train()
        model.save(f"{MODELS}/bi_{name}{SUFFIX}")
        print(f"[bi] {name}: {time.time() - t:.0f}s, saved {MODELS}/bi_{name}{SUFFIX}", flush=True)


def step_ce():
    from datasets import Dataset
    from sentence_transformers.cross_encoder import CrossEncoder, CrossEncoderTrainer, CrossEncoderTrainingArguments
    from sentence_transformers.cross_encoder.losses import BinaryCrossEntropyLoss
    mined = [m for m in load_json(MINED) if m["ds"] in TRAIN_DS]
    corpora = {ds: load_corpus(ds) for ds in TRAIN_DS}
    rng = random.Random(1)
    rows = {"query": [], "passage": [], "label": []}
    for m in mined:
        C = corpora[m["ds"]]
        allp = list(C)
        for rep in range(2 if m["ds"] == "qasper" else 1):
            negs = list(m["negs"])
            while len(negs) < 7:
                negs.append(rng.choice(allp))
            rows["query"].append(m["ce_query"]); rows["passage"].append(R.passage_str(C[rng.choice(m["pos"])]))
            rows["label"].append(1.0)
            for n in rng.sample(negs, 7):
                rows["query"].append(m["ce_query"]); rows["passage"].append(R.passage_str(C[n])); rows["label"].append(0.0)
    data = Dataset.from_dict(rows).shuffle(seed=0)
    print(f"[ce] {len(data)} training pairs", flush=True)
    t = time.time()
    model = CrossEncoder(R.RERANKER, num_labels=1, max_length=384, device="cuda")
    args = CrossEncoderTrainingArguments(
        output_dir=f"{MODELS}/tmp_ce{SUFFIX}", num_train_epochs=1, per_device_train_batch_size=64, learning_rate=2e-5,
        warmup_ratio=0.1, lr_scheduler_type="linear", fp16=True, logging_steps=200, save_strategy="no",
        report_to="none", seed=0)
    tr = CrossEncoderTrainer(model=model, args=args, train_dataset=data, loss=BinaryCrossEntropyLoss(model))
    tr.train()
    model.save(f"{MODELS}/ce{SUFFIX}")
    print(f"[ce] {time.time() - t:.0f}s, saved {MODELS}/ce{SUFFIX}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("steps", nargs="+", choices=["mine", "bi", "ce"])
    ap.add_argument("--bi", default="small,base", help="which bi-encoders to fine-tune")
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS), help="train on these datasets' labels only")
    ap.add_argument("--suffix", default="", help="model folder suffix, e.g. _2ds")
    a = ap.parse_args()
    TRAIN_DS, SUFFIX = a.datasets, a.suffix
    assert "mine" not in a.steps or TRAIN_DS == list(DATASETS), "mining covers all datasets; filter at training time"
    os.makedirs(MODELS, exist_ok=True)
    for s in a.steps:
        {"mine": step_mine, "bi": lambda: step_bi(tuple(a.bi.split(","))), "ce": step_ce}[s]()
