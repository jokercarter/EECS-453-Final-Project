"""Stage-1 retrieval improvements, inference only: no training and no new downloads (see notes/retrieval_lit.md).

Steps (each caches its output under INDEX/v2/, so they can be run one at a time):
  dense   bge-base dense lists and their BM25 hybrid                  [GPU, sentence-transformers; vLLM must be off]
  docs    MultiDoc2Dial page ranking from the whole dialogue (BM25 + dense)              [CPU]
  gen     Qwen3-4B writes standalone query rewrites (MD2D) and a hypothetical fact (OBQA)  [vLLM server]
  pool    first-stage lists for the new queries and the candidate pool per example       [CPU]
  ce      MiniLM cross-encoder score for every pool candidate (the current reranker)     [--device cpu if vLLM runs]
  llm     Qwen3-4B relevance score for every pool candidate: logit of "Yes" vs "No"      [vLLM server]
  eval    Recall@k of every variant on the same rows; writes INDEX/ret_{ds}_{split}_v2-<variant>.json

Methods (papers in notes/retrieval_lit.md): LLM pointwise reranking (RankGPT, "Beyond Yes and No"), conversational
query rewriting with an open LLM (CHIQ, LLM-aided rewriting), page-level coarse-to-fine retrieval for document-grounded
dialogue (Re3G), hypothetical-document queries (HyDE, Query2doc), and a larger off-the-shelf encoder (bge-base).

Rows: dev = all OBQA (500) and QASPER (1,005) dev questions and a fixed sample of 600 MultiDoc2Dial dev turns;
test = the same 500 examples per dataset that evaluate.py answers (sample(rows, 500, seed=0)).
The retriever never sees answers or gold passages; gold passages are used only to compute recall.
"""
import argparse, collections, json, math, os, re, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import *
import retrieval as R

V2 = f"{INDEX}/v2"
os.makedirs(V2, exist_ok=True)
BGE_BASE = os.environ.get("BGE_BASE", "BAAI/bge-base-en-v1.5")   # the runs used revision a5beb1e3e68b9ab74eb54cfd186867f64f240e1a
R.DENSE["bgeb"] = BGE_BASE
R.QUERY_PREFIX["bgeb"] = R.QUERY_PREFIX["bge"]
CUT = {"obqa": 40, "qasper": 150, "md2d": 110}          # passage words shown to the LLM, as in the reader prompt
BASE = {"obqa": "bge+opt", "qasper": "rerank", "md2d": "rerank"}   # current best retriever per dataset
FIRST = {"obqa": "bge+opt", "qasper": "hybrid", "md2d": "hybrid"}  # its first stage
TOP = 20
# first-stage lists fused per dataset in stage 1 (the old first stage plus the new queries / encoder)
FUSE = {"obqa": ["first", "bgeb", "hyde"], "qasper": ["first", "hybridb"], "md2d": ["first", "rw", "pages"]}
# stage 2: retrievers fine-tuned on our training labels (src/retrieval_ft.py)
# Environment switches (2026-12-01, two-dataset retrain); the defaults reproduce the original stage 2:
#   FT_SUFFIX    fine-tuned model folders bi_small{FT_SUFFIX}, bi_base{FT_SUFFIX}, ce{FT_SUFFIX}
#   RV_TAG       prefix of the stage-2 outputs: caches <name>_<tag>, INDEX/ret_*_<tag>-<variant>.json, recall_<tag>_<split>
#   RV_DATASETS  datasets to run in stage 2 (space-separated)
MODELS = f"{ROOT}/models"
FT_SUFFIX = os.environ.get("FT_SUFFIX", "")
RV_TAG = os.environ.get("RV_TAG", "v3")
RV_DATASETS = os.environ.get("RV_DATASETS", " ".join(DATASETS)).split()
_FTK = FT_SUFFIX.replace("_", "")          # '' or e.g. '2ds': keeps the corpus-embedding caches of different models apart
FTS, FTB = "fts" + _FTK, "ftb" + _FTK
R.DENSE[FTS], R.DENSE[FTB] = f"{MODELS}/bi_small{FT_SUFFIX}", f"{MODELS}/bi_base{FT_SUFFIX}"
R.QUERY_PREFIX[FTS] = R.QUERY_PREFIX[FTB] = R.QUERY_PREFIX["bge"]
FT_NAMES = [n for n in (FTS, FTB) if os.path.isdir(R.DENSE[n])]   # fine-tuned bi-encoders that exist
FT_POOL = {"obqa": list(FT_NAMES), "qasper": [n + "hyb" for n in FT_NAMES],
           "md2d": [n + "hyb" for n in FT_NAMES]}  # added to the pool
STAGE = 1


def c2(name):
    """Stage-2 cache name: unchanged for the original run, tagged for any other RV_TAG."""
    return name if RV_TAG == "v3" else f"{name}_{RV_TAG}"


def pool_name():
    return "pool" if STAGE == 1 else c2("pool2")


# ------------------------------------------------------------------ helpers
def rows_for(ds, split):
    rows = load_split(ds, split)
    if split == "test":
        return sample(rows, 500, seed=0)
    return sample(rows, 600, seed=0) if ds == "md2d" else list(rows)


def cpath(name, ds, split):
    return f"{V2}/{name}_{ds}_{split}.json"


def cload(name, ds, split, default=None):
    p = cpath(name, ds, split)
    return load_json(p) if os.path.exists(p) else default


def csave(obj, name, ds, split):
    save_json(obj, cpath(name, ds, split))


def old(ds, split, m):
    return load_json(f"{INDEX}/ret_{ds}_{split}_{m}.json")


def cut(s, n):
    w = s.split()
    return " ".join(w[:n]) + (" ..." if len(w) > n else "")


def doc_of(pid):                     # md2d::<page title>#<section>::<n> -> page title
    return pid.split("::")[1].split("#")[0]


def ranked(scores):                  # {pid: score} -> [[pid, score], ...] best first
    return [[p, float(s)] for p, s in sorted(scores.items(), key=lambda x: -x[1])]


_enc = {}


def encoder(name, device):
    if (name, device) not in _enc:
        from sentence_transformers import SentenceTransformer
        m = SentenceTransformer(R.DENSE[name], device=device)
        m.max_seq_length = 512
        _enc[(name, device)] = m
    return _enc[(name, device)]


def dense_lists(ds, texts, prefix, device, name="bge"):
    """Top-TOP passages of the whole collection (OBQA, MD2D) for each query text."""
    pids, E = R.embed_corpus(ds, name)
    Q = encoder(name, device).encode([prefix + t for t in texts], batch_size=64, normalize_embeddings=True,
                                     convert_to_numpy=True, show_progress_bar=False).astype(np.float32)
    S = Q @ E.T
    out = []
    for s in S:
        top = np.argsort(-s)[:TOP]
        out.append([[pids[j], float(s[j])] for j in top])
    return out


def dlg_lines(ex, n=6):
    lines = [f"{'User' if t['role'] == 'user' else 'Agent'}: {t['text']}" for t in ex["history"][-n:]]
    return "\n".join(lines + [f"User: {ex['question']}"])


def options(ex):
    return "  ".join(f"{L}. {o}" for L, o in zip(LABELS, ex["options"]))


# ------------------------------------------------------------------ prompts
def rewrite_prompt(ex):
    return ("Dialogue between a user and an agent of a U.S. government service (DMV, Social Security, Veterans "
            "Affairs, or Federal Student Aid):\n" + dlg_lines(ex) + "\n\nRewrite the user's last message as one "
            "standalone search query for the agency's web pages. Name the topic and include the details from earlier "
            "turns that the message refers to. Reply with the query only.")


def hyde_prompt(ex):
    return (f"Question: {ex['question']}\nOptions: {options(ex)}\n\nWrite one short, general science fact (one "
            "sentence) that is needed to answer this question. Reply with the fact only.")


def judge_prompt(ds, ex, p, title):
    """The shared part (question / dialogue) comes first so the server's prefix cache reuses it across candidates."""
    text = cut(p["text"], CUT[ds])
    if ds == "obqa":
        return (f"Science question: {ex['question']}\nOptions: {options(ex)}\n\nFact: {text}\n\nIs this fact useful "
                "for answering the question? Answer only Yes or No.")
    if ds == "qasper":
        return (f"Paper: {title}\nQuestion about the paper: {ex['question']}\n\nPassage from the paper "
                f"({p['title']}): {text}\n\nDoes this passage contain information that answers the question, fully "
                "or in part? Answer only Yes or No.")
    return ("Dialogue between a user and an agent of a U.S. government service:\n" + dlg_lines(ex, 4) +
            f"\n\nWeb page: {p['title']}\nPassage: {text}\n\nDoes this passage contain the information the agent "
            "needs for the next reply? Answer only Yes or No.")


# ------------------------------------------------------------------ steps
def step_dense(split, device):
    for ds in DATASETS:
        t = time.time()
        rows = rows_for(ds, split)
        raw = R.dense_search(ds, rows, "bgeb", 2)
        bm = old(ds, split, "bm25+opt" if ds == "obqa" else "bm25")
        out = {}
        for ex in rows:
            dl = R.final_list(ds, raw[ex["id"]], ds == "obqa")
            out[ex["id"]] = {"bgeb": dl, "hybridb": R.rrf([bm[ex["id"]], dl])}
        csave(out, "dense", ds, split)
        print(f"[dense {split}] {ds}: {len(rows)} rows, {time.time() - t:.0f}s", flush=True)


def step_docs(split, device):
    from rank_bm25 import BM25Okapi
    corpus = load_corpus("md2d")
    docs = collections.defaultdict(list)
    for pid in corpus:
        docs[doc_of(pid)].append(pid)
    names = sorted(docs)
    bm = BM25Okapi([R.tok(" ".join(R.passage_str(corpus[p]) for p in docs[d])) for d in names])
    pids, E = R.embed_corpus("md2d", "bge")
    pidx = {p: i for i, p in enumerate(pids)}
    D = np.stack([E[[pidx[p] for p in docs[d]]].mean(0) for d in names])
    D /= np.linalg.norm(D, axis=1, keepdims=True)
    rows = rows_for("md2d", split)
    # the whole dialogue, most recent turn first (the encoder keeps the first 512 tokens)
    qs = [" ".join([ex["question"]] + [t["text"] for t in ex["history"][::-1]]) for ex in rows]
    Q = encoder("bge", device).encode([R.QUERY_PREFIX["bge"] + q for q in qs], batch_size=64, normalize_embeddings=True,
                                      convert_to_numpy=True, show_progress_bar=False)
    out = {}
    for ex, q, qv in zip(rows, qs, Q):
        sb, sd = bm.get_scores(R.tok(q)), D @ qv
        lb = [[names[j], float(sb[j])] for j in np.argsort(-sb)[:TOP]]
        ld = [[names[j], float(sd[j])] for j in np.argsort(-sd)[:TOP]]
        out[ex["id"]] = [d for d, _ in R.rrf([lb, ld])]
    csave(out, "docs", "md2d", split)
    base = old("md2d", split, "rerank")
    have = [ex for ex in rows if ex["gold_pids"]]
    for k in (1, 2, 3, 5):
        hit = np.mean([bool({doc_of(p) for p in ex["gold_pids"]} & set(out[ex["id"]][:k])) for ex in have])
        top1 = np.mean([bool({doc_of(p) for p in ex["gold_pids"]} & {doc_of(p) for p, _ in base[ex["id"]][:k]})
                        for ex in have])
        print(f"[docs {split}] gold page in top-{k} pages: {hit:.3f} (pages of the current top-{k} passages: {top1:.3f})")


def step_gen(split, device):
    from vllm_client import VLLMClient
    llm = VLLMClient()
    t = time.time()
    rows = rows_for("md2d", split)
    texts, _ = llm.generate_fast([llm.chat(rewrite_prompt(ex)) for ex in rows], 64)
    csave({ex["id"]: s for ex, s in zip(rows, texts)}, "rewrite", "md2d", split)
    rows = rows_for("obqa", split)
    texts, _ = llm.generate_fast([llm.chat(hyde_prompt(ex)) for ex in rows], 48)
    csave({ex["id"]: s for ex, s in zip(rows, texts)}, "hyde", "obqa", split)
    print(f"[gen {split}] {time.time() - t:.0f}s", flush=True)


def step_pool(split, device):
    from rank_bm25 import BM25Okapi
    for ds in DATASETS:
        rows = rows_for(ds, split)
        dense = cload("dense", ds, split)
        lists = {ex["id"]: {"base": old(ds, split, BASE[ds])[ex["id"]][:TOP],
                            "first": old(ds, split, FIRST[ds])[ex["id"]][:TOP],
                            "bgeb": dense[ex["id"]]["bgeb"], "hybridb": dense[ex["id"]]["hybridb"]} for ex in rows}
        corpus = load_corpus(ds)
        if ds in ("obqa", "md2d"):
            pids = [p for p in corpus]
            bm = BM25Okapi([R.tok(R.passage_str(corpus[p])) or ["_"] for p in pids])

            def bm_list(q):
                s = bm.get_scores(R.tok(q) or ["_"])
                return [[pids[j], float(s[j])] for j in np.argsort(-s)[:TOP]]
        if ds == "obqa":
            hy = cload("hyde", ds, split)
            hyde = dense_lists(ds, [hy[ex["id"]] for ex in rows], "", device)          # fact embedded as a passage
            q2d = dense_lists(ds, [f"{ex['question']} {hy[ex['id']]}" for ex in rows], R.QUERY_PREFIX["bge"], device)
            for ex, a, b in zip(rows, hyde, q2d):
                L = lists[ex["id"]]
                L["hyde"], L["q2d"] = a, b
                L["opt+hyde"] = R.rrf([L["first"], a])
                L["opt+q2d"] = R.rrf([L["first"], b])
        if ds == "md2d":
            rw = cload("rewrite", ds, split)
            dq = dense_lists(ds, [rw[ex["id"]] for ex in rows], R.QUERY_PREFIX["bge"], device)
            pages = cload("docs", ds, split)
            pids_all, E = R.embed_corpus(ds, "bge")
            pidx = {p: i for i, p in enumerate(pids_all)}
            by_doc = collections.defaultdict(list)
            for p in corpus:
                by_doc[doc_of(p)].append(p)
            Qrw = encoder("bge", device).encode([R.QUERY_PREFIX["bge"] + rw[ex["id"]] for ex in rows], batch_size=64,
                                                normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
            for ex, d, qv in zip(rows, dq, Qrw):
                L = lists[ex["id"]]
                L["rw"] = R.rrf([bm_list(rw[ex["id"]]), d])
                L["hist+rw"] = R.rrf([L["first"], L["rw"]])
                exp = []
                for page in pages[ex["id"]][:2]:          # best passages inside the two best pages
                    cand = by_doc[page]
                    s = E[[pidx[p] for p in cand]] @ qv
                    exp += [[cand[j], float(s[j])] for j in np.argsort(-s)[:6]]
                L["pages"] = exp
        pool = {}
        for ex in rows:
            L = lists[ex["id"]]
            keep = ["first", "hybridb"] + (["bgeb", "hyde", "q2d"] if ds == "obqa" else []) + \
                   (["rw", "pages"] if ds == "md2d" else [])
            seen = []
            for k in keep:
                for p, _ in L[k][:TOP]:
                    if p not in seen:
                        seen.append(p)
            pool[ex["id"]] = seen
        csave(lists, "lists", ds, split)
        csave(pool, "pool", ds, split)
        have = [ex for ex in rows if ex["gold_pids"]]
        cov = np.mean([bool(set(ex["gold_pids"]) & set(pool[ex["id"]])) for ex in have])
        size = np.mean([len(v) for v in pool.values()])
        print(f"[pool {split}] {ds}: {len(rows)} rows, mean pool size {size:.1f}, gold in pool {cov:.3f}", flush=True)


def step_ce(split, device):
    from sentence_transformers import CrossEncoder
    ce = CrossEncoder(R.RERANKER, device=device, max_length=384)
    for ds in DATASETS:
        t = time.time()
        rows = rows_for(ds, split)
        pool = cload("pool", ds, split)
        corpus = load_corpus(ds)
        pairs, own = [], []
        for ex in rows:
            q = R.queries(ds, ex, 2)[0]
            for p in pool[ex["id"]]:
                pairs.append((q, R.passage_str(corpus[p]))); own.append((ex["id"], p))
        s = ce.predict(pairs, batch_size=64, show_progress_bar=False)
        out = collections.defaultdict(dict)
        for (i, p), v in zip(own, s):
            out[i][p] = float(v)
        csave(out, "ce", ds, split)
        print(f"[ce {split}] {ds}: {len(pairs)} pairs, {time.time() - t:.0f}s", flush=True)


def yes_logit(prompt):
    from vllm_client import _post, SERVED
    out = _post("/v1/completions", {"model": SERVED, "prompt": prompt, "max_tokens": 1, "temperature": 0.0,
                                    "logprobs": 20})
    top = out["choices"][0]["logprobs"]["top_logprobs"][0]
    ly = max([v for k, v in top.items() if k.strip() == "Yes"], default=-30.0)
    ln = max([v for k, v in top.items() if k.strip() == "No"], default=-30.0)
    return ly - ln


def step_llm(split, device, datasets=DATASETS):
    from concurrent.futures import ThreadPoolExecutor
    from vllm_client import VLLMClient
    llm = VLLMClient()
    titles = load_json(f"{DATA}/qasper_titles.json")
    for ds in datasets:
        t = time.time()
        rows = rows_for(ds, split)
        pool = cload(pool_name(), ds, split)
        corpus = load_corpus(ds)
        out = cload("llm", ds, split, {})              # shared by both stages: same prompts, only new pairs scored
        jobs = []
        for ex in rows:
            title = titles.get(ex["corpus"].split(":", 1)[-1], "") if ds == "qasper" else ""
            for p in pool[ex["id"]]:
                if p not in out.get(ex["id"], {}):
                    jobs.append((ex["id"], p, llm.chat(judge_prompt(ds, ex, corpus[p], title))))
        print(f"[llm {split}] {ds}: {len(jobs)} prompts to score", flush=True)
        for a in range(0, len(jobs), 4000):                       # save every 4,000 prompts
            chunk = jobs[a:a + 4000]
            with ThreadPoolExecutor(96) as pool_ex:
                vals = list(pool_ex.map(lambda j: yes_logit(j[2]), chunk))
            for (i, p, _), v in zip(chunk, vals):
                out.setdefault(i, {})[p] = v
            csave(out, "llm", ds, split)
            print(f"    {a + len(chunk)}/{len(jobs)}  {time.time() - t:.0f}s", flush=True)


# ------------------------------------------------------------------ evaluation
def rrf_rank(lists, k=60):
    return R.rrf(lists, k)


def mcnemar(a, b):
    """Exact two-sided McNemar test on paired hits (a, b: lists of bools)."""
    n10 = sum(x and not y for x, y in zip(a, b)); n01 = sum(y and not x for x, y in zip(a, b))
    n = n10 + n01
    if n == 0:
        return 1.0
    k = min(n10, n01)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def variants(ds, ex, L, ce, lm, pages):
    """All rankings for one example. L: first-stage lists; ce / lm: {pid: score} over the pool."""
    V = {"base": L["base"], "first": L["first"], "bgeb": L["bgeb"], "hybridb": L["hybridb"]}
    for k in ("hyde", "q2d", "opt+hyde", "opt+q2d", "rw", "hist+rw"):
        if k in L:
            V[k] = L[k]
    # all first-stage lists of this dataset fused (the old first stage plus the new queries / encoder)
    V["fused"] = rrf_rank([L[k] for k in FUSE[ds] if k in L])
    if ce:
        V["ce-pool"] = ranked(ce)
    if lm:
        V["llm"] = ranked(lm)
        if ce:
            V["llm+ce"] = rrf_rank([V["llm"], V["ce-pool"]])
            V["llm+ce+fused"] = rrf_rank([V["llm"], V["ce-pool"], V["fused"]])
        V["llm+first"] = rrf_rank([V["llm"], L["first"]])
        V["llm+fused"] = rrf_rank([V["llm"], V["fused"]])
        if pages:
            rank = {d: r for r, d in enumerate(pages)}
            # page prior: passages ordered by the rank of their page, ties broken by the LLM score
            prior = sorted(lm, key=lambda p: (rank.get(doc_of(p), 99), -lm[p]))
            V["llm+page"] = rrf_rank([V["llm"], [[p, 0] for p in prior]])
            if ce:
                V["llm+ce+page"] = rrf_rank([V["llm"], V["ce-pool"], [[p, 0] for p in prior]])
    return {k: v[:TOP] for k, v in V.items()}


def step_eval(split, device):
    report = {}
    for ds in DATASETS:
        rows = rows_for(ds, split)
        lists, ce, lm = cload("lists", ds, split), cload("ce", ds, split, {}), cload("llm", ds, split, {})
        pages = cload("docs", ds, split, {}) if ds == "md2d" else {}
        allv = {ex["id"]: variants(ds, ex, lists[ex["id"]], ce.get(ex["id"]), lm.get(ex["id"]), pages.get(ex["id"]))
                for ex in rows}
        names = sorted(set.intersection(*[set(v) for v in allv.values()]), key=lambda n: (n != "base", n))
        have = [ex for ex in rows if ex["gold_pids"]]
        hits = {n: {k: [any(p in set(ex["gold_pids"]) for p, _ in allv[ex["id"]][n][:k]) for ex in have]
                    for k in (1, 3, 5, 10, 20)} for n in names}
        report[ds] = {}
        print(f"\n[eval {split}] {ds}: {len(have)} examples with gold passages")
        for n in names:
            r = {f"R@{k}": float(np.mean(h)) for k, h in hits[n].items()}
            r["p_R@3_vs_base"] = mcnemar(hits["base"][3], hits[n][3])
            report[ds][n] = r
            print(f"  {n:12s} " + "  ".join(f"{k}={v * 100:5.1f}" for k, v in r.items() if k.startswith("R@")) +
                  f"   p(R@3 vs base)={r['p_R@3_vs_base']:.3g}")
            save_json({i: allv[i][n] for i in allv}, f"{INDEX}/ret_{ds}_{split}_v2-{n}.json")
    save_json(report, f"{RESULTS}/recall_v2_{split}.json")


# ------------------------------------------------------------------ stage 2: fine-tuned retrievers
def step_dense2(split, device):
    """First-stage lists of the fine-tuned bge-small (fts) and bge-base (ftb), alone and fused with BM25."""
    for ds in RV_DATASETS:
        t = time.time()
        rows = rows_for(ds, split)
        bm = old(ds, split, "bm25+opt" if ds == "obqa" else "bm25")
        out = {ex["id"]: {} for ex in rows}
        for name in FT_NAMES:
            raw = R.dense_search(ds, rows, name, 2)
            for ex in rows:
                dl = R.final_list(ds, raw[ex["id"]], ds == "obqa")
                out[ex["id"]][name] = dl
                out[ex["id"]][name + "hyb"] = R.rrf([bm[ex["id"]], dl])
        csave(out, c2("dense2"), ds, split)
        print(f"[dense2 {split}] {ds}: {len(rows)} rows, {time.time() - t:.0f}s", flush=True)


def step_pool2(split, device):
    """Stage-1 pool plus the top 20 of the fine-tuned first stages; 'fused2' = stage-1 fused lists + those."""
    for ds in RV_DATASETS:
        rows = rows_for(ds, split)
        lists, pool, d2 = cload("lists", ds, split), cload("pool", ds, split), cload(c2("dense2"), ds, split)
        for ex in rows:
            L = lists[ex["id"]]
            L.update(d2[ex["id"]])
            L["fused2"] = R.rrf([L[k] for k in FUSE[ds] + FT_POOL[ds]])
            seen = list(pool[ex["id"]])
            for k in FT_POOL[ds]:
                for p, _ in L[k][:TOP]:
                    if p not in seen:
                        seen.append(p)
            pool[ex["id"]] = seen
        csave(lists, c2("lists2"), ds, split)
        csave(pool, c2("pool2"), ds, split)
        have = [ex for ex in rows if ex["gold_pids"]]
        cov = np.mean([bool(set(ex["gold_pids"]) & set(pool[ex["id"]])) for ex in have])
        print(f"[pool2 {split}] {ds}: mean pool size {np.mean([len(v) for v in pool.values()]):.1f}, gold in pool {cov:.3f}",
              flush=True)


def step_ce2(split, device):
    """The fine-tuned cross-encoder scores every stage-2 pool candidate."""
    from sentence_transformers import CrossEncoder
    from retrieval_ft import ce_query
    ce = CrossEncoder(f"{MODELS}/ce{FT_SUFFIX}", device=device, max_length=384)
    for ds in RV_DATASETS:
        t = time.time()
        rows = rows_for(ds, split)
        pool = cload(c2("pool2"), ds, split)
        corpus = load_corpus(ds)
        pairs, own = [], []
        for ex in rows:
            q = ce_query(ds, ex)
            for p in pool[ex["id"]]:
                pairs.append((q, R.passage_str(corpus[p]))); own.append((ex["id"], p))
        s = ce.predict(pairs, batch_size=64, show_progress_bar=False)
        out = collections.defaultdict(dict)
        for (i, p), v in zip(own, s):
            out[i][p] = float(v)
        csave(out, c2("ce2"), ds, split)
        print(f"[ce2 {split}] {ds}: {len(pairs)} pairs, {time.time() - t:.0f}s", flush=True)


def variants2(ds, L, ce2, lm, s1):
    def rerank_list(lst, sc):
        return ranked({p: sc[p] for p, _ in lst[:TOP] if p in sc})
    V = {"base": L["base"], "s1": s1}
    for n in FT_NAMES:
        V[n], V[n + "hyb"] = L[n], L[n + "hyb"]
        V[f"ce2-{n}hyb"] = rerank_list(L[n + "hyb"], ce2)     # fine-tuned first stage + fine-tuned reranker
    V["fused2"] = L["fused2"]
    V["ce2-first"] = rerank_list(L["first"], ce2)            # the old pipeline with the fine-tuned reranker
    V["ce2-pool"] = ranked(ce2)
    V["ce2+fused2"] = rrf_rank([V["ce2-pool"], V["fused2"]])
    if lm:
        V["llm"] = ranked(lm)
        V["llm+ce2"] = rrf_rank([V["llm"], V["ce2-pool"]])
        V["llm+fused2"] = rrf_rank([V["llm"], V["fused2"]])
        V["llm+ce2+fused2"] = rrf_rank([V["llm"], V["ce2-pool"], V["fused2"]])
    return {k: v[:TOP] for k, v in V.items()}


def step_eval2(split, device):
    best1 = load_json(f"{RESULTS}/best_retriever_v2.json")
    report = {}
    for ds in RV_DATASETS:
        rows = rows_for(ds, split)
        lists, ce2, lm = cload(c2("lists2"), ds, split), cload(c2("ce2"), ds, split), cload("llm", ds, split, {})
        pool = cload(c2("pool2"), ds, split)
        s1 = load_json(f"{INDEX}/ret_{ds}_{split}_{best1[ds]}.json")
        allv = {}
        for ex in rows:
            i = ex["id"]
            l = lm.get(i, {})
            full = l if all(p in l for p in pool[i]) else None   # LLM variants only when every candidate is scored
            allv[i] = variants2(ds, lists[i], ce2[i], full, s1[i])
        names = sorted(set.intersection(*[set(v) for v in allv.values()]), key=lambda n: (n not in ("base", "s1"), n))
        have = [ex for ex in rows if ex["gold_pids"]]
        hits = {n: {k: [any(p in set(ex["gold_pids"]) for p, _ in allv[ex["id"]][n][:k]) for ex in have]
                    for k in (1, 3, 5, 10, 20)} for n in names}
        report[ds] = {}
        print(f"\n[eval2 {split}] {ds}: {len(have)} examples with gold passages")
        for n in names:
            r = {f"R@{k}": float(np.mean(h)) for k, h in hits[n].items()}
            r["p_R@3_vs_base"] = mcnemar(hits["base"][3], hits[n][3])
            r["p_R@3_vs_s1"] = mcnemar(hits["s1"][3], hits[n][3])
            report[ds][n] = r
            print(f"  {n:15s} " + "  ".join(f"{k}={v * 100:5.1f}" for k, v in r.items() if k.startswith("R@")) +
                  f"   p vs base={r['p_R@3_vs_base']:.3g}  vs stage 1={r['p_R@3_vs_s1']:.3g}")
            save_json({i: allv[i][n] for i in allv}, f"{INDEX}/ret_{ds}_{split}_{RV_TAG}-{n}.json")
    save_json(report, f"{RESULTS}/recall_{RV_TAG}_{split}.json")


STEPS = {"dense": step_dense, "docs": step_docs, "gen": step_gen, "pool": step_pool, "ce": step_ce, "llm": step_llm,
         "eval": step_eval}
STEPS2 = {"dense": step_dense2, "pool": step_pool2, "ce": step_ce2,
          "llm": lambda split, device: step_llm(split, device, RV_DATASETS), "eval": step_eval2}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("steps", nargs="+", choices=list(STEPS))
    ap.add_argument("--split", default="dev")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--stage", type=int, default=1, choices=[1, 2])
    a = ap.parse_args()
    STAGE = a.stage
    for s in a.steps:
        (STEPS if a.stage == 1 else STEPS2)[s](a.split, a.device)
