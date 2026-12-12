"""Retrieval: BM25, dense (sentence-transformers + CPU FAISS), hybrid (RRF), and cross-encoder rerank.

Usage:
  python src/retrieval.py embed            # encode all corpora with the dense models (cached)
  python src/retrieval.py run  --splits dev test train
Writes INDEX/ret_{ds}_{split}_{method}.json  = {example_id: [[pid, score], ...top-20]}
and RESULTS/recall_{split}.json             = Recall@k per dataset / method.
"""
import argparse, re, time, collections, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import *

TOPN = 20
DENSE = {"minilm": "sentence-transformers/all-MiniLM-L6-v2", "bge": "BAAI/bge-small-en-v1.5"}
QUERY_PREFIX = {"minilm": "", "bge": "Represent this sentence for searching relevant passages: "}
RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"
ACTIVE_DENSE = list(DENSE)   # can be narrowed from the command line (e.g. --dense none)
STOP = None


def tok(s):
    global STOP
    if STOP is None:
        from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
        STOP = set(ENGLISH_STOP_WORDS)
    return [w for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in STOP]


# ------------------------------------------------------------------ queries
def queries(ds, ex, md2d_hist=2):
    """Return a list of query strings (OBQA option-aware gives 4 extra)."""
    if ds == "md2d":
        return [md2d_query(ex, md2d_hist)]
    if ds == "obqa":
        return [ex["question"]] + [f"{ex['question']} {o}" for o in ex["options"]]
    return [ex["question"]]


def groups(ds, rows):
    """Examples grouped by the corpus they search (one group, or one per QASPER paper)."""
    g = collections.defaultdict(list)
    for ex in rows:
        g[ex["corpus"]].append(ex)
    return g


# ------------------------------------------------------------------ dense
_models = {}


def st_model(name):
    if name not in _models:
        from sentence_transformers import SentenceTransformer
        _models[name] = SentenceTransformer(DENSE[name], device="cuda")
    return _models[name]


def embed_corpus(ds, name):
    path = f"{INDEX}/emb_{name}_{ds}.npy"
    corpus = load_corpus(ds)
    pids = list(corpus)
    if os.path.exists(path):
        return pids, np.load(path)
    t = time.time()
    m = st_model(name)
    m.max_seq_length = 256
    E = m.encode([passage_str(corpus[p]) for p in pids], batch_size=128, normalize_embeddings=True,
                 show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
    np.save(path, E)
    print(f"  embedded {ds} with {name}: {E.shape} in {time.time()-t:.0f}s")
    return pids, E


def dense_search(ds, rows, name, md2d_hist):
    import faiss
    pids, E = embed_corpus(ds, name)
    pid_idx = {p: i for i, p in enumerate(pids)}
    m = st_model(name)
    qs = [q for ex in rows for q in queries(ds, ex, md2d_hist)]
    Q = m.encode([QUERY_PREFIX[name] + q for q in qs], batch_size=128, normalize_embeddings=True,
                 show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
    qpos, i = {}, 0
    for ex in rows:
        n = len(queries(ds, ex, md2d_hist)); qpos[ex["id"]] = (i, i + n); i += n
    corpus = load_corpus(ds)
    out = {}
    for cname, exs in groups(ds, rows).items():
        sub = [pid_idx[p] for p, v in corpus.items() if v["corpus"] == cname] if ds == "qasper" else list(range(len(pids)))
        index = faiss.IndexFlatIP(E.shape[1]); index.add(E[sub])
        for ex in exs:
            a, b = qpos[ex["id"]]
            S, I = index.search(Q[a:b], min(TOPN, len(sub)))
            out[ex["id"]] = [[[pids[sub[j]], float(s)] for s, j in zip(S[r], I[r]) if j >= 0] for r in range(b - a)]
    return out  # id -> list (per query) of ranked [pid, score]


# ------------------------------------------------------------------ BM25
def bm25_search(ds, rows, md2d_hist):
    from rank_bm25 import BM25Okapi
    corpus = load_corpus(ds)
    out = {}
    for cname, exs in groups(ds, rows).items():
        pids = [p for p, v in corpus.items() if v["corpus"] == cname]
        bm = BM25Okapi([tok(passage_str(corpus[p])) or ["_"] for p in pids])
        for ex in exs:
            lists = []
            for q in queries(ds, ex, md2d_hist):
                s = bm.get_scores(tok(q) or ["_"])
                top = np.argsort(-s)[:TOPN]
                lists.append([[pids[j], float(s[j])] for j in top])
            out[ex["id"]] = lists
    return out


# ------------------------------------------------------------------ fusion / rerank
def rrf(lists, k=60):
    sc = collections.defaultdict(float)
    for L in lists:
        for r, (pid, _) in enumerate(L):
            sc[pid] += 1.0 / (k + r + 1)
    return [[p, s] for p, s in sorted(sc.items(), key=lambda x: -x[1])][:TOPN]


def final_list(ds, per_query, option_aware):
    """Collapse the per-query lists to one ranked list. OBQA: question-only list unless option_aware."""
    if ds == "obqa":
        return rrf(per_query[1:]) if option_aware else per_query[0][:TOPN]
    return per_query[0][:TOPN]


_reranker = None


def rerank(ds, rows, cand, md2d_hist, depth=20):
    global _reranker
    from sentence_transformers import CrossEncoder
    if _reranker is None:
        _reranker = CrossEncoder(RERANKER, device="cuda", max_length=384)
    corpus = load_corpus(ds)
    pairs, owners = [], []
    for ex in rows:
        q = queries(ds, ex, md2d_hist)[0]
        for pid, _ in cand[ex["id"]][:depth]:
            pairs.append((q, passage_str(corpus[pid]))); owners.append((ex["id"], pid))
    scores = _reranker.predict(pairs, batch_size=64, show_progress_bar=False)
    out = collections.defaultdict(list)
    for (eid, pid), s in zip(owners, scores):
        out[eid].append([pid, float(s)])
    return {k: sorted(v, key=lambda x: -x[1]) for k, v in out.items()}


# ------------------------------------------------------------------ evaluation
def recall_at(ret, rows, ks=(1, 3, 5, 10, 20)):
    have = [ex for ex in rows if ex["gold_pids"]]
    res = {}
    for k in ks:
        hit = [any(p in set(ex["gold_pids"]) for p, _ in ret[ex["id"]][:k]) for ex in have]
        res[f"R@{k}"] = float(np.mean(hit))
    res["n"] = len(have)
    return res


def run(splits, md2d_hist=2, rerank_on=True, max_n=None):
    for split in splits:
        table = {}
        for ds in DATASETS:
            rows = load_split(ds, split)
            if max_n and split == "train":
                rows = sample(rows, max_n, seed=0)   # same order as train_qlora's sample(seed=0)
            t = time.time()
            raw = {"bm25": bm25_search(ds, rows, md2d_hist)}
            for name in ACTIVE_DENSE:
                raw[name] = dense_search(ds, rows, name, md2d_hist)
            methods = {}
            variants = [False, True] if ds == "obqa" else [False]
            for oa in variants:
                suf = "+opt" if oa else ""
                for m in raw:
                    methods[m + suf] = {i: final_list(ds, raw[m][i], oa) for i in raw[m]}
                if "bge" in raw:
                    # hybrid = RRF of BM25 and the stronger dense model
                    methods["hybrid" + suf] = {i: rrf([methods["bm25" + suf][i], methods["bge" + suf][i]]) for i in raw["bm25"]}
                    if rerank_on:
                        methods["rerank" + suf] = rerank(ds, rows, methods["hybrid" + suf], md2d_hist)
            for m, ret in methods.items():
                save_json(ret, f"{INDEX}/ret_{ds}_{split}_{m}.json")
            table[ds] = {m: recall_at(ret, rows) for m, ret in methods.items()}
            print(f"[{split}] {ds}: {len(rows)} examples, {time.time()-t:.0f}s")
            for m, r in table[ds].items():
                print(f"    {m:12s} " + "  ".join(f"{k}={v:.3f}" for k, v in r.items() if k != "n"))
        save_json(table, f"{RESULTS}/recall_{split}.json")


def md2d_history_sweep():
    """Dev-set check: how many previous turns to put in the MultiDoc2Dial query."""
    rows = load_split("md2d", "dev")
    res = {}
    for h in [0, 1, 2, 4, 8]:
        r = {"bm25": recall_at({i: v[0] for i, v in bm25_search("md2d", rows, h).items()}, rows)}
        if "bge" in ACTIVE_DENSE:
            r["bge"] = recall_at({i: v[0] for i, v in dense_search("md2d", rows, "bge", h).items()}, rows)
        res[h] = r
        print(f"  hist={h}: " + "  ".join(f"{m} R@1={v['R@1']:.3f} R@5={v['R@5']:.3f}" for m, v in r.items()), flush=True)
    save_json(res, f"{RESULTS}/md2d_history_sweep_dev.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["embed", "run", "md2d_hist"])
    ap.add_argument("--splits", nargs="+", default=["dev", "test"])
    ap.add_argument("--md2d_hist", type=int, default=2)
    ap.add_argument("--no_rerank", action="store_true")
    ap.add_argument("--dense", nargs="+", default=list(DENSE), help="dense models to use, or 'none'")
    ap.add_argument("--max_n", type=int, default=None, help="train split: only the first max_n of the seed-0 sample")
    a = ap.parse_args()
    ACTIVE_DENSE[:] = [] if a.dense == ["none"] else a.dense
    if a.cmd == "embed":
        for ds in DATASETS:
            for name in DENSE:
                embed_corpus(ds, name)
    elif a.cmd == "md2d_hist":
        md2d_history_sweep()
    else:
        run(a.splits, a.md2d_hist, not a.no_rerank, a.max_n)
