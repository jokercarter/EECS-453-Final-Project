"""Run one model (base or base+adapter) over several context settings and score it.

Context setting strings:
  none              question only (no retrieval)
  <ret>@<k>         top-k passages from retriever <ret> (bm25, bge, minilm, hybrid, rerank, rerank+opt, ...)
  oracle:<ret>@<k>  gold passages first, then fill to k with <ret> results (perfect-retriever upper bound)

Example:
  python src/evaluate.py --tag base --ctx none rerank@1 rerank@3 rerank@5 oracle:rerank@3 --split test
Outputs: RUNS/<tag>/<ds>_<split>_<ctx>.jsonl (predictions) and RESULTS/runs.jsonl (one metrics line per run).
"""
import argparse, json, os, random, sys, time
sys.path.insert(0, os.path.dirname(__file__))
from common import *
import metrics as M
import numpy as np

N_EVAL = {"test": {"obqa": 500, "qasper": 500, "md2d": 500}, "dev": {"obqa": 200, "qasper": 200, "md2d": 200}}


def resolve(ctx, ds):
    """'best' in a context string -> the retriever chosen on dev for this dataset; 'v2best' -> the stage-1
    retriever of src/retrieval_v2.py chosen on dev (results/best_retriever_v2.json); 'v3best' -> the stage-2
    retriever (fine-tuned models, results/best_retriever_v3.json); 'w3best' -> the stage-2 retriever whose models were
    fine-tuned on OpenBookQA and QASPER only (results/best_retriever_w3.json, 2026-12-01)."""
    if "w3best" in ctx:
        return ctx.replace("w3best", load_json(f"{RESULTS}/best_retriever_w3.json")[ds])
    if "v3best" in ctx:
        return ctx.replace("v3best", load_json(f"{RESULTS}/best_retriever_v3.json")[ds])
    if "v2best" in ctx:
        return ctx.replace("v2best", load_json(f"{RESULTS}/best_retriever_v2.json")[ds])
    if "best" not in ctx:
        return ctx
    best = load_json(f"{RESULTS}/best_retriever.json")
    return ctx.replace("best", best[ds])


def pick_passages(ex, corpus, ret, ctx):
    if ctx == "none":
        return []
    spec, k = ctx.rsplit("@", 1)
    k = int(k)
    if spec.startswith("oracle:"):
        rname = spec.split(":", 1)[1]
        gold = list(ex.get("target_gold_pids") or ex["gold_pids"])[:k]
        fill = [p for p, _ in ret[rname][ex["id"]] if p not in gold]
        pids = gold + fill[: k - len(gold)]
    else:
        pids = [p for p, _ in ret[spec][ex["id"]][:k]]
    return [corpus[p] for p in pids]


def pick_demos(ds, shots, max_words=40):
    """Worked examples for few-shot prompts: fixed per dataset, taken from the training split (seed 0).
    QASPER cycles through extractive / yes-no / abstractive answers and never shows an "Unanswerable" one;
    targets longer than max_words are skipped so the examples stay short."""
    rows = list(load_split(ds, "train"))
    random.Random(0).shuffle(rows)
    rows = [ex for ex in rows if len(ex["target"].split()) <= max_words]
    if ds != "qasper":
        return rows[:shots]
    cycle, out, used = ["extractive", "boolean", "abstractive"], [], set()
    while len(out) < shots:
        want = cycle[len(out) % len(cycle)]
        ex = next(e for e in rows if e["answer_type"] == want and e["id"] not in used)
        out.append(ex); used.add(ex["id"])
    return out


def score_rows(ds, rows, preds):
    if ds == "obqa":
        acc = [float(int(np.argmax(p)) == ex["answer_idx"]) for ex, p in zip(rows, preds)]
        conf = [float(max(p)) for p in preds]
        return {"acc": M.mean(acc), "mean_conf": M.mean(conf)}, [{"correct": a} for a in acc]
    per = []
    for ex, p in zip(rows, preds):
        f1 = M.max_over_refs(M.token_f1, p, ex["answers"])
        em = M.max_over_refs(M.exact_match, p, ex["answers"])
        rl = M.max_over_refs(M.rouge_l, p, ex["answers"])
        per.append({"f1": f1, "em": em, "rougeL": rl})
    out = {k: M.mean([r[k] for r in per]) for k in ["f1", "em", "rougeL"]}
    if ds == "qasper":
        for t in ["extractive", "abstractive", "boolean", "none"]:
            sel = [r["f1"] for r, ex in zip(per, rows) if ex["answer_type"] == t]
            out[f"f1_{t}"] = M.mean(sel); out[f"n_{t}"] = len(sel)
    return out, per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--split", default="test")
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    ap.add_argument("--ctx", nargs="+", default=["none"])
    ap.add_argument("--n", type=int, default=None, help="override number of eval examples")
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--shots", type=int, default=0, help="worked examples from the training split shown before each question")
    a = ap.parse_args()

    from llm import LLM, user_prompt, MAX_NEW
    import torch
    t0 = time.time()
    llm = LLM(a.adapter)
    load_s = time.time() - t0
    os.makedirs(f"{RUNS}/{a.tag}", exist_ok=True)
    for ds in a.datasets:
        rows = sample(load_split(ds, a.split), a.n or N_EVAL[a.split][ds], seed=0)
        corpus = load_corpus(ds)
        ctxs = [resolve(c, ds) for c in a.ctx]
        names = sorted({c.split("@")[0].split(":")[-1] for c in ctxs if c != "none"})
        ret = {r: load_json(f"{INDEX}/ret_{ds}_{a.split}_{r}.json") for r in names}
        if a.shots:
            demo_rows = pick_demos(ds, a.shots)
            ret_tr = {r: load_json(f"{INDEX}/ret_{ds}_train_{r}.json") for r in names}
        for ctx_name, ctx in zip(a.ctx, ctxs):
            # worked examples use the same context setting as the question, with passages from the train retrieval
            demos = [(user_prompt(d, pick_passages(d, corpus, ret_tr, ctx)), d["target"]) for d in demo_rows] if a.shots else None
            prompts = [llm.chat(user_prompt(ex, pick_passages(ex, corpus, ret, ctx)), demos) for ex in rows]
            ntok = [llm.n_tokens(p) for p in prompts]
            torch.cuda.reset_peak_memory_stats()
            t = time.time()
            if ds == "obqa":
                preds = llm.score_mc(prompts, bs=a.bs)
            else:
                preds = llm.generate(prompts, MAX_NEW[ds], bs=a.bs)
            secs = time.time() - t
            m, per = score_rows(ds, rows, preds)
            m.update(dict(tag=a.tag, adapter=a.adapter, ds=ds, split=a.split, ctx=ctx_name, ctx_resolved=ctx, n=len(rows),
                          sec_per_ex=secs / len(rows), prompt_tokens=float(np.mean(ntok)),
                          peak_gb=torch.cuda.max_memory_allocated() / 2**30, load_s=load_s))
            if a.shots:
                m["shots"] = a.shots
            with open(f"{RUNS}/{a.tag}/{ds}_{a.split}_{ctx_name.replace(':', '-').replace('@', '_')}.jsonl", "w", encoding="utf-8") as f:
                for ex, p, s in zip(rows, preds, per):
                    f.write(json.dumps({"id": ex["id"], "pred": p, "answers": ex["answers"][:3], **s}, ensure_ascii=False) + "\n")
            with open(f"{RESULTS}/runs.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(m) + "\n")
            show = {k: round(v, 4) for k, v in m.items() if k in ("acc", "f1", "em", "rougeL", "sec_per_ex", "prompt_tokens", "peak_gb")}
            print(f"[{a.tag}] {ds} {a.split} {ctx_name} ({ctx}): {show}", flush=True)


if __name__ == "__main__":
    main()
