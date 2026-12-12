"""Evaluation job: one model, one context setting, one output format, on a QASPER split (optionally one shard).

Per question it records (all from one prefill of the prompt):
  greedy    the model's own output (it may answer "Unanswerable" itself)
  p_abstain P(abstain text | prompt), teacher-forced (src/abstain.py's p_un for format A)
  forced    greedy output that may not abstain at its first decision (src/abstain.py's "forced" for format A)
  type_lp   log P(type) for the four types (format TEA)
  samples   k sampled outputs (temperature 0.7, top-p 0.8, top-k 20: Qwen3's non-thinking defaults)
Scores (token F1, max over annotators) are stored too; thresholds and policies are fitted offline on dev.

  python -m gqa.infer --split dev --ctx W --fmt EA --out OUT [--adapter DIR] [--hints rerank] [--k 8] [--shard 0/3]
"""
import argparse, json, os, sys, time
import torch
from . import metrics as M
from .common import (ADAPTERS, MY_RET, STD_RET, env_info, eval_rows, paper_of, papers, ret_lists, save_json,
                     titles, corpus)
from .model import Session, load
from .prompts import ABSTAIN, FORCE_PREFIX, TYPES, PaperView, chat, parse, rag_prompt

MAX_NEW = {"A": 48, "EA": 96, "TEA": 104}


def f1(pred, refs):
    return M.max_over_refs(M.token_f1, pred, refs)


def ev_f1(pred, gold):
    pred, gold = set(pred or []), set(gold or [])
    if not pred and not gold:
        return 1.0
    if not pred or not gold:
        return 0.0
    tp = len(pred & gold)
    return 0.0 if tp == 0 else 2 * tp / (len(pred) + len(gold))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--ctx", choices=["R", "W", "WH"], required=True)
    ap.add_argument("--fmt", choices=["A", "EA", "TEA"], default="A")
    ap.add_argument("--ret", default=MY_RET, help="retriever for R passages")
    ap.add_argument("--hints", default=STD_RET, help="retriever for WH hints")
    ap.add_argument("--adapter", default=None, help="adapter dir (absolute, or a name under GQA_ADAPTERS)")
    ap.add_argument("--cap", type=int, default=12000, help="prompt token cap for W/WH")
    ap.add_argument("--k", type=int, default=0, help="sampled outputs per question")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--no_forced", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    si, sn = map(int, a.shard.split("/"))
    os.makedirs(a.out, exist_ok=True)
    path = f"{a.out}/preds_{a.split}_{si}of{sn}.jsonl"
    done = set()
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            done = {json.loads(l)["id"] for l in f if l.strip()}
    rows = eval_rows(a.split, a.n)
    plist = sorted({paper_of(ex) for ex in rows})
    mine = {p for i, p in enumerate(plist) if i % sn == si}
    rows = [ex for ex in rows if paper_of(ex) in mine]
    order = sorted(range(len(rows)), key=lambda i: (paper_of(rows[i]), i))     # same paper -> shared cache prefix
    todo = [rows[i] for i in order if rows[i]["id"] not in done]
    adapter = a.adapter if (not a.adapter or os.path.isabs(a.adapter)) else f"{ADAPTERS}/{a.adapter}"
    save_json({"args": vars(a), "adapter_path": adapter, "env": env_info(), "n_rows": len(rows)},
              f"{a.out}/config_{a.split}_{si}of{sn}.json")
    print(f"[infer] {a.ctx}/{a.fmt} {a.split} shard {si}/{sn}: {len(rows)} rows, {len(todo)} to do", flush=True)
    if not todo:
        return

    tok, model = load(adapter)
    S = Session(tok, model)
    enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
    abst = enc(ABSTAIN[a.fmt])
    prefix = enc(FORCE_PREFIX[a.fmt]) if FORCE_PREFIX[a.fmt] else []
    if a.fmt == "A":
        ban = sorted({enc("Unanswerable")[0], enc("unanswerable")[0]})
    else:
        ban = sorted({enc(" none")[0], enc("none")[0], enc(" None")[0]})
    type_ids = {t: enc(" " + t) for t in TYPES}
    rets = ret_lists(a.split, a.ret) if a.ctx == "R" else {}
    hints = ret_lists(a.split, a.hints) if a.ctx == "WH" else {}
    gen = torch.Generator(device=model.device).manual_seed(a.seed)
    views, t0 = {}, time.time()
    torch.cuda.reset_peak_memory_stats()
    def one(ex):
        pid, title = paper_of(ex), titles().get(paper_of(ex), "")
        rec = {"id": ex["id"], "paper": pid, "type": ex["answer_type"], "answers": ex["answers"]}
        if a.ctx == "R":
            ps = [corpus()[p] for p, _ in rets[ex["id"]][:3]]
            prompt, pmap = chat(tok, rag_prompt(ex, ps, title)), {}
            rec.update(n_paras=len(papers()[pid]), n_kept=None)
        else:
            if pid not in views:                  # keep only the current paper's view
                views.clear()
                views[pid] = PaperView(tok, title, papers()[pid], a.cap, reserve=MAX_NEW[a.fmt])
            hp = [p for p, _ in hints.get(ex["id"], [])[:3]] if a.ctx == "WH" else None
            prompt, pmap, m = views[pid].build(ex["question"], a.fmt, hp)
            rec.update(n_paras=len(papers()[pid]), n_kept=m)
        ids = enc(prompt)
        S.prefill(ids)
        rec["n_tok"], rec["reused"] = len(ids), S.reused
        gids = S.decode(MAX_NEW[a.fmt])
        g = parse(S.text(gids), a.fmt)
        rec.update(greedy=g, f1_greedy=f1(g["answer"], ex["answers"]))
        rec["lp_abstain"] = S.cont_logprob(abst)
        if not a.no_forced:
            k = len(prefix)
            if gids[:k] == prefix and (len(gids) == k or gids[k] not in ban):
                # greedy did not abstain at its first decision, so constrained decoding would give the same output
                fo = g; n_skip[0] += 1
            else:
                fo = parse(S.text(S.decode(MAX_NEW[a.fmt], prefix=prefix, ban=ban)), a.fmt)
            rec.update(forced=fo, f1_forced=f1(fo["answer"], ex["answers"]))
        rec["f1_un"] = f1("Unanswerable", ex["answers"])
        if a.fmt == "TEA":
            # log P(type | prompt + "Type:"): extend the prompt by "Type:" (cached prefix reused), score each type,
            # then return to the plain prompt for sampling
            S.prefill(ids + enc("Type:"))
            rec["type_lp"] = {t: S.cont_logprob(type_ids[t]) for t in TYPES}
            S.prefill(ids)
        if a.k:
            rec["samples"] = []
            for _ in range(a.k):
                s = parse(S.text(S.decode(MAX_NEW[a.fmt], sample=True, gen=gen)), a.fmt)
                rec["samples"].append({**s, "f1": f1(s["answer"], ex["answers"])})
        if a.ctx != "R":
            # gold evidence in the full paper's numbering (truncation drops paragraphs from the end, so the kept
            # paragraphs keep their numbers); gold_in_view says whether all of it survived truncation
            full = {p["pid"]: f"P{i}" for i, p in enumerate(papers()[pid], 1)}
            gold = sorted({full[p] for p in ex.get("gold_pids", []) if p in full}, key=lambda s: int(s[1:]))
            rec["gold_ev"] = gold
            rec["gold_in_view"] = all(p in pmap for p in ex.get("gold_pids", []) if p in full)
            rec["ev_f1_greedy"] = ev_f1(g["evidence"], gold) if g["evidence"] is not None else None
        return rec

    n_skip = [0]
    with open(path, "a", encoding="utf-8") as fout:
        for j, ex in enumerate(todo):
            t1 = time.time()
            for attempt in (0, 1):
                try:
                    rec = one(ex)
                    break
                except torch.OutOfMemoryError:
                    # drop the cached paper and retry once; a second failure is recorded, not fatal
                    from transformers import DynamicCache
                    S.cache, S.ids, S.L = DynamicCache(), [], 0
                    torch.cuda.empty_cache()
                    rec = {"id": ex["id"], "paper": paper_of(ex), "type": ex["answer_type"], "answers": ex["answers"],
                           "error": "OOM"}
            rec["sec"] = round(time.time() - t1, 2)
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n"); fout.flush()
            if j % 20 == 0:
                el = time.time() - t0
                print(f"  {j+1}/{len(todo)} {el/(j+1):.1f}s/q tok {rec.get('n_tok')} reused {S.reused} "
                      f"forced_skipped {n_skip[0]} peak {torch.cuda.max_memory_allocated()/2**30:.2f}GB", flush=True)
    save_json({"secs": time.time() - t0, "peak_gb": torch.cuda.max_memory_allocated() / 2**30, "n": len(todo),
               "forced_skipped": n_skip[0]}, f"{a.out}/done_{a.split}_{si}of{sn}.json")


if __name__ == "__main__":
    main()
