"""Whole-document inference for any multi-annotator dataset, any chat model, and paragraph-deletion conditions.

Same prompt, cap, decoding and records as `infer.py --ctx W --fmt EA` for QASPER; two things are new:
  * --data PATH reads a unified JSONL file, so other datasets use the same code:
      {"id", "dataset", "doc_id", "title", "question",
       "paragraphs":  [{"text": str, "title": section or "Figure/Table" or ""}, ...],       # document order
       "annotations": [{"unanswerable": bool, "answers": [str, ...], "evidence": [0-based paragraph index, ...]}, ...]}
    Every annotator keeps a separate entry; nothing is aggregated here.
  * --base PREDS re-asks the questions a previous run answered, after deleting paragraphs (kept paragraphs keep
    their numbers, nothing is moved into the freed space):
      cited      the paragraphs the base run cited
      ctl_cited  as many paragraphs that are neither cited nor gold, matched on kind (body / caption) and length
      gold       the annotators' evidence paragraphs
      ctl_gold   matched controls for gold

  python -m gqa.infer_doc --data qasper:test_holdout --out OUT --adapter DIR
  python -m gqa.infer_doc --data nq.jsonl --model /path/to/model --noun document --out OUT
  python -m gqa.infer_doc --data qasper:dev --base 'OLD/preds_dev_*.jsonl' --adapter DIR --out OUT
"""
import argparse, glob, json, os, re, time

UNANS = "unanswerable"
CONDS = ("cited", "ctl_cited", "gold", "ctl_gold")


def is_unans(s):
    return re.sub(r"[^a-z]", "", s.lower()) == UNANS


# ---------------------------------------------------------------- data
def load_rows(spec):
    """Rows in the unified format. qasper:dev, qasper:test500 and qasper:test_holdout come from the repo's own files."""
    if not spec.startswith("qasper:"):
        with open(spec, encoding="utf-8") as f:
            return [json.loads(l) for l in f if l.strip()]
    from .common import eval_rows, load_split, paper_of, papers, titles
    part = spec.split(":", 1)[1]
    if part == "dev":
        rows = eval_rows("dev")
    elif part in ("test500", "test_holdout"):
        used = eval_rows("test")
        seen = {ex["id"] for ex in used}
        rows = used if part == "test500" else [ex for ex in load_split("test") if ex["id"] not in seen]
    else:
        raise SystemExit(f"unknown QASPER part: {part}")
    out = []
    for ex in rows:
        d = paper_of(ex)
        ps = papers()[d]
        idx = {p["pid"]: i for i, p in enumerate(ps)}
        gold = sorted(idx[p] for p in ex.get("gold_pids", []) if p in idx)
        # the processed file stores evidence once per question (union over annotators); put it on the answering ones
        ann = [{"unanswerable": is_unans(a), "answers": [] if is_unans(a) else [a],
                "evidence": [] if is_unans(a) else gold} for a in ex["answers"]]
        out.append({"id": ex["id"], "dataset": "qasper", "doc_id": d, "title": titles().get(d, ""),
                    "question": ex["question"], "paragraphs": ps, "annotations": ann})
    return out


def refs(row):
    """Reference strings, one or more per annotator, with abstentions spelled as in QASPER."""
    r = []
    for a in row["annotations"]:
        r += ["Unanswerable"] if a["unanswerable"] else list(a["answers"])
    return r


def gold_idx(row):
    return sorted({i for a in row["annotations"] for i in a.get("evidence", [])})


# ---------------------------------------------------------------- deletion sets
def matched_control(target, avoid, keep, lens, kinds):
    """One paragraph per target: same kind, closest token length, then closest position; None if there are too few."""
    used, out = set(target) | set(avoid), []
    for t in sorted(target, key=lambda i: (-lens[i], i)):
        pool = [i for i in keep if i not in used and kinds[i] == kinds[t]]
        if not pool:
            return None
        c = min(pool, key=lambda i: (abs(lens[i] - lens[t]), abs(i - t), i))
        used.add(c); out.append(c)
    return sorted(out)


def drop_sets(cited, gold, keep, lens, kinds):
    """condition -> paragraph indices to delete. A pair (treatment, control) is present only if both exist."""
    keepset, sets = set(keep), {}
    cited = sorted(set(cited) & keepset)
    gold = sorted(set(gold) & keepset)
    for name, target in (("cited", cited), ("gold", gold)):
        ctl = matched_control(target, set(cited) | set(gold), keep, lens, kinds) if target else None
        if ctl is not None:
            sets[name], sets["ctl_" + name] = target, ctl
    return sets


def doc_view(tok, row, cap, reserve, noun):
    from .prompts import FMT_RULE, PaperView, chat, whole_prompt

    class DocView(PaperView):
        def kept(self, question, fmt):
            """0-based indices of the paragraphs the usual truncation keeps."""
            _, pmap, _ = self.build(question, fmt)
            return sorted(int(v[1:]) - 1 for v in pmap.values())

        def prompt(self, question, fmt, keep, drop=()):
            drop = set(drop)
            lines = [self.lines[i] for i in keep if i not in drop]
            user = whole_prompt(self.title, lines, question, fmt)
            if noun != "paper":                       # only the template's own words, never the document or question
                assert user.startswith("Paper: ") and user.endswith(FMT_RULE[fmt])
                user = (noun.capitalize() + user[len("Paper"):-len(FMT_RULE[fmt])] +
                        FMT_RULE[fmt].replace("the paper", f"the {noun}"))
            return chat(self.tok, user)

    ps = [{"title": "", **p, "pid": f"{row['doc_id']}::p{i}"} for i, p in enumerate(row["paragraphs"])]
    return DocView(tok, row["title"], ps, cap, reserve=reserve)


# ---------------------------------------------------------------- run
def read_jsonl(patterns):
    out = {}
    for pat in patterns:
        for f in sorted(glob.glob(pat)):
            with open(f, encoding="utf-8") as fh:
                for l in fh:
                    if l.strip():
                        r = json.loads(l)
                        out[r["id"]] = r
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default=None, help="model path or hub id (default: GQA_MODEL)")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--noun", default="paper", help="what the prompt calls the text: paper (as trained), document, ...")
    ap.add_argument("--base", nargs="+", default=None, help="base predictions (glob); switches to deletion mode")
    ap.add_argument("--conds", nargs="+", default=list(CONDS), choices=CONDS)
    ap.add_argument("--cap", type=int, default=12000)
    ap.add_argument("--limit", type=int, default=None, help="first N rows only (smoke test)")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.model:
        os.environ["GQA_MODEL"] = a.model             # read when .common is imported
    import torch
    from . import metrics as M
    from .common import env_info, save_json
    from .infer import MAX_NEW
    from .model import Session, load
    from .prompts import ABSTAIN, FORCE_PREFIX, parse

    fmt = "EA"
    si, sn = map(int, a.shard.split("/"))
    os.makedirs(a.out, exist_ok=True)
    kind = "del" if a.base else "preds"
    path = f"{a.out}/{kind}_{si}of{sn}.jsonl"
    done = set()
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            done = {(r["id"], r.get("cond", "base")) for r in map(json.loads, filter(str.strip, f))}
    rows = load_rows(a.data)[:a.limit]
    docs = sorted({r["doc_id"] for r in rows})
    mine = {d for i, d in enumerate(docs) if i % sn == si}
    rows = sorted((r for r in rows if r["doc_id"] in mine), key=lambda r: r["doc_id"])
    base = read_jsonl(a.base) if a.base else None
    if a.base and not base:
        raise SystemExit(f"no base predictions match {a.base}")
    save_json({"args": vars(a), "env": env_info(), "n_rows": len(rows)}, f"{a.out}/config_{kind}_{si}of{sn}.json")

    tok, model = load(a.adapter)
    S = Session(tok, model)
    enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
    abst, prefix = enc(ABSTAIN[fmt]), enc(FORCE_PREFIX[fmt])
    ban = sorted({enc(w)[0] for w in (" none", "none", " None")})
    f1 = lambda p, rs: M.max_over_refs(M.token_f1, p, rs)
    views, t0, n = {}, time.time(), 0

    def ask(prompt):
        S.prefill(enc(prompt))
        g = parse(S.text(S.decode(MAX_NEW[fmt])), fmt)
        lp = S.cont_logprob(abst)
        fo = parse(S.text(S.decode(MAX_NEW[fmt], prefix=prefix, ban=ban)), fmt)
        return {"n_tok": S.L, "greedy": g, "forced": fo, "lp_abstain": lp}

    def jobs(row):
        """(condition, prompt, extra fields) for one question."""
        if row["doc_id"] not in views:
            views.clear()
            views[row["doc_id"]] = doc_view(tok, row, a.cap, MAX_NEW[fmt], a.noun)
        v = views[row["doc_id"]]
        keep, gold, total = v.kept(row["question"], fmt), gold_idx(row), len(v.lines)
        meta = {"n_paras": total, "n_kept": len(keep), "gold_ev": [f"P{i + 1}" for i in gold],
                "gold_in_view": set(gold) <= set(keep)}
        if base is None:
            yield "base", v.prompt(row["question"], fmt, keep), meta
            return
        b = base.get(row["id"])
        # truncated documents are left out: deleting text there is not the only thing missing from the prompt
        if b is None or "error" in b or len(keep) < total:
            return
        cited = [int(p[1:]) - 1 for p in b["greedy"]["evidence"] or []]
        if is_unans(b["greedy"]["answer"]):
            cited = []                                # nothing was answered, so there is no answer to depend on them
        kinds = ["cap" if p.get("title") == "Figure/Table" else "body" for p in v.passages]
        sets = drop_sets(cited, gold, keep, v.lens, kinds)
        for c in a.conds:
            if c in sets:
                yield c, v.prompt(row["question"], fmt, keep, sets[c]), {
                    **meta, "dropped": [f"P{i + 1}" for i in sets[c]], "dropped_tok": sum(v.lens[i] for i in sets[c]),
                    "base_answer": b["greedy"]["answer"], "base_evidence": b["greedy"]["evidence"]}

    with open(path, "a", encoding="utf-8") as fout:
        for k, row in enumerate(rows):
            for cond, prompt, meta in jobs(row):
                if (row["id"], cond) in done:
                    continue
                t1 = time.time()
                rec = {"id": row["id"], "dataset": row["dataset"], "doc_id": row["doc_id"], "cond": cond,
                       "annotations": row["annotations"], **meta}
                for attempt in (0, 1):
                    try:
                        res, err = ask(prompt), None
                        break
                    except torch.OutOfMemoryError:
                        from transformers import DynamicCache
                        S.cache, S.ids, S.L = DynamicCache(), [], 0
                        torch.cuda.empty_cache()
                        res, err = {}, "OOM"
                if err:
                    rec["error"] = err
                else:
                    r = refs(row)
                    rec.update(res, f1_greedy=f1(res["greedy"]["answer"], r), f1_forced=f1(res["forced"]["answer"], r))
                rec["sec"] = round(time.time() - t1, 2)
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n"); fout.flush()
                n += 1
                if n % 20 == 1:
                    print(f"  row {k + 1}/{len(rows)} records {n} {(time.time() - t0) / n:.1f}s/rec "
                          f"peak {torch.cuda.max_memory_allocated() / 2**30:.2f}GB", flush=True)
    save_json({"secs": time.time() - t0, "n": n, "peak_gb": torch.cuda.max_memory_allocated() / 2**30},
              f"{a.out}/done_{kind}_{si}of{sn}.json")


if __name__ == "__main__":
    main()
