"""Natural Questions dev (Hugging Face parquet) -> nq_debug.jsonl, nq_eval.jsonl, nq_stats.json (PLAN.md, "Data").

  python build_nq.py --out OUT                 # downloads 7 parquet files (1.3 GB) and the tokenizers, CPU only
  python build_nq.py --out OUT --raw DIR       # parquet files already on disk

The label counts of the whole dev set are printed first, before the slow length check.
Labels and lengths only; no model is run. One annotator = one entry, nothing is merged.
Unanswerable for one annotator = no long answer, no short answer and no yes/no answer.
"""
import argparse, collections, glob, hashlib, json, multiprocessing as mp, os, random, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "..", "whole_paper", "kaggle")]      # package gqa: copied next to this file, or the repo's
REPO = "google-research-datasets/natural_questions"
PANEL = ["Qwen/Qwen3-1.7B", "Qwen/Qwen3-4B", "Qwen/Qwen3-8B", "microsoft/Phi-4-mini-instruct",
         "HuggingFaceTB/SmolLM3-3B", "ibm-granite/granite-3.3-8b-instruct"]
CAP, RESERVE, FMT, NOUN = 12000, 96, "EA", "document"       # RESERVE = MAX_NEW["EA"] in gqa/infer.py
N_EVAL, N_DEBUG, SEED, N_ROWS = 1000, 200, 0, 7830
HEAD = {f"<H{i}>" for i in range(1, 7)}
SEP = {"</Td>": " |", "</Th>": " |", "</Tr>": ";", "</Li>": ";", "</Dd>": ";", "</Dt>": ":"}
QUOTES = {"``": '"', "''": '"'}


def rows_of(x):
    """A `datasets` Sequence of dicts is stored as a dict of lists or as a list of dicts, depending on the version."""
    if isinstance(x, dict):
        k = list(x)
        return [dict(zip(k, v)) for v in zip(*(x[c] for c in k))]
    return list(x or [])


def span_text(T, a, b):
    """Text of tokens a..b-1. Tokens that touch in the HTML are joined without a space."""
    s, end = "", None
    for i in range(a, b):
        tok = T["token"][i]
        if T["is_html"][i]:
            sep = SEP.get(tok)
            if sep and s and s[-1] not in "|;:":
                s += sep
            end = None
            continue
        if s and end != T["start_byte"][i]:
            s += " "
        s += QUOTES.get(tok, tok)
        end = T["end_byte"][i]
    return " ".join(s.split()).strip(" |;")


def paragraphs(T, cands):
    """Top-level candidates in document order, plus any text outside them; headings become the section title.
    Returns (paragraphs, function: token span -> paragraph index or None)."""
    n = len(T["token"])
    tops = sorted((c["start_token"], c["end_token"]) for c in cands if c["top_level"])
    out, where, sec, pos = [], [], "", 0

    def add(a, b):
        t = span_text(T, a, b)
        if t:
            where.append((a, b)); out.append({"text": t, "title": sec})

    def outside(a, b):
        nonlocal sec
        i = start = a
        while i < b:
            if T["is_html"][i] and T["token"][i] in HEAD:
                add(start, i)
                close, j = T["token"][i].replace("<", "</"), i + 1
                while j < b and T["token"][j] != close:
                    j += 1
                sec = span_text(T, i, j) or sec
                i = start = j + 1
            else:
                i += 1
        add(start, b)

    for a, b in tops:
        if a < pos:                       # overlaps the previous one; does not happen in well-formed pages
            continue
        outside(pos, a); add(a, b); pos = b
    outside(pos, n)
    return out, lambda a, b: next((k for k, (s, e) in enumerate(where) if s <= a and b <= e), None)


def yes_no(v):
    return {0: "No", 1: "Yes", "NO": "No", "YES": "Yes"}.get(v)


def convert(r):
    d, T = r["document"], r["document"]["tokens"]
    if not isinstance(T, dict):
        T = {k: [t[k] for t in T] for k in ("token", "is_html", "start_byte", "end_byte")}
    ps, find = paragraphs(T, rows_of(r["long_answer_candidates"]))
    ann, lost = [], 0
    for a in rows_of(r["annotations"]):
        la, yn = a["long_answer"], yes_no(a["yes_no_answer"])
        shorts = [s for s in rows_of(a["short_answers"])]
        has_long = la["start_token"] >= 0 and la["end_token"] > la["start_token"]
        spans = [(s["start_token"], s["end_token"]) for s in shorts]
        if spans:                          # several spans are one list answer, joined as for QASPER
            ans = [", ".join(span_text(T, *s) for s in spans)]
        elif yn:
            ans = [yn]
        else:
            ans = [span_text(T, la["start_token"], la["end_token"])] if has_long else []
        if has_long and not any(ans):      # the short span has no visible text
            ans = [span_text(T, la["start_token"], la["end_token"])]
        ans = [x for x in ans if x]        # empty only if the whole answer has no text, e.g. an image; counted in the stats
        ev = {find(*s) for s in ([(la["start_token"], la["end_token"])] if has_long else spans)}
        lost += None in ev
        ann.append({"unanswerable": not (has_long or spans or yn), "answers": ans, "evidence": sorted(ev - {None})})
    q = r["question"]
    return {"id": f"nq_{r['id']}", "dataset": "nq", "doc_id": hashlib.sha1(d["url"].encode()).hexdigest()[:16],
            "title": d["title"], "question": q["text"] if isinstance(q, dict) else q,
            "paragraphs": ps, "annotations": ann}, lost


_TOK = None


def fits(row):
    """Name of the first tokenizer whose prompt would have to drop a paragraph, or None if all fit."""
    global _TOK
    from gqa.infer_doc import doc_view
    if _TOK is None:
        from transformers import AutoTokenizer
        _TOK = [(m, AutoTokenizer.from_pretrained(m)) for m in PANEL]
    for m, tok in _TOK:
        if len(doc_view(tok, row, CAP, RESERVE, NOUN).kept(row["question"], FMT)) < len(row["paragraphs"]):
            return m
    return None


COLS = ["id", "document.title", "document.url", "document.tokens", "question.text", "long_answer_candidates", "annotations"]


def work(job):
    """Rows first..last-1 of one file. Small batches: a page is a list of thousands of tokens."""
    import pyarrow.parquet as pq
    path, first, last = job
    out, k = [], 0
    for b in pq.ParquetFile(path).iter_batches(batch_size=25, columns=COLS):
        if k + len(b) > first and k < last:
            for i, r in enumerate(b.to_pylist(), k):
                if first <= i < last:
                    row, lost = convert(r)
                    out.append((row, lost, fits(row)))
        k += len(b)
        if k >= last:
            break
    return out


def raw_labels(files):
    """Annotator count and unanswerable count of every question, from the annotation column alone."""
    import pyarrow.parquet as pq
    out = []
    for f in files:
        for r in pq.read_table(f, columns=["annotations"]).to_pylist():
            out.append([a["long_answer"]["start_token"] < 0 and not rows_of(a["short_answers"]) and not yes_no(a["yes_no_answer"])
                        for a in rows_of(r["annotations"])])
    return out


def label_stats(rows):
    if not rows:
        return {"questions": 0}
    c = collections.Counter((len(r["annotations"]), sum(a["unanswerable"] for a in r["annotations"])) for r in rows)
    cont = sum(v for (n, u), v in c.items() if 0 < u < n)
    return {"questions": len(rows), "documents": len({r["doc_id"] for r in rows}),
            "min_annotators": min(n for n, _ in c), "contested": cont, "contested_share": round(cont / len(rows), 4),
            "all_answerable": sum(v for (n, u), v in c.items() if u == 0),
            "all_unanswerable": sum(v for (n, u), v in c.items() if u == n),
            "annotators_unanswerable_count": {f"{n}/{u}": v for (n, u), v in sorted(c.items())}}


def check(rows):
    for r in rows:
        assert r["paragraphs"] and r["question"].strip() and all(p["text"] for p in r["paragraphs"])
        for a in r["annotations"]:
            assert all(0 <= i < len(r["paragraphs"]) for i in a["evidence"])
            assert not a["unanswerable"] or not (a["evidence"] or a["answers"]), r["id"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--raw", default=None)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    import pyarrow.parquet as pq
    rev = None
    if a.raw is None:
        from huggingface_hub import HfApi, snapshot_download
        rev = HfApi().dataset_info(REPO).sha
        a.raw = snapshot_download(REPO, repo_type="dataset", revision=rev, allow_patterns=["default/validation-*.parquet"])
    files = sorted(glob.glob(f"{a.raw}/**/validation-*.parquet", recursive=True))
    u = raw_labels(files)
    c = collections.Counter((len(x), sum(x)) for x in u)
    print(f"NQ dev: {len(u)} questions; annotators per question {dict(collections.Counter(map(len, u)))}; "
          f"contested {sum(v for (n, k), v in c.items() if 0 < k < n)}; "
          f"annotators/unanswerable {dict(sorted(c.items()))}", flush=True)
    jobs = [(f, i, i + 250) for f in files for i in range(0, pq.ParquetFile(f).metadata.num_rows, 250)]
    got = []
    with mp.Pool(a.workers) as pool:
        for k, res in enumerate(pool.imap(work, jobs), 1):
            got += res
            print(f"part {k}/{len(jobs)}: {len(got)} questions", flush=True)
    if len(got) != N_ROWS or len({r["id"] for r, _, _ in got}) != N_ROWS:
        raise SystemExit(f"expected {N_ROWS} distinct questions, got {len(got)}")
    everything = [r for r, _, _ in got]
    ok = sorted((r for r, _, bad in got if bad is None), key=lambda r: r["id"])
    random.Random(SEED).shuffle(ok)                              # uniform, blind to the labels
    ev = ok[:N_EVAL]
    docs = {r["doc_id"] for r in ev}
    dbg = [r for r in ok[N_EVAL:] if r["doc_id"] not in docs][:N_DEBUG]      # no document in both files
    assert len(ev) == N_EVAL and len(dbg) == N_DEBUG
    assert not {r["id"] for r in ev} & {r["id"] for r in dbg} and not docs & {r["doc_id"] for r in dbg}
    check(ev); check(dbg)
    st = {"source": REPO, "revision": rev, "seed": SEED, "cap": CAP, "reserve": RESERVE, "panel": PANEL,
          "dev": label_stats(everything), "fits": label_stats(ok),
          "excluded": label_stats([r for r, _, bad in got if bad]), "eval": label_stats(ev), "debug": label_stats(dbg),
          "excluded_too_long": len(got) - len(ok), "excluded_share": round(1 - len(ok) / len(got), 4),
          "first_tokenizer_over_cap": collections.Counter(b for _, _, b in got if b),
          "answerable_annotations_without_text": sum(not a["unanswerable"] and not a["answers"] for r in ev + dbg for a in r["annotations"]),
          "annotations_with_unmapped_evidence": sum(l for _, l, _ in got)}
    e = st["eval"]
    st["entry_rule_met"] = e["min_annotators"] >= 3 and e["contested"] >= 100
    os.makedirs(a.out, exist_ok=True)
    for name, rows in (("nq_debug", dbg), ("nq_eval", ev)):
        with open(f"{a.out}/{name}.jsonl", "w", encoding="utf-8", newline="\n") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    st["sha256"] = {n: hashlib.sha256(open(f"{a.out}/{n}.jsonl", "rb").read()).hexdigest() for n in ("nq_debug", "nq_eval")}
    with open(f"{a.out}/nq_stats.json", "w", encoding="utf-8") as f:
        json.dump(st, f, indent=1)
    print(json.dumps(st, indent=1))


if __name__ == "__main__":
    main()
