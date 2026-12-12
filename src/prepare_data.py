"""Turn the three raw datasets into one common JSONL format.

Outputs (in DATA_DIR):
  {ds}_corpus.jsonl            passages: pid, corpus, title, text
  {ds}_{train,dev,test}.jsonl  examples: id, dataset, split, question, history,
                               options, answer_idx, answers, answer_type, target,
                               corpus, gold_pids, target_gold_pids
Datasets: obqa (OpenBookQA), qasper (QASPER), md2d (MultiDoc2Dial).
"""
import json, os, re, random, collections
import numpy as np
import pandas as pd

ROOT = os.environ.get("GQA_ROOT", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "work")).replace("\\", "/")   # see common.py
RAW = f"{ROOT}/raw"
DATA_DIR = f"{ROOT}/data"
os.makedirs(DATA_DIR, exist_ok=True)


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"  wrote {len(rows):6d} -> {os.path.basename(path)}")


def lst(x):
    """numpy array / list / None -> python list"""
    if x is None:
        return []
    return list(x)


# ---------------------------------------------------------------- OpenBookQA
def prep_obqa():
    print("OpenBookQA")
    splits = {"train": "train", "dev": "validation", "test": "test"}
    dfs = {k: pd.read_parquet(f"{RAW}/openbookqa/additional__{v}-00000-of-00001.parquet") for k, v in splits.items()}
    facts = sorted(set().union(*[set(d.fact1) for d in dfs.values()]))
    pid_of = {f: f"obqa::{i}" for i, f in enumerate(facts)}
    write_jsonl(f"{DATA_DIR}/obqa_corpus.jsonl",
                [{"pid": pid_of[f], "corpus": "obqa", "title": "", "text": f} for f in facts])
    for k, d in dfs.items():
        rows = []
        for _, r in d.iterrows():
            labels = lst(r.choices["label"]); opts = [str(t) for t in lst(r.choices["text"])]
            ai = labels.index(r.answerKey)
            rows.append(dict(id=f"obqa-{r.id}", dataset="obqa", split=k, question=r.question_stem.strip(),
                             history=[], options=opts, answer_idx=ai, answers=[labels[ai]],
                             answer_type="mc", target=labels[ai], corpus="obqa",
                             gold_pids=[pid_of[r.fact1]], target_gold_pids=[pid_of[r.fact1]]))
        write_jsonl(f"{DATA_DIR}/obqa_{k}.jsonl", rows)


# ---------------------------------------------------------------- QASPER
def qasper_answer(ann):
    if ann["unanswerable"]:
        return "Unanswerable", "none"
    spans = lst(ann["extractive_spans"])
    if len(spans) > 0:
        return ", ".join(spans), "extractive"
    if isinstance(ann["free_form_answer"], str) and ann["free_form_answer"].strip():
        return ann["free_form_answer"].strip(), "abstractive"
    if ann["yes_no"] is not None:
        return ("Yes" if ann["yes_no"] else "No"), "boolean"
    return "", "empty"


def norm_ws(s):
    return re.sub(r"\s+", " ", s).strip()


def prep_qasper():
    print("QASPER")
    corpus, stats = [], collections.Counter()
    for k, v in {"train": "train", "dev": "validation", "test": "test"}.items():
        d = pd.read_parquet(f"{RAW}/qasper/qasper__{v}__0000.parquet")
        rows = []
        for _, paper in d.iterrows():
            pidx, ptext = 0, {}
            def add(title, text):
                nonlocal pidx
                text = norm_ws(text)
                if not text:
                    return None
                pid = f"{paper.id}::p{pidx}"; pidx += 1
                corpus.append({"pid": pid, "corpus": f"qasper:{paper.id}", "title": title, "text": text})
                ptext.setdefault(text, pid)
                return pid
            add("Abstract", paper.abstract)
            ft = paper.full_text
            for sec, paras in zip(lst(ft["section_name"]), lst(ft["paragraphs"])):
                for para in lst(paras):
                    add(str(sec or ""), para)
            caps = {}
            for cap in lst(paper.figures_and_tables["caption"]):
                pid = add("Figure/Table", cap)
                if pid: caps[norm_ws(cap)] = pid

            def ev_to_pid(ev):
                ev = norm_ws(ev)
                if ev.startswith("FLOAT SELECTED:"):
                    c = norm_ws(ev[len("FLOAT SELECTED:"):])
                    if c in caps: return caps[c]
                    for cc, pid in caps.items():
                        if cc.startswith(c[:60]) or c.startswith(cc[:60]): return pid
                    return None
                return ptext.get(ev)

            qas = paper.qas
            for qi, (q, qid, anns) in enumerate(zip(lst(qas["question"]), lst(qas["question_id"]), lst(qas["answers"]))):
                anns = [a for a in lst(anns["answer"])]
                refs, types, union, per_ann = [], [], [], []
                for a in anns:
                    s, t = qasper_answer(a)
                    if not s: continue
                    pids = []
                    for ev in lst(a["evidence"]):
                        stats["evidence"] += 1
                        pid = ev_to_pid(ev)
                        if pid: pids.append(pid); stats["evidence_mapped"] += 1
                    refs.append(s); types.append(t); per_ann.append(sorted(set(pids)))
                    union += pids
                if not refs: continue
                rows.append(dict(id=f"qasper-{qid}", dataset="qasper", split=k, question=q.strip(), history=[],
                                 options=None, answer_idx=None, answers=refs, answer_type=types[0],
                                 target=refs[0], corpus=f"qasper:{paper.id}",
                                 gold_pids=sorted(set(union)), target_gold_pids=per_ann[0]))
        write_jsonl(f"{DATA_DIR}/qasper_{k}.jsonl", rows)
    write_jsonl(f"{DATA_DIR}/qasper_corpus.jsonl", corpus)
    print(f"  evidence strings mapped to passages: {stats['evidence_mapped']}/{stats['evidence']}"
          f" ({stats['evidence_mapped']/max(1,stats['evidence']):.1%})")


# ---------------------------------------------------------------- MultiDoc2Dial
MAX_W, SPLIT_W = 100, 150


def md2d_passages(docs):
    """Merge a document's small sections into ~100-word passages (title kept separately).
    Returns passages and a map doc_id -> list of (start, end, pid) char ranges."""
    out, ranges = [], {}
    for _, row in docs.iterrows():
        text, title = row.doc_text, row.title.split("#")[0].strip()
        secs = collections.OrderedDict()
        for s in lst(row.spans):
            secs.setdefault(s["id_sec"], []).append((s["start_sp"], s["end_sp"]))
        units = []  # (start, end) pieces no longer than SPLIT_W words
        for sps in secs.values():
            a, b = min(x[0] for x in sps), max(x[1] for x in sps)
            if len(text[a:b].split()) <= SPLIT_W:
                units.append((a, b)); continue
            cur = None
            for sa, sb in sorted(sps):
                if cur and len(text[cur[0]:sb].split()) > MAX_W:
                    units.append(cur); cur = None
                cur = (cur[0], sb) if cur else (sa, sb)
            if cur: units.append(cur)
        units.sort()
        chunks, cur = [], None
        for a, b in units:
            if cur and len(text[cur[0]:b].split()) > MAX_W:
                chunks.append(cur); cur = None
            cur = (cur[0], b) if cur else (a, b)
        if cur: chunks.append(cur)
        rr = []
        for i, (a, b) in enumerate(chunks):
            pid = f"md2d::{row.doc_id}::{i}"
            out.append({"pid": pid, "corpus": "md2d", "title": title, "text": norm_ws(text[a:b]), "domain": row.domain})
            rr.append((a, b, pid))
        ranges[row.doc_id] = rr
    return out, ranges


def parse_md2d_question(q):
    cur, _, hist = q.partition("[SEP]")
    turns = []
    for t in [x for x in hist.split("||") if x.strip()]:
        role, _, utt = t.partition(":")
        turns.append({"role": role.strip(), "text": utt.strip()})
    return cur.strip(), turns[::-1]  # chronological order


def prep_md2d():
    print("MultiDoc2Dial")
    docs = pd.read_parquet(f"{RAW}/multidoc2dial/document_domain__train__0000.parquet")
    corpus, ranges = md2d_passages(docs)
    write_jsonl(f"{DATA_DIR}/md2d_corpus.jsonl", corpus)
    wl = np.array([len(p["text"].split()) for p in corpus])
    print(f"  passages: {len(corpus)}  words median {np.median(wl):.0f}  p90 {np.percentile(wl, 90):.0f}  max {wl.max()}")

    def convert(df, split_of):
        rows, miss = collections.defaultdict(list), 0
        for _, r in df.iterrows():
            cur, hist = parse_md2d_question(r.question)
            a = int(r.answers["answer_start"][0]); b = a + len(r.answers["text"][0])
            gold = [pid for (s, e, pid) in ranges[r.title] if s < b and e > a]
            if not gold: miss += 1
            dial = r.id.rsplit("_", 1)[0]
            sp = split_of(dial)
            rows[sp].append(dict(id=f"md2d-{r.id}", dataset="md2d", split=sp, question=cur, history=hist,
                                 options=None, answer_idx=None, answers=[r.utterance.strip()],
                                 answer_type=r.da, target=r.utterance.strip(), corpus="md2d",
                                 gold_pids=gold, target_gold_pids=gold, grounding=r.answers["text"][0].strip(),
                                 domain=r.domain, dialogue=dial))
        return rows, miss

    tr = pd.read_parquet(f"{RAW}/multidoc2dial/multidoc2dial__train__0000.parquet")
    dials = sorted(tr.id.str.rsplit("_", n=1).str[0].unique())
    random.Random(0).shuffle(dials)
    dev_dials = set(dials[: len(dials) // 10])  # 10% of training dialogues -> dev (dialogue-disjoint)
    rows, miss = convert(tr, lambda d: "dev" if d in dev_dials else "train")
    va = pd.read_parquet(f"{RAW}/multidoc2dial/multidoc2dial__validation__0000.parquet")
    rows2, miss2 = convert(va, lambda d: "test")  # official validation = our final test (as in the proposal)
    print(f"  turns without gold passage: {miss + miss2}")
    for k in ["train", "dev"]:
        write_jsonl(f"{DATA_DIR}/md2d_{k}.jsonl", rows[k])
    write_jsonl(f"{DATA_DIR}/md2d_test.jsonl", rows2["test"])


if __name__ == "__main__":
    prep_obqa()
    prep_qasper()
    prep_md2d()
