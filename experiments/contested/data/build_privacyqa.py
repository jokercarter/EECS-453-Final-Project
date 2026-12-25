"""PrivacyQA test set -> privacyqa_eval.jsonl, privacyqa_stats.json.

  python build_privacyqa.py --csv policy_test_data.csv --out OUT

The CSV is data/policy_test_data.csv of github.com/AbhilashaRavichander/PrivacyQA_EMNLP. One policy sentence = one
paragraph. A column AnnK that is "None" for a question means that no judgment is published for that expert, so it
gives no entry. The authors removed "unanswerable" votes when they were the minority (arXiv 1911.00841, section 3.2).
"""
import argparse, collections, csv, hashlib, json, os

ANN = [f"Ann{i}" for i in range(1, 7)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    by = collections.OrderedDict()
    with open(a.csv, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            by.setdefault(r["QueryID"], []).append(r)
    rows, texts = [], {}
    for q, rs in by.items():
        rs.sort(key=lambda r: int(r["SentID"].rsplit("_", 1)[1]))
        doc = rs[0]["DocID"]
        rs = [r for r in rs if r["Segment"].strip()]
        text = [" ".join(r["Segment"].split()) for r in rs]
        assert texts.setdefault(doc, text) == text, f"policy text differs between questions: {doc}"
        assert len({r["Query"] for r in rs}) == 1 and len({r["DocID"] for r in rs}) == 1
        ann = []
        for c in ANN:
            v = [r[c] for r in rs]
            assert set(v) <= {"Relevant", "Irrelevant"} or set(v) == {"None"}, (q, c, set(v))
            if v[0] != "None":
                ev = [i for i, x in enumerate(v) if x == "Relevant"]
                ann.append({"unanswerable": not ev, "answers": [" ".join(text[i] for i in ev)] if ev else [], "evidence": ev})
        rows.append({"id": "pqa_" + q.replace(" ", ""), "dataset": "privacyqa", "doc_id": doc.replace(" ", ""),
                     "title": doc.rsplit("_", 1)[0].strip() + " privacy policy", "question": rs[0]["Query"].strip(),
                     "paragraphs": [{"text": t, "title": ""} for t in text], "annotations": ann})
    assert len(rows) == len({r["id"] for r in rows}) == 400 and len(texts) == 8
    c = collections.Counter((len(r["annotations"]), sum(x["unanswerable"] for x in r["annotations"])) for r in rows)
    os.makedirs(a.out, exist_ok=True)
    p = f"{a.out}/privacyqa_eval.jsonl"
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    st = {"questions": len(rows), "documents": len(texts), "contested": sum(v for (n, u), v in c.items() if 0 < u < n),
          "all_answerable": sum(v for (n, u), v in c.items() if u == 0),
          "all_unanswerable": sum(v for (n, u), v in c.items() if u == n),
          "annotators_unanswerable_count": {f"{n}/{u}": v for (n, u), v in sorted(c.items())},
          "words_per_document": {d: sum(len(t.split()) for t in ts) for d, ts in texts.items()},
          "sha256": hashlib.sha256(open(p, "rb").read()).hexdigest()}
    with open(f"{a.out}/privacyqa_stats.json", "w", encoding="utf-8") as f:
        json.dump(st, f, indent=1)
    print(json.dumps(st, indent=1))


if __name__ == "__main__":
    main()
