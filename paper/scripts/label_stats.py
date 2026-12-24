"""Label statistics of QASPER by annotator agreement on answerability. Reads labels only; no model output is scored.

  python label_stats.py --qasper DIR --repo REPO_ROOT --out ../data/label_stats.json
DIR holds qasper-{dev,test}-v0.3.json from the official release (qasper-dataset.s3.us-west-2.amazonaws.com).
The ids of the 500 test questions used in earlier work are read from that work's saved predictions.
"""
import argparse, collections, glob, json, os

# label of a question from (number of "unanswerable" votes, number of annotators); None = question left out
RULES = {
    "any": lambda u, m: u > 0,
    "majority": lambda u, m: 2 * u > m,                                   # ties: answerable
    "lab": lambda u, m: u == m if m <= 3 else u >= m - 1,                 # Buchmann et al. 2024, sec. 4.2.4
    "all": lambda u, m: u == m,
    "filter": lambda u, m: None if 0 < u < m else u == m,                 # AbstentionBench code: unanimous only
}


def vote(a):
    if a["unanswerable"]:
        return 1
    return 0 if a["extractive_spans"] or a["free_form_answer"].strip() or a["yes_no"] is not None else None


def stats(rows):
    votes = [(sum(v), len(v)) for _, _, v in rows]
    multi = [(u, m) for u, m in votes if m >= 2]
    n, un = sum(m for _, m in multi), sum(u for u, _ in multi)
    dis = sum(2 * u * (m - u) / (m - 1) for u, m in multi) / n           # observed disagreement, pairs within question
    exp = 2 * un * (n - un) / (n * (n - 1))                              # expected if votes were shuffled over questions
    out = {"questions": len(rows), "papers": len({p for p, _, _ in rows}),
           "annotators": dict(sorted(collections.Counter(m for _, m in votes).items())), "multi": len(multi),
           "none": sum(u == 0 for u, _ in multi), "contested": sum(0 < u < m for u, m in multi),
           "all": sum(u == m for u, m in multi), "contested_3plus": sum(0 < u < m and m >= 3 for u, m in multi),
           "agreement": round(1 - dis, 4), "alpha": round(1 - dis / exp, 4), "rules": {}}
    for name, f in RULES.items():
        lab = [f(u, m) for u, m in votes]
        kept = [x for x in lab if x is not None]
        out["rules"][name] = {"kept": len(kept), "unanswerable": sum(kept)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qasper", required=True); ap.add_argument("--repo", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = os.path.join(a.repo, "experiments/whole_paper/results")
    ids = lambda pat: [json.loads(l) for f in sorted(glob.glob(os.path.join(res, pat))) for l in open(f, encoding="utf-8")]
    used = {r["id"].removeprefix("qasper-") for r in ids("s2/te_w_ea_s0/preds_test_*.jsonl")}
    assert len(used) == 500
    out = {}
    for split in ("train", "dev", "test"):
        d = json.load(open(os.path.join(a.qasper, f"qasper-{split}-v0.3.json"), encoding="utf-8"))
        rows = [(p, q["question_id"], [v for v in (vote(x["answer"]) for x in q["answers"]) if v is not None])
                for p, paper in d.items() for q in paper["qas"]]
        out[split] = stats(rows)
        if split == "test":
            old, new = [r for r in rows if r[1] in used], [r for r in rows if r[1] not in used]
            out["test_used"], out["test_new"] = stats(old), stats(new)
            seen = {r[0] for r in old}
            out["test_new"]["questions_in_used_papers"] = sum(r[0] in seen for r in new)
    dev = ids("s1/ev_w_ea/preds_dev_*.jsonl")
    out["dev"]["truncated"] = sum(r["n_kept"] < r["n_paras"] for r in dev)
    json.dump(out, open(a.out, "w", encoding="utf-8"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
