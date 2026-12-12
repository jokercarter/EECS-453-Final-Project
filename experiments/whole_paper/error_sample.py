"""Draw a fixed random sample of failures (F1 < 0.5) of the selected QASPER system, seed 0, on test, and dump each
with the question, the chosen action, its answer and cited paragraphs, the references, and the gold paragraphs, for
manual labeling (post hoc, used for no choice).
    python error_sample.py   -> results/posthoc/error_sample.md (+ .json with the ids)
"""
import json, os, random, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "kaggle"))
from gqa.common import papers, load_split  # noqa: E402
import fuse as FU  # noqa: E402

R = os.path.join(HERE, "results")
E = json.load(open(os.path.join(R, "posthoc", "evidence.json")))
rows = E["per_item"]["0"]
fails = [r for r in rows if r["f1"] < 0.5]
random.Random(0).shuffle(fails)
pick = fails[:30]
news = [FU.load_new(os.path.join(HERE, d), "test") for d in ("results/s2/te_w_ea_s0", "results/s2/te_wh_tea_s0")]
split = {ex["id"]: ex for ex in load_split("test")}
P = papers()


def para(paper, tag):
    i = int(tag[1:]) - 1
    ps = P[paper]
    if not 0 <= i < len(ps):
        return "(no such paragraph)"
    p = ps[i]
    w = p["text"].split()
    return f"[{tag}] ({p.get('title', '')}) " + " ".join(w[:90]) + (" ..." if len(w) > 90 else "")


out = [f"# {len(pick)} random failures (F1 < 0.5) of fix 3, seed 0, test; {len(fails)} failures of 500\n"]
for k, r in enumerate(pick, 1):
    i = r["id"]
    ex = split[i]
    a = r["action"]
    n = news[0 if a in ("Unanswerable", "B2") else 1][i]
    ans = "Unanswerable" if a == "Unanswerable" else (n.get("forced") or n["greedy"])["answer"]
    c = r.get("cited", [])
    out.append(f"## {k}. {i}  (paper {r['paper']}, type {r['type']}, F1 {r['f1']:.2f}, action {a}, "
               f"truncated {r['trunc']})")
    out.append(f"Q: {ex['question']}")
    out.append(f"Answer: {ans}")
    out.append(f"B2 answer: {(news[0][i].get('forced') or news[0][i]['greedy'])['answer']}  |  "
               f"B4 answer: {(news[1][i].get('forced') or news[1][i]['greedy'])['answer']}")
    out.append(f"References: {n['answers']}")
    out.append(f"Cited: {c}   Gold: {r['gold']}")
    for t in c[:3]:
        out.append("  cited " + para(r["paper"], t))
    for t in [g for g in r["gold"] if g not in c][:2]:
        out.append("  gold  " + para(r["paper"], t))
    out.append("")
open(os.path.join(R, "posthoc", "error_sample.md"), "w", encoding="utf-8").write("\n".join(out))
json.dump({"ids": [r["id"] for r in pick], "n_fail": len(fails)}, open(os.path.join(R, "posthoc", "error_sample.json"), "w"))
print(len(fails), "failures; wrote", len(pick))
