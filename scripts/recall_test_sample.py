"""Recall@k of every saved test ranking on ONE question set: the fixed 500-question test sample per dataset
(sample(rows, 500, seed=0), the questions the readers answer and the upgraded retriever was scored on), restricted
to questions with a gold passage.  results/recall_test.json scored the standard retrievers on all QASPER test
questions with a gold passage (1,351), so its rows are not comparable with the upgraded retriever's rows; this
script rescores the saved rankings (INDEX/ret_*_test_*.json) without re-running any model.
Writes results/recall_test_sample.json."""
import math, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from common import INDEX, RESULTS, load_json, load_split, sample, save_json

KS = (1, 3, 5, 10, 20)
METHODS = {
    "obqa": ["bm25", "minilm", "bge", "hybrid", "rerank", "bm25+opt", "minilm+opt", "bge+opt", "hybrid+opt",
             "rerank+opt", "w3-base", "w3-s1", "w3-ce2-first", "w3-llm+ce2+fused2"],
    "qasper": ["bm25", "minilm", "bge", "hybrid", "rerank", "w3-base", "w3-s1", "w3-ce2-first", "w3-llm+ce2"],
}
FINAL = {"obqa": "w3-llm+ce2+fused2", "qasper": "w3-llm+ce2"}      # results/best_retriever_w3.json
STANDARD = {"obqa": "bge+opt", "qasper": "rerank"}                  # chosen on dev (best_retriever.json)


def mcnemar(a, b):
    """Exact two-sided McNemar test on paired hits."""
    n10 = sum(x and not y for x, y in zip(a, b)); n01 = sum(y and not x for x, y in zip(a, b))
    n = n10 + n01
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(n10, n01) + 1)) / 2 ** n)


out = {}
for ds, methods in METHODS.items():
    rows = sample(load_split(ds, "test"), 500, seed=0)
    have = [ex for ex in rows if ex["gold_pids"]]
    hits = {}
    out[ds] = {}
    for m in methods:
        ret = load_json(f"{INDEX}/ret_{ds}_test_{m}.json")
        hits[m] = {k: [any(p in set(ex["gold_pids"]) for p, _ in ret[ex["id"]][:k]) for ex in have] for k in KS}
        out[ds][m] = {f"R@{k}": sum(h) / len(h) for k, h in hits[m].items()}
        out[ds][m]["n"] = len(have)
    for m in methods:
        out[ds][m]["p_R@3_vs_standard"] = mcnemar(hits[STANDARD[ds]][3], hits[m][3])
    out[ds]["_meta"] = {"standard": STANDARD[ds], "final": FINAL[ds], "sample": 500, "with_gold": len(have)}
    print(f"\n{ds}: {len(have)} of {len(rows)} sampled test questions have a gold passage")
    for m in methods:
        r = out[ds][m]
        print(f"  {m:20s} " + "  ".join(f"R@{k}={100 * r[f'R@{k}']:5.1f}" for k in (1, 3, 5)) +
              f"   p(R@3 vs standard)={r['p_R@3_vs_standard']:.3g}")
save_json(out, f"{RESULTS}/recall_test_sample.json")
