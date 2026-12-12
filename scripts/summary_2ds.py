"""Numbers for the two-dataset system (2026-12-01): test scores of the final system and every baseline, paired
bootstrap of the final system against each, Recall@3 of the standard vs. the two-dataset retriever (exact McNemar),
and training cost.  Writes results/summary_2ds.json.
Final system = qlora_raft_2ds reader + w3best@3 passages + the "Unanswerable" threshold chosen on 1,005 dev questions."""
import ast, json, os, re, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from abstain import fname, per_item
from common import *
from evaluate import resolve
from stats import paired_bootstrap
from scipy.stats import binomtest

DS = ["obqa", "qasper"]
fit = load_json(f"{RESULTS}/abstain_2ds.json")["runs"]["qlora_raft_2ds|w3best@3"]
tau = fit["tau"]


def items(tag, ds, ctx):
    rows = load_jsonl(f"{RUNS}/{tag}/{ds}_test_{ctx}.jsonl")
    return {r["id"]: r["correct" if ds == "obqa" else "f1"] for r in rows}


final = {"obqa": items("qlora_raft_2ds", "obqa", "w3best_3")}
T = load_jsonl(fname("qlora_raft_2ds", "test", "w3best@3"))
final["qasper"] = dict(zip([r["id"] for r in T], per_item(T, tau)))
cfg = {"A_base": ("base", "none"), "B_std_rag": ("base", "best_3"), "B2_base_my_retriever": ("base", "w3best_3"),
       "C_qlora_no_passages": ("qlora_ret_2ds", "none"), "D_qlora_std_retriever": ("qlora_ret_2ds", "best_3"),
       "D_qlora_my_retriever": ("qlora_ret_2ds", "w3best_3"), "Dp_raft_std_retriever": ("qlora_raft_2ds", "best_3"),
       "Dp_raft_my_retriever_greedy": ("qlora_raft_2ds", "w3best_3"), "gold_passages_raft": ("qlora_raft_2ds", "oracle-best_3")}
out = {"tau": tau, "threshold_vs_greedy": fit["sig_dev_vs_greedy"], "greedy_abstain": fit["greedy"]["abstain"],
       "final_abstain": fit["test"]["abstain"], "scores": {}, "vs_final": {}}
for ds in DS:
    ids = list(final[ds]); f = np.array([final[ds][i] for i in ids])
    out["scores"].setdefault("final", {})[ds] = round(float(f.mean()) * 100, 1)
    for name, (tag, ctx) in cfg.items():
        b = items(tag, ds, ctx); a = np.array([b[i] for i in ids])
        out["scores"].setdefault(name, {})[ds] = round(float(a.mean()) * 100, 1)
        s = paired_bootstrap(a, f)
        out["vs_final"].setdefault(name, {})[ds] = {"diff": round(s["diff"] * 100, 1), "p": s["p"],
                                                    "ci": [round(s["lo"] * 100, 1), round(s["hi"] * 100, 1)]}

# Recall@3 on test questions with gold passages: standard (best) vs. two-dataset retriever
out["recall3"] = {}
for ds in DS:
    rows = [ex for ex in sample(load_split(ds, "test"), 500, seed=0) if ex["gold_pids"]]
    hits = []
    for c in ["best@3", "w3best@3"]:
        name = resolve(c, ds).split("@")[0]
        ret = load_json(f"{INDEX}/ret_{ds}_test_{name}.json")
        h = []
        for ex in rows:
            g = ex["gold_pids"]; g = set(ast.literal_eval(g) if isinstance(g, str) else g)
            h.append(bool(g & {x if isinstance(x, str) else x[0] for x in ret[ex["id"]][:3]}))
        hits.append(h)
    a, b = hits
    n01 = sum((not x) and y for x, y in zip(a, b)); n10 = sum(x and not y for x, y in zip(a, b))
    out["recall3"][ds] = {"standard": round(100 * np.mean(a), 1), "mine": round(100 * np.mean(b), 1),
                          "variant": resolve("w3best@3", ds), "n": len(rows),
                          "p_mcnemar": binomtest(n01, n01 + n10, 0.5).pvalue}

# training cost
out["train"] = {}
for tag in ["qlora_raft_2ds", "qlora_ret_2ds"]:
    d = load_json(f"{RESULTS}/train_{tag}.json")
    out["train"][tag] = {"items": d["n_items"], "minutes": round(d["total_sec"] / 60, 1), "peak_gb": round(d["peak_gb"], 2)}
log = open(f"{RESULTS}/logs/two_ds.log", encoding="utf-8", errors="ignore").read()
out["train"]["retriever_sec"] = {m.group(1) or "ce": int(m.group(2)) for m in
                                 re.finditer(r"\[(?:bi\] (small|base)|ce\]):? ?(\d+)s, saved", log)}
save_json(out, f"{RESULTS}/summary_2ds.json")
print(json.dumps(out, indent=1))
