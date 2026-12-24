"""Score the new runs against the paper's existing ones (CPU only), with the paper's statistics:
paired bootstrap over papers, 10,000 resamples. Run from the repository root:
  python score_new.py e1                      # full-evidence oracle vs gold@3 and vs whole-paper B2
  python score_new.py e3 DIR_OF_KAGGLE_OUTPUT # matched RAG reader (R->A, QASPER only) vs B2, both with dev tau
Writes new_results/scores_<exp>.json."""
import json, glob, math, os, sys
import numpy as np
TAUS = [round(x, 2) for x in np.arange(0.0, 1.0001, 0.02)]
WP = "experiments/whole_paper/results"
def kaggle(dirpath, split):
    d = {}
    for f in glob.glob(f"{dirpath}/preds_{split}_*.jsonl"):
        for l in open(f, encoding="utf-8"):
            x = json.loads(l); d[x["id"]] = x
    return d
def tau_policy(dev, test):
    def f(rows, t): return {i: 100 * (x["f1_un"] if math.exp(x["lp_abstain"]) >= t else x.get("f1_forced", x["f1_greedy"])) for i, x in rows.items()}
    t = max(TAUS, key=lambda t: np.mean(list(f(dev, t).values())))
    return t, f(test, t)
paper = {i: x["paper"] for i, x in kaggle(f"{WP}/s2/te_w_ea_s0", "test").items()}
def boot(a, b, B=10000, seed=0):
    ids = sorted(set(a) & set(b)); ps = sorted({paper[i] for i in ids}); k = {p: j for j, p in enumerate(ps)}
    S = np.zeros((2, len(ps))); N = np.zeros(len(ps))
    for i in ids: S[0, k[paper[i]]] += a[i]; S[1, k[paper[i]]] += b[i]; N[k[paper[i]]] += 1
    W = np.random.default_rng(seed).multinomial(len(ps), [1 / len(ps)] * len(ps), size=B).astype(float)
    M = (W @ S.T) / (W @ N)[:, None]; d = np.sort(M[:, 0] - M[:, 1])
    return dict(n=len(ids), a=round(S[0].sum() / N.sum(), 2), b=round(S[1].sum() / N.sum(), 2),
                diff=round(S[0].sum() / N.sum() - S[1].sum() / N.sum(), 2), lo=round(d[int(.025 * B)], 2),
                hi=round(d[int(.975 * B) - 1], 2), p=round(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())), 4))
def run(tag, ctx):
    p = f"work/runs/{tag}/qasper_test_{ctx}.jsonl"
    return {json.loads(l)["id"]: 100 * json.loads(l)["f1"] for l in open(p, encoding="utf-8")} if os.path.exists(p) else None
def b2(seed):
    s = "s1/ev_w_ea" if seed == 0 else "s2/ev_w_ea_s1"; t = "s2/te_w_ea_s0" if seed == 0 else "s2/te_w_ea_s1"
    return tau_policy(kaggle(f"{WP}/{s}", "dev"), kaggle(f"{WP}/{t}", "test"))[1]
out = {}
if sys.argv[1] == "e1":
    greedy_b2 = {i: 100 * x["f1_greedy"] for i, x in kaggle(f"{WP}/s2/te_w_ea_s0", "test").items()}
    for tag in ["base", "qlora_ret_2ds", "qlora_raft_2ds", "qlora_raft_2ds_s1"]:
        g3 = run(tag, "oracle-best_3")
        for suf, ctx in [("", "goldall-best_3"), ("_nocut", "goldall-best_3")]:
            ga = run(tag + suf, ctx)
            if ga is None: continue
            out[f"{tag}{suf}|goldall"] = {"goldall_vs_gold3": boot(ga, g3) if g3 else None,
                                          "B2greedy_vs_goldall": boot(greedy_b2, ga)}
elif sys.argv[1] == "e3":
    D = sys.argv[2]
    for s in (0, 1):
        sfx = "s0" if s == 0 else "s1"
        t, r = tau_policy(kaggle(f"{D}/ev_r_a_{sfx}", "dev"), kaggle(f"{D}/te_r_a_{sfx}", "test"))
        out[f"seed{s}"] = {"tau": t, "B2_vs_matchedRAG": boot(b2(s), r)}
os.makedirs("new_results", exist_ok=True); json.dump(out, open(f"new_results/scores_{sys.argv[1]}.json", "w"), indent=1); print(json.dumps(out, indent=1))
