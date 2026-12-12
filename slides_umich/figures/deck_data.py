"""Collect every number the slide figures use, from the project's own result files and per-question runs.
Re-uses the project's loaders and paired bootstrap (src/analyze_2ds.py, src/stats.py), then checks the
values against the report tables. Usage: python deck_data.py <project_root> <out.json>"""
import ast, json, os, sys
sys.stdout.reconfigure(encoding="utf-8")
PROJ, OUT = sys.argv[1], sys.argv[2]
sys.path.insert(0, os.path.join(PROJ, "src"))
import numpy as np
import analyze_2ds as A                     # module-level code only loads results (main is guarded)
from stats import paired_bootstrap
from abstain import fname, per_item
from common import load_json, load_jsonl, load_split, DATA, INDEX, RESULTS

RET, RAFT, DS, KEY = A.RET, A.RAFT, A.DS, A.KEY
RNG_SEED, NB = 0, 10000


def boot_ci(x):
    x = np.asarray(x, float)
    rng = np.random.default_rng(RNG_SEED)
    m = x[rng.integers(0, len(x), size=(NB, len(x)))].mean(axis=1)
    lo, hi = np.percentile(m, [2.5, 97.5])
    return {"mean": 100 * float(x.mean()), "lo": 100 * float(lo), "hi": 100 * float(hi), "n": int(len(x))}


def pb(a, b):            # b - a, paired, in points
    s = paired_bootstrap(a, b)
    return {"diff": 100 * s["diff"], "lo": 100 * s["lo"], "hi": 100 * s["hi"], "p": s["p"]}


D = {}
# ------------------------------------------------------------------ per-question scores of every system
SYS = {"A": ("base", "none"), "B": ("base", "best@3"), "B2": ("base", "w3best@3"),
       "C": (RET, "none"), "D": (RET, "best@3"), "Dmy": (RET, "w3best@3"),
       "Cp": (RAFT, "none"), "Dp": (RAFT, "best@3"), "Dpmy_greedy": (RAFT, "w3best@3"),
       "gold": (RAFT, "oracle:best@3"), "gold_base": ("base", "oracle:best@3")}
FIN1 = A.FIN1
arr = {}
for ds in DS:
    ids = sorted(A.FINAL[ds])
    arr[ds] = {}
    for k, (tag, ctx) in SYS.items():
        P = A.preds(tag, ds, ctx)
        arr[ds][k] = np.array([P[i][KEY[ds]] for i in ids], float)
    arr[ds]["final"] = np.array([A.FINAL[ds][i] for i in ids], float)
    if ds == "obqa":
        P1 = A.preds(RAFT + "_s1", "obqa", "w3best@3")
        arr[ds]["final_s1"] = np.array([P1[i]["correct"] for i in ids], float)
    else:
        T1 = load_jsonl(fname(RAFT + "_s1", "test", "w3best@3"))
        m1 = dict(zip([r["id"] for r in T1], per_item(T1, FIN1["tau"])))
        arr[ds]["final_s1"] = np.array([m1[i] for i in ids], float)
D["systems"] = {ds: {k: boot_ci(v) for k, v in arr[ds].items()} for ds in DS}
D["vs_final"] = {ds: {k: pb(v, arr[ds]["final"]) for k, v in arr[ds].items() if k != "final"} for ds in DS}
D["steps"] = {ds: {"retrieval (A->B)": pb(arr[ds]["A"], arr[ds]["B"]),
                   "fix1 (B->B2)": pb(arr[ds]["B"], arr[ds]["B2"]),
                   "fix2 (B2->final)": pb(arr[ds]["B2"], arr[ds]["final"]),
                   "fix2 first (B->Dp)": pb(arr[ds]["B"], arr[ds]["Dp"]),
                   "fix1 after (Dp->final)": pb(arr[ds]["Dp"], arr[ds]["final"])} for ds in DS}
C = load_json(f"{RESULTS}/classic_obqa.json")
D["tfidf_lr_obqa"] = 100 * C["lr"]["test_acc"]

# ------------------------------------------------------------------ hit / miss under the standard retriever
hits = {}
for ds in DS:
    name = A.resolve("best@3", ds).split("@")[0]
    rows = {ex["id"]: ex for ex in load_split(ds, "test")}
    ret = load_json(f"{INDEX}/ret_{ds}_test_{name}.json")
    ids = sorted(A.FINAL[ds])
    flag = {}
    for i in ids:
        g = rows[i]["gold_pids"]; g = set(ast.literal_eval(g) if isinstance(g, str) else g)
        if not g:
            continue
        top = {x if isinstance(x, str) else x[0] for x in ret[i][:3]}
        flag[i] = bool(g & top)
    hits[ds] = {}
    for rk, (tag, ctx) in {"base": ("base", "best@3"), "qlora": (RET, "best@3"), "raft": (RAFT, "best@3")}.items():
        P = A.preds(tag, ds, ctx)
        h = [P[i][KEY[ds]] for i in flag if flag[i]]
        mi = [P[i][KEY[ds]] for i in flag if not flag[i]]
        hits[ds][rk] = {"hit": boot_ci(h), "miss": boot_ci(mi)}
D["hits"] = hits

# ------------------------------------------------------------------ QASPER answer types (500-question test sample)
types = ["extractive", "abstractive", "boolean", "none"]
rows = {ex["id"]: ex for ex in load_split("qasper", "test")}
ids = sorted(A.FINAL["qasper"])
D["types"] = {}
for rk, key in {"base_std": "B", "qlora_std": "D", "raft_std": "Dp", "final": "final"}.items():
    v = dict(zip(ids, arr["qasper"][key]))
    D["types"][rk] = {t: boot_ci([v[i] for i in ids if rows[i]["answer_type"] == t]) for t in types}
D["type_counts"] = {t: sum(rows[i]["answer_type"] == t for i in ids) for t in types}
gl = lambda i: bool(set(ast.literal_eval(rows[i]["gold_pids"]) if isinstance(rows[i]["gold_pids"], str) else rows[i]["gold_pids"]))
D["type_with_gold"] = {t: sum(rows[i]["answer_type"] == t and gl(i) for i in ids) for t in types}

# ------------------------------------------------------------------ recall@k (test; same questions for every row)
std = load_json(f"{RESULTS}/recall_test_sample.json")
w3 = load_json(f"{RESULTS}/recall_w3_test.json")
an = load_json(f"{RESULTS}/analysis_2ds.json")
KS = ["R@1", "R@3", "R@5", "R@10", "R@20"]
rk = {}
for ds in DS:
    opt = "+opt" if ds == "obqa" else ""
    rows_ = {nm: std[ds][key + opt] for nm, key in [("BM25", "bm25"), ("MiniLM", "minilm"), ("BGE-small", "bge"),
                                                     ("Hybrid", "hybrid"), ("Hybrid + rerank", "rerank")]}
    rows_["Stage 1: + LLM judge"] = std[ds]["w3-s1"]
    rows_["Stage 2 without LLM judge"] = w3[ds][an["recall_variants"]["s2_no_llm"][ds].replace("w3-", "")]
    rows_["Stage 2: final"] = w3[ds][an["recall_variants"]["s2"][ds].replace("w3-", "")]
    rk[ds] = {nm: [100 * r[k] for k in KS] for nm, r in rows_.items()}
    rk[ds]["_standard"] = {"obqa": "BGE-small", "qasper": "Hybrid + rerank"}[ds]
    rk[ds]["_n"] = std[ds]["_meta"]["with_gold"]
D["recall"] = rk
D["recall_ks"] = [1, 3, 5, 10, 20]
D["mcnemar"] = an["mcnemar"]

# ------------------------------------------------------------------ abstention curves (both seeds) and k curves
ab = load_json(f"{RESULTS}/abstain_2ds_seeds.json")
D["abstain"] = {"taus": ab["taus"], "runs": {}}
for key, nm in [(f"{RAFT}|w3best@3", "seed 0"), (f"{RAFT}_s1|w3best@3", "seed 1")]:
    r = ab["runs"][key]
    D["abstain"]["runs"][nm] = {"tau": r["tau"], "dev_f1": [100 * x for x in r["dev_curve"]],
                                "test_f1": [100 * c[0] for c in r["test_curve"]],
                                "test_abstain": [100 * c[2] for c in r["test_curve"]],
                                "greedy": {k: 100 * v for k, v in r["greedy"].items()},
                                "test": {k: 100 * v for k, v in r["test"].items()},
                                "dev_tau_boot_iqr": r["dev_tau_boot_iqr"], "test_unans_credit": 100 * r["test_unans_credit"],
                                "dev_unans_credit": 100 * r["dev_unans_credit"],
                                "never_abstain_f1": 100 * r["never_abstain_f1"], "oracle_tau_f1": 100 * r["oracle_tau_f1"],
                                "sig_dev_vs_greedy": r["sig_dev_vs_greedy"]}
D["kcurve"] = {ds: {t: {c: A.m(t, ds, c) for c in ["none", "best@1", "best@3", "best@5", "oracle:best@3", "w3best@3"]}
                    for t in ["base", RET, RAFT]} for ds in DS}

# ------------------------------------------------------------------ corpora: words per passage
D["passage_words"] = {}
for ds in DS:
    n = [len(json.loads(l)["text"].split()) for l in open(f"{DATA}/{ds}_corpus.jsonl", encoding="utf-8")]
    n = np.array(n)
    edges = np.unique(np.round(np.logspace(0, np.log10(1000), 41)).astype(int))
    cnt, _ = np.histogram(np.clip(n, 1, 999), bins=edges)
    D["passage_words"][ds] = {"n": int(len(n)), "median": float(np.median(n)), "p10": float(np.percentile(n, 10)),
                              "p90": float(np.percentile(n, 90)), "edges": edges.tolist(), "counts": cnt.tolist(),
                              "pct": {str(q): float(np.percentile(n, q)) for q in (5, 10, 25, 50, 75, 90, 95)}}
D["data_stats"] = load_json(f"{RESULTS}/data_stats.json")
D["summary_2ds"] = load_json(f"{RESULTS}/summary_2ds.json")

# ------------------------------------------------------------------ checks against the report tables
exp = {"obqa": {"A": 78.8, "B": 84.0, "B2": 86.4, "C": 88.2, "D": 90.6, "Dmy": 91.0, "Cp": 87.0, "Dp": 90.8,
                "Dpmy_greedy": 90.8, "final": 90.8, "final_s1": 91.8, "gold": 91.6, "gold_base": 87.2},
       "qasper": {"A": 21.2, "B": 42.6, "B2": 49.3, "C": 25.8, "D": 46.3, "Dmy": 51.8, "Cp": 25.8, "Dp": 48.5,
                  "Dpmy_greedy": 54.0, "final": 53.7, "final_s1": 55.0, "gold": 57.1, "gold_base": 49.5}}
bad = []
for ds in DS:
    for k, v in exp[ds].items():
        got = round(D["systems"][ds][k]["mean"], 1)
        if abs(got - v) > 0.051:
            bad.append((ds, k, got, v))
vf = D["summary_2ds"]["vs_final"]
for ds in DS:
    for k_s, k_m in [("A_base", "A"), ("B_std_rag", "B"), ("B2_base_my_retriever", "B2"), ("D_qlora_std_retriever", "D"),
                     ("gold_passages_raft", "gold")]:
        a, b = vf[k_s][ds]["diff"], round(D["vs_final"][ds][k_m]["diff"], 1)
        if abs(a - b) > 0.051:
            bad.append(("vs_final", ds, k_m, b, a))
tt = {"base_std": [37.7, 27.0, 78.9, 49.0], "raft_std": [42.7, 25.1, 86.8, 75.8], "final": [53.3, 31.8, 87.2, 53.7]}
for rk_, vals in tt.items():
    for t, v in zip(types, vals):
        if abs(round(D["types"][rk_][t]["mean"], 1) - v) > 0.051:
            bad.append(("types", rk_, t, D["types"][rk_][t]["mean"], v))
hx = {"base": (86.6, 77.7, 51.1, 25.1), "qlora": (92.6, 85.8, 49.7, 33.8), "raft": (93.2, 85.1, 54.3, 34.0)}
for r_, (oh, om, qh, qm) in hx.items():
    for ds, h_, m_ in [("obqa", oh, om), ("qasper", qh, qm)]:
        if abs(round(hits[ds][r_]["hit"]["mean"], 1) - h_) > 0.051 or abs(round(hits[ds][r_]["miss"]["mean"], 1) - m_) > 0.051:
            bad.append(("hits", r_, ds))
for ds, med in [("obqa", 9.0), ("qasper", 54.0)]:
    if D["passage_words"][ds]["median"] != med:
        bad.append(("words", ds, D["passage_words"][ds]["median"], med))
# ------------------------------------------------------------------ OpenBookQA best system, mean of its two training
# seeds (per question), against the basic baselines; question-level paired bootstrap (questions are independent)
fm = (arr["obqa"]["final"] + arr["obqa"]["final_s1"]) / 2
D["obqa_best"] = {"mean": boot_ci(fm), "s0": boot_ci(arr["obqa"]["final"]), "s1": boot_ci(arr["obqa"]["final_s1"]),
                  "vs_A": pb(arr["obqa"]["A"], fm), "vs_B": pb(arr["obqa"]["B"], fm)}
# ------------------------------------------------------------------ fix 3: whole-paper reading (QASPER), from
# experiments/whole_paper/final_numbers.py (paper-level cluster bootstrap on the same 500 test questions)
WP = os.path.join(PROJ, "experiments", "whole_paper", "results")
D["wholepaper"] = load_json(f"{WP}/final_numbers.json")
D["wholepaper"]["dev_cv"] = {c: r["dev_cv_mean"] for c, r in load_json(f"{WP}/test/summary.json")["candidates"].items()}
for k_w, k_m in [("A", "A"), ("B", "B"), ("B_mine", "B2"), ("rag_s0", "final"), ("rag_s1", "final_s1"), ("gold", "gold")]:
    if abs(D["wholepaper"]["systems"][k_w]["mean"] - D["systems"]["qasper"][k_m]["mean"]) > 1e-6:
        bad.append(("wholepaper", k_w, D["wholepaper"]["systems"][k_w]["mean"], D["systems"]["qasper"][k_m]["mean"]))
# fix 3's cited evidence and 30 hand-labelled failures (post hoc: experiments/whole_paper/evidence_analysis.py,
# error_sample.py; labels in results/posthoc/error_labels.json)
EV = load_json(f"{WP}/posthoc/evidence.json")
D["evidence"] = {"seed_mean": EV["seed_mean"], "pooled": EV["pooled"],
                 "diff": {nm: [EV[f"seed{k}"]["retrievers_same_questions"][f"reader_minus_{nm}_same_budget"]
                               for k in (0, 1)] for nm in ("standard", "upgraded")},
                 "retrievers": EV["seed_mean_retrievers"],
                 "abstain": {"share": sum(EV[f"seed{k}"]["fused"]["abstained"] for k in (0, 1))
                             / sum(EV[f"seed{k}"]["fused"]["n"] for k in (0, 1)),
                             "precision_any": EV["seed_mean"]["abstain_precision_any"],
                             "recall_all_un": EV["seed_mean"]["abstain_recall_all_un"],
                             "n_all_un": EV["seed0"]["fused"]["n_all_un"]}}
EL = load_json(f"{WP}/posthoc/error_labels.json")
D["errors"] = {"counts": EL["counts"], "n_fail": EL["n_fail_seed0"], "n_labeled": len(EL["labels"]),
               "other_action_ok": EL["fail_where_another_action_scores_ge_0.5"]}
for k in ("hit", "f1_hit"):          # the pooled point and the seed mean differ only by the seeds' sample sizes
    if abs(EV["pooled"]["reader_hit" if k == "hit" else k]["mean"] - EV["seed_mean"][k]) > 0.15:
        bad.append(("evidence pooled vs seed mean", k))
D["_checks_failed"] = bad
json.dump(D, open(OUT, "w", encoding="utf-8"), indent=1)
print("checks failed:", bad if bad else "none")
print("hit counts:", {ds: (hits[ds]["base"]["hit"]["n"], hits[ds]["base"]["miss"]["n"]) for ds in DS})
print("type counts:", D["type_counts"], "with gold:", D["type_with_gold"])
for ds in DS:
    print(ds, {k: f"{v['mean']:.1f} [{v['lo']:.1f}, {v['hi']:.1f}]" for k, v in D["systems"][ds].items()})
    print(ds, "steps", {k: f"{v['diff']:+.1f} [{v['lo']:.1f}, {v['hi']:.1f}] p={v['p']:.4f}" for k, v in D["steps"][ds].items()})
