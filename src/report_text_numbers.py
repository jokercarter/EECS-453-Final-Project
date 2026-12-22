"""Numbers that the report states only in its text (every other number is in a figure or table, see
src/report_figures.py). Reads saved predictions and rankings; writes results/report_text_numbers.json.

  - RQ1: exact McNemar tests on Recall@3 (standard -> stage 1 -> stage 2)
  - RQ2: val-chosen abstention threshold vs greedy decoding; Tuned RAG (seed 0) vs its reader given gold passages
  - RQ2: mean answer length of standard RAG and of the QLoRA-ret reader, and of the reference answers
  - RQ3: WPR minus reader B2 alone; abstention of WPR; val F1 of the decision layers
QASPER intervals resample papers (experiments/whole_paper/bootstrap.cluster_bootstrap, 10,000 resamples, seed 0).

    python src/report_text_numbers.py      (after src/analyze_2ds.py and the scripts in experiments/whole_paper)
"""
import ast, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WP = os.path.join(os.path.dirname(HERE), "experiments", "whole_paper")
sys.path.insert(0, HERE)
sys.path.insert(0, WP)
import analyze_2ds as A                       # module level only loads results (no writes)
from abstain import fname, per_item
from common import load_jsonl, load_json, load_split, save_json, RESULTS, RUNS
from bootstrap import cluster_bootstrap

NB, SEED = 10000, 0
WJ = lambda *p: json.load(open(os.path.join(WP, "results", *p), encoding="utf-8"))
PAPER = dict(zip(*[WJ("test", "s0_c4.json")["test_per_item"][k] for k in ("ids", "papers")]))
OUT = {}


def paired(a, b):
    """Mean of b - a in points with a cluster-bootstrap interval over papers; a, b: dicts id -> score in [0, 1]."""
    ids = sorted(b)
    assert set(a) == set(b) and all(i in PAPER for i in ids)
    by = {}
    for n, i in enumerate(ids):
        by.setdefault(PAPER[i], []).append(n)
    m, lo, hi, p = cluster_bootstrap(np.array([b[i] - a[i] for i in ids], float), [np.array(g) for g in by.values()], NB, SEED)
    return {"diff": 100 * m, "lo": 100 * lo, "hi": 100 * hi, "p": p}


OUT["mcnemar_R@3"] = load_json(f"{RESULTS}/analysis_2ds.json")["mcnemar"]

OUT["val_threshold_minus_greedy_F1"] = {}
for f, key, name in (("abstain_2ds_seeds.json", "qlora_raft_2ds|w3best@3", "Tuned RAG, seed 0"),
                     ("abstain_2ds_seeds.json", "qlora_raft_2ds_s1|w3best@3", "Tuned RAG, seed 1"),
                     ("abstain_2ds_k3.json", "qlora_ret_2ds|best@3", "QLoRA-ret, standard top 3")):
    run = load_json(f"{RESULTS}/{f}")["runs"][key]
    tag, ctx = key.split("|")
    T = load_jsonl(fname(tag, "test", ctx))
    greedy = {r["id"]: r["f1"] for r in load_jsonl(f"{RUNS}/{tag}/qasper_test_{ctx.replace('@', '_')}.jsonl")}
    OUT["val_threshold_minus_greedy_F1"][name] = {
        "tau": run["tau"], **paired(greedy, dict(zip([r["id"] for r in T], map(float, per_item(T, run["tau"])))))}

gold = {i: r[A.KEY["qasper"]] for i, r in A.preds(A.RAFT, "qasper", "oracle:best@3").items()}
OUT["gold_passages_minus_tuned_rag_seed0_F1"] = paired(A.FINAL["qasper"], gold)

words = lambda P: float(np.mean([len(r["pred"].split()) for r in P.values()]))
rows = {ex["id"]: ex for ex in load_split("qasper", "test")}
refs = lambda x: ast.literal_eval(x) if isinstance(x, str) else x
OUT["mean_answer_words"] = {
    "standard RAG (B)": words(A.preds("base", "qasper", "best@3")),
    "QLoRA-ret (D)": words(A.preds(A.RET, "qasper", "best@3")),
    "references": float(np.mean([np.mean([len(a.split()) for a in refs(rows[i]["answers"])]) for i in A.FINAL["qasper"]]))}

OUT["wpr_minus_b2_alone_F1"] = WJ("final_numbers.json")["vs"]["wp_mean - b2_mean"]
fz = [WJ("posthoc", "evidence.json")[f"seed{s}"]["fused"] for s in (0, 1)]
OUT["wpr_abstention"] = {"abstains_pct": 100 * sum(f["abstained"] for f in fz) / sum(f["n"] for f in fz),
                         "per_seed": [{k: v for k, v in f.items() if not isinstance(v, (list, dict))} for f in fz]}
OUT["val_cv_F1"] = {
    "WPR (B2 + B4), mean of 2 seeds": float(np.mean([WJ(f)["dev_cv"]["fused"] for f in
                                                     ("fuse_dev_both_nocur.json", "fuse_dev_s1_both_nocur.json")])),
    "two B2 seeds fused": WJ("posthoc", "same_b2.json")["dev_cv"]["fused"],
    "two B4 seeds fused": WJ("posthoc", "same_b4.json")["dev_cv"]["fused"]}

save_json(OUT, f"{RESULTS}/report_text_numbers.json")
print(json.dumps(OUT, indent=1))
