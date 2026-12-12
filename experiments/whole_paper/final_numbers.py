"""Every QASPER test number the report and the slides use for the final comparison, from the saved per-question
scores (no GPU, no new test decisions).

Systems on the same 500 QASPER test questions (293 papers):
  basic baselines   A  = base Qwen3-4B, no passages;  B = standard RAG (base reader + standard retriever, top 3)
  retrieval system  base reader + my retriever; fixes 1+2 (QLoRA-RAFT reader + my retriever + dev tau), seeds 0 / 1;
                    the same reader given gold passages (ceiling of the passage-based design)
  whole paper       B2 / B4 alone with a dev tau; the selected decision-layer system (candidate 4), seeds 0 / 1
Intervals: 95% paired cluster bootstrap over papers (bootstrap.cluster_bootstrap, 10,000 resamples, seed 0).
Whole-paper numbers are the per-question mean over the two training seeds unless a seed is named.

    python final_numbers.py   ->  results/final_numbers.json
"""
import ast
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(PROJ, "src"))
sys.path.insert(0, HERE)
import analyze_2ds as A                                   # noqa: E402  (module level only loads results)
from abstain import fname, per_item                       # noqa: E402
from common import load_jsonl, load_json, load_split, INDEX  # noqa: E402
from bootstrap import cluster_bootstrap                   # noqa: E402

R = os.path.join(HERE, "results")
NB, SEED = 10000, 0


def per(path, key):
    t = json.load(open(path))["test_per_item"]
    return dict(zip(t["ids"], t[key])), dict(zip(t["ids"], t["papers"]))


def main():
    # ---------------- per-question F1, keyed by question id
    S, papers = {}, None
    for k, (tag, ctx) in {"A": ("base", "none"), "B": ("base", "best@3"), "B_mine": ("base", "w3best@3"),
                          "Dp": (A.RAFT, "best@3"), "gold": (A.RAFT, "oracle:best@3")}.items():
        P = A.preds(tag, "qasper", ctx)
        S[k] = {i: P[i]["f1"] for i in A.FINAL["qasper"]}
    S["rag_s0"] = dict(A.FINAL["qasper"])
    T1 = load_jsonl(fname(A.RAFT + "_s1", "test", "w3best@3"))
    S["rag_s1"] = dict(zip([r["id"] for r in T1], per_item(T1, A.FIN1["tau"])))
    for s in (0, 1):
        f = os.path.join(R, "test", f"s{s}_c4.json")
        S[f"wp_s{s}"], papers = per(f, "fused")
        S[f"b2_s{s}"], _ = per(f, "ev_w_ea_tau" if s == 0 else "ev_w_ea_s1_tau")
        S[f"b4_s{s}"], _ = per(f, "ev_wh_tea_tau" if s == 0 else "ev_wh_tea_s1_tau")
        cur, _ = per(f, "cur_tau")
        assert all(abs(cur[i] - S["rag_s0"][i]) < 1e-9 for i in cur), "fuse.py's current system != final system"
    S["control_router"], _ = per(os.path.join(R, "control_cur2seeds", "fuse_v2.json"), "fused")
    for m in ("wp", "b2", "b4", "rag"):
        S[f"{m}_mean"] = {i: (S[f"{m}_s0"][i] + S[f"{m}_s1"][i]) / 2 for i in S[f"{m}_s0"]}
    ids = sorted(papers)
    for k, v in S.items():
        assert set(v) == set(ids), f"{k} covers different questions"
    by = {}
    for n, i in enumerate(ids):
        by.setdefault(papers[i], []).append(n)
    groups = [np.array(g) for g in by.values()]
    vec = {k: np.array([v[i] for i in ids], float) for k, v in S.items()}

    def ci(x, g=groups):
        m, lo, hi, _ = cluster_bootstrap(x, g, NB, SEED)
        return {"mean": 100 * m, "lo": 100 * lo, "hi": 100 * hi}

    def diff(a, b, g=groups, sel=None):
        x = vec[a] - vec[b] if sel is None else (vec[a] - vec[b])[sel]
        m, lo, hi, p = cluster_bootstrap(x, g, NB, SEED)
        return {"diff": 100 * m, "lo": 100 * lo, "hi": 100 * hi, "p": p}

    out = {"n_questions": len(ids), "n_papers": len(groups), "resamples": NB,
           "systems": {k: ci(v) for k, v in vec.items()}}
    out["vs"] = {f"{a} - {b}": diff(a, b) for a, b in [
        ("wp_mean", "A"), ("wp_mean", "B"), ("wp_mean", "B_mine"), ("wp_mean", "rag_mean"), ("wp_mean", "rag_s0"),
        ("wp_mean", "rag_s1"), ("wp_mean", "gold"), ("wp_mean", "control_router"), ("wp_mean", "b2_mean"),
        ("wp_mean", "b4_mean"), ("wp_s0", "B"), ("wp_s1", "B"), ("b2_mean", "B"), ("b2_mean", "rag_mean"),
        ("b2_mean", "gold"), ("rag_mean", "B"), ("rag_s0", "B"), ("B", "A"), ("B_mine", "B"), ("rag_s0", "B_mine")]}

    # ---------------- where the whole-paper reader gains: retrieval hit / miss, answer type (analysis, not selection)
    rows = {ex["id"]: ex for ex in load_split("qasper", "test")}
    gold = {}
    for i in ids:
        g = rows[i]["gold_pids"]
        gold[i] = set(ast.literal_eval(g) if isinstance(g, str) else g)
    out["subsets"] = {}
    for rname, ctx in [("mine", "w3best@3"), ("standard", "best@3")]:
        ret = load_json(f"{INDEX}/ret_qasper_test_{A.resolve(ctx, 'qasper').split('@')[0]}.json")
        flag = {i: bool(gold[i] & {x if isinstance(x, str) else x[0] for x in ret[i][:3]}) for i in ids if gold[i]}
        for part, want in [("hit", True), ("miss", False)]:
            sel = np.array([i in flag and flag[i] == want for i in ids])
            out["subsets"][f"{rname}_{part}"] = _subset(sel, ids, papers, vec, ci, diff)
    for t in ["extractive", "abstractive", "boolean", "none"]:
        sel = np.array([rows[i]["answer_type"] == t for i in ids])
        out["subsets"][f"type_{t}"] = _subset(sel, ids, papers, vec, ci, diff)
    sel = np.array([not gold[i] for i in ids])
    out["subsets"]["no_gold_passage"] = _subset(sel, ids, papers, vec, ci, diff)
    # decision layer: share of each action on test, per seed
    out["action_share"] = {s: json.load(open(os.path.join(R, "test", f"s{s}_c4.json")))["test"]["action_share"]
                           for s in (0, 1)}
    json.dump(out, open(os.path.join(R, "final_numbers.json"), "w"), indent=1)
    sy = out["systems"]
    for k in ["A", "B", "B_mine", "Dp", "rag_s0", "rag_s1", "rag_mean", "gold", "control_router", "b2_s0", "b2_s1",
              "b4_s0", "b4_s1", "wp_s0", "wp_s1", "wp_mean"]:
        print(f"{k:15s} {sy[k]['mean']:5.1f} [{sy[k]['lo']:.1f}, {sy[k]['hi']:.1f}]")
    for k, v in out["vs"].items():
        print(f"{k:24s} {v['diff']:+5.1f} [{v['lo']:+.1f}, {v['hi']:+.1f}] p={v['p']:.4f}")
    for k, v in out["subsets"].items():
        print(f"{k:18s} n={v['n']:3d} rag {v['rag_mean']['mean']:5.1f}  wp {v['wp_mean']['mean']:5.1f}  "
              f"B {v['B']['mean']:5.1f}  wp-rag {v['wp-rag']['diff']:+5.1f} [{v['wp-rag']['lo']:+.1f}, "
              f"{v['wp-rag']['hi']:+.1f}] p={v['wp-rag']['p']:.3f}")
    print("action share", out["action_share"])


def _subset(sel, ids, papers, vec, ci, diff):
    sub = [n for n in range(len(ids)) if sel[n]]
    by = {}
    for k, n in enumerate(sub):
        by.setdefault(papers[ids[n]], []).append(k)
    g = [np.array(v) for v in by.values()]
    res = {"n": len(sub), "n_papers": len(g)}
    for k in ("B", "rag_mean", "wp_mean", "b2_mean", "gold"):
        res[k] = ci(vec[k][sel], g)
    res["wp-rag"] = diff("wp_mean", "rag_mean", g, sel)
    res["wp-B"] = diff("wp_mean", "B", g, sel)
    return res


if __name__ == "__main__":
    main()
