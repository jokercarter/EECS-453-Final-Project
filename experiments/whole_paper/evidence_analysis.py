"""Post-hoc analysis of the selected QASPER system (candidate 4) on test: which action it took per question, the
paragraphs its answer cites against the gold evidence, and its abstentions. Nothing here is used for any choice.

For each seed the dev policy is refitted exactly as fuse.py does (same features, same lambda as stored in
results/test/s{k}_c4.json) and applied to test; the per-question F1 must reproduce the stored test_per_item["fused"].

  python evidence_analysis.py            -> results/posthoc/evidence.json
"""
import ast
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fuse as FU  # noqa: E402
PROJ = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(PROJ, "src"))
import analyze_2ds as A  # noqa: E402
from common import load_json, load_split, INDEX, RUNS  # noqa: E402
from bootstrap import cluster_bootstrap  # noqa: E402

R = os.path.join(HERE, "results")
CUR = f"{RUNS}/qlora_raft_2ds"
SEEDS = {0: (["results/s1/ev_w_ea", "results/s1/ev_wh_tea"], ["results/s2/te_w_ea_s0", "results/s2/te_wh_tea_s0"]),
         1: (["results/s2/ev_w_ea_s1", "results/s2/ev_wh_tea_s1"], ["results/s2/te_w_ea_s1", "results/s2/te_wh_tea_s1"])}
READER = {1: "B2", 2: "B4"}


def P(rel):
    return os.path.join(HERE, rel)


def cited(n):
    return list((n.get("forced") or n["greedy"]).get("evidence") or [])


def ev_scores(c, g):
    c, g = set(c), set(g)
    if not c:
        return 0.0, 0.0, 0.0
    tp = len(c & g)
    p, r = tp / len(c), tp / len(g)
    return p, r, (2 * p * r / (p + r) if tp else 0.0)


def seed_run(k):
    stored = json.load(open(os.path.join(R, "test", f"s{k}_c4.json")))
    dev_dirs, test_dirs = SEEDS[k]
    assert [os.path.normpath(P(d)) for d in dev_dirs] == [os.path.normpath(P(d)) for d in stored["new"]]
    news_dev = [FU.load_new(P(d), "dev") for d in dev_dirs]
    ids, keys, X, Y, Pr, papers = FU.build(news_dev, FU.load_cur(CUR, "dev"))
    cols = [0, 1, 2]                                                   # candidate 4: no current-system action
    models = FU.policy_fit(X, Y, stored["best_lambda"], cols)
    news_t = [FU.load_new(P(d), "test") for d in test_dirs]
    tids, tkeys, Xt, Yt, Pt, tpapers = FU.build(news_t, FU.load_cur(CUR, "test"))
    assert tkeys == keys and tids == stored["test_per_item"]["ids"]
    ct = FU.policy_apply(models, Xt, cols)
    f = FU.evaluate(Yt, ct)
    assert np.allclose(f, stored["test_per_item"]["fused"]), "refit does not reproduce the stored test decisions"
    rows = []
    for j, i in enumerate(tids):
        r0 = news_t[0][i]
        gold = list(r0.get("gold_ev") or [])
        a = int(ct[j])
        row = {"id": i, "paper": tpapers[j], "type": r0["type"], "action": ["Unanswerable", "B2", "B4"][a],
               "f1": float(f[j]), "f1_un": float(r0["f1_un"]), "gold": gold, "trunc": r0["n_kept"] < r0["n_paras"],
               "all_un": all(str(x).strip().lower() == "unanswerable" for x in r0["answers"])}
        if a > 0:
            n = news_t[a - 1][i]
            c = cited(n)
            row.update(cited=c, n_cited=len(c))
            if gold:
                p, rc, fe = ev_scores(c, gold)
                row.update(ev_p=p, ev_r=rc, ev_f1=fe, hit=float(bool(set(c) & set(gold))))
        rows.append(row)
    # the two readers alone with their dev threshold (fuse.py tau), for comparison
    alone = {}
    for a, name in READER.items():
        t = FU.tau_fit(Y, Pr[:, a - 1], a)
        abst = Pt[:, a - 1] >= t
        hits, fes, ncs = [], [], []
        for j, i in enumerate(tids):
            n = news_t[a - 1][i]
            gold = list(n.get("gold_ev") or [])
            if not abst[j]:
                c = cited(n)
                ncs.append(len(c))
                if gold:
                    fes.append(ev_scores(c, gold)[2])
                    hits.append(float(bool(set(c) & set(gold))))
        alone[name] = {"tau": t, "f1": 100 * float(FU.tau_apply(Yt, Pt[:, a - 1], a, t).mean()),
                       "abstain": float(abst.mean()), "hit": 100 * float(np.mean(hits)),
                       "ev_f1": 100 * float(np.mean(fes)), "n_cited": float(np.mean(ncs)), "n_scored": len(hits)}
    return rows, alone


def summarize(rows):
    ans = [r for r in rows if r["action"] != "Unanswerable"]
    sc = [r for r in ans if "hit" in r]
    hit = [r for r in sc if r["hit"]]
    miss = [r for r in sc if not r["hit"]]
    ab = [r for r in rows if r["action"] == "Unanswerable"]
    any_un = [r for r in rows if r["f1_un"] > 0]
    all_un = [r for r in rows if r["all_un"]]
    m = lambda xs, k: 100 * float(np.mean([x[k] for x in xs])) if xs else float("nan")
    return {
        "n": len(rows), "answered": len(ans), "abstained": len(ab),
        "evidence_scored": len(sc), "cites_none": sum(r["n_cited"] == 0 for r in ans),
        "n_cited_mean": float(np.mean([r["n_cited"] for r in ans])),
        "hit": m(sc, "hit"), "ev_p": m(sc, "ev_p"), "ev_r": m(sc, "ev_r"), "ev_f1": m(sc, "ev_f1"),
        "f1_hit": m(hit, "f1"), "f1_miss": m(miss, "f1"), "n_hit": len(hit), "n_miss": len(miss),
        "abstain_precision_any": 100 * float(np.mean([r["f1_un"] > 0 for r in ab])),
        "abstain_recall_all_un": 100 * float(np.mean([r["action"] == "Unanswerable" for r in all_un])),
        "abstain_recall_any_un": 100 * float(np.mean([r["action"] == "Unanswerable" for r in any_un])),
        "n_all_un": len(all_un), "n_any_un": len(any_un),
        "action_share": {a: float(np.mean([r["action"] == a for r in rows])) for a in ("Unanswerable", "B2", "B4")},
        "truncated": sum(r["trunc"] for r in rows),
    }


def retriever_hits(rows):
    """Recall of the standard and the upgraded retriever on the same answered questions with gold evidence: top 1,
    top 3, and top n where n is the number of paragraphs the selected answer cites (same budget)."""
    split = {ex["id"]: ex for ex in load_split("qasper", "test")}
    gold = {}
    for i, ex in split.items():
        g = ex["gold_pids"]
        gold[i] = set(ast.literal_eval(g) if isinstance(g, str) else g)
    sc = [r for r in rows if "hit" in r]
    assert all(len(gold[r["id"]]) == len(r["gold"]) for r in sc), "gold evidence differs between files"
    out = {}
    for rname, ctx in [("standard", "best@3"), ("upgraded", "w3best@3")]:
        ret = load_json(f"{INDEX}/ret_qasper_test_{A.resolve(ctx, 'qasper').split('@')[0]}.json")
        top = {r["id"]: [x if isinstance(x, str) else x[0] for x in ret[r["id"]]] for r in sc}
        h = lambda r, k: float(bool(gold[r["id"]] & set(top[r["id"]][:k])))
        for r in sc:                                   # keep per-question hits for the pooled intervals
            r[f"{rname}_n"], r[f"{rname}_3"] = h(r, max(r["n_cited"], 1)), h(r, 3)
        d = np.array([r["hit"] - h(r, max(r["n_cited"], 1)) for r in sc])
        pap = np.array([r["paper"] for r in sc])
        obs, lo, hi, p = cluster_bootstrap(d, [np.flatnonzero(pap == q) for q in sorted(set(pap))])
        out[f"reader_minus_{rname}_same_budget"] = {"diff": 100 * obs, "lo": 100 * lo, "hi": 100 * hi, "p": p,
                                                    "n": len(sc)}
        out[rname] = {"R@1": 100 * float(np.mean([h(r, 1) for r in sc])),
                      "R@3": 100 * float(np.mean([h(r, 3) for r in sc])),
                      "R@n_cited": 100 * float(np.mean([h(r, max(r["n_cited"], 1)) for r in sc]))}
    return out


def main():
    out = {"note": "post hoc; decisions refitted exactly as fuse.py (asserted against results/test/s*_c4.json)"}
    allrows = {}
    for k in SEEDS:
        rows, alone = seed_run(k)
        allrows[k] = rows
        out[f"seed{k}"] = {"fused": summarize(rows), "alone": alone, "retrievers_same_questions": retriever_hits(rows)}
        print("   retrievers on the same questions:", {a: {b: round(c, 3) for b, c in v.items()}
                                                      for a, v in out[f"seed{k}"]["retrievers_same_questions"].items()})
        s = out[f"seed{k}"]["fused"]
        print(f"seed {k}: answered {s['answered']}, cites a gold paragraph {s['hit']:.1f}% (n={s['evidence_scored']}), "
              f"ev P/R/F1 {s['ev_p']:.1f}/{s['ev_r']:.1f}/{s['ev_f1']:.1f}, cited {s['n_cited_mean']:.2f}, "
              f"F1 hit {s['f1_hit']:.1f} (n={s['n_hit']}) vs miss {s['f1_miss']:.1f} (n={s['n_miss']}); "
              f"abstain prec {s['abstain_precision_any']:.1f}, recall all-un {s['abstain_recall_all_un']:.1f} "
              f"(n={s['n_all_un']}), any-un {s['abstain_recall_any_un']:.1f} (n={s['n_any_un']})")
        for nme, v in alone.items():
            print(f"   {nme} alone: F1 {v['f1']:.1f}, abstain {100 * v['abstain']:.1f}%, hit {v['hit']:.1f}, "
                  f"ev F1 {v['ev_f1']:.1f}, cited {v['n_cited']:.2f}")
    keys = ["hit", "ev_p", "ev_r", "ev_f1", "n_cited_mean", "f1_hit", "f1_miss", "abstain_precision_any",
            "abstain_recall_all_un", "abstain_recall_any_un"]
    out["seed_mean"] = {k: float(np.mean([out[f"seed{s}"]["fused"][k] for s in SEEDS])) for k in keys}
    out["seed_mean_alone"] = {nme: {k: float(np.mean([out[f"seed{s}"]["alone"][nme][k] for s in SEEDS]))
                                    for k in ("f1", "abstain", "hit", "ev_f1", "n_cited")} for nme in READER.values()}
    out["seed_mean_retrievers"] = {nm: {k: float(np.mean([out[f"seed{s}"]["retrievers_same_questions"][nm][k]
                                                         for s in SEEDS])) for k in ("R@1", "R@3", "R@n_cited")}
                                   for nm in ("standard", "upgraded")}
    # pooled over both seeds (each seed's answered questions with gold evidence; resampling papers, so a paper's rows
    # from both seeds move together): the seed-averaged rates the slides show, with 95% intervals
    pool = [r for k in SEEDS for r in allrows[k] if "hit" in r]
    pap = np.array([r["paper"] for r in pool])
    groups = [np.flatnonzero(pap == q) for q in sorted(set(pap))]
    def ci(vals, sel=None):
        v = np.array(vals, dtype=float)
        if sel is not None:
            idx = np.flatnonzero(sel)
            v = v[idx]
            pp = pap[idx]
            g = [np.flatnonzero(pp == q) for q in sorted(set(pp))]
        else:
            g = groups
        m, lo, hi, _ = cluster_bootstrap(v, g)
        return {"mean": 100 * m, "lo": 100 * lo, "hi": 100 * hi, "n": int(len(v))}
    hit = np.array([r["hit"] for r in pool])
    out["pooled"] = {"reader_hit": ci(hit),
                     **{f"{nm}_{k}": ci([r[f"{nm}_{k}"] for r in pool]) for nm in ("standard", "upgraded")
                        for k in ("n", "3")},
                     "f1_hit": ci([r["f1"] for r in pool], hit == 1), "f1_miss": ci([r["f1"] for r in pool], hit == 0)}
    print("pooled:", {k: (round(v["mean"], 1), round(v["lo"], 1), round(v["hi"], 1), v["n"])
                      for k, v in out["pooled"].items()})
    out["per_item"] = {str(k): v for k, v in allrows.items()}
    os.makedirs(os.path.join(R, "posthoc"), exist_ok=True)
    json.dump(out, open(os.path.join(R, "posthoc", "evidence.json"), "w"), indent=1)
    print("seed mean:", {k: round(v, 1) for k, v in out["seed_mean"].items()})


if __name__ == "__main__":
    main()
