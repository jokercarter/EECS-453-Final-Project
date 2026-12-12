"""Robustness check (post hoc, test): score the final systems against ONE reference answer instead of the max over
all references.

Test questions carry more references than dev (2.47 vs 1.76 on average), and QASPER F1 takes the max over them, which
lifts every system on test. This rescoring keeps every decision unchanged (the dev-fitted policy and thresholds of
fuse.py, refitted here deterministically at the saved lambda) and changes only the scoring:
  max  - the official max over references (must reproduce fuse.py exactly; asserted);
  first - the first reference only;
  mean - the mean over references (expected F1 against one random annotator).

    python single_ref.py [--out results/posthoc/single_ref.json]
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fuse  # noqa: E402
from fuse import load_new, load_cur, build, policy_fit, policy_apply, tau_fit, answer, token_f1  # noqa: E402

CUR = os.path.join(os.environ.get("GQA_ROOT", os.path.join(HERE, "..", "..", "work")), "runs", "qlora_raft_2ds")
R = os.path.join(HERE, "results")
SEEDS = {0: (["s1/ev_w_ea", "s1/ev_wh_tea"], ["s2/te_w_ea_s0", "s2/te_wh_tea_s0"]),
         1: (["s2/ev_w_ea_s1", "s2/ev_wh_tea_s1"], ["s2/te_w_ea_s1", "s2/te_wh_tea_s1"])}


def scores(pred, refs):
    f = [token_f1(pred, r) for r in refs]
    return max(f), f[0], float(np.mean(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(R, "posthoc", "single_ref.json"))
    a = ap.parse_args()
    items = {}
    res = {"note": "post hoc robustness check; decisions as in results/test/s{seed}_c4.json, only the scoring changes"}
    cur_s1 = load_new(os.path.join(R, "control_cur2seeds"), "test")          # current system, seed 1
    tau_s1 = json.load(open(os.path.join(R, "control_cur2seeds", "fuse_v2.json")))["dev_fit_all"]["taus"]
    for s, (dev, test) in SEEDS.items():
        saved = json.load(open(os.path.join(R, "test", f"s{s}_c4.json")))
        news_d = [load_new(os.path.join(R, d), "dev") for d in dev]
        ids, keys, X, Y, P, _ = build(news_d, load_cur(CUR, "dev"))
        K, cols = len(dev), list(range(len(dev) + 1))                        # candidate 4: cur not an action
        models = policy_fit(X, Y, saved["best_lambda"], cols)
        taus = [tau_fit(Y, P[:, j], j + 1) for j in range(K)] + [tau_fit(Y, P[:, K], K + 1)]
        news_t, cur_t = [load_new(os.path.join(R, d), "test") for d in test], load_cur(CUR, "test")
        tids, tkeys, Xt, Yt, Pt, _ = build(news_t, cur_t)
        assert tkeys == keys and tids == saved["test_per_item"]["ids"]
        choice = policy_apply(models, Xt, cols)
        texts = lambda i: ["Unanswerable", *[answer(n[i]) for n in news_t], cur_t[i]["forced"]]
        systems = {"fused": choice,
                   **{f"reader{j + 1}_tau": np.where(Pt[:, j] >= taus[j], 0, j + 1) for j in range(K)},
                   "cur_s0_tau": np.where(Pt[:, K] >= taus[K], 0, K + 1)}
        out = {}
        for name, ch in systems.items():
            m = np.array([scores(texts(i)[c], news_t[0][i]["answers"]) for i, c in zip(tids, ch)])
            if name == "fused":
                assert np.allclose(m[:, 0], saved["test_per_item"]["fused"]), "max-scoring does not reproduce fuse.py"
            out[name] = dict(zip(["max", "first", "mean"], (100 * m.mean(0)).tolist()))
            items[(s, name)] = m[:, 2]
        # current system seed 1 with its dev-fitted threshold (negative-control reader)
        ch = [math_un(cur_s1[i], tau_s1["control_cur2seeds"]) for i in tids]
        m = np.array([scores("Unanswerable" if c else answer(cur_s1[i]), news_t[0][i]["answers"])
                      for i, c in zip(tids, ch)])
        out["cur_s1_tau"] = dict(zip(["max", "first", "mean"], (100 * m.mean(0)).tolist()))
        items[(s, "cur_s1_tau")] = m[:, 2]
        base_ids, base_papers = tids, saved["test_per_item"]["papers"]
        res[f"seed{s}"] = out
        print(f"seed {s}: " + "  ".join(f"{k} " + "/".join(f"{v[x]:.1f}" for x in ("max", "first", "mean"))
                                       for k, v in out.items()) + "   (max/first/mean)")
    refs = [len(r["answers"]) for r in load_new(os.path.join(R, SEEDS[0][1][0]), "test").values()]
    res["test_refs_per_question"] = float(np.mean(refs))
    # per-item mean-over-references F1, averaged over seeds, for bootstrap.py (FILE:KEY)
    tpi = {"ids": base_ids, "papers": base_papers,
           "fused": ((items[(0, "fused")] + items[(1, "fused")]) / 2).tolist(),
           "reader1_tau": ((items[(0, "reader1_tau")] + items[(1, "reader1_tau")]) / 2).tolist(),
           "cur_mean_tau": ((items[(0, "cur_s0_tau")] + items[(0, "cur_s1_tau")]) / 2).tolist()}
    # basic baselines (A: base model, no passages; B: standard RAG), rescored the same way from their saved answers
    sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))
    import analyze_2ds as A2                                         # noqa: E402
    refs = {i: r["answers"] for i, r in load_new(os.path.join(R, SEEDS[0][1][0]), "test").items()}
    for name, ctx in [("A", "none"), ("B", "best@3")]:
        P = A2.preds("base", "qasper", ctx)
        m = np.array([scores(P[i]["pred"], refs[i]) for i in base_ids])
        assert np.allclose(m[:, 0], [float(P[i]["f1"]) for i in base_ids], atol=1e-6), f"{name}: max-scoring mismatch"
        res[f"baseline_{name}"] = dict(zip(["max", "first", "mean"], (100 * m.mean(0)).tolist()))
        tpi[name] = m[:, 2].tolist()
        print(f"baseline {name}: " + "/".join(f"{x:.1f}" for x in 100 * m.mean(0)) + "   (max/first/mean)")
    res["test_per_item"] = tpi
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)


def math_un(r, t):
    return float(np.exp(r["lp_abstain"]) >= t)


if __name__ == "__main__":
    main()
