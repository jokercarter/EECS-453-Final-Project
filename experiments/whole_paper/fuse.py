"""Decision layer (S2): for every question choose one output among
    "Unanswerable" | each new whole-paper reader's answer | the current RAG system's answer
from signals that are available at test time (no gold answer type, no gold evidence). Fitted on dev only.

Per action a model predicts that action's F1 from the features (ridge regression on standardised features, one model
per action); the policy picks the action with the highest prediction. Dev numbers are 5-fold cross-validated with
folds grouped by paper, so a paper's questions never sit in both the fitting and the scored part. Baselines on the
same folds: each system alone with its abstention threshold tau (tau chosen on the fitting folds, src/abstain.py
style), and the per-question oracle (upper bound). The final policy (fit on all of dev, ridge strength chosen by the
dev CV) is applied to test only with --test.

  python fuse.py --new DEV_RUN [DEV_RUN ...] --cur $GQA_ROOT/runs/qlora_raft_2ds
                 [--no_cur] [--test --new_test TEST_RUN [TEST_RUN ...]] [--out f.json]
--new: Kaggle infer output dirs (preds_dev_*), one per reader; --new_test: the same readers' test dirs (default: the
--new dirs). --no_cur drops the current system as an action (its signals stay features: they exist at test time).
"""
import argparse, glob, json, math, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "kaggle"))
from gqa.metrics import token_f1   # noqa: E402

TAUS = [round(x, 2) for x in np.arange(0.0, 1.0001, 0.02)]
LAMBDAS = [0.1, 1.0, 10.0, 100.0]
TYPES = ["yes/no", "extractive", "abstractive", "none"]


def load_new(run, split):
    rows = {}
    for f in sorted(glob.glob(f"{run}/preds_{split}_*of*.jsonl")):
        for l in open(f, encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                if "error" not in r:
                    rows[r["id"]] = r
    return rows


def load_cur(run, split):
    name = "dev1005" if split == "dev" else "test"
    f = f"{run}/abstain_qasper_{name}_w3best_3.jsonl"
    return {r["id"]: r for r in map(json.loads, open(f, encoding="utf-8"))} if os.path.exists(f) else {}


def is_un(s):
    return s.strip().lower().startswith("unanswerable")


def yn(s):
    return float(s.strip().lower().rstrip(".") in ("yes", "no"))


def answer(n):
    return (n.get("forced") or n["greedy"])["answer"]


def features(n, c):
    """Signals of one new reader and the current system for one question; none uses the gold answer or evidence."""
    na = answer(n)
    ca = c["forced"]
    p_n, p_c = math.exp(n["lp_abstain"]), c["p_un"]
    f = {
        "p_abstain_new": p_n, "p_abstain_cur": p_c,
        "logit_new": math.log((p_n + 1e-6) / (1 - p_n + 1e-6)), "logit_cur": math.log((p_c + 1e-6) / (1 - p_c + 1e-6)),
        "greedy_abstained_new": float(is_un(n["greedy"]["answer"])),
        "forced_changed_new": float(n.get("forced") is not None and n["forced"]["answer"] != n["greedy"]["answer"]),
        "agree": token_f1(na, ca) if na and ca else 0.0,
        "len_new": math.log1p(len(na.split())), "len_cur": math.log1p(len(ca.split())),
        "yesno_new": yn(na), "yesno_cur": yn(ca),
        "n_evidence_new": math.log1p(len(n["greedy"].get("evidence") or [])),
        "truncated": float(n.get("n_kept") is not None and n["n_kept"] < n["n_paras"]),
        "log_tokens": math.log(n.get("n_tok") or 1),
    }
    if n.get("type_lp"):
        lp = np.array([n["type_lp"][t] for t in TYPES])
        p = np.exp(lp - lp.max()); p /= p.sum()
        f.update({f"p_type_{t}": float(v) for t, v in zip(TYPES, p)})
    return f


def all_features(news, c, i):
    """One reader: the features above (names unchanged). Several: reader k's features prefixed r{k}_ (the current
    system's own signals kept once), plus the answer agreement of every pair of readers."""
    if len(news) == 1:
        return features(news[0][i], c[i])
    f = {}
    for k, new in enumerate(news):
        for key, v in features(new[i], c[i]).items():
            if key.endswith("_cur") and k > 0:
                continue
            f[key if key.endswith("_cur") else f"r{k}_{key}"] = v
    for k in range(len(news)):
        for m in range(k + 1, len(news)):
            a, b = answer(news[k][i]), answer(news[m][i])
            f[f"agree_r{k}_r{m}"] = token_f1(a, b) if a and b else 0.0
    return f


def build(news, cur):
    """X features; Y[:, 0] F1 of "Unanswerable", Y[:, 1..K] F1 of reader k's forced answer, Y[:, K+1] current system;
    P[:, 0..K-1] P(abstain) of each reader, P[:, K] of the current system."""
    ids = sorted(set(cur).intersection(*[set(n) for n in news]))
    F = [all_features(news, cur, i) for i in ids]
    keys = sorted(F[0])
    X = np.array([[f[k] for k in keys] for f in F])
    Y = np.array([[news[0][i]["f1_un"]] + [n[i].get("f1_forced", n[i]["f1_greedy"]) for n in news]
                  + [cur[i]["f1_forced"]] for i in ids])
    P = np.array([[math.exp(n[i]["lp_abstain"]) for n in news] + [cur[i]["p_un"]] for i in ids])
    papers = [news[0][i]["paper"] for i in ids]
    return ids, keys, X, Y, P, papers


def ridge_fit(X, y, lam):
    mu, sd = X.mean(0), X.std(0) + 1e-8
    Z = np.hstack([(X - mu) / sd, np.ones((len(X), 1))])
    reg = lam * np.eye(Z.shape[1]); reg[-1, -1] = 0.0
    w = np.linalg.solve(Z.T @ Z + reg, Z.T @ y)
    return mu, sd, w


def ridge_pred(m, X):
    mu, sd, w = m
    return np.hstack([(X - mu) / sd, np.ones((len(X), 1))]) @ w


def policy_fit(X, Y, lam, cols):
    return [ridge_fit(X, Y[:, a], lam) for a in cols]


def policy_apply(models, X, cols):
    """Returns the chosen column of Y for every row."""
    S = np.stack([ridge_pred(m, X) for m in models], 1)
    return np.array(cols)[S.argmax(1)]


def tau_fit(Y, p, sys_col):
    """Threshold policy of one system: Unanswerable iff P(abstain) >= tau, else that system's answer."""
    return max(TAUS, key=lambda t: np.where(p >= t, Y[:, 0], Y[:, sys_col]).mean())


def tau_apply(Y, p, sys_col, t):
    return np.where(p >= t, Y[:, 0], Y[:, sys_col])


def folds(papers, k=5, seed=0):
    up = sorted(set(papers))
    rng = np.random.RandomState(seed)
    rng.shuffle(up)
    fold_of = {p: i % k for i, p in enumerate(up)}
    return np.array([fold_of[p] for p in papers])


def evaluate(Y, choice):
    return Y[np.arange(len(Y)), choice]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", nargs="+", required=True, help="Kaggle infer output dir(s) of the new reader(s), dev")
    ap.add_argument("--new_test", nargs="+", default=None, help="the same readers' test dirs (default: --new)")
    ap.add_argument("--cur", required=True, help="current system's run dir (abstain_qasper_*_w3best_3.jsonl)")
    ap.add_argument("--no_cur", action="store_true", help="the current system is not an action (features only)")
    ap.add_argument("--test", action="store_true", help="apply the dev-fitted policy to test (final evaluation only)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    K = len(a.new)
    names = [os.path.basename(os.path.normpath(d)) for d in a.new]
    action_names = ["unanswerable", *names, "cur"]
    cols = list(range(K + 1)) + ([] if a.no_cur else [K + 1])       # Y columns the policy may choose

    ids, keys, X, Y, P, papers = build([load_new(d, "dev") for d in a.new], load_cur(a.cur, "dev"))
    fo = folds(papers)
    res = {"new": a.new, "no_cur": a.no_cur, "actions": [action_names[c] for c in cols], "n_dev": len(ids),
           "features": keys, "dev_cv": {}}
    # dev cross-validation: every policy is fitted on 4 folds and scored on the held-out fold
    base = ["cur_tau", *[f"{n}_tau" for n in names]]
    cv = {name: np.zeros(len(ids)) for name in [*base, *[f"fused_l{l}" for l in LAMBDAS]]}
    for k in range(5):
        tr, te = fo != k, fo == k
        cv["cur_tau"][te] = tau_apply(Y[te], P[te, K], K + 1, tau_fit(Y[tr], P[tr, K], K + 1))
        for j, n in enumerate(names):
            cv[f"{n}_tau"][te] = tau_apply(Y[te], P[te, j], j + 1, tau_fit(Y[tr], P[tr, j], j + 1))
        for lam in LAMBDAS:
            cv[f"fused_l{lam}"][te] = evaluate(Y[te], policy_apply(policy_fit(X[tr], Y[tr], lam, cols), X[te], cols))
    cv["oracle"] = Y[:, cols].max(1)
    for name, v in cv.items():
        res["dev_cv"][name] = 100 * float(v.mean())
    best_lam = max(LAMBDAS, key=lambda l: res["dev_cv"][f"fused_l{l}"])
    res["best_lambda"] = best_lam
    res["dev_cv"]["fused"] = res["dev_cv"][f"fused_l{best_lam}"]
    print(f"dev ({len(ids)} questions, 5-fold CV by paper; actions: {', '.join(res['actions'])}):")
    for name in [*base, f"fused_l{best_lam}", "oracle"]:
        print(f"  {name:22s} F1 {res['dev_cv'][name]:.1f}")

    models = policy_fit(X, Y, best_lam, cols)
    taus = {"cur": tau_fit(Y, P[:, K], K + 1), **{n: tau_fit(Y, P[:, j], j + 1) for j, n in enumerate(names)}}
    choice = policy_apply(models, X, cols)
    res["dev_fit_all"] = {"taus": taus,
                          "action_share": {action_names[c]: float(np.mean(choice == c)) for c in cols},
                          "weights": {action_names[c]: dict(zip(keys + ["bias"], map(float, m[2])))
                                      for c, m in zip(cols, models)}}
    if a.test:
        tdirs = a.new_test or a.new
        assert len(tdirs) == K, "--new_test needs one dir per reader"
        tids, tkeys, Xt, Yt, Pt, tpapers = build([load_new(d, "test") for d in tdirs], load_cur(a.cur, "test"))
        assert tkeys == keys, "test features differ from dev features"
        ct = policy_apply(models, Xt, cols)
        per = {"fused": evaluate(Yt, ct), "cur_tau": tau_apply(Yt, Pt[:, K], K + 1, taus["cur"]),
               **{f"{n}_tau": tau_apply(Yt, Pt[:, j], j + 1, taus[n]) for j, n in enumerate(names)}}
        test = {"new_test": tdirs, "n": len(tids), **{k: 100 * float(v.mean()) for k, v in per.items()},
                "oracle": 100 * float(Yt[:, cols].max(1).mean()),
                "action_share": {action_names[c]: float(np.mean(ct == c)) for c in cols}}
        res["test"] = test
        res["test_per_item"] = {"ids": tids, "papers": tpapers, "oracle": Yt[:, cols].max(1).tolist(),
                                **{k: v.tolist() for k, v in per.items()}}
        print(f"test ({len(tids)}): " + "  ".join(f"{k} {test[k]:.1f}" for k in [*per, "oracle"]))
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
