"""Calibrated abstention for QASPER.

Greedy decoding says "Unanswerable" whenever its first token is the single most likely one, even if most of the
probability mass is on (many different wordings of) a real answer.  Instead, per question we compute
  p_un   = P("Unanswerable" | prompt)            (exact, teacher-forced over its three tokens)
  forced = greedy answer with "Un"/"un" banned as the first token (the best non-abstaining answer)
and answer "Unanswerable" only if p_un >= tau, with tau tuned on the dev split.  Everything except the two
model passes is offline, so the full tau sweep is free.

  python src/abstain.py run --tag qlora_raft --adapter <dir> --ctx none best@3 oracle:best@3
  python src/abstain.py fit                    # choose tau on dev, report test, write results/abstain.json
  python src/abstain.py run --tag T --splits dev --n 1005 --ctx best@3   # whole dev split -> ..._dev1005_...
  python src/abstain.py fit --dev dev1005      # choose tau on the whole dev split -> results/abstain_dev1005.json
"""
import argparse, json, math, os, sys
sys.path.insert(0, os.path.dirname(__file__))
from common import *
import metrics as M
import numpy as np

TAUS = [round(x, 2) for x in np.arange(0.0, 1.0001, 0.02)]


def fname(tag, split, ctx):
    return f"{RUNS}/{tag}/abstain_qasper_{split}_{ctx.replace(':', '-').replace('@', '_')}.jsonl"


def run(a):
    from llm import LLM, user_prompt, MAX_NEW
    from evaluate import resolve, pick_passages, N_EVAL
    llm = LLM(a.adapter)
    UN = llm.tok.encode("Unanswerable", add_special_tokens=False)
    ban = sorted({UN[0], llm.tok.encode("unanswerable", add_special_tokens=False)[0]})
    corpus = load_corpus("qasper")
    os.makedirs(f"{RUNS}/{a.tag}", exist_ok=True)
    for split in a.splits:
        rows = sample(load_split("qasper", split), a.n or N_EVAL[split]["qasper"], seed=0)
        for ctx_name in a.ctx:
            ctx = resolve(ctx_name, "qasper")
            names = sorted({c.split("@")[0].split(":")[-1] for c in [ctx] if c != "none"})
            ret = {r: load_json(f"{INDEX}/ret_qasper_{split}_{r}.json") for r in names}
            prompts = [llm.chat(user_prompt(ex, pick_passages(ex, corpus, ret, ctx))) for ex in rows]
            lp = llm.seq_logprob(prompts, UN, bs=a.bs)
            forced = llm.generate(prompts, MAX_NEW["qasper"], bs=a.bs, ban_first=ban)
            label = split if a.n is None else f"{split}{a.n}"
            with open(fname(a.tag, label, ctx_name), "w", encoding="utf-8") as f:
                for ex, l, y in zip(rows, lp, forced):
                    f.write(json.dumps({
                        "id": ex["id"], "p_un": math.exp(l), "forced": y,
                        "f1_forced": M.max_over_refs(M.token_f1, y, ex["answers"]),
                        "em_forced": M.max_over_refs(M.exact_match, y, ex["answers"]),
                        "f1_un": M.max_over_refs(M.token_f1, "Unanswerable", ex["answers"]),
                        "em_un": M.max_over_refs(M.exact_match, "Unanswerable", ex["answers"]),
                        "type": ex["answer_type"]}, ensure_ascii=False) + "\n")
            print(f"[{a.tag}] {label} {ctx_name}: mean p_un {np.mean(np.exp(lp)):.3f}, "
                  f"never-abstain F1 {np.mean([M.max_over_refs(M.token_f1, y, ex['answers']) for ex, y in zip(rows, forced)]):.4f}",
                  flush=True)


def policy(R, tau):
    use_un = np.array([r["p_un"] >= tau for r in R])
    f1 = np.where(use_un, [r["f1_un"] for r in R], [r["f1_forced"] for r in R])
    em = np.where(use_un, [r["em_un"] for r in R], [r["em_forced"] for r in R])
    return float(f1.mean()), float(em.mean()), float(use_un.mean())


def per_item(R, tau):
    return np.array([r["f1_un"] if r["p_un"] >= tau else r["f1_forced"] for r in R])


def crossfit(T, folds=5, repeats=20, seed=0):
    """Choose tau on 4/5 of the test questions and apply it to the held-out 1/5 (no question's own label ever picks
    its threshold).  Averaged over random partitions.  Returns per-item F1 (mean over repeats), abstain rate, taus."""
    rng = np.random.default_rng(seed)
    n = len(T)
    f1 = np.zeros(n); rate = []; taus = []
    curves = np.array([per_item(T, t) for t in TAUS])          # [len(TAUS), n]
    for _ in range(repeats):
        fold = rng.permutation(n) % folds
        for k in range(folds):
            tr, te = fold != k, fold == k
            t = int(np.argmax(curves[:, tr].mean(1)))
            f1[te] += curves[t, te] / repeats
            taus.append(TAUS[t]); rate.append(float(np.mean([T[i]["p_un"] >= TAUS[t] for i in np.where(te)[0]])))
    return f1, float(np.mean(rate)), taus


def fit(a):
    from stats import paired_bootstrap
    out = {}
    for tag in a.tags:
        for ctx in a.ctx:
            pd, pt = fname(tag, a.dev, ctx), fname(tag, "test", ctx)
            if not (os.path.exists(pd) and os.path.exists(pt)):
                continue
            D, T = load_jsonl(pd), load_jsonl(pt)
            dev_curve = [policy(D, t)[0] for t in TAUS]
            tau = TAUS[int(np.argmax(dev_curve))]
            dcur = np.array([per_item(D, t) for t in TAUS]); rng = np.random.default_rng(0)
            boot_taus = [TAUS[int(np.argmax(dcur[:, rng.integers(0, len(D), len(D))].mean(1)))] for _ in range(1000)]
            f1, em, rate = policy(T, tau)
            g = [r for r in load_jsonl(f"{RUNS}/{tag}/qasper_test_{ctx.replace(':', '-').replace('@', '_')}.jsonl")]
            greedy = {"f1": float(np.mean([r["f1"] for r in g])), "em": float(np.mean([r["em"] for r in g])),
                      "abstain": float(np.mean([r["pred"].lower().startswith("unanswerable") for r in g]))}
            gmap = {r["id"]: r["f1"] for r in g}
            assert all(r["id"] in gmap for r in T), "abstain run and greedy run cover different questions"
            g_items = np.array([gmap[r["id"]] for r in T])
            cv_items, cv_rate, cv_taus = crossfit(T)
            sig_dev = paired_bootstrap(g_items, per_item(T, tau))
            sig_cv = paired_bootstrap(g_items, cv_items)
            out[f"{tag}|{ctx}"] = {"tau": tau, "test": {"f1": f1, "em": em, "abstain": rate}, "greedy": greedy,
                                   "never_abstain_f1": policy(T, 1.01)[0],
                                   "oracle_tau_f1": max(policy(T, t)[0] for t in TAUS),
                                   "crossfit": {"f1": float(cv_items.mean()), "abstain": cv_rate,
                                                "tau_median": float(np.median(cv_taus)),
                                                "tau_iqr": [float(x) for x in np.percentile(cv_taus, [25, 75])]},
                                   "sig_dev_vs_greedy": sig_dev, "sig_crossfit_vs_greedy": sig_cv,
                                   "dev_n": len(D), "dev_tau_boot_iqr": [float(x) for x in np.percentile(boot_taus, [25, 75])],
                                   "dev_unans_credit": policy(D, 0.0)[0], "test_unans_credit": policy(T, 0.0)[0],
                                   "test_curve": [policy(T, t) for t in TAUS], "dev_curve": dev_curve}
            print(f"{tag:12s} {ctx:14s} tau={tau:.2f}  greedy F1 {100*greedy['f1']:.1f} (abstain {greedy['abstain']:.2f})"
                  f"  ->  calibrated F1 {100*f1:.1f} EM {100*em:.1f} (abstain {rate:.2f}, {100*sig_dev['diff']:+.1f} p={sig_dev['p']:.3f});"
                  f"  cross-fit F1 {100*cv_items.mean():.1f} (tau~{np.median(cv_taus):.2f}, abstain {cv_rate:.2f},"
                  f" {100*sig_cv['diff']:+.1f} p={sig_cv['p']:.3f});  never-abstain {100*out[f'{tag}|{ctx}']['never_abstain_f1']:.1f}")
    save_json({"taus": TAUS, "dev": a.dev, "runs": out},
              f"{RESULTS}/{a.out}.json" if a.out else
              f"{RESULTS}/abstain.json" if a.dev == "dev" else f"{RESULTS}/abstain_{a.dev}.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "fit"])
    ap.add_argument("--tag")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--tags", nargs="+", default=["base", "qlora_ret", "qlora_raft"])
    ap.add_argument("--ctx", nargs="+", default=["none", "best@3", "oracle:best@3"])
    ap.add_argument("--splits", nargs="+", default=["dev", "test"])
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--dev", default="dev", help="dev file label used to choose tau in fit (e.g. dev1005)")
    ap.add_argument("--out", default=None, help="results file name for fit, without .json (default: by --dev)")
    a = ap.parse_args()
    run(a) if a.cmd == "run" else fit(a)
