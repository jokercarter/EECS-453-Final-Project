"""Score Kaggle runs locally from their prediction files (all shards), the same way src/abstain.py does.

  python analyze.py RUN_DIR [RUN_DIR ...] [--out results.json]
A run dir holds preds_<split>_<i>of<n>.jsonl. For each run: greedy F1, forced F1 (never abstain), and the
threshold policy (answer "Unanswerable" iff P(abstain) >= tau) with tau chosen on dev and applied to test; F1 by
answer type, abstention rate, evidence F1, truncation. Numbers are percentages.
"""
import argparse, glob, json, math, os, sys
import numpy as np

TAUS = [round(x, 2) for x in np.arange(0.0, 1.0001, 0.02)]
TYPES = ["extractive", "abstractive", "boolean", "none"]


def load(run, split):
    rows = {}
    for f in sorted(glob.glob(f"{run}/preds_{split}_*of*.jsonl")):
        for l in open(f, encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                rows[r["id"]] = r
    return list(rows.values())


def per_item(R, tau):
    return np.array([r["f1_un"] if math.exp(r["lp_abstain"]) >= tau else r.get("f1_forced", r["f1_greedy"]) for r in R])


def summary(R, tau=None):
    g = np.array([r["f1_greedy"] for r in R])
    out = {"n": len(R), "greedy_f1": 100 * g.mean(),
           "greedy_abstain": float(np.mean([r["greedy"]["answer"].lower().startswith("unanswerable") for r in R]))}
    if "f1_forced" in R[0]:
        out["forced_f1"] = 100 * float(np.mean([r["f1_forced"] for r in R]))
    if tau is not None:
        f = per_item(R, tau)
        out.update(tau=tau, policy_f1=100 * f.mean(),
                   policy_abstain=float(np.mean([math.exp(r["lp_abstain"]) >= tau for r in R])))
        for t in TYPES:
            sel = [x for x, r in zip(f, R) if r["type"] == t]
            out[f"policy_f1_{t}"] = 100 * float(np.mean(sel)) if sel else None
    for t in TYPES:
        sel = [r["f1_greedy"] for r in R if r["type"] == t]
        out[f"greedy_f1_{t}"] = 100 * float(np.mean(sel)) if sel else None
        out[f"n_{t}"] = len(sel)
    ev = [r["ev_f1_greedy"] for r in R if r.get("ev_f1_greedy") is not None and r.get("gold_ev")]
    if ev:
        out["evidence_f1"] = 100 * float(np.mean(ev))
    if R[0].get("n_kept") is not None:
        out["truncated_frac"] = float(np.mean([r["n_kept"] < r["n_paras"] for r in R]))
        out["gold_cut_frac"] = float(np.mean([not r.get("gold_in_view", True) for r in R]))
        out["tokens_median"] = float(np.median([r["n_tok"] for r in R]))
    if R[0].get("samples"):
        out["sample_mean_f1"] = 100 * float(np.mean([np.mean([s["f1"] for s in r["samples"]]) for r in R]))
        out["sample_oracle_f1"] = 100 * float(np.mean([max(s["f1"] for s in r["samples"]) for r in R]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    res = {}
    for run in a.runs:
        D, T = load(run, "dev"), load(run, "test")
        entry = {}
        tau = None
        if D:
            curve = [per_item(D, t).mean() for t in TAUS]
            tau = TAUS[int(np.argmax(curve))]
            entry["dev"] = summary(D, tau)
        if T:
            entry["test"] = summary(T, tau)
        res[os.path.basename(run.rstrip("/"))] = entry
        for split in ("dev", "test"):
            if split in entry:
                e = entry[split]
                print(f"{os.path.basename(run):28s} {split:4s} n={e['n']:4d} greedy {e['greedy_f1']:.1f} "
                      f"forced {e.get('forced_f1', float('nan')):.1f} policy {e.get('policy_f1', float('nan')):.1f} "
                      f"(tau {e.get('tau')}, abstain {e.get('policy_abstain', float('nan')):.2f}) "
                      f"ev {e.get('evidence_f1', float('nan')):.1f}")
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
