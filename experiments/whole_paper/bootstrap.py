"""Paired bootstrap on test (final evaluation only): system A vs system B on the same questions.

Resamples papers with replacement (questions of one paper are correlated, so the paper is the unit), recomputes the
mean F1 difference A - B, and reports it with a 95% percentile interval and a two-sided p-value
(2 * share of resamples on the other side of 0, capped at 1). Inputs are fuse.py --test outputs; a system is
FILE:KEY with KEY one of the test_per_item arrays (fused, cur_tau, <reader>_tau, oracle).

  python bootstrap.py A_FILE:KEY B_FILE:KEY [--n 10000] [--seed 0] [--out f.json]
"""
import argparse, json
import numpy as np


def load(spec):
    f, key = spec.rsplit(":", 1)
    t = json.load(open(f))["test_per_item"]
    return dict(zip(t["ids"], t[key])), dict(zip(t["ids"], t["papers"])) if "papers" in t else None


def cluster_bootstrap(d, groups, n=10000, seed=0):
    """d: per-question values (a difference, or one system's scores); groups: index arrays, one per paper.
    Returns the mean, the 95% percentile interval over paper resamples, and the two-sided percentile p-value
    for "mean = 0" (only meaningful when d is a difference)."""
    rng = np.random.RandomState(seed)
    sums = np.array([g.size for g in groups]), np.array([d[g].sum() for g in groups])
    boot = np.empty(n)
    for r in range(n):
        pick = rng.randint(0, len(groups), len(groups))
        boot[r] = sums[1][pick].sum() / sums[0][pick].sum()
    obs = d.mean()
    lo, hi = np.percentile(boot, [2.5, 97.5])
    p = min(1.0, 2 * float(np.mean(boot <= 0) if obs > 0 else np.mean(boot >= 0)))
    return obs, lo, hi, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a"); ap.add_argument("b")
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    x = ap.parse_args()
    (A, pa), (B, pb) = load(x.a), load(x.b)
    papers_of = pa or pb
    assert papers_of is not None, "neither file has paper ids (re-run fuse.py --test)"
    ids = sorted(set(A) & set(B))
    assert len(ids) == len(A) == len(B), f"systems cover different questions ({len(A)}, {len(B)}, common {len(ids)})"
    d = np.array([A[i] - B[i] for i in ids])
    by_paper = {}
    for k, i in enumerate(ids):
        by_paper.setdefault(papers_of[i], []).append(k)
    groups = [np.array(v) for v in by_paper.values()]
    obs, lo, hi, p = cluster_bootstrap(d, groups, x.n, x.seed)
    res = {"a": x.a, "b": x.b, "n_questions": len(ids), "n_papers": len(groups),
           "mean_a": 100 * float(np.mean([A[i] for i in ids])), "mean_b": 100 * float(np.mean([B[i] for i in ids])),
           "diff": 100 * float(obs), "ci95": [100 * float(lo), 100 * float(hi)], "p_two_sided": p,
           "resamples": x.n, "seed": x.seed}
    print(f"A {res['mean_a']:.1f}  B {res['mean_b']:.1f}  A-B {res['diff']:+.1f} "
          f"[{res['ci95'][0]:+.1f}, {res['ci95'][1]:+.1f}]  p={p:.4f}  ({len(ids)} questions, {len(groups)} papers)")
    if x.out:
        json.dump(res, open(x.out, "w"), indent=1)


if __name__ == "__main__":
    main()
