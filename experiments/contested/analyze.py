"""Analyses fixed in PLAN.md. Reads infer_doc.py outputs (or the older infer.py outputs, for checks on old data).

  python analyze.py rules  --sys NAME=GLOB ...                       H1: do label rules change system comparisons?
  python analyze.py track  --sys NAME=GLOB[,GLOB] ...                H2: does P(unanswerable) follow disagreement?
  python analyze.py credit --sys NAME=GLOB@TAU ...                   H3: where does the QASPER abstention gain come from?
  python analyze.py delete --base GLOB [GLOB ...] --del GLOB [...]   H4: do answers depend on the cited paragraphs?
All intervals are 95% percentile intervals over 10,000 resamples of documents.
"""
import argparse, glob, itertools, json, os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "whole_paper", "kaggle"))
from gqa.infer_doc import is_unans  # noqa: E402
from gqa.metrics import max_over_refs, token_f1  # noqa: E402

B = 10000
RULES = {                               # share of annotators who said "unanswerable" -> label (None: question left out)
    "any": lambda u: u > 0,
    "majority": lambda u: u > 0.5,      # ties count as answerable
    "all": lambda u: u == 1,
    "unanimous_only": lambda u: None if 0 < u < 1 else u == 1,
}
MAIN_RULES = ("any", "majority", "all")


SKIP_DOCS = set()                       # --exclude_docs: documents left out of every analysis


def read(pattern):
    out = {}
    for f in sorted(glob.glob(pattern)):
        with open(f, encoding="utf-8") as fh:
            for r in map(json.loads, filter(str.strip, fh)):
                if "error" in r:
                    continue
                if "annotations" not in r:                         # infer.py format
                    r["annotations"] = [{"unanswerable": is_unans(a), "answers": [a]} for a in r["answers"]]
                    r["doc_id"] = r["paper"]
                if r["doc_id"] not in SKIP_DOCS:
                    out[(r["id"], r.get("cond", "base"))] = r
    if not out:
        raise SystemExit(f"no records match {pattern}")
    return out


def share(r):
    return float(np.mean([a["unanswerable"] for a in r["annotations"]]))


def p_un(r):
    return float(np.exp(r["lp_abstain"]))


def common(runs, min_ann=2):
    """Question ids answered by every run and judged by at least min_ann annotators."""
    ids = set.intersection(*[{k[0] for k in r} for r in runs])
    r0 = runs[0]
    return sorted(i for i in ids if len(r0[(i, "base")]["annotations"]) >= min_ann)


class Boot:
    """Document-level resampling; every statistic of one call uses the same draws, so comparisons are paired."""

    def __init__(self, docs, n=B, seed=0):
        u, self.inv = np.unique(np.asarray(docs), return_inverse=True)
        self.k = len(u)
        self.w = np.random.default_rng(seed).multinomial(self.k, np.full(self.k, 1 / self.k), size=n).astype(np.float32)

    def total(self, x):
        """x: (questions, columns) -> resampled column sums, (n, columns)."""
        x = np.asarray(x, np.float32).reshape(len(self.inv), -1)
        s = np.zeros((self.k, x.shape[1]), np.float32)
        np.add.at(s, self.inv, x)
        return self.w @ s


def ci(v, axis=0):
    lo, hi = np.nanpercentile(v, [2.5, 97.5], axis=axis)
    return lo, hi


# ---------------------------------------------------------------- H1
def pair_status(z, y, boot):
    """z: abstained (questions, systems); y: label. Returns F1 per system and -1/0/+1 for each system pair."""
    y = np.asarray(y, bool)[:, None]
    tp, wrong = z & y, z ^ y
    f = lambda a, b: 2 * a / np.maximum(2 * a + b, 1e-9)
    obs = f(tp.sum(0), wrong.sum(0))
    bt = f(boot.total(tp), boot.total(wrong))
    st = {}
    for i, j in itertools.combinations(range(z.shape[1]), 2):
        lo, hi = ci(bt[:, i] - bt[:, j])
        st[i, j] = 1 if lo > 0 else -1 if hi < 0 else 0
    return obs, st


def changed(statuses):
    pairs = statuses[0].keys()
    any_change = np.mean([len({s[p] for s in statuses}) > 1 for p in pairs])
    reversal = np.mean([{1, -1} <= {s[p] for s in statuses} for p in pairs])
    return float(any_change), float(reversal)


def rules(systems, ref_draws=50):
    names, runs = list(systems), [read(g) for g in systems.values()]
    ids = common(runs)
    r0 = [runs[0][(i, "base")] for i in ids]
    u, docs = np.array([share(r) for r in r0]), [r["doc_id"] for r in r0]
    z = np.array([[is_unans(run[(i, "base")]["greedy"]["answer"]) for run in runs] for i in ids])
    res = {"n": len(ids), "docs": len(set(docs)), "contested": int(((u > 0) & (u < 1)).sum()),
           "all_unanswerable": int((u == 1).sum()), "systems": names,
           "abstention_rate": dict(zip(names, z.mean(0).round(4).tolist())), "f1": {}}
    boot, st = Boot(docs), {}
    for name, rule in RULES.items():
        lab = [rule(x) for x in u]
        keep = np.array([l is not None for l in lab])
        b = boot if keep.all() else Boot(np.array(docs)[keep])
        obs, st[name] = pair_status(z[keep], [l for l in lab if l is not None], b)
        res["f1"][name] = dict(zip(names, obs.round(4).tolist()))
    soft = np.where(z, u[:, None], 1 - u[:, None]).mean(0)       # credit = share of annotators who agree
    res["soft_accuracy"] = dict(zip(names, soft.round(4).tolist()))
    res["pairs_changed"], res["pairs_reversed"] = changed([st[r] for r in MAIN_RULES])
    # reference, not a criterion: the same two label changes made to randomly chosen unanimous questions instead
    rng, small, ref = np.random.default_rng(1), Boot(docs, 1000), []
    una, maj = np.flatnonzero((u == 0) | (u == 1)), u > 0.5
    n_any, n_all = int(((u > 0) & ~maj).sum()), int((maj & (u < 1)).sum())
    if n_any + n_all <= len(una):
        for _ in range(ref_draws):
            pick, labs = rng.permutation(una), [maj]
            for chosen in (pick[:n_any], pick[n_any:n_any + n_all]):
                l = maj.copy(); l[chosen] = ~l[chosen]; labs.append(l)
            ref.append(changed([pair_status(z, l, small)[1] for l in labs])[0])
        res["pairs_changed_random_reference"] = [float(np.mean(ref)), *map(float, np.percentile(ref, [2.5, 97.5]))]
    return res


# ---------------------------------------------------------------- H2
def track(systems):
    out = {}
    for name, globs in systems.items():
        runs = [read(g) for g in globs.split(",")]               # several seeds of one system: average P
        ids = common(runs)
        r0 = [runs[0][(i, "base")] for i in ids]
        u = np.array([share(r) for r in r0])
        p = np.mean([[p_un(run[(i, "base")]) for i in ids] for run in runs], 0)
        docs = np.array([r["doc_id"] for r in r0])
        groups = {"none": u == 0, "contested": (u > 0) & (u < 1), "all": u == 1}
        b = Boot(docs)
        m = {g: b.total(p * k)[:, 0] / np.maximum(b.total(k)[:, 0], 1e-9) for g, k in groups.items()}
        d = {"n": {g: int(k.sum()) for g, k in groups.items()}, "mean": {g: float(p[k].mean()) for g, k in groups.items()},
             "contested_minus_none": list(map(float, ci(m["contested"] - m["none"]))),
             "all_minus_contested": list(map(float, ci(m["all"] - m["contested"])))}
        k = groups["contested"] & (np.array([len(r["annotations"]) for r in r0]) >= 3)
        if k.sum() >= 50 and len(set(u[k])) > 1:                 # graded: does P rise with the share, among contested only?
            from scipy.stats import rankdata, spearmanr
            x, y, dk = rankdata(u[k]), rankdata(p[k]), docs[k]
            bb = Boot(dk)
            s = bb.total(np.c_[np.ones_like(x), x, y, x * x, y * y, x * y])
            n, sx, sy, sxx, syy, sxy = s.T.astype(float)
            rho = (n * sxy - sx * sy) / np.sqrt(np.maximum((n * sxx - sx**2) * (n * syy - sy**2), 1e-9))
            d["spearman_within_contested"] = [float(spearmanr(u[k], p[k])[0]), *map(float, ci(rho)), int(k.sum())]
        d["two_state"] = two_state(p, groups, b)
        out[name] = d
    return out


def two_state(p, groups, boot, lo=0.2, hi=0.8):
    """Secondary, no pass mark (PLAN.md, deviation 6). If every question were simply answerable or not and annotators
    only erred at random, contested questions would be a mix of the two unanimous groups. The mix with the same mean
    P(un) predicts how many contested questions have P(un) in [lo, hi]; "excess" = observed - predicted."""
    mid = (p >= lo) & (p <= hi)
    cols = np.c_[[x * groups[g] for g in ("none", "contested", "all") for x in (np.ones_like(p), p, mid)]].T

    def stat(t):
        n, m, q = (np.stack([t[..., 3 * k + j] for k in range(3)], -1) for j in range(3))
        n = np.maximum(n, 1e-9)
        m, q = m / n, q / n
        gap = m[..., 2] - m[..., 0]
        w = np.clip((m[..., 1] - m[..., 0]) / np.where(gap == 0, 1e-9, gap), 0, 1)
        return q, (1 - w) * q[..., 0] + w * q[..., 2], w

    q, exp, w = stat(cols.sum(0))
    qb, eb, _ = stat(boot.total(cols).astype(float))
    return {"middle_share": dict(zip(("none", "contested", "all"), map(float, q))), "weight_all": float(w),
            "predicted_contested": float(exp), "excess": [float(q[1] - exp), *map(float, ci(qb[:, 1] - eb))]}


# ---------------------------------------------------------------- H3
def credit(systems):
    """Per system: max-F1 gain of its frozen threshold over always answering, and the share from contested questions.
    Systems are averaged question by question before resampling (seeds of one reader)."""
    runs, taus = zip(*[(read(s.rsplit("@", 1)[0]), float(s.rsplit("@", 1)[1])) for s in systems.values()])
    ids = common(runs, 1)
    r0 = [runs[0][(i, "base")] for i in ids]
    u, docs = np.array([share(r) for r in r0]), [r["doc_id"] for r in r0]
    con = (u > 0) & (u < 1)
    refs = [["Unanswerable" if a["unanswerable"] else s for a in r["annotations"]
             for s in (a["answers"] or ["Unanswerable"])] for r in r0]
    G = []
    for run, t in zip(runs, taus):
        g = []
        for i, rf in zip(ids, refs):
            r = run[(i, "base")]
            g.append(max_over_refs(token_f1, "Unanswerable", rf) - max_over_refs(token_f1, r["forced"]["answer"], rf)
                     if p_un(r) >= t else 0.0)
        G.append(100 * np.array(g))
    b, res = Boot(docs), {"n": len(ids), "contested_prevalence": float(con.mean())}
    for name, g in [*zip(systems, G), ("mean", np.mean(G, 0))]:
        t = b.total(np.c_[g, g * con, np.ones(len(g))])
        # the share is undefined when the resampled gain is not positive; such draws count as 0 (against the hypothesis)
        sh = np.where(t[:, 0] > 0, t[:, 1] / np.where(t[:, 0] > 0, t[:, 0], 1), 0.0)
        res[name] = {"gain": [float(g.mean()), *map(float, ci(t[:, 0] / t[:, 2]))],
                     "gain_from_contested": float((g * con).mean()),
                     "contested_share": [float((g * con).sum() / g.sum()) if g.sum() > 0 else None, *map(float, ci(sh))]}
    return res


# ---------------------------------------------------------------- H4
def delete(bases, dels):
    """Change = 1 - token F1 between the answers before and after deletion; seeds are averaged per question."""
    D, res = {}, {"seeds": len(bases)}
    for bg, dg in zip(bases, dels):
        base, dl = read(bg), read(dg)
        for (i, c), r in dl.items():
            before = base[(i, "base")]["greedy"]["answer"]
            after = r["greedy"]["answer"]
            D.setdefault((i, c), []).append((1 - token_f1(before, after), is_unans(after), r["doc_id"], share(r)))
    for name in ("cited", "gold"):
        ids = sorted(i for i, c in D if c == name and (i, "ctl_" + name) in D)
        if not ids:
            continue
        a, b = (np.array([[np.mean([x[k] for x in D[(i, c)]]) for k in (0, 1)] for i in ids])
                for c in (name, "ctl_" + name))
        docs = [D[(i, name)][0][2] for i in ids]
        bt = Boot(docs)
        n = bt.total(np.ones(len(ids)))
        diff = 100 * (a - b)
        res[name] = {"n": len(ids), "change": 100 * float(a[:, 0].mean()), "change_control": 100 * float(b[:, 0].mean()),
                     "D": [float(diff[:, 0].mean()), *(float(v[0]) for v in ci(bt.total(diff[:, :1]) / n))],
                     "abstain": 100 * float(a[:, 1].mean()), "abstain_control": 100 * float(b[:, 1].mean())}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["rules", "track", "credit", "delete"])
    ap.add_argument("--sys", nargs="+", default=[])
    ap.add_argument("--base", nargs="+", default=[])
    ap.add_argument("--del", nargs="+", default=[], dest="dels")
    ap.add_argument("--out", default=None)
    ap.add_argument("--exclude_docs", nargs="+", default=[], help="predictions whose documents are left out")
    a = ap.parse_args()
    SKIP_DOCS.update({r["doc_id"] for g in a.exclude_docs for r in read(g).values()})
    s = dict(x.split("=", 1) for x in a.sys)
    res = delete(a.base, a.dels) if a.what == "delete" else {"rules": rules, "track": track, "credit": credit}[a.what](s)
    txt = json.dumps(res, indent=1, ensure_ascii=False)
    print(txt)
    if a.out:
        open(a.out, "w", encoding="utf-8").write(txt)


if __name__ == "__main__":
    main()
