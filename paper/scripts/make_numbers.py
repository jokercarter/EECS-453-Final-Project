"""data/*.json -> numbers.tex. Every number that the paper takes from a result file is a macro defined here.

  python scripts/make_numbers.py          (run in paper/)
A macro whose data file is missing is not written, so LaTeX fails on it instead of printing an old value.
"""
import json, os

os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
load = lambda n: json.load(open(f"data/{n}.json", encoding="utf-8"))
M = {}
pct = lambda x, d=1: f"{100 * x:.{d}f}"
p3 = lambda x: f"{x:.3f}".lstrip("0")
rng = lambda lo, hi, f: f"[{f(lo)}, {f(hi)}]"

L = load("label_stats")
for key, name in (("dev", "Dev"), ("test", "Test"), ("test_used", "Used"), ("test_new", "New"), ("train", "Train")):
    s = L[key]
    for f, n in (("questions", "Q"), ("papers", "Papers"), ("multi", "Multi"), ("none", "None"), ("contested", "Con"),
                 ("all", "All"), ("contested_3plus", "ConThree")):
        M[f"n{name}{n}"] = f"{s[f]:,}".replace(",", "{,}")
    M[f"agree{name}"], M[f"alpha{name}"] = pct(s["agreement"]), f"{s['alpha']:.2f}".lstrip("0")
    for r, n in (("any", "Any"), ("majority", "Maj"), ("lab", "Lab"), ("all", "Unan"), ("filter", "Filt")):
        q = s["rules"][r]
        M[f"r{name}{n}"], M[f"r{name}{n}Kept"] = str(q["unanswerable"]), f"{q['kept']:,}".replace(",", "{,}")
        M[f"r{name}{n}Pct"] = pct(q["unanswerable"] / q["kept"])
M["ruleRatioTest"] = f"{L['test']['rules']['any']['unanswerable'] / L['test']['rules']['all']['unanswerable']:.1f}"
M["nNewInUsedPapers"] = str(L["test_new"]["questions_in_used_papers"])
M["nDevTrunc"], M["pctDevTrunc"] = str(L["dev"]["truncated"]), pct(L["dev"]["truncated"] / L["dev"]["questions"])

S, num = load("nq_stats"), lambda x: f"{x:,}".replace(",", "{,}")


def agreement(counts):
    """{"m/k": questions} -> pairwise agreement and Krippendorff's alpha (formulas in the appendix)."""
    v = [(*map(int, key.split("/")), c) for key, c in counts.items()]
    n, un = sum(m * c for m, _, c in v), sum(k * c for _, k, c in v)
    dis = sum(2 * k * (m - k) / (m - 1) * c for m, k, c in v) / n
    return 1 - dis, 1 - dis / (2 * un * (n - un) / (n * (n - 1)))


for key, name in (("dev", "NqDev"), ("fits", "NqFits"), ("excluded", "NqExcl"), ("eval", "NqEval"), ("debug", "NqDebug")):
    s, c = S[key], S[key]["annotators_unanswerable_count"]
    assert s["questions"] == sum(c.values()) and s["min_annotators"] == 5
    assert s["contested"] == sum(c[f"5/{k}"] for k in range(1, 5))
    for f, n in (("questions", "Q"), ("documents", "Docs"), ("contested", "Con"), ("all_answerable", "None"), ("all_unanswerable", "All")):
        M[f"n{name}{n}"] = num(s[f])
    M[f"n{name}ConPct"] = pct(s["contested"] / s["questions"], 0)
    for k, word in enumerate(("Zero", "One", "Two", "Three", "Four", "Five")):
        M[f"n{name}K{word}"] = pct(c[f"5/{k}"] / s["questions"])
    a, al = agreement(c)
    M[f"agree{name}"], M[f"alpha{name}"] = pct(a), f"{al:.2f}".lstrip("0")
c = S["dev"]["annotators_unanswerable_count"]
for n, lo in (("Any", 1), ("Maj", 3), ("Two", 4), ("Unan", 5)):          # unanswerable if at least lo of 5 votes say so
    M[f"rNqDev{n}Pct"] = pct(sum(c[f"5/{k}"] for k in range(lo, 6)) / S["dev"]["questions"], 0)
M["nqExclShare"] = pct(S["excluded_share"], 0)
P = load("privacyqa_stats")
M["nPrivCon"], M["nPrivNone"], M["nPrivAll"] = (str(P[k]) for k in ("contested", "all_answerable", "all_unanswerable"))
assert all(2 * int(x.split("/")[1]) > int(x.split("/")[0]) for x in P["annotators_unanswerable_count"]
           if 0 < int(x.split("/")[1]) < int(x.split("/")[0]))            # text: every contested question has a majority of abstentions

T = load("pilot_track")
for sysname, n in (("B2", "Cite"), ("B4", "Hint")):
    t = T[sysname]
    for g, k in (("none", "None"), ("contested", "Con"), ("all", "All")):
        M[f"pil{n}{k}"] = p3(t["mean"][g])
    M[f"pil{n}DiffA"] = p3(t["mean"]["contested"] - t["mean"]["none"])
    M[f"pil{n}DiffB"] = p3(t["mean"]["all"] - t["mean"]["contested"])
    M[f"pil{n}CIA"], M[f"pil{n}CIB"] = rng(*t["contested_minus_none"], p3), rng(*t["all_minus_contested"], p3)
    w, whole = t["two_state"], lambda x: pct(x, 0)
    M[f"pil{n}MidObs"], M[f"pil{n}MidExp"] = whole(w["middle_share"]["contested"]), whole(w["predicted_contested"])
    M[f"pil{n}MidAll"], M[f"pil{n}MidNone"] = whole(w["middle_share"]["all"]), whole(w["middle_share"]["none"])
    M[f"pil{n}MidEx"], M[f"pil{n}MidExCI"] = whole(w["excess"][0]), rng(*w["excess"][1:], whole)

C = load("pilot_credit")
one = lambda x: f"{x:.1f}"
g, sh = C["mean"]["gain"], C["mean"]["contested_share"]
M["pilGain"], M["pilGainCI"] = one(g[0]), rng(g[1], g[2], one)
M["pilShare"], M["pilShareCI"] = pct(sh[0], 0), rng(sh[1], sh[2], lambda x: pct(x, 0))
M["pilPrev"] = pct(C["contested_prevalence"], 0)

R = load("pilot_rules")
M["pilPairs"], ref = pct(R["pairs_changed"], 0), R["pairs_changed_random_reference"]
M["pilPairsRef"], M["pilPairsRefCI"] = pct(ref[0], 0), rng(ref[1], ref[2], lambda x: pct(x, 0))
M["pilRev"] = pct(R["pairs_reversed"], 0)
k = len(R["systems"])
M["pilSystems"], M["pilPairsN"] = str(k), str(k * (k - 1) // 2)

with open("numbers.tex", "w", encoding="utf-8") as f:
    f.write("% Generated by scripts/make_numbers.py from data/*.json. Do not edit.\n")
    f.writelines(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in sorted(M.items()))
print(len(M), "macros")
