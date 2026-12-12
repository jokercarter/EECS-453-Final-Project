"""LaTeX tables and the gains figure for the report, from saved result files only.

  report/tables/best.tex         main comparison: basic baselines vs. the best system per dataset
  report/tables/wp_select.tex    fix 3 decision-layer candidates: dev CV (selection) and test (reported once)
  report/tables/wp_ablation.tex  fix 3 parts and controls on QASPER test (appendix)
  report/tables/wp_evidence.tex  evidence cited by fix 3 and its readers vs retriever recall (post hoc, evidence_analysis.py)
  figures/wp_gains.pdf           QASPER gain of the best system over standard RAG, by question subset

Inputs: results/final_numbers.json (final_numbers.py), results/test/summary.json (summarize_test.py),
results/posthoc/*.json, slides_umich/figures/deck_data.json (deck_data.py; OpenBookQA numbers).
    python make_report_tables.py
"""
import json
import os

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.abspath(os.path.join(HERE, "..", ".."))
R = os.path.join(HERE, "results")
TAB = os.path.join(PROJ, "report", "tables")
os.makedirs(TAB, exist_ok=True)
os.makedirs(os.path.join(PROJ, "figures"), exist_ok=True)
J = lambda *p: json.load(open(os.path.join(*p), encoding="utf-8"))
FN = J(R, "final_numbers.json")
SUM = J(R, "test", "summary.json")
DD = J(PROJ, "slides_umich", "figures", "deck_data.json")
SR = J(R, "posthoc", "single_ref.json")


def f1(x):
    return f"{x:.1f}"


def ci(s):
    return f"{s['mean']:.1f} {{\\scriptsize [{s['lo']:.1f}, {s['hi']:.1f}]}}"


def stars(p):
    return "^{***}" if p < 0.001 else "^{**}" if p < 0.01 else "^{*}" if p < 0.05 else ""


def num(x):
    """Signed number for text mode: a real minus sign."""
    return f"{x:.1f}".replace("-", "$-$")


def dlt(v, show_ci=True):
    if 0.04 <= v["p"] < 0.06:                       # borderline: give the p-value instead of a star
        s = f"${v['diff']:+.1f}$ ($p={v['p']:.2f}$)"
    else:
        s = f"${v['diff']:+.1f}{stars(v['p'])}$"
    return s + (f" {{\\scriptsize [{num(v['lo'])}, {num(v['hi'])}]}}" if show_ci else "")


def best_table():
    so, ob = DD["systems"]["obqa"], DD["obqa_best"]
    sq, vq = FN["systems"], FN["vs"]
    L = [r"\begin{tabular}{lllll}", r"\toprule",
         r" & \multicolumn{2}{c}{OpenBookQA accuracy (\%)} & \multicolumn{2}{c}{QASPER F1 (\%)} \\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
         r"System & score [95\% CI] & best $-$ row & score [95\% CI] & best $-$ row \\", r"\midrule",
         f"(A) Base Qwen3-4B, no passages & {ci(so['A'])} & {dlt(ob['vs_A'])} & {ci(sq['A'])} & {dlt(vq['wp_mean - A'])} \\\\",
         f"(B) Standard RAG: base + standard retriever, $k{{=}}3$ & {ci(so['B'])} & {dlt(ob['vs_B'])} & {ci(sq['B'])} & "
         f"{dlt(vq['wp_mean - B'])} \\\\", r"\midrule",
         f"\\textbf{{Best system}}, mean of 2 seeds & \\textbf{{{ob['mean']['mean']:.1f}}} {{\\scriptsize "
         f"[{ob['mean']['lo']:.1f}, {ob['mean']['hi']:.1f}]}} & & \\textbf{{{sq['wp_mean']['mean']:.1f}}} {{\\scriptsize "
         f"[{sq['wp_mean']['lo']:.1f}, {sq['wp_mean']['hi']:.1f}]}} & \\\\",
         f"\\quad seed 0 / seed 1 & {ob['s0']['mean']:.1f} / {ob['s1']['mean']:.1f} & & {sq['wp_s0']['mean']:.1f} / "
         f"{sq['wp_s1']['mean']:.1f} & \\\\",
         r"\quad which system & \multicolumn{2}{l}{fixes 1 + 2: upgraded retriever + QLoRA reader} & "
         r"\multicolumn{2}{l}{fix 3: whole paper + decision layer} \\", r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(TAB, "best.tex"), "w", encoding="utf-8").write("\n".join(L))


def select_table():
    C = SUM["candidates"]
    name = {"1": "Unanswerable / B2 / retrieval system", "2": "Unanswerable / B4 / retrieval system",
            "3": "Unanswerable / B2 / B4 / retrieval system", "4": "Unanswerable / B2 / B4 (retrieval system as features)"}
    L = [r"\begin{tabular}{lcccccc}", r"\toprule",
         r" & \multicolumn{3}{c}{dev, 5-fold CV F1 (selection)} & \multicolumn{3}{c}{test F1 (run once)} \\",
         r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
         r"Actions of the decision layer & seed 0 & seed 1 & mean & seed 0 & seed 1 & mean \\", r"\midrule"]
    for c in ("1", "2", "3", "4"):
        r = C[c]
        d0, d1 = r["dev_cv_fused"]["0"], r["dev_cv_fused"]["1"]
        t = r["test"]["fused"]["per_seed"]
        sel = c == str(SUM["selected"])
        b = (lambda x: f"\\textbf{{{x}}}") if sel else (lambda x: x)
        L.append(f"({c}) {name[c]}{' (selected)' if sel else ''} & {f1(d0)} & {f1(d1)} & {b(f'{r['dev_cv_mean']:.2f}')} & "
                 f"{f1(t[0])} & {f1(t[1])} & {b(f'{sum(t) / 2:.1f}')} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(TAB, "wp_select.tex"), "w", encoding="utf-8").write("\n".join(L))


def ablation_table():
    S, V = FN["systems"], FN["vs"]
    rows = [("Basic baselines", None),
            ("(A) Base, no passages", ("A", None, "wp_mean - A")),
            ("(B) Standard RAG", ("B", None, "wp_mean - B")),
            ("Retrieval system (fixes 1 + 2), RAFT reader + upgraded retriever + $\\tau$", ("rag_mean", ("rag_s0", "rag_s1"), "wp_mean - rag_mean")),
            ("\\quad same reader given gold passages (ceiling of that design)", ("gold", None, "wp_mean - gold")),
            ("Router over the retrieval system's two seeds (negative control)", ("control_router", None, "wp_mean - control_router")),
            ("Parts of fix 3", None),
            ("Reader B2 alone, dev-chosen threshold on $p_{\\mathrm{abs}}$", ("b2_mean", ("b2_s0", "b2_s1"), "wp_mean - b2_mean")),
            ("Reader B4 alone, dev-chosen threshold on $p_{\\mathrm{abs}}$", ("b4_mean", ("b4_s0", "b4_s1"), "wp_mean - b4_mean")),
            ("\\textbf{Fix 3}: B2 + B4 + decision layer (best system)", ("wp_mean", ("wp_s0", "wp_s1"), None))]
    L = [r"\begin{tabular}{lccl}", r"\toprule", r"QASPER test (500 questions, 293 papers) & F1 [95\% CI] & seeds 0 / 1 & "
         r"fix 3 $-$ row \\", r"\midrule"]
    for lab, spec in rows:
        if spec is None:
            L.append(f"\\multicolumn{{4}}{{l}}{{\\emph{{{lab}}}}} \\\\")
            continue
        k, seeds, vk = spec
        sd = f"{S[seeds[0]]['mean']:.1f} / {S[seeds[1]]['mean']:.1f}" if seeds else "--"
        L.append(f"{lab} & {ci(S[k])} & {sd} & {dlt(V[vk]) if vk else ''} \\\\")
    pc = {k: J(R, "posthoc", f"same_{k}.json") for k in ("b2", "b4")}
    bt = {k: J(R, "posthoc", f"boot_seedmean_c4_vs_same_{k}.json") for k in ("b2", "b4")}
    L.append(r"\multicolumn{4}{l}{\emph{Post-hoc controls (not used for any choice)}} \\")
    for k, lab in (("b2", "B2 seed 0 + B2 seed 1 + decision layer"), ("b4", "B4 seed 0 + B4 seed 1 + decision layer")):
        b = bt[k]
        L.append(f"{lab} (dev CV {pc[k]['dev_cv']['fused']:.1f}) & {pc[k]['test']['fused']:.1f} & -- & "
                 f"${b['diff']:+.1f}$ {{\\scriptsize [{num(b['ci95'][0])}, {num(b['ci95'][1])}]}} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(TAB, "wp_ablation.tex"), "w", encoding="utf-8").write("\n".join(L))


def evidence_table():
    E = J(R, "posthoc", "evidence.json")
    sm, sa, sr = E["seed_mean"], E["seed_mean_alone"], E["seed_mean_retrievers"]
    fz = [E[f"seed{k}"]["fused"] for k in (0, 1)]
    abst = 100 * sum(f["abstained"] for f in fz) / sum(f["n"] for f in fz)
    d = [E[f"seed{k}"]["retrievers_same_questions"] for k in (0, 1)]
    L = [r"\begin{tabular}{lccccc}", r"\toprule",
         r"QASPER test, mean of 2 seeds & F1 & abstains & paragraphs & cites a gold & evidence \\",
         r" & & (\%) & cited & paragraph (\%) & F1 \\", r"\midrule"]
    for nm, lab in (("B2", "Reader B2 alone, dev threshold"), ("B4", "Reader B4 alone, dev threshold")):
        a = sa[nm]
        L.append(f"{lab} & {a['f1']:.1f} & {100 * a['abstain']:.1f} & {a['n_cited']:.2f} & {a['hit']:.1f} & "
                 f"{a['ev_f1']:.1f} \\\\")
    L.append(f"\\textbf{{Fix 3}} (best system) & \\textbf{{{FN['systems']['wp_mean']['mean']:.1f}}} & {abst:.1f} & "
             f"{sm['n_cited_mean']:.2f} & \\textbf{{{sm['hit']:.1f}}} & {sm['ev_f1']:.1f} \\\\")
    L.append(r"\midrule")
    L.append(r"\multicolumn{6}{l}{\emph{Retrievers on fix 3's answered questions, top $n$ with $n$ = paragraphs fix 3 "
             r"cites (top 3 in brackets)}} \\")
    for nm, lab in (("standard", "Standard retriever"), ("upgraded", "Upgraded retriever (fix 1)")):
        r = sr[nm]
        dd = [x[f"reader_minus_{nm}_same_budget"] for x in d]
        L.append(f"{lab} & & & & {r['R@n_cited']:.1f} ({r['R@3']:.1f}) & \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(TAB, "wp_evidence.tex"), "w", encoding="utf-8").write("\n".join(L))
    print("fix 3 cites gold minus retriever at same budget, per seed:",
          {nm: [(round(x[f"reader_minus_{nm}_same_budget"]["diff"], 1), round(x[f"reader_minus_{nm}_same_budget"]["lo"], 1),
                 round(x[f"reader_minus_{nm}_same_budget"]["hi"], 1), x[f"reader_minus_{nm}_same_budget"]["p"]) for x in d]
           for nm in ("standard", "upgraded")})


def gains_fig():
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman"], "font.size": 8,
                         "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    SS = FN["subsets"]
    rows = [("standard_hit", "gold passage in standard top 3"), ("standard_miss", "gold passage missed"),
            None, ("type_extractive", "extractive"), ("type_abstractive", "abstractive"), ("type_boolean", "yes/no"),
            ("type_none", "unanswerable")]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.8, 1.95), gridspec_kw={"width_ratios": [1.15, 1]})
    y = 0
    labs, ys = [], []
    for r in rows:
        if r is None:
            y += 0.6
            continue
        k, lab = r
        s = SS[k]
        for off, key, col, mk in ((-0.17, "B", "#8C97A8", "o"), (0.17, "wp_mean", "#00274C", "s")):
            v = s[key]
            a1.plot([v["lo"], v["hi"]], [y + off] * 2, color=col, lw=1.1)
            a1.plot([v["mean"]], [y + off], mk, color=col, ms=3.6)
        labs.append(f"{lab} ({s['n']})")
        ys.append(y)
        d = s["wp-B"]
        sig = d["p"] < 0.05
        a2.plot([d["lo"], d["hi"]], [y, y], color="#00274C" if sig else "#6F93CF", lw=1.1)
        a2.plot([d["diff"]], [y], "o", color="#00274C" if sig else "#6F93CF", ms=3.6)
        a2.text(41, y, f"{d['diff']:+.1f}" + ("*" * (3 if d["p"] < 0.001 else 2 if d["p"] < 0.01 else 1) if sig else " n.s."),
                va="center", fontsize=7.5)
        y += 1
    for a in (a1, a2):
        a.set_ylim(y - 0.4, -0.6)
        a.set_yticks(ys)
        a.grid(axis="x", color="#E3E7ED", lw=0.6)
        a.set_axisbelow(True)
        a.tick_params(length=0)
    a1.set_yticklabels(labs)
    a2.set_yticklabels([])
    a1.set_xlim(15, 95)
    a1.set_xlabel("QASPER test F1 (%), 95% CI")
    a1.plot([], [], "o", color="#8C97A8", ms=3.6, label="(B) standard RAG")
    a1.plot([], [], "s", color="#00274C", ms=3.6, label="best system (fix 3)")
    a1.legend(loc="lower left", bbox_to_anchor=(0.0, 0.99), ncol=2, fontsize=7.5, frameon=False, handletextpad=0.3,
              borderaxespad=0.0)
    a2.axvline(0, color="#8C97A8", lw=0.8)
    a2.set_xlim(-5, 52)
    a2.set_xticks([0, 10, 20, 30, 40])
    a2.set_xlabel("best $-$ (B), F1 points, 95% CI")
    fig.tight_layout(w_pad=0.6)
    out = os.path.join(PROJ, "figures", "wp_gains.pdf")
    fig.savefig(out, bbox_inches="tight")
    print("wrote", out)


if __name__ == "__main__":
    best_table()
    select_table()
    ablation_table()
    evidence_table()
    gains_fig()
    print("single-reference (mean over references):", {k: round(v["mean"], 1) for k, v in SR.items() if
                                                      k.startswith("baseline_")})
