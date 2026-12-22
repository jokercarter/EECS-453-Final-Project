"""Tables, figures and numbers for the two-dataset report (OpenBookQA + QASPER; retrained 2026-12-01).
Writes report/tables/*.tex, figures/*_2ds.pdf and results/analysis_2ds.json. CPU only."""
import ast, json, os, sys
sys.path.insert(0, os.path.dirname(__file__))
from common import *
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from analyze import runs, COL, preds
from stats import compare, paired_bootstrap
from abstain import fname, per_item
from evaluate import resolve
from scipy.stats import binomtest

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150, "savefig.bbox": "tight"})
DS = ["obqa", "qasper"]
DSNAME = {"obqa": "OpenBookQA", "qasper": "QASPER"}
MAIN = {"obqa": "acc", "qasper": "f1"}
KEY = {"obqa": "correct", "qasper": "f1"}
RET, RAFT = "qlora_ret_2ds", "qlora_raft_2ds"
NAME = {"base": "Base", RET: "QLoRA", RAFT: "QLoRA-RAFT", "base_fewshot3": "Base, 3 examples"}
TCOL = {"base": COL[0], RET: COL[1], RAFT: COL[2]}
TABLES = os.path.join(os.path.dirname(FIGS), "report", "tables")
R = runs("test")
AB = load_json(f"{RESULTS}/abstain_2ds_k3.json")
FIN = load_json(f"{RESULTS}/abstain_2ds.json")["runs"][f"{RAFT}|w3best@3"]
_S = f"{RESULTS}/abstain_2ds_seeds.json"
FIN1 = load_json(_S)["runs"].get(f"{RAFT}_s1|w3best@3") if os.path.exists(_S) else None
OUT = {}


def m(tag, ds, ctx):
    r = R.get((tag, ds, ctx))
    return None if r is None else 100 * r[MAIN[ds]]


def final_items():
    """Per-question scores of the final system: RAFT reader + my retriever + dev-chosen threshold (QASPER)."""
    out = {"obqa": {i: r["correct"] for i, r in preds(RAFT, "obqa", "w3best@3").items()}}
    T = load_jsonl(fname(RAFT, "test", "w3best@3"))
    out["qasper"] = dict(zip([r["id"] for r in T], per_item(T, FIN["tau"])))
    return out


FINAL = final_items()


def vs_final(ds, tag, ctx):
    P = preds(tag, ds, ctx)
    ids = sorted(FINAL[ds])
    s = paired_bootstrap(np.array([P[i][KEY[ds]] for i in ids], float), np.array([FINAL[ds][i] for i in ids], float))
    return {k: (100 * s[k] if k in ("diff", "lo", "hi") else s[k]) for k in ("diff", "lo", "hi", "p")}


def cmp(ds, a, b):
    c = compare(ds, a, b)
    return {k: round(c[k], 4) for k in ("diff", "lo", "hi", "p", "a_mean", "b_mean")}


# ---------------------------------------------------------------- recall
def recall_rows():
    # Standard retrievers rescored on the same 500-question test sample as the upgraded retriever
    # (scripts/recall_test_sample.py); recall_test.json used all QASPER test questions, so its rows did not compare.
    std = load_json(f"{RESULTS}/recall_test_sample.json")
    v2 = load_json(f"{RESULTS}/recall_v2_test.json")
    w3 = load_json(f"{RESULTS}/recall_w3_test.json")
    best_v2 = load_json(f"{RESULTS}/best_retriever_v2.json")
    best_w3 = load_json(f"{RESULTS}/best_retriever_w3.json")
    w3dev = load_json(f"{RESULTS}/recall_w3_dev.json")
    nollm = {}
    for d in DS:  # dev-chosen stage-2 ranking without the LLM judge (highest dev R@3, ties by R@1)
        cands = [k for k in w3dev[d] if "llm" not in k and k not in ("base", "s1")]
        nollm[d] = max(cands, key=lambda k: (w3dev[d][k]["R@3"], w3dev[d][k]["R@1"]))
    rows = {}
    names = {"bm25": "BM25", "minilm": "MiniLM (dense)", "bge": "BGE-small (dense)", "hybrid": "Hybrid (RRF)",
             "rerank": "Hybrid + rerank"}
    for k, nm in names.items():
        rows[nm] = {d: std[d][k + ("+opt" if d == "obqa" else "")] for d in DS}
    rows["stem"] = {"obqa": std["obqa"]["bge"]}
    rows["s1"] = {d: v2[d][best_v2[d].replace("v2-", "")] for d in DS}
    rows["s2"] = {d: w3[d][best_w3[d].replace("w3-", "")] for d in DS}
    rows["s2nollm"] = {d: w3[d][nollm[d]] for d in DS}
    OUT["recall_variants"] = {"s1": best_v2, "s2": best_w3, "s2_no_llm": nollm}
    return rows, names


def mcnemar(ds, name_a, name_b):
    exs = [ex for ex in sample(load_split(ds, "test"), 500, seed=0) if ex["gold_pids"]]
    hits = []
    for nm in (name_a, name_b):
        ret = load_json(f"{INDEX}/ret_{ds}_test_{nm}.json")
        h = []
        for ex in exs:
            g = ex["gold_pids"]; g = set(ast.literal_eval(g) if isinstance(g, str) else g)
            h.append(bool(g & {x if isinstance(x, str) else x[0] for x in ret[ex["id"]][:3]}))
        hits.append(h)
    a, b = hits
    n01 = sum((not x) and y for x, y in zip(a, b)); n10 = sum(x and not y for x, y in zip(a, b))
    return {"a": 100 * np.mean(a), "b": 100 * np.mean(b), "n": len(exs), "p": binomtest(n01, n01 + n10, 0.5).pvalue}


def tex_recall():
    rows, names = recall_rows()
    best_std = {d: max(rows[nm][d]["R@3"] for nm in names.values()) for d in DS}
    f = lambda r, d, bold=False: [f"\\textbf{{{100*r[k]:.1f}}}" if (k == "R@3" and bold) else f"{100*r[k]:.1f}"
                                 for k in ("R@1", "R@3", "R@5")]
    L = [r"\begin{tabular}{lcccccc}", r"\toprule",
         r" & \multicolumn{3}{c}{OpenBookQA$^\dagger$} & \multicolumn{3}{c}{QASPER} \\",
         r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
         r"Retriever & R@1 & R@3 & R@5 & R@1 & R@3 & R@5 \\", r"\midrule"]
    for nm in names.values():
        L.append(nm + " & " + " & ".join(sum((f(rows[nm][d], d, abs(rows[nm][d]["R@3"] - best_std[d]) < 1e-9) for d in DS), [])) + r" \\")
    L.append(r"\midrule")
    for key, nm in [("s1", r"Stage 1: + LLM judge (no training)"), ("s2", r"Stage 2: + fine-tuned models (\textbf{final})"),
                    ("s2nollm", r"\quad stage 2 without the LLM judge")]:
        L.append(nm + " & " + " & ".join(sum((f(rows[key][d], d, key == "s2") for d in DS), [])) + r" \\")
    L += [r"\midrule", "BGE-small, OBQA stem-only query & " + " & ".join(f(rows["stem"]["obqa"], "obqa")) + r" & & & \\",
          r"\bottomrule", r"\end{tabular}"]
    OUT["mcnemar"] = {d: {"std_vs_s1": mcnemar(d, load_json(f"{RESULTS}/best_retriever.json")[d], load_json(f"{RESULTS}/best_retriever_v2.json")[d]),
                          "s1_vs_s2": mcnemar(d, load_json(f"{RESULTS}/best_retriever_v2.json")[d], load_json(f"{RESULTS}/best_retriever_w3.json")[d]),
                          "std_vs_s2": mcnemar(d, load_json(f"{RESULTS}/best_retriever.json")[d], load_json(f"{RESULTS}/best_retriever_w3.json")[d])}
                      for d in DS}
    return "\n".join(L)


# ---------------------------------------------------------------- main table
def cells(tag, ctx):
    out = []
    for d in DS:
        r = R.get((tag, d, ctx))
        if d == "obqa":
            out.append(f"{100*r['acc']:.1f}" if r else "--")
        else:
            out += [f"{100*r['f1']:.1f}", f"{100*r['em']:.1f}"] if r else ["--", "--"]
    return out


def tex_main():
    C = load_json(f"{RESULTS}/classic_obqa.json")
    L = [r"\begin{tabular}{llccc}", r"\toprule",
         r" & & OBQA & \multicolumn{2}{c}{QASPER} \\", r"\cmidrule(lr){3-3}\cmidrule(lr){4-5}",
         r"Model & Passages in prompt & Acc. & F1 & EM \\", r"\midrule"]
    for key, nm, ctx in [("ir_fact", "Fact overlap (no training)", "best fact"), ("lr", "TF-IDF + logistic reg.", r"all facts$^\ast$"),
                         ("svm", "TF-IDF + linear SVM", r"all facts$^\ast$")]:
        L.append(f"{nm} & {ctx} & {100*C[key]['test_acc']:.1f} & -- & -- \\\\")
    L.append(r"\midrule")
    for lab, tag, ctx, cname in [("A", "base", "none", "none"), ("B", "base", "best@3", "standard, $k{=}3$"),
                                 ("", "base_fewshot3", "none", "none"), ("", "base_fewshot3", "best@3", "standard, $k{=}3$"),
                                 ("C", RET, "none", "none"), ("D", RET, "best@3", "standard, $k{=}3$"),
                                 ("C$'$", RAFT, "none", "none"), ("D$'$", RAFT, "best@3", "standard, $k{=}3$")]:
        L.append(f"{'(' + lab + ') ' if lab else ''}{NAME[tag]} & {cname} & " + " & ".join(cells(tag, ctx)) + r" \\")
    L.append(r"\midrule")
    for tag in ["base", RET, RAFT]:
        L.append(f"{NAME[tag]} & better, $k{{=}}3$ & " + " & ".join(cells(tag, "w3best@3")) + r" \\")
    fo = 100 * np.mean(list(FINAL["obqa"].values()))
    L.append(rf"\textbf{{Tuned RAG}}: QLoRA-RAFT + threshold & better, $k{{=}}3$ & \textbf{{{fo:.1f}}} & "
             rf"\textbf{{{100*FIN['test']['f1']:.1f}}} & {100*FIN['test']['em']:.1f} \\")
    if FIN1:
        P1 = preds(RAFT + "_s1", "obqa", "w3best@3")
        L.append(rf"\quad same, second training seed & better, $k{{=}}3$ & {100*np.mean([r['correct'] for r in P1.values()]):.1f} & "
                 rf"{100*FIN1['test']['f1']:.1f} & {100*FIN1['test']['em']:.1f} \\")
    L.append(r"\midrule")
    for tag in ["base", RET, RAFT]:
        L.append(f"{NAME[tag]} & gold + standard, $k{{=}}3$ & " + " & ".join(cells(tag, "oracle:best@3")) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L)


# ---------------------------------------------------------------- hits, answer types
def hit_analysis(tag, ctx="best@3"):
    out = {}
    for ds in DS:
        name = resolve(ctx, ds).split("@")[0]
        k = int(ctx.rsplit("@", 1)[1])
        P = preds(tag, ds, ctx)
        rows = {ex["id"]: ex for ex in load_split(ds, "test")}
        ret = load_json(f"{INDEX}/ret_{ds}_test_{name}.json")
        hit, miss = [], []
        for i, r in P.items():
            g = rows[i]["gold_pids"]; g = set(ast.literal_eval(g) if isinstance(g, str) else g)
            if not g: continue
            top = {x if isinstance(x, str) else x[0] for x in ret[i][:k]}
            (hit if g & top else miss).append(r[KEY[ds]])
        out[ds] = {"hit": 100 * float(np.mean(hit)), "n_hit": len(hit), "miss": 100 * float(np.mean(miss)), "n_miss": len(miss)}
    return out


def tex_hits():
    H = {t: hit_analysis(t) for t in ["base", RET, RAFT]}
    L = [r"\begin{tabular}{lcccc}", r"\toprule",
         r" & \multicolumn{2}{c}{OBQA acc.} & \multicolumn{2}{c}{QASPER F1} \\", r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
         "Reader & " + " & ".join(f"hit ({H['base'][d]['n_hit']}) & miss ({H['base'][d]['n_miss']})" for d in DS) + r" \\", r"\midrule"]
    for t in H:
        L.append(f"{NAME[t]} & " + " & ".join(f"{H[t][d]['hit']:.1f} & {H[t][d]['miss']:.1f}" for d in DS) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    OUT["hits"] = H
    return "\n".join(L)


def tex_types():
    types = ["extractive", "abstractive", "boolean", "none"]
    m0 = R[("base", "qasper", "none")]
    L = [r"\begin{tabular}{lcccc}", r"\toprule",
         "Reader & " + " & ".join(f"{t} ({m0['n_' + t]})" for t in types) + r" \\", r"\midrule"]
    for tag in ["base", RET, RAFT]:
        r = R[(tag, "qasper", "best@3")]
        L.append(f"{NAME[tag]}, standard $k{{=}}3$ & " + " & ".join(f"{100*r['f1_' + t]:.1f}" for t in types) + r" \\")
    rows = {ex["id"]: ex["answer_type"] for ex in load_split("qasper", "test")}
    by = {t: [] for t in types}
    for i, v in FINAL["qasper"].items():
        by[rows[i]].append(v)
    L.append("Final system & " + " & ".join(f"{100*np.mean(by[t]):.1f}" for t in types) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    OUT["types_final"] = {t: 100 * float(np.mean(by[t])) for t in types}
    return "\n".join(L)


# ---------------------------------------------------------------- abstention
def tex_abstain():
    def c(f1, rate, p=None):
        mark = r"$^\dagger$" if p is not None and p < 0.05 else ""
        return f"{100*f1:.1f}{mark} ({100*rate:.0f})"
    L = [r"\begin{tabular}{llccccc}", r"\toprule",
         r"Passages ($k{=}3$) & Reader & Greedy & $\tau$ (dev) & Threshold, dev & Threshold, cross-fit & Best $\tau$ \\", r"\midrule"]
    runs_ = [("standard", t, AB["runs"][f"{t}|best@3"]) for t in ["base", RET, RAFT]] + [("mine", RAFT, FIN)]
    if FIN1:
        runs_.append(("mine", RAFT + "_s1", FIN1))
    for i, (cname, t, r) in enumerate(runs_):
        if i == 3: L.append(r"\midrule")
        nm = NAME[t] if t in NAME else NAME[RAFT] + ", seed 1"
        L.append(f"{cname if i in (0, 3) else ''} & {nm} & " + " & ".join([
            c(r["greedy"]["f1"], r["greedy"]["abstain"]), f"{r['tau']:.2f}",
            c(r["test"]["f1"], r["test"]["abstain"], r["sig_dev_vs_greedy"]["p"]),
            c(r["crossfit"]["f1"], r["crossfit"]["abstain"], r["sig_crossfit_vs_greedy"]["p"]),
            f"{100*r['oracle_tau_f1']:.1f}"]) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    OUT["abstain"] = {f"{cn}|{t}": {"tau": r["tau"], "greedy": r["greedy"], "test": r["test"],
                                    "dev_p": r["sig_dev_vs_greedy"], "cv": r["crossfit"], "cv_p": r["sig_crossfit_vs_greedy"],
                                    "best": r["oracle_tau_f1"], "unans_credit": r["test_unans_credit"]} for cn, t, r in runs_}
    return "\n".join(L)


def fig_abstain():
    taus = AB["taus"]
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.2))
    series = [(NAME[t] + ", standard", TCOL[t], AB["runs"][f"{t}|best@3"], "-") for t in ["base", RET, RAFT]]
    series.append(("QLoRA-RAFT, my retriever (final)", COL[3], FIN, "-"))
    if FIN1:
        series.append(("same, seed 1", COL[3], FIN1, ":"))
    for lab, col, r, ls in series:
        f1 = [100 * c[0] for c in r["test_curve"]]; rate = [100 * c[2] for c in r["test_curve"]]
        axs[0].plot(taus, f1, color=col, lw=1.3, ls=ls, label=lab)
        axs[0].axhline(100 * r["greedy"]["f1"], color=col, ls="--", lw=0.8)
        axs[1].plot(taus, rate, color=col, lw=1.3, ls=ls)
        axs[1].axhline(100 * r["greedy"]["abstain"], color=col, ls="--", lw=0.8)
        i = taus.index(r["tau"])
        axs[0].plot([r["tau"]], [f1[i]], "s", mec=col, mfc=col, ms=5, zorder=5)
        axs[1].plot([r["tau"]], [rate[i]], "s", mec=col, mfc=col, ms=5, zorder=5)
    axs[0].set_ylim(36, 57)
    axs[1].axhspan(5, 16, color="gray", alpha=0.15, lw=0)
    axs[1].text(0.97, 10.5, "in the references: 5-16%", fontsize=6.5, ha="right", va="center")
    axs[0].set_ylabel("QASPER test F1 (%)"); axs[1].set_ylabel('"Unanswerable" replies (%)')
    for ax in axs:
        ax.set_xlabel(r"abstention threshold $\tau$"); ax.set_xlim(0, 1); ax.grid(alpha=.3)
    h, _ = axs[0].get_legend_handles_labels()
    h += [Line2D([], [], color="gray", ls="--", lw=0.8, label="greedy decoding"),
          Line2D([], [], color="gray", marker="s", ls="none", label=r"$\tau$ chosen on dev (1,005)")]
    fig.tight_layout(w_pad=1.5)
    fig.legend(handles=h, fontsize=6.5, frameon=False, loc="lower center", ncol=3, columnspacing=1.0,
               bbox_to_anchor=(0.5, 1.0))
    fig.savefig(f"{FIGS}/abstain_2ds.pdf"); plt.close(fig)


# ---------------------------------------------------------------- k curves, training curves
def fig_k():
    xs = ["none", "best@1", "best@3", "best@5", "oracle:best@3"]
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.3))
    for ax, ds in zip(axs, DS):
        for t, lab in [("base", "Base"), (RET, "QLoRA (retrieved-context training)"), (RAFT, "QLoRA-RAFT")]:
            ys = [m(t, ds, c) if m(t, ds, c) is not None else np.nan for c in xs]
            ax.plot(range(4), ys[:4], marker="o", ms=3, lw=1.3, color=TCOL[t], label=lab)
            ax.plot([3, 4], ys[3:], ls=":", lw=1.1, color=TCOL[t])
            ax.plot([4], ys[4:], marker="*", ms=6, color=TCOL[t])
            y = m(t, ds, "w3best@3")
            ax.plot([2], [y], marker="D", ms=4.5, mfc="white", mec=TCOL[t], mew=1.3, ls="none",
                    label="my retriever, $k{=}3$" if t == "base" else None)
        ax.set_xticks(range(5)); ax.set_xticklabels(["0", "1", "3", "5", "gold"])
        ax.set_xlabel("passages in prompt ($k$)"); ax.set_title(DSNAME[ds], fontsize=9); ax.grid(alpha=.3)
        ax.set_ylabel({"obqa": "accuracy (%)", "qasper": "answer F1 (%)"}[ds])
    h, l = axs[0].get_legend_handles_labels()
    h[-1] = Line2D([], [], marker="D", ms=4.5, mfc="white", mec="gray", mew=1.3, ls="none")
    fig.legend(h, l, loc="upper center", ncol=4, fontsize=7.2, frameon=False, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout(w_pad=1.5)
    fig.savefig(f"{FIGS}/k_curves_2ds.pdf"); plt.close(fig)


def fig_train():
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.1))
    for t, lab in [(RET, "QLoRA"), (RAFT, "QLoRA-RAFT")]:
        L = load_json(f"{RESULTS}/train_{t}.json")
        s = np.array([x["step"] for x in L["train"]]); y = np.array([x["loss"] for x in L["train"]])
        w = 9; ys = np.convolve(y, np.ones(w) / w, mode="valid")
        axs[0].plot(s[len(s) - len(ys):], ys, color=TCOL[t], lw=1.2, label=lab)
        dv = L["dev"][1:]
        for sfx, ls, nm in [("ctx", "-", "with passages"), ("noctx", "--", "no passages")]:
            axs[1].plot([d["step"] for d in dv], [np.mean([d[f"{ds}_{sfx}"] for ds in DS]) for d in dv],
                        ls=ls, marker="o", ms=2.5, color=TCOL[t], label=f"{lab}, {nm}")
    axs[0].set_title("training loss (moving average)", fontsize=9); axs[0].set_xlabel("optimizer step")
    axs[1].set_title("dev loss on answer tokens (mean of 2 datasets)", fontsize=9); axs[1].set_xlabel("optimizer step")
    for ax in axs: ax.grid(alpha=.3); ax.legend(fontsize=6.5, frameon=False)
    fig.tight_layout(w_pad=1.5)
    fig.savefig(f"{FIGS}/train_curves_2ds.pdf"); plt.close(fig)


# ---------------------------------------------------------------- transfer / data size (needs the seed-1 run)
def tex_transfer():
    S1 = "qlora_raft_2ds_s1"
    rows = [("none (base model)", "base"), ("300 per dataset (checkpoint, seed 1)", f"{S1}_n300"),
            ("600 per dataset (checkpoint, seed 1)", f"{S1}_n600"), ("1,200 per dataset (seed 1)", S1),
            ("1,200 per dataset (seed 0; C$'$/D$'$)", RAFT), ("OpenBookQA only (1,200)", "single_obqa"),
            ("QASPER only (1,200)", "single_qasper")]
    L = [r"\begin{tabular}{lcccc}", r"\toprule",
         r" & \multicolumn{2}{c}{OBQA acc.} & \multicolumn{2}{c}{QASPER F1} \\", r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
         r"QLoRA-RAFT training data & $k{=}0$ & $k{=}3$ & $k{=}0$ & $k{=}3$ \\", r"\midrule"]
    for i, (nm, tag) in enumerate(rows):
        if i == 5: L.append(r"\midrule")
        cs = []
        for d in DS:
            for c in ["none", "best@3"]:
                v = m(tag, d, c)
                s = f"{v:.1f}" if v is not None else "--"
                if tag == f"single_{d}" and v is not None: s = r"\textbf{" + s + "}"
                cs.append(s)
        L.append(f"{nm} & " + " & ".join(cs) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L)


# ---------------------------------------------------------------- numbers quoted in the text
def tex_cost():
    lat = load_json(f"{RESULTS}/latency_2ds.json")
    best = load_json(f"{RESULTS}/best_retriever.json")
    rr = lambda d: lat["retriever"][d]["bge" if best[d].startswith("bge") else "hybrid+rerank"]
    rd = lambda tag, d, k: lat["reader"][tag][d][str(k)]
    # earlier benchmark (28 Nov) on the same 30 test queries per dataset while the GPU ran at full power; only
    # the retrieval and base-model numbers are used (its adapter row belongs to an older adapter)
    full = load_json(f"{RESULTS}/latency.json")
    fr = lambda d: full["retriever"][d]["bge" if best[d].startswith("bge") else "hybrid+rerank"]
    fd = lambda d, k: full["reader"]["base"][d][str(k)]
    for d in DS:  # same queries: identical prompt and output lengths
        assert abs(fd(d, 3)["prompt_tokens"] - rd("base", d, 3)["prompt_tokens"]) < 1e-6
    L = [r"\begin{tabular}{lcc}", r"\toprule", r" & OpenBookQA & QASPER \\", r"\midrule",
         "Retrieval, standard retriever (ms / query) & " + " & ".join(f"{1000*rr(d):.0f} ({1000*fr(d):.0f})" for d in DS) + r" \\",
         "Prompt tokens, $k=0$ / $k=3$ & " + " & ".join(
             f"{R[('base', d, 'none')]['prompt_tokens']:.0f} / {R[('base', d, 'best@3')]['prompt_tokens']:.0f}" for d in DS) + r" \\"]
    for tag, nm in [("base", "Base model"), ("qlora", "With LoRA adapter")]:
        L.append(f"{nm}, s / query, $k=0$ / $k=3$ & " + " & ".join(
            f"{rd(tag, d, 0)['sec']:.2f} / {rd(tag, d, 3)['sec']:.2f}" for d in DS) + r" \\")
        if tag == "base":
            L.append(r"\quad same, GPU at full power (earlier run) & " + " & ".join(
                f"{fd(d, 0)['sec']:.2f} / {fd(d, 3)['sec']:.2f}" for d in DS) + r" \\")
    L.append("Generated tokens, base / adapter ($k=3$) & 1 (scored) & "
             f"{rd('base', 'qasper', 3)['new_tokens']:.0f} / {rd('qlora', 'qasper', 3)['new_tokens']:.0f}" + r" \\")
    S1 = load_json(f"{RESULTS}/train_qlora_raft_2ds_s1.json")
    # full-speed time: median step time over the first 50 steps of the seed-1 run (the laptop GPU later dropped to
    # about a quarter of its speed, as in every run; see the text), scaled to all 150 steps
    steps = np.diff([0.0] + [e["sec"] for e in S1["train"]])
    fast = float(np.median(steps[:50]))
    T = [load_json(f"{RESULTS}/train_{t}.json") for t in (RET, RAFT, RAFT + "_s1")]
    act = [t["total_sec"] / 60 for t in T]
    L += [r"\midrule",
          rf"\multicolumn{{3}}{{l}}{{Training one adapter (2,400 examples): about {fast*len(steps)/60:.0f} min at full GPU power "
          rf"({fast/S1['args']['accum']:.2f} s / example); our runs took {min(act):.0f}--{max(act):.0f} min.}} \\",
          rf"\multicolumn{{3}}{{l}}{{Peak GPU memory in training {max(t['peak_gb'] for t in T):.1f}\,GB; adapter file 132\,MB "
          rf"(33.0M fp32 weights); model {lat['model_gb']['base']:.1f}\,GB.}} \\", r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L)


def seed_numbers():
    S1 = "qlora_raft_2ds_s1"
    out = {}
    for d in DS:
        for c in ["none", "best@3", "oracle:best@3", "w3best@3"]:
            if preds(S1, d, c):
                out[f"{d}|{c}"] = {"seed0": m(RAFT, d, c), "seed1": m(S1, d, c), "s1_vs_s0": cmp(d, (RAFT, c), (S1, c))}
                if c in ("best@3", "oracle:best@3"):
                    out[f"{d}|{c}|s1_vs_ret"] = cmp(d, (RET, c), (S1, c))
                    # average of the two RAFT seeds against the retrieved-context adapter
                    a = load_jsonl(f"{RUNS}/{RET}/{d}_test_{c.replace(':', '-').replace('@', '_')}.jsonl")
                    P0, P1 = preds(RAFT, d, c), preds(S1, d, c)
                    ids = [r["id"] for r in a]
                    s = paired_bootstrap(np.array([r[KEY[d]] for r in a], float),
                                         np.array([(P0[i][KEY[d]] + P1[i][KEY[d]]) / 2 for i in ids], float))
                    out[f"{d}|{c}|avg_vs_ret"] = {k: (100 * s[k] if k in ("diff", "lo", "hi") else s[k]) for k in ("diff", "lo", "hi", "p")}
        for n in (300, 600):
            out[f"{d}|n{n}"] = m(f"{S1}_n{n}", d, "best@3")
    p = fname(S1, "test", "w3best@3")
    if os.path.exists(p):
        T = load_jsonl(p)
        ids = [r["id"] for r in T]
        # the seed-1 system uses its own threshold chosen on dev (results/abstain_2ds_seeds.json)
        tau1 = FIN1["tau"] if FIN1 else FIN["tau"]
        f = per_item(T, tau1)
        s = paired_bootstrap(np.array([FINAL["qasper"][i] for i in ids], float), np.array(f, float))
        out["final_s1_qasper"] = {"tau": tau1, "f1": 100 * float(np.mean(f)),
                                  "vs_final_s0": {k: (100 * s[k] if k in ("diff", "lo", "hi") else s[k]) for k in ("diff", "p")},
                                  "abstain": float(np.mean([r["p_un"] >= tau1 for r in T]))}
        # counterfactual: the seed-1 reader with seed 0's threshold (how much a per-run threshold matters)
        f0 = per_item(T, FIN["tau"])
        out["final_s1_qasper_seed0_tau"] = {"tau": FIN["tau"], "f1": 100 * float(np.mean(f0)),
                                            "abstain": float(np.mean([r["p_un"] >= FIN["tau"] for r in T]))}
        P = preds(S1, "obqa", "w3best@3")
        out["final_s1_obqa"] = 100 * float(np.mean([r["correct"] for r in P.values()]))
        out["final_s1_vs_B"] = {d: vs_final_s1(d, f if d == "qasper" else None, ids) for d in DS}
    L = load_json(f"{RESULTS}/train_{S1}.json") if os.path.exists(f"{RESULTS}/train_{S1}.json") else None
    if L:
        out["train"] = {"minutes": L["total_sec"] / 60, "peak_gb": L["peak_gb"], "s_per_item": L["total_sec"] / L["n_items"]}
    OUT["seed1"] = out


def vs_final_s1(d, f_qasper, ids_qasper):
    """Seed-1 final system (same retriever, its own dev tau) against standard RAG (B)."""
    S1 = "qlora_raft_2ds_s1"
    B = preds("base", d, "best@3")
    if d == "qasper":
        ids = ids_qasper; b = np.array(f_qasper, float)
    else:
        P = preds(S1, d, "w3best@3"); ids = sorted(P); b = np.array([P[i]["correct"] for i in ids], float)
    s = paired_bootstrap(np.array([B[i][KEY[d]] for i in ids], float), b)
    return {k: (100 * s[k] if k in ("diff", "lo", "hi") else s[k]) for k in ("diff", "p")}


def numbers():
    N = {}
    for d in DS:
        n = N[d] = {}
        n["B_vs_A"] = cmp(d, ("base", "none"), ("base", "best@3"))
        n["C_vs_A"] = cmp(d, ("base", "none"), (RET, "none"))
        n["Cp_vs_A"] = cmp(d, ("base", "none"), (RAFT, "none"))
        n["D_vs_B"] = cmp(d, ("base", "best@3"), (RET, "best@3"))
        n["D_vs_C"] = cmp(d, (RET, "none"), (RET, "best@3"))
        n["Dp_vs_B"] = cmp(d, ("base", "best@3"), (RAFT, "best@3"))
        n["Dp_vs_Cp"] = cmp(d, (RAFT, "none"), (RAFT, "best@3"))
        n["raft_vs_ret_k3"] = cmp(d, (RET, "best@3"), (RAFT, "best@3"))
        n["raft_vs_ret_gold"] = cmp(d, (RET, "oracle:best@3"), (RAFT, "oracle:best@3"))
        n["raft_vs_ret_k0"] = cmp(d, (RET, "none"), (RAFT, "none"))
        n["raft_vs_ret_mine"] = cmp(d, (RET, "w3best@3"), (RAFT, "w3best@3"))
        n["fs_vs_A"] = cmp(d, ("base", "none"), ("base_fewshot3", "none"))
        n["fs_vs_B"] = cmp(d, ("base", "best@3"), ("base_fewshot3", "best@3"))
        n["D_vs_fsk3"] = cmp(d, ("base_fewshot3", "best@3"), (RET, "best@3"))
        n["C_vs_fsk0"] = cmp(d, ("base_fewshot3", "none"), (RET, "none"))
        for t in ["base", RET, RAFT]:
            n[f"gold_vs_k3|{t}"] = cmp(d, (t, "best@3"), (t, "oracle:best@3"))
            n[f"bm25_vs_k3|{t}"] = cmp(d, (t, "bm25@3"), (t, "best@3"))
            n[f"mine_vs_std|{t}"] = cmp(d, (t, "best@3"), (t, "w3best@3"))
            n[f"gold_vs_mine|{t}"] = cmp(d, (t, "w3best@3"), (t, "oracle:best@3"))
            n[f"k|{t}"] = {c: m(t, d, c) for c in ["none", "best@1", "best@3", "best@5", "oracle:best@3", "bm25@3", "w3best@3"]}
        n["mine_ft_vs_base"] = cmp(d, ("base", "w3best@3"), (RAFT, "w3best@3"))
        n["final_vs"] = {nm: vs_final(d, t, c) for nm, (t, c) in {
            "A": ("base", "none"), "B": ("base", "best@3"), "B2": ("base", "w3best@3"), "C": (RET, "none"),
            "D": (RET, "best@3"), "D_mine": (RET, "w3best@3"), "Dp": (RAFT, "best@3"), "Dp_mine_greedy": (RAFT, "w3best@3"),
            "gold_raft": (RAFT, "oracle:best@3")}.items()}
        n["final"] = 100 * float(np.mean(list(FINAL[d].values())))
        for t in ["single_obqa", "single_qasper"]:
            for c in ["none", "best@3"]:
                if preds(t, d, c):
                    n[f"{t}_vs_shared|{c}"] = cmp(d, (RAFT, c), (t, c))
                    n[f"{t}_vs_base|{c}"] = cmp(d, ("base", c), (t, c))
    # QASPER answer length and abstention rate
    rows = {ex["id"]: ex for ex in load_split("qasper", "test")}
    lens = {}
    for t in ["base", RET, RAFT, "single_obqa", "single_qasper"]:
        for c in ["none", "best@3", "w3best@3"]:
            P = preds(t, "qasper", c)
            if not P: continue
            ans = [r["pred"] for r in P.values() if not r["pred"].lower().startswith("unanswerable")]
            lens[f"{t}|{c}"] = {"words_answered": float(np.median([len(a.split()) for a in ans])),
                                "mean_words": float(np.mean([len(r["pred"].split()) for r in P.values()])),
                                "abstain": float(np.mean([r["pred"].lower().startswith("unanswerable") for r in P.values()])),
                                "f1_answered": float(np.mean([r["f1"] for r in P.values() if not r["pred"].lower().startswith("unanswerable")]))}
    ref = [np.mean([len(a.split()) for a in (ast.literal_eval(ex["answers"]) if isinstance(ex["answers"], str) else ex["answers"])])
           for ex in rows.values()]
    lens["ref_mean_words"] = float(np.mean(ref))
    N["lengths"] = lens
    # training-target share of "Unanswerable"
    N["prompt_tokens"] = {d: {c: R[("base", d, c)]["prompt_tokens"] for c in ["none", "best@3", "w3best@3"] if ("base", d, c) in R}
                          for d in DS}
    N["fewshot_prompt_tokens"] = {d: R[("base_fewshot3", d, "best@3")]["prompt_tokens"] for d in DS}
    for t in [RET, RAFT]:
        T = load_json(f"{RESULTS}/train_{t}.json")
        secs = [e["sec"] for e in T["train"]]
        steps = np.diff([0.0] + secs)
        N[f"train|{t}"] = {"minutes": T["total_sec"] / 60, "peak_gb": T["peak_gb"], "n": T["n_items"],
                           "median_step_s": float(np.median(steps)), "first100_median_step_s": float(np.median(steps[:100])),
                           "fastest_decile_step_s": float(np.percentile(steps, 10))}
    OUT["numbers"] = N


if __name__ == "__main__":
    os.makedirs(TABLES, exist_ok=True)
    w = lambda n, s: open(f"{TABLES}/{n}.tex", "w", encoding="utf-8").write(s)
    w("recall", tex_recall()); w("main", tex_main()); w("hits", tex_hits()); w("qasper_types", tex_types())
    w("abstain", tex_abstain())
    if R.get(("qlora_raft_2ds_s1", "qasper", "best@3")):
        w("transfer", tex_transfer())
        seed_numbers()
    if os.path.exists(f"{RESULTS}/latency_2ds.json") and os.path.exists(f"{RESULTS}/train_qlora_raft_2ds_s1.json"):
        w("cost", tex_cost())
    fig_abstain(); fig_k(); fig_train()
    numbers()
    save_json(OUT, f"{RESULTS}/analysis_2ds.json")
    print("ok")
