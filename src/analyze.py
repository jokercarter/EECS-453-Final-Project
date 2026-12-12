"""Collect results into tables (Markdown + LaTeX rows) and figures for the report."""
import json, os, sys, collections
sys.path.insert(0, os.path.dirname(__file__))
from common import *
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150, "savefig.bbox": "tight"})
DSNAME = {"obqa": "OpenBookQA", "qasper": "QASPER", "md2d": "MultiDoc2Dial"}
MAIN = {"obqa": "acc", "qasper": "f1", "md2d": "f1"}
COL = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#937860"]


def runs(split="test"):
    """Latest metrics line per (tag, ds, ctx)."""
    out = {}
    if not os.path.exists(f"{RESULTS}/runs.jsonl"):
        return out
    for l in open(f"{RESULTS}/runs.jsonl", encoding="utf-8"):
        m = json.loads(l)
        if m["split"] == split:
            out[(m["tag"], m["ds"], m["ctx"])] = m
    return out


def fig_recall(split="test"):
    R = load_json(f"{RESULTS}/recall_{split}.json")
    ks = [1, 3, 5, 10, 20]
    names = {"bm25": "BM25", "minilm": "MiniLM", "bge": "BGE-small", "hybrid": "hybrid (RRF)", "rerank": "hybrid + rerank"}
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.2))
    for ax, ds in zip(axs, DATASETS):
        for i, m in enumerate(names):
            key = m + "+opt" if ds == "obqa" else m
            ax.plot(ks, [R[ds][key][f"R@{k}"] for k in ks], marker="o", ms=2.5, lw=1.2, color=COL[i],
                    label=names[m] if ds == "qasper" else None)
        if ds == "obqa":
            ax.plot(ks, [R[ds]["bge"][f"R@{k}"] for k in ks], ls="--", lw=1.0, color="gray", label="BGE, stem-only query")
            ax.legend(fontsize=6, frameon=False, loc="lower right")
        ax.set_xscale("log"); ax.set_xticks(ks); ax.set_xticklabels(ks); ax.minorticks_off()
        ax.set_title(DSNAME[ds] + (" (per-option queries)" if ds == "obqa" else ""), fontsize=8.5)
        ax.set_xlabel("k"); ax.set_ylim(0, 1); ax.grid(alpha=.3)
        if ds == "obqa": ax.set_ylabel("Recall@k")
    axs[1].legend(fontsize=6, frameon=False, loc="lower right")
    fig.savefig(f"{FIGS}/recall_{split}.pdf"); plt.close(fig)


def table_recall(split="test"):
    R = load_json(f"{RESULTS}/recall_{split}.json")
    lines = ["| Retriever | " + " | ".join(f"{DSNAME[d]} R@1 / R@3 / R@5" for d in DATASETS) + " |", "|---" * 4 + "|"]
    meths = sorted({m.replace("+opt", "") for d in DATASETS for m in R[d]}, key=["bm25", "minilm", "bge", "hybrid", "rerank"].index)
    for m in meths:
        cells = []
        for d in DATASETS:
            key = m + "+opt" if d == "obqa" else m
            r = R[d].get(key)
            cells.append(" / ".join(f"{r[f'R@{k}']:.2f}" for k in [1, 3, 5]) if r else "-")
        lines.append(f"| {m} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main_table(tags, ctxs, split="test"):
    R = runs(split)
    lines = []
    for tag in tags:
        for c in ctxs:
            cells = []
            for d in DATASETS:
                m = R.get((tag, d, c))
                if not m:
                    cells.append("-"); continue
                if d == "obqa":
                    cells.append(f"{100*m['acc']:.1f}")
                elif d == "qasper":
                    cells.append(f"{100*m['f1']:.1f} / {100*m['em']:.1f}")
                else:
                    cells.append(f"{100*m['f1']:.1f} / {100*m['rougeL']:.1f}")
            lines.append(f"| {tag} | {c} | " + " | ".join(cells) + " |")
    return "| Model | Context | OBQA acc | QASPER F1 / EM | MD2D F1 / RL |\n|---|---|---|---|---|\n" + "\n".join(lines)


TAGCOL = {"base": COL[0], "qlora_ret": COL[1], "qlora_raft": COL[2]}


def fig_k_curves(tags, labels, split="test"):
    R = runs(split)
    xs = ["none", "best@1", "best@3", "best@5", "oracle:best@3"]
    xl = ["0", "1", "3", "5", "gold"]
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.25))
    for ax, ds in zip(axs, DATASETS):
        for t, lab in zip(tags, labels):
            ys = [100 * R[(t, ds, c)][MAIN[ds]] if (t, ds, c) in R else np.nan for c in xs]
            ax.plot(range(4), ys[:4], marker="o", ms=3, lw=1.3, color=TAGCOL[t], label=lab)
            ax.plot([3, 4], ys[3:], ls=":", lw=1.1, color=TAGCOL[t])
            ax.plot([4], ys[4:], marker="*", ms=6, color=TAGCOL[t])
        ax.set_xticks(range(len(xs))); ax.set_xticklabels(xl)
        ax.set_xlabel("passages in prompt ($k$)"); ax.set_title(DSNAME[ds], fontsize=9); ax.grid(alpha=.3)
        ax.set_ylabel({"obqa": "accuracy (%)", "qasper": "answer F1 (%)", "md2d": "response F1 (%)"}[ds])
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, fontsize=7.5, frameon=False, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout(w_pad=1.2)
    fig.savefig(f"{FIGS}/k_curves_{split}.pdf"); plt.close(fig)


def fig_train(tags, labels):
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.1))
    for t, lab in zip(tags, labels):
        p = f"{RESULTS}/train_{t}.json"
        if not os.path.exists(p): continue
        L = load_json(p)
        tr = L["train"]
        s = np.array([x["step"] for x in tr]); y = np.array([x["loss"] for x in tr])
        w = 9
        ys = np.convolve(y, np.ones(w) / w, mode="valid") if len(y) > w else y
        axs[0].plot(s[len(s) - len(ys):], ys, color=TAGCOL[t], lw=1.2, label=lab)
        dv = L["dev"][1:]
        st = [d["step"] for d in dv]
        for sfx, ls, nm in [("ctx", "-", "with passages"), ("noctx", "--", "no passages")]:
            v = [np.mean([d[f"{ds}_{sfx}"] for ds in DATASETS]) for d in dv]
            axs[1].plot(st, v, ls=ls, marker="o", ms=2.5, color=TAGCOL[t], label=f"{lab}, {nm}")
    axs[0].set_title("training loss (moving average)", fontsize=9); axs[0].set_xlabel("optimizer step")
    axs[1].set_title("dev loss on answer tokens (mean of 3 datasets)", fontsize=9); axs[1].set_xlabel("optimizer step")
    for ax in axs: ax.grid(alpha=.3); ax.legend(fontsize=6.5, frameon=False)
    fig.tight_layout(w_pad=1.5)
    fig.savefig(f"{FIGS}/train_curves.pdf"); plt.close(fig)


def hit_analysis(tag, ctx, split="test"):
    """Score when the gold passage was / was not among the k passages shown."""
    out = {}
    for ds in DATASETS:
        best = load_json(f"{RESULTS}/best_retriever.json")[ds]
        k = int(ctx.rsplit("@", 1)[1])
        path = f"{RUNS}/{tag}/{ds}_{split}_{ctx.replace(':', '-').replace('@', '_')}.jsonl"
        if not os.path.exists(path): continue
        preds = {r["id"]: r for r in load_jsonl(path)}
        rows = {ex["id"]: ex for ex in load_split(ds, split)}
        ret = load_json(f"{INDEX}/ret_{ds}_{split}_{best}.json")
        key = "correct" if ds == "obqa" else "f1"
        hit, miss = [], []
        for i, r in preds.items():
            g = set(rows[i]["gold_pids"])
            if not g: continue
            top = [p for p, _ in ret[i][:k]]
            (hit if g & set(top) else miss).append(r[key])
        out[ds] = {"hit": float(np.mean(hit)) if hit else None, "n_hit": len(hit),
                   "miss": float(np.mean(miss)) if miss else None, "n_miss": len(miss)}
    return out


# ---------------------------------------------------------------- report tables (LaTeX, written to report/tables)
TABLES = os.path.join(os.path.dirname(FIGS), "report", "tables")
TAGNAME = {"base": "Base", "qlora_ret": "QLoRA", "qlora_raft": "QLoRA-RAFT", "base_fewshot3": "Base, 3 examples"}


def preds(tag, ds, ctx, split="test"):
    p = f"{RUNS}/{tag}/{ds}_{split}_{ctx.replace(':', '-').replace('@', '_')}.jsonl"
    return {r["id"]: r for r in load_jsonl(p)} if os.path.exists(p) else None


def sig(ds, name):
    S = load_json(f"{RESULTS}/significance.json") if os.path.exists(f"{RESULTS}/significance.json") else {}
    return S.get(ds, {}).get(name)


def tex_recall(split="test"):
    R = load_json(f"{RESULTS}/recall_{split}.json")
    names = {"bm25": "BM25", "minilm": "MiniLM (dense)", "bge": "BGE-small (dense)", "hybrid": "Hybrid (RRF)", "rerank": "Hybrid + rerank"}
    L = [r"\begin{tabular}{lccccccccc}", r"\toprule",
         r" & \multicolumn{3}{c}{OpenBookQA$^\dagger$} & \multicolumn{3}{c}{QASPER} & \multicolumn{3}{c}{MultiDoc2Dial} \\",
         r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}",
         r"Retriever & R@1 & R@3 & R@5 & R@1 & R@3 & R@5 & R@1 & R@3 & R@5 \\", r"\midrule"]
    best = {d: max(R[d][m + ("+opt" if d == "obqa" else "")]["R@3"] for m in names if (m + ("+opt" if d == "obqa" else "")) in R[d]) for d in DATASETS}
    for m, nm in names.items():
        cells = []
        for d in DATASETS:
            r = R[d].get(m + "+opt" if d == "obqa" else m)
            for k in [1, 3, 5]:
                v = 100 * r[f"R@{k}"]
                cells.append(f"\\textbf{{{v:.1f}}}" if k == 3 and abs(r["R@3"] - best[d]) < 1e-9 else f"{v:.1f}")
        L.append(f"{nm} & " + " & ".join(cells) + r" \\")
    r0 = R["obqa"]["bge"]
    L += [r"\midrule", "BGE-small, OBQA stem-only query & " + " & ".join(f"{100*r0[f'R@{k}']:.1f}" for k in [1, 3, 5]) + r" & & & & & & \\",
          r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L)


def cell(m, ds, bold=False):
    if not m:
        return ["--"] if ds == "obqa" else ["--", "--"]
    if ds == "obqa":
        v = [100 * m["acc"]]
    elif ds == "qasper":
        v = [100 * m["f1"], 100 * m["em"]]
    else:
        v = [100 * m["f1"], 100 * m["rougeL"]]
    return [f"{x:.1f}" for x in v]


def tex_main(split="test"):
    R = runs(split)
    C = load_json(f"{RESULTS}/classic_obqa.json")
    AB = load_json(f"{RESULTS}/abstain.json")["runs"] if os.path.exists(f"{RESULTS}/abstain.json") else {}
    L = [r"\begin{tabular}{llccccc}", r"\toprule",
         r" & & OBQA & \multicolumn{2}{c}{QASPER} & \multicolumn{2}{c}{MultiDoc2Dial} \\",
         r"\cmidrule(lr){3-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
         r"Model & Passages in prompt & Acc. & F1 & EM & F1 & R-L \\", r"\midrule"]
    for key, nm, ctx in [("ir_fact", "Fact overlap (no training)", "best fact"), ("lr", "TF-IDF + logistic reg.", r"all facts$^\ast$"),
                         ("svm", "TF-IDF + linear SVM", r"all facts$^\ast$")]:
        L.append(f"{nm} & {ctx} & {100*C[key]['test_acc']:.1f} & -- & -- & -- & -- \\\\")
    L.append(r"\midrule")
    rows = [("A", "base", "none", "none"), ("B", "base", "best@3", "retrieved, $k{=}3$"),
            ("", "base_fewshot3", "none", "none"), ("", "base_fewshot3", "best@3", "retrieved, $k{=}3$"),
            ("C", "qlora_ret", "none", "none"), ("D", "qlora_ret", "best@3", "retrieved, $k{=}3$"),
            ("C$'$", "qlora_raft", "none", "none"), ("D$'$", "qlora_raft", "best@3", "retrieved, $k{=}3$")]
    for lab, tag, ctx, cname in rows:
        cells = sum((cell(R.get((tag, d, ctx)), d) for d in DATASETS), [])
        L.append(f"{'(' + lab + ') ' if lab else ''}{TAGNAME[tag]} & {cname} & " + " & ".join(cells) + r" \\")
    L.append(r"\midrule")
    for tag in ["base", "qlora_ret", "qlora_raft"]:
        cells = sum((cell(R.get((tag, d, "oracle:best@3")), d) for d in DATASETS), [])
        L.append(f"{TAGNAME[tag]} & gold + retrieved, $k{{=}}3$ & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L)


def tex_qasper_types(split="test"):
    R = runs(split)
    AB = load_json(f"{RESULTS}/abstain.json")["runs"] if os.path.exists(f"{RESULTS}/abstain.json") else {}
    types = ["extractive", "abstractive", "boolean", "none"]
    m0 = R[("base", "qasper", "none")]
    L = [r"\begin{tabular}{lcccc}", r"\toprule",
         "Reader ($k{=}3$) & " + " & ".join(f"{t} ({m0['n_' + t]})" for t in types) + r" \\", r"\midrule"]
    for tag in ["base", "qlora_ret", "qlora_raft"]:
        m = R[(tag, "qasper", "best@3")]
        L.append(f"{TAGNAME[tag]} & " + " & ".join(f"{100*m['f1_' + t]:.1f}" for t in types) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L)


def hit_table(tags=("base", "qlora_ret", "qlora_raft"), ctx="best@3"):
    out = {t: hit_analysis(t, ctx) for t in tags}
    L = [r"\begin{tabular}{lcccccc}", r"\toprule",
         r" & \multicolumn{2}{c}{OBQA acc.} & \multicolumn{2}{c}{QASPER F1} & \multicolumn{2}{c}{MD2D F1} \\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}"]
    h = out[tags[0]]
    L.append("Reader & " + " & ".join(f"hit ({h[d]['n_hit']}) & miss ({h[d]['n_miss']})" for d in DATASETS) + r" \\")
    L.append(r"\midrule")
    for t in tags:
        L.append(f"{TAGNAME[t]} & " + " & ".join(f"{100*out[t][d]['hit']:.1f} & {100*out[t][d]['miss']:.1f}" for d in DATASETS) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L), out


def length_stats():
    out = {}
    for ds in ["qasper", "md2d"]:
        rows = {ex["id"]: ex for ex in load_split(ds, "test")}
        for t in ["base", "qlora_ret", "qlora_raft"]:
            for c in ["none", "best@3"]:
                P = preds(t, ds, c)
                if not P: continue
                out[f"{ds}|{t}|{c}"] = {
                    "pred_words": float(np.mean([len(r["pred"].split()) for r in P.values()])),
                    "ref_words": float(np.mean([np.mean([len(a.split()) for a in rows[i]["answers"]]) for i in P])),
                    "abstain": float(np.mean([r["pred"].lower().startswith("unanswerable") for r in P.values()]))}
    return out


def md2d_by_act(tags=("base", "qlora_raft"), ctx="best@3"):
    rows = {ex["id"]: ex for ex in load_split("md2d", "test")}
    out = {}
    for t in tags:
        P = preds(t, "md2d", ctx)
        by = collections.defaultdict(list)
        for i, r in P.items():
            by[rows[i]["answer_type"]].append(r["f1"])
        out[t] = {k: (float(np.mean(v)), len(v)) for k, v in by.items()}
    return out


def fig_abstain(ctx="best@3", png=None):
    """Test F1 and abstention rate vs. tau; markers show where tau lands when chosen on dev (200 / 1,005)."""
    from matplotlib.lines import Line2D
    A = load_json(f"{RESULTS}/abstain.json")
    F = load_json(f"{RESULTS}/abstain_dev1005.json")["runs"] if os.path.exists(f"{RESULTS}/abstain_dev1005.json") else {}
    taus = A["taus"]
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.2))
    for t in ["base", "qlora_ret", "qlora_raft"]:
        r = A["runs"].get(f"{t}|{ctx}")
        if not r:
            continue
        f1 = [100 * c[0] for c in r["test_curve"]]
        rate = [100 * c[2] for c in r["test_curve"]]
        axs[0].plot(taus, f1, color=TAGCOL[t], lw=1.3, label=TAGNAME[t])
        axs[0].axhline(100 * r["greedy"]["f1"], color=TAGCOL[t], ls="--", lw=0.9)
        axs[1].plot(taus, rate, color=TAGCOL[t], lw=1.3)
        axs[1].axhline(100 * r["greedy"]["abstain"], color=TAGCOL[t], ls="--", lw=0.9)
        marks = [(r["tau"], "o", "none")]
        if f"{t}|{ctx}" in F:
            marks.append((F[f"{t}|{ctx}"]["tau"], "s", TAGCOL[t]))
        for tau, m, fc in marks:
            i = taus.index(tau)
            axs[0].plot([tau], [f1[i]], m, mec=TAGCOL[t], mfc=fc, mew=1.3, ms=5.5, zorder=5)
            axs[1].plot([tau], [rate[i]], m, mec=TAGCOL[t], mfc=fc, mew=1.3, ms=5.5, zorder=5)
    axs[0].set_ylim(36, 52)
    axs[1].axhspan(5, 16, color="gray", alpha=0.15, lw=0)
    axs[1].text(0.03, 10.5, "in the references: 5-16%", fontsize=6.5, ha="left", va="center")
    axs[0].set_ylabel("QASPER test F1 (%)")
    axs[1].set_ylabel('"Unanswerable" replies (%)')
    for ax in axs:
        ax.set_xlabel(r"abstention threshold $\tau$")
        ax.set_xlim(0, 1)
        ax.grid(alpha=.3)
    h, _ = axs[0].get_legend_handles_labels()
    h += [Line2D([], [], color="gray", ls="--", lw=0.9, label="greedy decoding"),
          Line2D([], [], color="gray", marker="o", mfc="none", ls="none", label=r"$\tau$ chosen on dev (200)")]
    if F:
        h.append(Line2D([], [], color="gray", marker="s", ls="none", label=r"$\tau$ chosen on dev (1,005)"))
    axs[0].legend(handles=h, fontsize=6.3, frameon=False, loc="lower right", ncol=2, columnspacing=0.8)
    fig.tight_layout(w_pad=1.5)
    fig.savefig(f"{FIGS}/abstain.pdf")
    if png:
        fig.savefig(png, dpi=220)
    plt.close(fig)


def tex_abstain():
    """QASPER F1 (abstention rate) for greedy decoding vs. a threshold on p(Unanswerable) chosen four ways."""
    A = load_json(f"{RESULTS}/abstain.json")["runs"]
    F = load_json(f"{RESULTS}/abstain_dev1005.json")["runs"] if os.path.exists(f"{RESULTS}/abstain_dev1005.json") else {}

    def c(f1, rate, p=None):
        mark = r"$^\dagger$" if p is not None and p < 0.05 else ""
        return f"{100*f1:.1f}{mark} ({100*rate:.0f})"
    L = [r"\begin{tabular}{llccccc}", r"\toprule",
         r" & & Greedy & \multicolumn{3}{c}{Threshold chosen on} & Best $\tau$ \\",
         r"\cmidrule(lr){4-6}",
         r"Passages ($k{=}3$) & Reader & decoding & dev, 200 & dev, 1,005 & test, cross-fit & (hindsight) \\", r"\midrule"]
    for j, (ctx, cname) in enumerate([("best@3", "retrieved"), ("oracle:best@3", "gold + retrieved")]):
        if j:
            L.append(r"\midrule")
        for i, tag in enumerate(["base", "qlora_ret", "qlora_raft"]):
            r = A[f"{tag}|{ctx}"]
            f = F.get(f"{tag}|{ctx}")
            cells = [c(r["greedy"]["f1"], r["greedy"]["abstain"]),
                     c(r["test"]["f1"], r["test"]["abstain"], r["sig_dev_vs_greedy"]["p"]),
                     c(f["test"]["f1"], f["test"]["abstain"], f["sig_dev_vs_greedy"]["p"]) if f else ("--" if F else "pending"),
                     c(r["crossfit"]["f1"], r["crossfit"]["abstain"], r["sig_crossfit_vs_greedy"]["p"]),
                     f"{100*r['oracle_tau_f1']:.1f}"]
            L.append(f"{cname if i == 0 else ''} & {TAGNAME[tag]} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L)


def tex_transfer(split="test"):
    """Training-data study: amount (mixed, 300/600/1200 per dataset) and single-dataset adapters."""
    R = runs(split)
    rows = [("none (base model)", "base"), ("300 per dataset (checkpoint, seed 1)", "qlora_raft_s1_n300"),
            ("600 per dataset (checkpoint, seed 1)", "qlora_raft_s1_n600"), ("1,200 per dataset (seed 1)", "qlora_raft_s1"),
            ("1,200 per dataset (seed 0; C$'$/D$'$)", "qlora_raft"),
            ("OpenBookQA only (1,200)", "single_obqa"), ("QASPER only (1,200)", "single_qasper"),
            ("MultiDoc2Dial only (1,200)", "single_md2d")]
    L = [r"\begin{tabular}{lcccccc}", r"\toprule",
         r" & \multicolumn{2}{c}{OBQA acc.} & \multicolumn{2}{c}{QASPER F1} & \multicolumn{2}{c}{MD2D F1} \\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
         r"QLoRA-RAFT training data & $k{=}0$ & $k{=}3$ & $k{=}0$ & $k{=}3$ & $k{=}0$ & $k{=}3$ \\", r"\midrule"]
    for i, (nm, tag) in enumerate(rows):
        if i == 5: L.append(r"\midrule")
        cells = []
        for d in DATASETS:
            for c in ["none", "best@3"]:
                m = R.get((tag, d, c))
                v = f"{100*m[MAIN[d]]:.1f}" if m else "--"
                if tag.startswith("single_") and tag.endswith(d) and m: v = r"\textbf{" + v + "}"
                cells.append(v)
        L.append(f"{nm} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L)


def tex_cost(split="test"):
    lat = load_json(f"{RESULTS}/latency.json")
    R = runs(split)
    best = load_json(f"{RESULTS}/best_retriever.json")
    rr = lambda d: lat["retriever"][d]["bge" if best[d].startswith("bge") else "hybrid+rerank"]
    rd = lambda tag, d, k: lat["reader"][tag][d][str(k)]
    L = [r"\begin{tabular}{lccc}", r"\toprule", r" & OpenBookQA & QASPER & MultiDoc2Dial \\", r"\midrule",
         "Retrieval, best retriever (ms / query) & " + " & ".join(f"{1000*rr(d):.0f}" for d in DATASETS) + r" \\",
         "Prompt tokens, $k=0$ / $k=3$ & " + " & ".join(
             f"{R[('base', d, 'none')]['prompt_tokens']:.0f} / {R[('base', d, 'best@3')]['prompt_tokens']:.0f}" for d in DATASETS) + r" \\"]
    for tag, nm in [("base", "Base model"), ("qlora", "With LoRA adapter")]:
        L.append(f"{nm}, s / query, $k=0$ / $k=3$ & " + " & ".join(
            f"{rd(tag, d, 0)['sec']:.2f} / {rd(tag, d, 3)['sec']:.2f}" for d in DATASETS) + r" \\")
    L.append("Generated tokens, base / adapter ($k=3$) & " + " & ".join(
        "1 (scored)" if d == "obqa" else f"{rd('base', d, 3)['new_tokens']:.0f} / {rd('qlora', d, 3)['new_tokens']:.0f}"
        for d in DATASETS) + r" \\")
    fast = f"{RESULTS}/train_qlora_raft_s1.json"
    T = load_json(fast if os.path.exists(fast) else f"{RESULTS}/train_qlora_raft.json")
    # the laptop GPU dropped to low power partway through every run (not a memory problem: see gpu_watch.log), so
    # report the full-power speed: median optimizer-step time over the first 100 steps, scaled to the whole run
    import numpy as np
    secs = [e["sec"] for e in T["train"]]
    step_s = float(np.median(np.diff([0.0] + secs[:100])))
    per_item = step_s / T["args"]["accum"]
    t = f"about {round(step_s * len(secs) / 60, -1):.0f} min at full GPU power ({per_item:.2f} s / example)"
    L += [r"\midrule", rf"\multicolumn{{4}}{{l}}{{Training one adapter (3,600 examples): {t}, peak {T['peak_gb']:.1f}\,GB.}} \\",
          rf"\multicolumn{{4}}{{l}}{{Adapter file 132\,MB (33.0M fp32 weights); model in GPU memory "
          rf"{lat.get('model_gb', {}).get('base', float('nan')):.1f}\,GB.}} \\",
          r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L)


def seed_stats(split="test"):
    """Second training seed: per-condition scores for seed 0 and seed 1, the seed-to-seed gap, and whether the
    RAFT-vs-retrieved comparisons (k=3 and gold passages) keep their sign and significance under seed 1."""
    from stats import compare
    R = runs(split)
    out = {}
    for base, s1 in [("qlora_ret", "qlora_ret_s1"), ("qlora_raft", "qlora_raft_s1")]:
        for d in DATASETS:
            for c in ["none", "best@3", "oracle:best@3"]:
                a, b = R.get((base, d, c)), R.get((s1, d, c))
                if a and b:
                    out[f"{base}|{d}|{c}"] = {"seed0": 100 * a[MAIN[d]], "seed1": 100 * b[MAIN[d]],
                                              "gap": 100 * (b[MAIN[d]] - a[MAIN[d]])}
    for d in DATASETS:
        for c in ["best@3", "oracle:best@3"]:
            for sfx in ["", "_s1"]:
                if R.get((f"qlora_ret{sfx}", d, c)) and R.get((f"qlora_raft{sfx}", d, c)):
                    out[f"raft_vs_ret{sfx or '_s0'}|{d}|{c}"] = compare(d, (f"qlora_ret{sfx}", c), (f"qlora_raft{sfx}", c))
    curve = {}
    for t in ["qlora_ret", "qlora_raft"]:
        for n, tag in [(300, f"{t}_s1_n300"), (600, f"{t}_s1_n600"), (1200, f"{t}_s1")]:
            for d in DATASETS:
                m = R.get((tag, d, "best@3"))
                if m:
                    curve[f"{t}|{n}|{d}"] = 100 * m[MAIN[d]]
    out["curve"] = curve
    return out


def write_all():
    os.makedirs(TABLES, exist_ok=True)
    if os.path.exists(f"{RESULTS}/abstain.json"):
        fig_abstain()
        open(f"{TABLES}/abstain.tex", "w").write(tex_abstain())
    open(f"{TABLES}/transfer.tex", "w").write(tex_transfer())
    if os.path.exists(f"{RESULTS}/latency.json") and "reader" in load_json(f"{RESULTS}/latency.json"):
        open(f"{TABLES}/cost.tex", "w").write(tex_cost())
    open(f"{TABLES}/recall.tex", "w").write(tex_recall())
    open(f"{TABLES}/main.tex", "w").write(tex_main())
    open(f"{TABLES}/qasper_types.tex", "w").write(tex_qasper_types())
    ht, hits = hit_table()
    open(f"{TABLES}/hits.tex", "w").write(ht)
    fig_recall("test")
    fig_k_curves(["base", "qlora_ret", "qlora_raft"], ["Base", "QLoRA (retrieved-context training)", "QLoRA-RAFT"])
    fig_train(["qlora_ret", "qlora_raft"], ["QLoRA", "QLoRA-RAFT"])
    extra = {"hits": hits, "lengths": length_stats(), "md2d_by_act": md2d_by_act(), "seeds": seed_stats()}
    save_json(extra, f"{RESULTS}/analysis_extra.json")
    print(main_table(["base", "qlora_ret", "qlora_raft"], ["none", "best@1", "best@3", "best@5", "oracle:best@3", "bm25@3"]))
    print(json.dumps(extra, indent=1))


if __name__ == "__main__":
    write_all()
