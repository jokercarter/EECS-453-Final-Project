"""Figures for the EECS 453 talk (U-M template), version 2. Every number is read from deck_data.json, which
deck_data.py builds from the project's result files and per-question runs. Each figure is drawn at the exact size
it is placed on the slide, so the font sizes here are the sizes the audience sees.
Usage: python make_figs_v2.py <deck_data.json> <out_dir>"""
import json
import sys

import numpy as np
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.transforms import blended_transform_factory as blend

sys.stdout.reconfigure(encoding="utf-8")
DATA, OUT = sys.argv[1], sys.argv[2]
D = json.load(open(DATA, encoding="utf-8"))

NAVY, BLUE2, ORANGE = "#00274C", "#2F65A7", "#D86018"
GRAY, KEPT, LGRAY = "#7D8798", "#687384", "#C9D0DA"
INK, BODY, MUTED, GRID, AXIS = "#1B2533", "#364152", "#5B6576", "#E3E7ED", "#8C97A8"
MAIZE_T = "#FFF3C4"
CARD_BG = "#F2F4F7"      # the deck's card fill, behind the threshold chart
MINUS = "−"
plt.rcParams.update({
    "font.family": "Calibri", "font.size": 12, "axes.titlesize": 13, "axes.labelsize": 12,
    "xtick.labelsize": 11.5, "ytick.labelsize": 11.5, "axes.edgecolor": AXIS, "axes.linewidth": 0.9,
    "axes.spines.top": False, "axes.spines.right": False, "xtick.color": BODY, "ytick.color": BODY,
    "xtick.major.size": 3, "ytick.major.size": 3, "axes.labelcolor": INK, "text.color": INK,
    "grid.color": GRID, "grid.linewidth": 0.9, "pdf.fonttype": 42, "svg.fonttype": "none",
    "mathtext.fontset": "custom", "mathtext.rm": "Calibri", "mathtext.it": "Calibri:italic",
    "mathtext.bf": "Calibri:bold", "legend.frameon": False, "legend.fontsize": 11,
    "axes.unicode_minus": True,
})


def new_fig(w, h):
    fig = plt.figure(figsize=(w, h))
    fig.patch.set_facecolor("white")
    return fig


def axes(fig, x, y, w, h):
    """Axes placed in inches from the figure's top-left corner, with a transparent background."""
    W, H = fig.get_size_inches()
    ax = fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])
    ax.patch.set_alpha(0)
    return ax


def ftext(fig, x, y, s, **kw):
    W, H = fig.get_size_inches()
    kw.setdefault("va", "top")
    return fig.text(x / W, 1 - y / H, s, **kw)


def save(fig, name, bg="white"):
    fig.savefig(f"{OUT}/{name}.png", dpi=300, facecolor=bg)
    fig.savefig(f"{OUT}/{name}.pdf", facecolor=bg)
    plt.close(fig)
    print("wrote", name)


def r1(x):
    return round(float(x) + 1e-9, 1)


def dlt(a, b):
    """Difference of the displayed (1-decimal) values, as the report computes it."""
    return r1(a) - r1(b)


def sgn(x):
    return f"{x:+.1f}".replace("-", MINUS)


def pfmt(p):
    if p < 0.001:
        e = int(np.floor(np.log10(p)))
        m = p / 10 ** e
        if m >= 9.5:
            m, e = 1, e + 1
        return f"p = {m:.0f}×10$^{{{e}}}$"
    return f"p = {p:.3f}"


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."


def light_axes(ax, grid_axis="x"):
    ax.grid(axis=grid_axis, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=4)


def ci_row(ax, x, y, lo, hi, col, mk, ms=7.5, hollow=False, lw=1.6, z=3):
    if lo is not None:
        ax.plot([lo, hi], [y, y], color=col, lw=lw, solid_capstyle="butt", zorder=z)
    ax.plot([x], [y], marker=mk, ms=ms, color=col, mfc="white" if hollow else col,
            mec=col if hollow else "white", mew=1.6 if hollow else 1.0, zorder=z + 1, ls="none")


# ================================================================== slide 2: where standard RAG loses points
def fig_mosaic():
    W, H = 7.75, 3.45
    fig = new_fig(W, H)
    panels = [("obqa", "OpenBookQA · accuracy (%)", "all 500 test questions", "correct", "wrong",
               "of all errors happen"),
              ("qasper", "QASPER · token F1 (%)", "467 test questions that have a gold passage", "F1 earned", "F1 lost",
               "of all lost F1 happens")]
    for j, (ds, title, sub, w_ok, w_bad, tail) in enumerate(panels):
        x0 = 0.5 + j * 3.75
        ax = axes(fig, x0, 0.62, 3.35, 1.9)
        b = D["hits"][ds]["base"]
        nh, nm = b["hit"]["n"], b["miss"]["n"]
        n = nh + nm
        sh, sm = b["hit"]["mean"], b["miss"]["mean"]
        wh = 100 * nh / n
        gap = 1.4
        for (a, z, s) in [(0, wh - gap / 2, sh), (wh + gap / 2, 100, sm)]:
            cx = (a + z) / 2
            ax.add_patch(Rectangle((a, 0), z - a, s, fc=KEPT, ec="none", zorder=2))
            ax.add_patch(Rectangle((a, s), z - a, 100 - s, fc=ORANGE, ec="none", zorder=2))
            ax.plot([a, z], [s, s], color="white", lw=1.6, zorder=3)
            ax.text(cx, s - 4, f"{r1(s):.1f}", ha="center", va="top", color="white", fontsize=15, fontweight="bold",
                    zorder=4)
            ax.text(cx, s - 17, w_ok, ha="center", va="top", color="white", fontsize=11.5, zorder=4)
            lost = 100 - s
            if lost * 1.9 / 100 > 0.5:
                ax.text(cx, s + lost / 2 + 5, f"{r1(lost):.1f}", ha="center", va="center", color="white",
                        fontsize=14, fontweight="bold", zorder=4)
                ax.text(cx, s + lost / 2 - 8, w_bad, ha="center", va="center", color="white", fontsize=11.5, zorder=4)
            else:
                ax.text(cx, s + lost / 2, f"{r1(lost):.1f} {w_bad}", ha="center", va="center", color="white",
                        fontsize=12, fontweight="bold", zorder=4)
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
        ax.set_yticks([0, 50, 100])
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=3)
        ftext(fig, x0, 0.02, title, fontsize=14, fontweight="bold")
        ftext(fig, x0, 0.27, sub, fontsize=11.5, color=MUTED)
        tr = blend(ax.transData, ax.transAxes)
        ax.text(wh / 2, -0.04, f"gold passage in top 3\n{100 * nh / n:.1f}% of questions (n = {nh})", transform=tr,
                ha="center", va="top", fontsize=11.5, color=INK)
        ax.text(wh + (100 - wh) / 2, -0.04, f"missed\n{100 * nm / n:.1f}% (n = {nm})", transform=tr,
                ha="center", va="top", fontsize=11.5, color=INK)
        lost_h, lost_m = nh * (100 - sh), nm * (100 - sm)
        share = 100 * lost_h / (lost_h + lost_m)
        ftext(fig, x0 + 1.68, 3.02, f"{share:.0f}% {tail}\nwith the gold passage already retrieved", fontsize=12,
              fontweight="bold", ha="center", color=INK, linespacing=1.15)
        D.setdefault("_derived", {})[f"loss_share_hit_{ds}"] = share
    save(fig, "fig_problem_mosaic")


# ================================================================== slide 3: the two corpora and the QASPER test mix
def fig_data():
    W, H = 6.1, 3.45
    fig = new_fig(W, H)
    ftext(fig, 0.0, 0.0, "Passage length (words per passage, log scale)", fontsize=13, fontweight="bold")
    ax = axes(fig, 1.95, 0.4, 3.95, 0.88)
    rows = [("obqa", "OpenBookQA facts", "1,326 facts", BLUE2),
            ("qasper", "QASPER passages", "92,914 from 1,585 papers", ORANGE)]
    for i, (ds, lab, n, col) in enumerate(rows):
        p = D["passage_words"][ds]["pct"]
        ax.plot([p["5"], p["95"]], [i, i], color=col, lw=1.6, solid_capstyle="butt", zorder=2)
        ax.add_patch(Rectangle((p["25"], i - 0.2), p["75"] - p["25"], 0.4, fc=col, ec="none", alpha=0.35, zorder=2))
        ax.plot([p["50"]], [i], "o", ms=8, color=col, mec="white", mew=1.2, zorder=3)
        ax.text(p["50"], i - 0.3, f"median {p['50']:.0f}", ha="center", va="bottom", fontsize=11.5,
                fontweight="bold", color=col)
        tr = blend(ax.transAxes, ax.transData)
        ax.text(-0.03, i + 0.04, lab, transform=tr, ha="right", va="center", fontsize=12, color=INK)
        ax.text(-0.03, i + 0.42, n, transform=tr, ha="right", va="center", fontsize=10.5, color=MUTED)
    ax.set_xscale("log")
    ax.set_xlim(3, 230)
    ax.set_xticks([3, 5, 10, 20, 50, 100, 200])
    ax.set_xticklabels(["3", "5", "10", "20", "50", "100", "200"])
    ax.minorticks_off()
    ax.set_ylim(1.6, -0.75)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    light_axes(ax)
    ftext(fig, 5.9, 1.52, "box: middle 50% · line: 5th–95th percentile", fontsize=10.5, color=MUTED, ha="right")
    ftext(fig, 0.0, 1.8, "QASPER test sample (500 questions) by answer type", fontsize=13, fontweight="bold")
    ax = axes(fig, 1.95, 2.15, 3.55, 0.98)
    types = [("extractive", "extractive"), ("abstractive", "abstractive"), ("boolean", "yes / no"),
             ("none", "unanswerable")]
    tc, tg = D["type_counts"], D["type_with_gold"]
    for i, (t, lab) in enumerate(types):
        g, ng = tg[t], tc[t] - tg[t]
        ax.barh(i, g, height=0.62, color=BLUE2, zorder=2)
        if ng:
            ax.barh(i, ng, left=g, height=0.62, color="white", edgecolor=GRAY, hatch="////", lw=0.8, zorder=2)
        ax.text(tc[t] + 4, i, f"{tc[t]}" + (f"  ({ng} without a gold passage)" if ng else ""), va="center",
                fontsize=11, color=INK)
        tr = blend(ax.transAxes, ax.transData)
        ax.text(-0.03, i, lab, transform=tr, ha="right", va="center", fontsize=12, color=INK)
    ax.set_xlim(0, 300)
    ax.set_ylim(3.5, -0.5)
    ax.set_yticks([])
    ax.set_xticks([])
    for sp in ("left", "bottom"):
        ax.spines[sp].set_visible(False)
    tot_ng = sum(tc[t] - tg[t] for t, _ in types)
    leg = [Patch(fc=BLUE2, label="has a gold passage"),
           Patch(fc="white", ec=GRAY, hatch="////", label=f"no gold passage ({tot_ng}; left out of Recall@k)")]
    fig.legend(handles=leg, loc="lower left", bbox_to_anchor=(0.0, 0.0), ncol=2, fontsize=10.5,
               handlelength=1.2, columnspacing=1.0, borderaxespad=0.0, borderpad=0.0)
    save(fig, "fig_data")


# ================================================================== slide 6: choosing the abstention threshold on dev
def fig_tau():
    W, H = 5.1, 1.5
    fig = new_fig(W, H)
    fig.patch.set_facecolor(CARD_BG)
    ax = axes(fig, 0.55, 0.1, 4.4, 1.0)
    r = D["abstain"]["runs"]["seed 0"]
    taus = np.array(D["abstain"]["taus"])
    f1 = np.array(r["dev_f1"])
    lo, hi = r["dev_tau_boot_iqr"]
    ax.axvspan(lo - 0.006, hi + 0.006, color=MAIZE_T, zorder=0)
    ax.plot(taus, f1, color=NAVY, lw=2.2, zorder=3)
    k = int(np.argmax(f1))
    assert abs(taus[k] - r["tau"]) < 1e-9, "tau must be the dev argmax"
    ax.plot([taus[k]], [f1[k]], "o", ms=7, color=NAVY, mec="white", mew=1.2, zorder=4)
    ax.annotate(f"$\\tau$ = {taus[k]:.2f}: best val F1 ({f1[k]:.1f})", (taus[k], f1[k]), xytext=(20, -9),
                textcoords="offset points", fontsize=11.5, fontweight="bold", color=NAVY, va="top")
    ax.annotate("shaded: middle 50% of bootstrap re-picks", (taus[k], f1[k]), xytext=(20, -26),
                textcoords="offset points", fontsize=10.5, color=MUTED, va="top")
    ax.annotate(f"always “Unanswerable”: {f1[0]:.1f}", (0, f1[0]), xytext=(8, 0), textcoords="offset points",
                fontsize=10.5, color=MUTED, va="center", zorder=2,
                bbox=dict(boxstyle="square,pad=0.15", fc=CARD_BG, ec="none"))
    ax.annotate(f"never “Unanswerable”: {f1[-1]:.1f}", (1, f1[-1]), xytext=(0, 4), textcoords="offset points",
                fontsize=10.5, color=MUTED, ha="right", va="bottom")
    ax.set_xlim(0, 1)
    ax.set_ylim(8, 52)
    ax.set_yticks([10, 30, 50])
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xticklabels(["0", "0.2", "0.4", "0.6", "0.8", "1"])
    ax.set_xlabel("threshold $\\tau$ on $p_{\\mathrm{un}}$ = P(“Unanswerable”)", fontsize=11, labelpad=1)
    ax.set_ylabel("val F1, seed 0", fontsize=10.5)
    light_axes(ax, "y")
    save(fig, "fig_tau", bg=CARD_BG)


# ================================================================== slide 8: RQ1, Recall@k
def fig_recall():
    W, H = 12.13, 4.3
    fig = new_fig(W, H)
    ks = np.array(D["recall_ks"])
    S2N = dict(color=ORANGE, lw=1.8, ls=(0, (4, 2.5)), marker="^", ms=6)
    S1 = dict(color=BLUE2, lw=2.2, marker="s", ms=6)
    FIN = dict(color=NAVY, lw=3.2, marker="o", ms=7.5)
    meta = {"obqa": ("OpenBookQA", "500 test questions · standard: BGE-small, per-option queries"),
            "qasper": ("QASPER", "467 questions with a gold passage · standard: hybrid + rerank")}
    for j, ds in enumerate(["obqa", "qasper"]):
        R = D["recall"][ds]
        std = R["_standard"]
        x0 = 0.7 + j * 6.05
        ax = axes(fig, x0, 0.98, 5.15, 2.82)
        ax.axvspan(2.62, 3.42, color=MAIZE_T, zorder=0)
        ax.text(3.0, 99, "reader sees top 3", ha="center", va="top", fontsize=10.5, color=MUTED)
        for nm in ["BM25", "MiniLM", "BGE-small", "Hybrid", "Hybrid + rerank"]:
            if nm != std:
                ax.plot(ks, R[nm], color=LGRAY, lw=1.3, zorder=1)
        ax.plot(ks, R[std], color=GRAY, lw=2.2, marker="o", ms=5.5, mec="white", mew=0.8, zorder=2)
        ax.plot(ks, R["Stage 2 without LLM judge"], zorder=3, mec="white", mew=0.8, **S2N)
        ax.plot(ks, R["Stage 1: + LLM judge"], zorder=3, mec="white", mew=0.8, **S1)
        ax.plot(ks, R["Stage 2: final"], zorder=4, mec="white", mew=0.8, **FIN)
        s3, m3, f3 = R[std][1], R["Stage 1: + LLM judge"][1], R["Stage 2: final"][1]
        ax.annotate(f"{r1(f3):.1f}", (3, f3), xytext=(0, 8), textcoords="offset points", ha="center", va="bottom",
                    fontsize=12, fontweight="bold", color=NAVY, bbox=dict(fc="white", ec="none", pad=0.4), zorder=6)
        ax.annotate(f"{r1(s3):.1f}", (3, s3), xytext=(0, -9), textcoords="offset points", ha="center", va="top",
                    fontsize=12, fontweight="bold", color=GRAY, bbox=dict(fc="white", ec="none", pad=0.4), zorder=6)
        mc = D["mcnemar"][ds]
        rows = [("At k = 3", "R@3", "gain", "McNemar", dict(color=MUTED), True),
                ("standard", f"{r1(s3):.1f}", "", "", dict(color=GRAY), False),
                ("+ LLM judge", f"{r1(m3):.1f}", sgn(dlt(m3, s3)), pfmt(mc["std_vs_s1"]["p"]),
                 dict(color=BLUE2), False),
                ("+ fine-tuned", f"{r1(f3):.1f}", sgn(dlt(f3, m3)), pfmt(mc["s1_vs_s2"]["p"]), dict(color=NAVY),
                 False),
                ("total", "", sgn(dlt(f3, s3)), pfmt(mc["std_vs_s2"]["p"]), dict(color=NAVY, fontweight="bold"), False)]
        cx = [0.50, 0.73, 0.835, 0.855]
        for i, (a, b, c, d, kw, hdr) in enumerate(rows):
            y = 0.30 - i * 0.066
            fs = 10.5 if hdr else 11.5
            ax.text(cx[0], y, a, transform=ax.transAxes, ha="left", va="center", fontsize=fs,
                    **({**kw, "fontweight": "bold"} if hdr else kw))
            ax.text(cx[1], y, b, transform=ax.transAxes, ha="right", va="center", fontsize=fs, **kw)
            ax.text(cx[2], y, c, transform=ax.transAxes, ha="right", va="center", fontsize=fs, **kw)
            ax.text(cx[3], y, d, transform=ax.transAxes, ha="left", va="center", fontsize=fs - 0.5, **kw)
        ax.add_patch(Rectangle((cx[0] - 0.015, 0.0), 1.0 - cx[0] + 0.015, 0.30 + 0.04, transform=ax.transAxes,
                               fc="white", ec="none", zorder=1.5))
        ax.plot([cx[0], 1.0], [0.30 - 0.033, 0.30 - 0.033], transform=ax.transAxes, color=LGRAY, lw=0.8,
                zorder=2)
        ax.set_xscale("log")
        ax.set_xlim(0.85, 24)
        ax.set_xticks(ks)
        ax.set_xticklabels([str(k) for k in ks])
        ax.minorticks_off()
        ax.set_ylim(20, 100)
        ax.set_yticks([20, 40, 60, 80, 100])
        ax.set_xlabel("k: passages retrieved", fontsize=12)
        ax.set_ylabel("Recall@k (%)", fontsize=12)
        light_axes(ax, "y")
        ftext(fig, x0 - 0.05, 0.6, meta[ds][0], fontsize=15, fontweight="bold")
        ftext(fig, x0 + (1.35 if ds == "obqa" else 0.86), 0.63, meta[ds][1], fontsize=11.5, color=MUTED)
    leg = [Line2D([], [], color=LGRAY, lw=1.3, label="other untrained retrievers"),
           Line2D([], [], color=GRAY, lw=2.2, marker="o", ms=5.5, mec="white", label="best untrained (standard)"),
           Line2D([], [], label="stage 1: + LLM judge (no training)", mec="white", **S1),
           Line2D([], [], label="stage 2: + fine-tuned models (final)", mec="white", **FIN),
           Line2D([], [], label="ablation: stage 2 without the LLM judge", mec="white", **S2N)]
    fig.legend(handles=leg, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=11.5,
               handlelength=2.4, columnspacing=1.6, borderaxespad=0.1)
    save(fig, "fig_recall")


# ================================================================== slide 10: RQ2 and every baseline, with 95% CIs
def fig_results():
    W, H = 12.13, 4.55
    fig = new_fig(W, H)
    S, V, ST = D["systems"], D["vs_final"], D["steps"]
    slots = [("hdr", "ADDING THE FIXES IN ORDER", "gain over the row above"),
             ("A", "(A) Base reader, no passages", "#AEB6C2", "o"),
             ("B", "(B) Standard RAG: + standard retriever", GRAY, "o"),
             ("B2", "+ my retriever (fix 1)", BLUE2, "o"),
             ("final", "+ QLoRA-RAFT reader, τ (fix 2) = mine", NAVY, "o"),
             ("gap",),
             ("hdr", "OTHER BASELINES", "mine − row"),
             ("C", "(C) QLoRA, no passages", GRAY, "o"),
             ("D", "(D) QLoRA + standard retriever (proposal)", GRAY, "o"),
             ("Dp", "(D′) QLoRA-RAFT + standard retriever", GRAY, "o"),
             ("tfidf", "TF-IDF + logistic regression", GRAY, "o"),
             ("gap",),
             ("gold", "Ceiling: QLoRA-RAFT + gold passages", MUTED, "D")]
    step_of = {"B": "retrieval (A->B)", "B2": "fix1 (B->B2)", "final": "fix2 (B2->final)"}
    ny = len(slots)
    yB = [i for i, s in enumerate(slots) if s[0] == "B"][0]
    yF = [i for i, s in enumerate(slots) if s[0] == "final"][0]
    cols = [("obqa", "OpenBookQA accuracy (%)", 3.0, 2.65, (74, 97), [75, 80, 85, 90, 95]),
            ("qasper", "QASPER token F1 (%)", 7.55, 2.65, (14, 66), [20, 30, 40, 50, 60])]
    top, h = 0.45, 3.5
    axs = []
    for ds, title, x0, w, lim, ticks in cols:
        ax = axes(fig, x0, top, w, h)
        axs.append(ax)
        ax.set_xlim(*lim)
        ax.set_ylim(ny - 0.5, -0.5)
        ax.set_xticks(ticks)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        light_axes(ax)
        ftext(fig, x0, 0.05, title, fontsize=13, fontweight="bold")
        g = S[ds]["gold"]["mean"]
        ax.axvline(g, color=MUTED, lw=1.1, ls=(0, (3, 2.5)), zorder=1)
        tr = blend(ax.transAxes, ax.transData)
        span = lim[1] - lim[0]
        lab_w = 0.36 / w * span                     # a value label is about 0.36 in wide
        dx = (w + 0.08) / w                          # step / Δ column, just right of the axes
        bx = (w + 0.92) / w                          # bracket column
        for y, sl in enumerate(slots):
            if sl[0] == "gap":
                continue
            if sl[0] == "hdr":
                ax.text(dx, y + 0.1, sl[2], transform=tr, ha="left", va="center", fontsize=10.5, color=MUTED)
                if ds == "obqa":
                    ax.text(-3.0 / w, y + 0.1, sl[1], transform=tr, ha="left", va="center", fontsize=10.5,
                            fontweight="bold", color=MUTED)
                continue
            key, lab, col, mk = sl
            mine = key == "final"
            if ds == "obqa":
                ax.text(-0.04, y, lab, transform=tr, ha="right", va="center", fontsize=12,
                        fontweight="bold" if mine else "normal", color=INK if (mine or key == "gold") else BODY,
                        style="italic" if key == "gold" else "normal")
            if key == "tfidf":
                if ds == "obqa":
                    ax.annotate(f"← {D['tfidf_lr_obqa']:.1f} (off scale)", (lim[0], y), xytext=(3, 0),
                                textcoords="offset points", va="center", fontsize=11, color=GRAY)
                else:
                    ax.text(lim[0] + 0.01 * span, y, "multiple choice only", va="center", fontsize=10.5,
                            color=MUTED, style="italic")
                ax.text(dx, y, "—", transform=tr, ha="left", va="center", fontsize=11, color=MUTED)
                continue
            s = S[ds][key]
            ax.plot([s["lo"], s["hi"]], [y, y], color=col, lw=2.6 if mine else 1.8, solid_capstyle="butt", zorder=3)
            for e in (s["lo"], s["hi"]):
                ax.plot([e, e], [y - 0.17, y + 0.17], color=col, lw=1.3, zorder=3)
            ax.plot([s["mean"]], [y], marker=mk, ms=9.5 if mine else 7.5, color=col if mk == "o" else "white",
                    mec=col if mk == "D" else "white", mew=1.6 if mk == "D" else 1.0, zorder=4, ls="none")
            if mine:
                s2 = S[ds]["final_s1"]["mean"]
                ax.plot([s2], [y], "o", ms=8.5, mfc="white", mec=NAVY, mew=1.7, zorder=5)
            left_ok = s["lo"] - 0.012 * span - lab_w > lim[0]
            vx, ha = (s["lo"] - 0.012 * span, "right") if left_ok else (s["hi"] + 0.012 * span, "left")
            ax.text(vx, y, f"{r1(s['mean']):.1f}", ha=ha, va="center", fontsize=11.5,
                    fontweight="bold" if mine else "normal", color=NAVY if mine else BODY, zorder=4)
            # right-hand column: the step gain for the build-up rows, mine − row for the others
            if key in step_of:
                v = ST[ds][step_of[key]]
            elif key != "final" and key != "A":
                v = V[ds][key]
            else:
                v = None
            if v is not None:
                sig = v["p"] < 0.05
                c = (NAVY if v["diff"] > 0 else ORANGE) if sig else MUTED
                ax.text(dx, y, f"{sgn(v['diff'])} {stars(v['p'])}", transform=tr, ha="left", va="center",
                        fontsize=11.5, color=c, fontweight="bold" if (sig or mine) else "normal")
        # bracket: mine vs standard RAG (B)
        ax.plot([bx, bx], [yB, yF], transform=tr, color=NAVY, lw=1.3, clip_on=False)
        for yy in (yB, yF):
            ax.plot([bx - 0.03, bx], [yy, yy], transform=tr, color=NAVY, lw=1.3, clip_on=False)
        v = V[ds]["B"]
        ax.text(bx + 0.03, (yB + yF) / 2 - 0.22, f"{sgn(v['diff'])} {stars(v['p'])}", transform=tr, ha="left",
                va="center", fontsize=12, fontweight="bold", color=NAVY)
        ax.text(bx + 0.03, (yB + yF) / 2 + 0.3, "mine − (B)", transform=tr, ha="left", va="center", fontsize=10.5,
                color=MUTED)
    inv = fig.transFigure.inverted()
    y_hi = inv.transform(axs[0].transData.transform((80, yF - 0.48)))[1]
    y_lo = inv.transform(axs[0].transData.transform((80, yF + 0.48)))[1]
    fig.patches.append(Rectangle((0.0, y_lo), 1.0, y_hi - y_lo, transform=fig.transFigure, fc=MAIZE_T, ec="none",
                                 zorder=-1))
    leg = [Line2D([], [], color=INK, lw=1.8, marker="o", ms=7, mec="white", label="mean with 95% bootstrap CI"),
           Line2D([], [], ls="none", marker="o", ms=8.5, mfc="white", mec=NAVY, mew=1.7, label="mine, second training seed"),
           Line2D([], [], color=MUTED, lw=1.1, ls=(0, (3, 2.5)), label="gold-passage ceiling")]
    fig.legend(handles=leg, loc="lower left", bbox_to_anchor=(0.0, 0.0), ncol=3, fontsize=11, handlelength=1.8,
               columnspacing=1.4, borderaxespad=0.05)
    ftext(fig, W - 0.02, H - 0.24, "Gains: paired bootstrap over the same test questions · *** p < 0.001 · "
          "** p < 0.01 · * p < 0.05", fontsize=10.5, color=MUTED, ha="right")
    save(fig, "fig_results")


# ================================================================== slide 11: what drives the gains, what the threshold trades
def fig_analysis():
    W, H = 12.13, 4.62
    fig = new_fig(W, H)
    # (a) hit / miss under the standard retriever
    ftext(fig, 0.0, 0.0, "(a) The tuned reader gains even when\nthe gold passage was missed", fontsize=13.5, fontweight="bold",
          linespacing=1.1)
    leg = [Line2D([], [], color=GRAY, marker="o", ms=7, lw=1.6, mec="white", label="base reader"),
           Line2D([], [], color=BLUE2, marker="s", ms=7, lw=1.6, mec="white", label="QLoRA-RAFT reader")]
    fig.legend(handles=leg, loc="upper left", bbox_to_anchor=(0.0, 1 - 0.58 / H), ncol=2, fontsize=11,
               handlelength=1.6, columnspacing=1.0, borderaxespad=0.0)
    sub = [("obqa", "OpenBookQA accuracy (%)", (68, 100), [70, 80, 90, 100]),
           ("qasper", "QASPER F1 (%)", (12, 66), [20, 40, 60])]
    for j, (ds, title, lim, ticks) in enumerate(sub):
        ax = axes(fig, 1.35, 1.2 + j * 1.6, 2.3, 0.9)
        Hh = D["hits"][ds]
        rows = [("hit", f"gold in top 3\n(n = {Hh['base']['hit']['n']})"),
                ("miss", f"missed\n(n = {Hh['base']['miss']['n']})")]
        for i, (k, lab) in enumerate(rows):
            b, r = Hh["base"][k], Hh["raft"][k]
            ci_row(ax, b["mean"], i - 0.17, b["lo"], b["hi"], GRAY, "o")
            ci_row(ax, r["mean"], i + 0.17, r["lo"], r["hi"], BLUE2, "s")
            ax.text(max(r["hi"], b["hi"]) + (lim[1] - lim[0]) * 0.03, i, sgn(dlt(r["mean"], b["mean"])),
                    va="center", fontsize=12, fontweight="bold", color=BLUE2)
            ax.text(-0.04, i, lab, transform=blend(ax.transAxes, ax.transData), ha="right", va="center",
                    fontsize=11.5, color=INK, linespacing=1.05)
        ax.set_xlim(*lim)
        ax.set_ylim(1.55, -0.6)
        ax.set_xticks(ticks)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        light_axes(ax)
        ax.set_title(title, fontsize=11.5, color=BODY, loc="left", pad=3)
    ftext(fig, 0.0, H - 0.28, "Hits and misses of the standard retriever, k = 3", fontsize=10.5, color=MUTED)

    # (b) QASPER answer types
    xb = 4.3
    ftext(fig, xb, 0.0, "(b) Gains on extractive and abstractive;\nfewer abstentions cost unanswerable F1", fontsize=13.5,
          fontweight="bold", linespacing=1.1)
    T, tc = D["types"], D["type_counts"]
    ser = [("base_std", GRAY, "o", -0.24, "base reader, standard retriever"),
           ("raft_std", BLUE2, "s", 0.0, "QLoRA-RAFT, standard retriever (D′)"),
           ("final", NAVY, "D", 0.24, "mine (my retriever and τ)")]
    leg = [Line2D([], [], color=c, marker=m, ms=7, lw=1.6, mec="white", label=l) for _, c, m, _, l in ser]
    fig.legend(handles=leg, loc="upper left", bbox_to_anchor=(xb / W, 1 - 0.58 / H), ncol=1, fontsize=10.5,
               handlelength=1.6, borderaxespad=0.0, labelspacing=0.25)
    ax = axes(fig, xb + 1.3, 1.36, 2.15, 2.6)
    types = [("extractive", "extractive"), ("abstractive", "abstractive"), ("boolean", "yes / no"),
             ("none", "unanswerable")]
    for i, (t, lab) in enumerate(types):
        for key, col, mk, off, _ in ser:
            s = T[key][t]
            ci_row(ax, s["mean"], i + off, s["lo"], s["hi"], col, mk, ms=7)
        d = dlt(T["final"][t]["mean"], T["raft_std"][t]["mean"])
        ax.text(1.04, i + 0.24, sgn(d), transform=blend(ax.transAxes, ax.transData), va="center", fontsize=12,
                fontweight="bold", color=NAVY if d > 0.5 else (ORANGE if d < -0.5 else MUTED))
        ax.text(-0.04, i, f"{lab}\n(n = {tc[t]})", transform=blend(ax.transAxes, ax.transData), ha="right",
                va="center", fontsize=11.5, color=INK, linespacing=1.05)
    ax.text(1.04, -0.62, "mine − D′", transform=blend(ax.transAxes, ax.transData), fontsize=10.5, color=MUTED,
            va="center")
    ax.set_xlim(0, 100)
    ax.set_ylim(3.55, -0.75)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    light_axes(ax)
    ax.set_xlabel("QASPER F1 (%), 95% CI", fontsize=11.5)

    # (c) abstention under greedy decoding vs the dev threshold, two training seeds; F1 under each rule as a table
    xc = 8.5
    ftext(fig, xc, 0.0, "(c) A per-run val threshold brings both\nseeds to the same abstention rate", fontsize=13.5,
          fontweight="bold", linespacing=1.1)
    A_ = D["abstain"]["runs"]
    seeds = [("seed 0", NAVY, "seed 0\n(reported)"), ("seed 1", BLUE2, "seed 1")]
    leg = [Line2D([], [], ls="none", marker="o", ms=7.5, mfc="white", mec=GRAY, mew=1.6, label="greedy decoding"),
           Line2D([], [], ls="none", marker="o", ms=7.5, color=NAVY, mec="white", label="τ chosen on val")]
    fig.legend(handles=leg, loc="upper left", bbox_to_anchor=(xc / W, 1 - 0.58 / H), ncol=2, fontsize=11,
               handlelength=1.0, columnspacing=1.2, borderaxespad=0.0)
    ax = axes(fig, xc + 0.9, 1.25, 2.7, 1.05)
    credit = A_["seed 0"]["test_unans_credit"]
    ax.axvline(credit, color=GRAY, lw=1.1, ls=(0, (2, 2)), zorder=1)
    ax.text(credit + 0.8, -0.5, f"any annotator: {credit:.0f}%", ha="left", va="center", fontsize=10.5, color=MUTED)
    for i, (nm, col, lab) in enumerate(seeds):
        r = A_[nm]
        g, t = r["greedy"]["abstain"], r["test"]["abstain"]
        ax.annotate("", xy=(t + 1.2, i), xytext=(g - 1.2, i),
                    arrowprops=dict(arrowstyle="-|>", color=col, lw=1.6, mutation_scale=12, shrinkA=0, shrinkB=0),
                    zorder=2)
        ci_row(ax, g, i, None, None, col, "o", ms=8, hollow=True)
        ci_row(ax, t, i, None, None, col, "o", ms=8.5)
        ax.text(g + 1.8, i, f"{g:.0f}%", va="center", ha="left", fontsize=11.5, color=col)
        ax.text(t - 1.8, i, f"{t:.0f}%", va="center", ha="right", fontsize=11.5, color=col, fontweight="bold")
        ax.text(-0.04, i, lab, transform=blend(ax.transAxes, ax.transData), ha="right", va="center",
                fontsize=11.5, color=INK, linespacing=1.05)
        ax.text(max((g + t) / 2, credit + 5.5), i + 0.36, f"τ = {r['tau']:.2f}", ha="center", va="center",
                fontsize=10.5, color=col)
    ax.set_xlim(0, 52)
    ax.set_ylim(1.62, -0.8)
    ax.set_xticks([0, 10, 20, 30, 40, 50])
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    light_axes(ax)
    ax.set_title("answered “Unanswerable” (%)", fontsize=11.5, color=BODY, loc="left", pad=3)
    # F1 under each decision rule, with the paired-bootstrap change from greedy decoding
    ftext(fig, xc, 2.78, "QASPER test F1 (%) under each rule", fontsize=11.5, color=BODY)
    cols = [(9.6, "greedy"), (10.3, "τ chosen\non val"), (11.05, "τ − greedy"), (11.8, "best τ\non test*")]
    for x, hd in cols:
        ftext(fig, x, 3.06, hd, fontsize=10.5, color=MUTED, ha="center", linespacing=1.0)
    W_, H_ = fig.get_size_inches()
    fig.add_artist(Line2D([xc / W_, 12.13 / W_], [1 - 3.46 / H_, 1 - 3.46 / H_], color=LGRAY, lw=0.9))
    for i, (nm, col, lab) in enumerate(seeds):
        r = A_[nm]
        y = 3.55 + i * 0.3
        ftext(fig, xc, y, nm, fontsize=11.5, color=INK)
        sg = r["sig_dev_vs_greedy"]
        sig = sg["p"] < 0.05
        cells = [(f"{r['greedy']['f1']:.1f}", BODY, "normal"), (f"{r['test']['f1']:.1f}", col, "bold"),
                 (f"{sgn(100 * sg['diff'])} {stars(sg['p'])}", NAVY if sig else MUTED, "bold" if sig else "normal"),
                 (f"{r['oracle_tau_f1']:.1f}", BODY, "normal")]
        for (x, _), (s, c, wt) in zip(cols, cells):
            ftext(fig, x, y, s, fontsize=11.5, color=c, ha="center", fontweight=wt)
    ftext(fig, xc, H - 0.44, "QASPER test · τ chosen on 1,005 val questions\nτ − greedy: paired bootstrap · *upper bound",
          fontsize=10.5, color=MUTED, linespacing=1.15)
    save(fig, "fig_analysis")


# ================================================================== RQ2 + RQ3: my best system vs the basic baselines
LIGHTNAVY = "#6F93CF"


def _sigtxt(v):
    if 0.04 <= v["p"] < 0.06:                    # borderline: show the p-value, not a star
        return f"{sgn(v['diff'])} (p = {v['p']:.2f})", MUTED, "normal"
    sig = v["p"] < 0.05
    return f"{sgn(v['diff'])} {stars(v['p'])}", (NAVY if sig else MUTED), ("bold" if sig else "normal")


def fig_final():
    W, H = 12.13, 4.28
    fig = new_fig(W, H)
    WPd, OB = D["wholepaper"], D["obqa_best"]
    SQ, VQ, SO = WPd["systems"], WPd["vs"], D["systems"]["obqa"]
    # rows: (key, label, colour, value dict, seeds, diff dict)
    rows = [("hdr", "OPENBOOKQA · accuracy (%) · 500 test questions"),
            ("A", "(A) Base Qwen3-4B, no passages", "#AEB6C2", SO["A"], None, OB["vs_A"]),
            ("B", "(B) Standard RAG: + standard retriever", GRAY, SO["B"], None, OB["vs_B"]),
            ("mine", "Mine: my retriever + QLoRA reader", NAVY, OB["mean"], (OB["s0"], OB["s1"]), None),
            ("gap",),
            ("hdr", "QASPER · token F1 (%) · 500 test questions, 293 papers"),
            ("A", "(A) Base Qwen3-4B, no passages", "#AEB6C2", SQ["A"], None, VQ["wp_mean - A"]),
            ("B", "(B) Standard RAG: + standard retriever", GRAY, SQ["B"], None, VQ["wp_mean - B"]),
            ("mine", "Mine: whole paper + decision layer", NAVY, SQ["wp_mean"], (SQ["wp_s0"], SQ["wp_s1"]), None)]
    ny = len(rows)
    x0, w, top, h = 2.95, 3.0, 0.62, 3.2
    lim = (14, 97)
    span = lim[1] - lim[0]
    ax = axes(fig, x0, top, w, h)
    ax.set_xlim(*lim)
    ax.set_ylim(ny - 0.5, -0.5)
    ax.set_xticks([20, 30, 40, 50, 60, 70, 80, 90])
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    light_axes(ax)
    ax.set_xlabel("test score (%)", fontsize=11.5, labelpad=2)
    ftext(fig, 0.0, 0.0, "(a) My best system beats both basic baselines", fontsize=13.5, fontweight="bold")
    ftext(fig, 0.0, 0.27, "mean of 2 training seeds with 95% CI · hollow: each seed", fontsize=10.5, color=MUTED)
    tr = blend(ax.transAxes, ax.transData)
    dx = (w + 0.12) / w
    lab_w = 0.36 / w * span
    inv = fig.transFigure.inverted()
    for y, r in enumerate(rows):
        if r[0] == "gap":
            continue
        if r[0] == "hdr":
            ax.text(-x0 / w, y + 0.12, r[1], transform=tr, ha="left", va="center", fontsize=10.5, fontweight="bold",
                    color=MUTED)
            ax.text(dx, y + 0.12, "mine − row", transform=tr, ha="left", va="center", fontsize=10.5, color=MUTED)
            continue
        key, lab, col, s, seeds, v = r
        mine = key == "mine"
        if mine:
            y_hi = inv.transform(ax.transData.transform((50, y - 0.5)))[1]
            y_lo = inv.transform(ax.transData.transform((50, y + 0.5)))[1]
            fig.patches.append(Rectangle((0.0, y_lo), 7.95 / W, y_hi - y_lo, transform=fig.transFigure, fc=MAIZE_T,
                                         ec="none", zorder=-1))
        ax.text(-0.03, y, lab, transform=tr, ha="right", va="center", fontsize=11.5,
                fontweight="bold" if mine else "normal", color=INK if mine else BODY)
        ax.plot([s["lo"], s["hi"]], [y, y], color=col, lw=2.6 if mine else 1.8, solid_capstyle="butt", zorder=3)
        for e in (s["lo"], s["hi"]):
            ax.plot([e, e], [y - 0.17, y + 0.17], color=col, lw=1.3, zorder=3)
        ax.plot([s["mean"]], [y], "o", ms=9.5 if mine else 7.5, color=col, mec="white", mew=1.0, zorder=4)
        if seeds:   # seed 0 above the row, seed 1 below, so close seeds do not overlap
            for sd, dy in zip(seeds, (-0.33, 0.33)):
                ax.plot([sd["mean"]], [y + dy], "o", ms=5.0, mfc="white", mec=col, mew=1.3, zorder=5)
        left_ok = s["lo"] - 0.02 * span - lab_w > lim[0]
        vx, ha = (s["lo"] - 0.02 * span, "right") if left_ok else (s["hi"] + 0.02 * span, "left")
        ax.text(vx, y, f"{r1(s['mean']):.1f}", ha=ha, va="center", fontsize=12 if mine else 11.5,
                fontweight="bold" if mine else "normal", color=NAVY if mine else BODY, zorder=4)
        if v is not None:
            txt, c, wt = _sigtxt(v)
            big = key == "B"
            ax.text(dx, y, txt, transform=tr, ha="left", va="center", fontsize=13 if big else 11.5, color=c,
                    fontweight=wt, bbox=dict(fc=MAIZE_T, ec="none", pad=1.5) if big else None)
            ax.text(dx + 1.0 / w, y, f"[{v['lo']:.1f}, {v['hi']:.1f}]", transform=tr, ha="left", va="center",
                    fontsize=10.5, color=MUTED)
    # ---------------- (b) QASPER: where the gain over standard RAG comes from
    xb, wb = 10.15, 1.2
    ftext(fig, 8.25, 0.0, "(b) QASPER: gain over standard RAG", fontsize=13.5, fontweight="bold")
    ftext(fig, 8.25, 0.27, "mine − (B), F1 points, 95% CI", fontsize=10.5, color=MUTED)
    SS = WPd["subsets"]
    brow = [("hdr", "STANDARD RETRIEVER'S TOP 3"),
            ("standard_hit", "gold passage found"), ("standard_miss", "gold passage missed"),
            ("gap",),
            ("hdr", "ANSWER TYPE"),
            ("type_extractive", "extractive"), ("type_abstractive", "abstractive"), ("type_boolean", "yes / no"),
            ("type_none", "unanswerable")]
    axb = axes(fig, xb, top, wb, h)
    nb = len(brow)
    axb.set_xlim(-4, 40)
    axb.set_ylim(nb - 0.5, -0.5)
    axb.set_xticks([0, 20, 40])
    axb.set_xticklabels(["0", "+20", "+40"])
    axb.set_yticks([])
    axb.spines["left"].set_visible(False)
    light_axes(axb)
    axb.axvline(0, color=AXIS, lw=1.0, zorder=1)
    axb.set_xlabel("F1 points", fontsize=11.5, labelpad=2)
    trb = blend(axb.transAxes, axb.transData)
    for y, r in enumerate(brow):
        if r[0] == "gap":
            continue
        if r[0] == "hdr":
            axb.text(-1.9 / wb, y + 0.12, r[1], transform=trb, ha="left", va="center", fontsize=10.5,
                     fontweight="bold", color=MUTED)
            continue
        sub = SS[r[0]]
        v = sub["wp-B"]
        sig = v["p"] < 0.05
        col = NAVY if sig else LIGHTNAVY
        axb.plot([v["lo"], v["hi"]], [y, y], color=col, lw=1.8, solid_capstyle="butt", zorder=3)
        axb.plot([v["diff"]], [y], "o", ms=7.5, color=col, mec="white", mew=1.0, zorder=4)
        axb.text(-0.04, y - 0.13, f"{r[1]} ({sub['n']})", transform=trb, ha="right", va="center", fontsize=11.5,
                 color=BODY)
        axb.text(-0.04, y + 0.27, f"{sub['B']['mean']:.1f} → {sub['wp_mean']['mean']:.1f}", transform=trb,
                 ha="right", va="center", fontsize=10.5, color=MUTED)
        txt, c, wt = _sigtxt(v)
        axb.text(1.04, y, txt, transform=trb, ha="left", va="center", fontsize=11.5, color=c, fontweight=wt)
    save(fig, "fig_final")   # statistics footnote is slide text (build_deck.py)


# ================================================================== RQ3 analysis: fix 3's cited evidence and its failures
def fig_evidence():
    W, H = 12.13, 4.36
    fig = new_fig(W, H)
    EV, ER = D["evidence"], D["errors"]
    PO, SM = EV["pooled"], EV["seed_mean"]
    x0, w = 3.5, 2.3
    lim = (25, 90)
    span = lim[1] - lim[0]

    def dotrows(ax, rows, top_marks=None):
        tr = blend(ax.transAxes, ax.transData)
        for y, (lab, sub, s, col, bold) in enumerate(rows):
            ax.text(-0.04, y - (0.13 if sub else 0), lab, transform=tr, ha="right", va="center", fontsize=11.5,
                    fontweight="bold" if bold else "normal", color=INK if bold else BODY)
            if sub:
                ax.text(-0.04, y + 0.28, sub, transform=tr, ha="right", va="center", fontsize=10.5, color=MUTED)
            ax.plot([s["lo"], s["hi"]], [y, y], color=col, lw=2.6 if bold else 1.8, solid_capstyle="butt", zorder=3)
            for e in (s["lo"], s["hi"]):
                ax.plot([e, e], [y - 0.16, y + 0.16], color=col, lw=1.3, zorder=3)
            ax.plot([s["pt"]], [y], "o", ms=9.5 if bold else 7.5, color=col, mec="white", mew=1.0, zorder=4)
            ax.text(s["lo"] - 0.012 * span, y, f"{s['pt']:.1f}", ha="right", va="center",
                    fontsize=12 if bold else 11.5, fontweight="bold" if bold else "normal",
                    color=NAVY if bold else BODY, zorder=4)
            if top_marks and top_marks.get(y) is not None:
                v = top_marks[y]
                ax.plot([v], [y], "o", ms=7.5, mfc="white", mec=col, mew=1.5, zorder=4)
                ax.text(v, y - 0.36, f"top 3: {v:.1f}", ha="center", va="center", fontsize=10.5, color=MUTED)

    def frame(ax, n, xlabel):
        ax.set_xlim(*lim)
        ax.set_ylim(n - 0.5, -0.5)
        ax.set_xticks([30, 40, 50, 60, 70, 80, 90])
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        light_axes(ax)
        ax.set_xlabel(xlabel, fontsize=11.5, labelpad=2)

    # ---------------- (a) citations vs retrievers, same number of paragraphs
    ftext(fig, 0.0, 0.0, "(a) Whole-paper reading cites a gold paragraph more often", fontsize=13.5, fontweight="bold")
    ftext(fig, 0.0, 0.27, f"QASPER test · answered questions with gold evidence ({PO['reader_hit']['n']} over 2 seeds) "
          "· 95% CI", fontsize=10.5, color=MUTED)
    pt = lambda k, m: dict(PO[k], pt=m)
    rows_a = [("Whole-paper reading: paragraphs it cites", f"{SM['n_cited_mean']:.1f} per answer on average",
               pt("reader_hit", SM["hit"]), NAVY, True),
              ("My retriever, as many paragraphs", None, pt("upgraded_n", EV["retrievers"]["upgraded"]["R@n_cited"]),
               BLUE2, False),
              ("Standard retriever, as many", None, pt("standard_n", EV["retrievers"]["standard"]["R@n_cited"]), GRAY,
               False)]
    ya, ha_ = 0.78, 1.35
    ax = axes(fig, x0, ya, w, ha_)
    frame(ax, 3, "% of questions")
    dotrows(ax, rows_a, top_marks={1: EV["retrievers"]["upgraded"]["R@3"], 2: EV["retrievers"]["standard"]["R@3"]})
    tr = blend(ax.transAxes, ax.transData)
    dx = 1 + 0.18 / w
    ax.text(dx, -0.62, "row 1 − row (seed 0 / 1)", transform=tr, ha="left", va="center", fontsize=10.5, color=MUTED)
    for y, nm in ((1, "upgraded"), (2, "standard")):
        d0, d1 = EV["diff"][nm]
        big = nm == "upgraded"
        ax.text(dx, y, f"{sgn(d0['diff'])} / {sgn(d1['diff'])} {stars(max(d0['p'], d1['p']))}", transform=tr,
                ha="left", va="center", fontsize=12.5 if big else 11.5, color=NAVY, fontweight="bold",
                bbox=dict(fc=MAIZE_T, ec="none", pad=1.5) if big else None)
    # ---------------- (b) answer F1 by citation correctness
    yb0 = 2.62
    ftext(fig, 0.0, yb0, "(b) Right evidence goes with better answers", fontsize=13.5, fontweight="bold")
    ftext(fig, 0.0, yb0 + 0.27, "answer F1 by whether the citations include a gold paragraph · 95% CI",
          fontsize=10.5, color=MUTED)
    rows_b = [(f"includes one ({PO['f1_hit']['n']})", None, pt("f1_hit", SM["f1_hit"]), NAVY, True),
              (f"includes none ({PO['f1_miss']['n']})", None, pt("f1_miss", SM["f1_miss"]), GRAY, False)]
    axb = axes(fig, x0, yb0 + 0.62, w, 0.7)
    frame(axb, 2, "answer F1 (%)")
    dotrows(axb, rows_b)
    # ---------------- (c) 30 hand-labelled failures
    xc = 7.75
    ftext(fig, xc, 0.0, f"(c) {ER['n_labeled']} random failures, read by hand", fontsize=13.5, fontweight="bold")
    ftext(fig, xc, 0.27, f"whole-paper reading, seed 0 · F1 < 0.5 ({ER['n_fail']} of 500) · one category each", fontsize=10.5,
          color=MUTED)
    C = ER["counts"]
    groups = [("RIGHT OR DEFENSIBLE, LOW F1", BLUE2,
               [("reworded", "correct but reworded"), ("incomplete", "correct but incomplete"),
                ("overlong", "contains it, over-long"), ("defensible", "defensible; references disagree")]),
              ("ERRORS", ORANGE,
               [("wrong_span", "wrong span or paragraph"), ("wrong_yesno", "wrong yes / no"),
                ("wrong_abstain", "abstained, answer in text"), ("missed_abstain", "answered the unanswerable"),
                ("table_only", "answer only in a table"), ("format", "broken output")])]
    rows_c = []
    for gi, (gname, col, items) in enumerate(groups):
        if gi:
            rows_c.append(None)
        rows_c.append(("hdr", f"{gname} · {sum(C[k] for k, _ in items)}", col))
        rows_c += [(k, lab, col) for k, lab in items]
    xcb, wcb = xc + 2.55, 1.5
    axc = axes(fig, xcb, 0.7, wcb, 3.05)
    n = len(rows_c)
    axc.set_xlim(0, 7)
    axc.set_ylim(n - 0.5, -0.5)
    axc.set_xticks([])
    axc.set_yticks([])
    for sp in ("left", "bottom"):
        axc.spines[sp].set_visible(False)
    trc = blend(axc.transAxes, axc.transData)
    for y, r in enumerate(rows_c):
        if r is None:
            continue
        if r[0] == "hdr":
            axc.text(-2.55 / wcb, y, r[1], transform=trc, ha="left", va="center", fontsize=10.5, fontweight="bold",
                     color=r[2])
            continue
        k, lab, col = r
        axc.barh(y, C[k], height=0.62, color=col, edgecolor="white", linewidth=1.0, zorder=3)
        axc.text(-0.04, y, lab, transform=trc, ha="right", va="center", fontsize=11.5, color=BODY)
        axc.text(C[k] + 0.15, y, f"{C[k]}", ha="left", va="center", fontsize=11.5, color=INK, fontweight="bold")
    ftext(fig, xc, 3.82, f"For {round(100 * ER['other_action_ok'] / ER['n_fail'])}% of all {ER['n_fail']} failures, "
          "another option scores ≥ 0.5", fontsize=10.5, color=MUTED)
    save(fig, "fig_evidence")   # footnote is slide text (build_deck.py)


if __name__ == "__main__":
    fig_evidence()
    fig_final()
    fig_mosaic()
    fig_data()
    fig_tau()
    fig_recall()
    fig_results()
    fig_analysis()
    print("derived:", {k: round(v, 1) for k, v in D.get("_derived", {}).items()})
