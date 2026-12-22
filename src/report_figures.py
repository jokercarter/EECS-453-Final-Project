"""Figures 1 and 6-11 of the report (figures/fig_*.pdf), the numbers behind them (figures/fig_data.json), and the body of
Table 3 (report/tables/robust_en.tex).

Every plotted or tabulated number is computed here from saved results (per-question predictions, final_numbers.json,
evidence.json, error_labels.json, posthoc/*.json, recall_w3_test.json, analysis_2ds.json). A PASS/FAIL list compares the
plotted point estimates (1 decimal) with the tables that src/analyze_2ds.py and
experiments/whole_paper/make_report_tables.py compute separately, so run those two first (README, section 1).
Bootstrap: 10,000 resamples, seed 0; questions (OpenBookQA) or papers (QASPER), with
experiments/whole_paper/bootstrap.cluster_bootstrap and src/stats.paired_bootstrap.
    python src/report_figures.py      (from the repository root)

  fig_diagnosis.pdf            Figure 1   where standard RAG loses points
  fig_recall.pdf               Figure 6   Recall@k and the ablation of the final fusion
  fig_main_results.pdf         Figure 7   main results
  fig_abstain.pdf              Figure 8   abstention thresholds
  fig_wp_gains.pdf             Figure 9   whole-paper reading by question subset
  fig_controls.pdf             Figure 10  paired controls
  fig_evidence_errors.pdf      Figure 11  cited evidence and error categories
"""
import json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.abspath(os.path.join(HERE, ".."))
WP = os.path.join(PROJ, "experiments", "whole_paper")
sys.path.insert(0, HERE)
sys.path.insert(0, WP)
import numpy as np
import analyze_2ds as A                                   # module level only loads results (no writes)
from abstain import fname, per_item
from common import load_jsonl
from stats import paired_bootstrap
from bootstrap import cluster_bootstrap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

NB, SEED = 10000, 0
FIG = os.path.join(PROJ, "figures")
TAB = os.path.join(PROJ, "report", "tables")
WPR_RES = os.path.join(WP, "results")
FN = json.load(open(os.path.join(WPR_RES, "final_numbers.json"), encoding="utf-8"))
EV = json.load(open(os.path.join(WPR_RES, "posthoc", "evidence.json"), encoding="utf-8"))
DATA = {}
CHECKS = []

# ------------------------------------------------------------------ style
plt.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "serif",
    "font.serif": ["Times New Roman", "STIX Two Text", "STIXGeneral"], "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 7.5, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.spines.top": False, "axes.spines.right": False,
    "grid.alpha": 0.3, "grid.linewidth": 0.4, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
C_BASE, C_STD, C_RET, C_RAFT, C_TUNED = "#7f7f7f", "#0072B2", "#E69F00", "#009E73", "#D55E00"
C_WPR, C_EA, C_TEA = "#8E3B6E", "#CC79A7", "#E3B5CF"
MINUS = "\u2212"
W1, W2 = 3.35, 7.0


def sg(x, d=1):
    return f"{x:+.{d}f}".replace("-", MINUS)


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."


def panel_letter(ax, s, dx=0.0, dy=1.0):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom", ha="left")


def save(fig, name):
    p = os.path.join(FIG, name)
    fig.savefig(p)
    plt.close(fig)
    print("wrote", p)


# ------------------------------------------------------------------ data: per-question scores
RAFT, RET = A.RAFT, A.RET
QIDS = sorted(A.FINAL["qasper"])
OIDS = sorted(A.FINAL["obqa"])


def q_scores(tag, ds, ctx, ids):
    P = A.preds(tag, ds, ctx)
    key = A.KEY[ds]
    return np.array([P[i][key] for i in ids], float)


def per(path, key):
    t = json.load(open(path))["test_per_item"]
    return dict(zip(t["ids"], t[key])), dict(zip(t["ids"], t["papers"]))


# QASPER vectors (same construction as experiments/whole_paper/final_numbers.py)
QV = {}
for k, (tag, ctx) in {"A": ("base", "none"), "B": ("base", "best@3"), "B_mine": ("base", "w3best@3"),
                      "Dp": (RAFT, "best@3"), "gold": (RAFT, "oracle:best@3"), "FS": ("base_fewshot3", "best@3"),
                      "C": (RET, "none"), "D": (RET, "best@3"), "Cp": (RAFT, "none"),
                      "T_ret": (RET, "w3best@3"), "T_raft": (RAFT, "w3best@3")}.items():
    QV[k] = q_scores(tag, "qasper", ctx, QIDS)
S0 = {i: v for i, v in A.FINAL["qasper"].items()}
T1 = load_jsonl(fname(RAFT + "_s1", "test", "w3best@3"))
S1 = dict(zip([r["id"] for r in T1], per_item(T1, A.FIN1["tau"])))
QV["rag_s0"] = np.array([S0[i] for i in QIDS], float)
QV["rag_s1"] = np.array([S1[i] for i in QIDS], float)
PAPERS = None
for s in (0, 1):
    f = os.path.join(WPR_RES, "test", f"s{s}_c4.json")
    d, PAPERS = per(f, "fused"); QV[f"wp_s{s}"] = np.array([d[i] for i in QIDS], float)
    d, _ = per(f, "ev_w_ea_tau" if s == 0 else "ev_w_ea_s1_tau"); QV[f"b2_s{s}"] = np.array([d[i] for i in QIDS], float)
    d, _ = per(f, "ev_wh_tea_tau" if s == 0 else "ev_wh_tea_s1_tau"); QV[f"b4_s{s}"] = np.array([d[i] for i in QIDS], float)
d, _ = per(os.path.join(WPR_RES, "control_cur2seeds", "fuse_v2.json"), "fused")
QV["control_router"] = np.array([d[i] for i in QIDS], float)
for m in ("wp", "b2", "b4", "rag"):
    QV[f"{m}_mean"] = (QV[f"{m}_s0"] + QV[f"{m}_s1"]) / 2
by = {}
for n, i in enumerate(QIDS):
    by.setdefault(PAPERS[i], []).append(n)
GROUPS = [np.array(g) for g in by.values()]
assert len(GROUPS) == FN["n_papers"] and len(QIDS) == FN["n_questions"]


def q_ci(k):
    if k in FN["systems"]:                         # existing CI used as is
        s = FN["systems"][k]
        return s["mean"], s["lo"], s["hi"], "final_numbers.json"
    m, lo, hi, _ = cluster_bootstrap(QV[k], GROUPS, NB, SEED)
    return 100 * m, 100 * lo, 100 * hi, "cluster bootstrap (computed)"


def q_diff(k, ref="B"):
    key = f"{k} - {ref}"
    if key in FN["vs"]:
        v = FN["vs"][key]
        return v["diff"], v["lo"], v["hi"], v["p"], "final_numbers.json"
    m, lo, hi, p = cluster_bootstrap(QV[k] - QV[ref], GROUPS, NB, SEED)
    return 100 * m, 100 * lo, 100 * hi, p, "cluster bootstrap (computed)"


# sanity: recomputation reproduces the stored intervals
for k in ("B", "rag_mean", "wp_mean"):
    m, lo, hi, _ = cluster_bootstrap(QV[k], GROUPS, NB, SEED)
    s = FN["systems"][k]
    assert abs(100 * m - s["mean"]) < 1e-6 and abs(100 * lo - s["lo"]) < 1e-6 and abs(100 * hi - s["hi"]) < 1e-6, k

# OpenBookQA vectors (accuracy, 0/1 per question)
OV = {}
for k, (tag, ctx) in {"A": ("base", "none"), "B": ("base", "best@3"), "FS": ("base_fewshot3", "best@3"),
                      "C": (RET, "none"), "D": (RET, "best@3"), "Cp": (RAFT, "none"), "Dp": (RAFT, "best@3"),
                      "B_mine": ("base", "w3best@3"), "T_ret": (RET, "w3best@3"), "T_raft": (RAFT, "w3best@3"),
                      "gold": (RAFT, "oracle:best@3")}.items():
    OV[k] = q_scores(tag, "obqa", ctx, OIDS)
OV["rag_s0"] = OV["T_raft"].copy()
OV["rag_s1"] = q_scores(RAFT + "_s1", "obqa", "w3best@3", OIDS)
OV["rag_mean"] = (OV["rag_s0"] + OV["rag_s1"]) / 2


def o_ci(k):
    x = OV[k]
    idx = np.random.default_rng(SEED).integers(0, len(x), size=(NB, len(x)))
    lo, hi = np.percentile(x[idx].mean(axis=1), [2.5, 97.5])
    return 100 * x.mean(), 100 * lo, 100 * hi


def o_diff(k, ref="B"):
    s = paired_bootstrap(OV[ref], OV[k], NB, SEED)
    return 100 * s["diff"], 100 * s["lo"], 100 * s["hi"], s["p"]


# ------------------------------------------------------------------ report-table parsing for the PASS/FAIL check
def tex_rows(name):
    return [l for l in open(os.path.join(TAB, name), encoding="utf-8").read().splitlines()]


MAIN = []
for l in tex_rows("main.tex"):
    c = [x.strip().rstrip("\\").strip() for x in l.split("&")]
    num = lambda s: float(re.sub(r"[^\d.]", "", s))
    if len(c) == 5 and re.fullmatch(r"(\\textbf\{)?\d+\.\d(\})?", c[2]) and re.fullmatch(r"(\\textbf\{)?\d+\.\d(\})?", c[3]):
        MAIN.append((num(c[2]), num(c[3])))
assert len(MAIN) == 16, len(MAIN)
MAIN_IDX = {"A": 0, "B": 1, "C": 4, "D": 5, "Cp": 6, "Dp": 7, "B_mine": 8, "T_ret": 9, "T_raft": 10, "rag_s0": 11,
            "rag_s1": 12, "gold": 15}
WPA = {}
for l in tex_rows("wp_ablation.tex"):
    m = re.search(r"([\d.]+) \{\\scriptsize \[([\d.]+), ([\d.]+)\]\}", l)
    if not m:
        continue
    for pre, k in (("(A)", "A"), ("(B)", "B"), ("Tuned RAG:", "rag_mean"), ("\\quad seed-0 reader given gold", "gold"),
                   ("Router", "control_router"), ("B2 reader alone", "b2_mean"), ("B4 reader alone", "b4_mean"),
                   ("\\textbf{WPR}", "wp_mean")):
        if l.startswith(pre):
            WPA[k] = tuple(float(x) for x in m.groups())
BEST = re.search(r"Best system\}, mean of 2 seeds & \\textbf\{([\d.]+)\} .*?\[([\d.]+), ([\d.]+)\]\}", " ".join(
    tex_rows("best.tex")))
assert BEST and len(WPA) == 8, (BEST, WPA)


def check(label, plotted, expected, tol=0.0):
    ok = f"{plotted:.1f}" == f"{expected:.1f}"
    CHECKS.append((label, round(plotted, 1), expected, ok))


# ------------------------------------------------------------------ Figure: where standard RAG loses points (intro)
def hit_flags(ds):
    """question id -> gold passage in the standard retriever's top 3 (questions with gold evidence only)."""
    import ast
    from common import load_split, load_json, INDEX
    name = A.resolve("best@3", ds).split("@")[0]
    rows = {ex["id"]: ex for ex in load_split(ds, "test")}
    ret = load_json(f"{INDEX}/ret_{ds}_test_{name}.json")
    flag = {}
    for i in sorted(A.FINAL[ds]):
        g = rows[i]["gold_pids"]
        g = set(ast.literal_eval(g) if isinstance(g, str) else g)
        if g:
            flag[i] = bool(g & {x if isinstance(x, str) else x[0] for x in ret[i][:3]})
    return flag


def fig_diagnosis():
    C_EARN, C_USE, C_FIND = "#E3E3E3", "#B2182B", "#3B4CC0"   # crimson / indigo: not used for any system
    rec = {}
    fig, axs = plt.subplots(1, 2, figsize=(W1, 1.9), gridspec_kw={"wspace": 0.12})
    for ax, ds, title in ((axs[0], "obqa", "(a) OpenBookQA, accuracy"), (axs[1], "qasper", "(b) QASPER, F1")):
        flag = hit_flags(ds)
        if ds == "obqa":
            sc = dict(zip(OIDS, OV["B"]))
            cell = {}
            for h in (True, False):
                x = np.array([sc[i] for i in flag if flag[i] == h], float)
                idx = np.random.default_rng(SEED).integers(0, len(x), size=(NB, len(x)))
                lo, hi = np.percentile(x[idx].mean(axis=1), [2.5, 97.5])
                cell[h] = (len(x), 100 * x.mean(), 100 * lo, 100 * hi)
        else:
            sc = dict(zip(QIDS, QV["B"]))
            cell = {}
            for h, k in ((True, "standard_hit"), (False, "standard_miss")):
                x = np.array([sc[i] for i in flag if flag[i] == h], float)
                v = FN["subsets"][k]["B"]
                assert len(x) == FN["subsets"][k]["n"] and abs(100 * x.mean() - v["mean"]) < 1e-6, k
                cell[h] = (len(x), v["mean"], v["lo"], v["hi"])
        n = cell[True][0] + cell[False][0]
        lost = {h: cell[h][0] * (100 - cell[h][1]) for h in cell}
        share_use = 100 * lost[True] / (lost[True] + lost[False])
        wh = 100 * cell[True][0] / n
        gap = 1.6
        for h, a, z in ((True, 0, wh - gap / 2), (False, wh + gap / 2, 100)):
            m, lo, hi = cell[h][1:]
            cx = (a + z) / 2
            ax.bar(cx, m, width=z - a, color=C_EARN, lw=0, zorder=2)
            ax.bar(cx, 100 - m, bottom=m, width=z - a, color=C_USE if h else C_FIND, lw=0, zorder=2)
            wx = z - 0.13 * (z - a)
            ax.plot([wx, wx], [lo, hi], color="white", lw=2.2, zorder=3.5, solid_capstyle="butt")
            ax.plot([wx, wx], [lo, hi], color="black", lw=0.8, zorder=4)
            ax.plot([a, z], [m, m], color="white", lw=0.8, zorder=3)
            ax.text(cx, m / 2, f"{m:.1f}", ha="center", va="center", fontsize=7.5, color="0.15", zorder=5)
            sh = share_use if h else 100 - share_use
            ax.text(cx, m + (100 - m) / 2, f"{sh:.0f}%", ha="center", va="center", fontsize=7.5, color="white",
                    fontweight="bold", zorder=5)
            ax.text(cx, -4, f"gold in top 3\n({100 * cell[h][0] / n:.1f}%, n={cell[h][0]})" if h else
                    f"missed\n(n={cell[h][0]})",
                    ha="center", va="top", fontsize=6.8, color="0.15", linespacing=1.0)
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
        ax.set_xticks([])
        ax.set_yticks([0, 50, 100])
        ax.spines["bottom"].set_visible(False)
        ax.set_title(title, fontsize=7.5, loc="left", pad=2)
        if ds == "qasper":
            ax.set_yticklabels([])
        rec[ds] = {"n_with_gold": n, "hit": dict(zip(("n", "mean", "lo", "hi"), cell[True])),
                   "miss": dict(zip(("n", "mean", "lo", "hi"), cell[False])), "pct_hit": wh,
                   "share_of_loss_with_gold_in_top3": share_use}
    axs[0].set_ylabel("standard RAG score (%)")
    h = [Patch(color=C_EARN, label="earned"), Patch(color=C_USE, label="lost: using evidence"),
         Patch(color=C_FIND, label="lost: finding evidence")]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.52, 0.97), ncol=3, frameon=False, handlelength=1.0,
               handletextpad=0.4, columnspacing=0.9, borderaxespad=0)
    DATA["fig_diagnosis"] = rec
    check("diagnosis: obqa % gold in top 3 (standard R@3)", rec["obqa"]["pct_hit"], 70.4)
    check("diagnosis: qasper % gold in top 3 (standard R@3)", rec["qasper"]["pct_hit"], 63.0)
    save(fig, "fig_diagnosis.pdf")


def greedy_abstain_mass():
    """Among test questions where greedy decoding replies "Unanswerable", the teacher-forced p_un (Tuned RAG reader)."""
    rec = {}
    for s, tag in ((0, RAFT), (1, RAFT + "_s1")):
        R = {r["id"]: r for r in load_jsonl(fname(tag, "test", "w3best@3"))}
        P = A.preds(tag, "qasper", "w3best@3")
        ab = np.array([R[i]["p_un"] for i in QIDS if P[i]["pred"].strip().lower().startswith("unanswerable")], float)
        rec[f"seed{s}"] = {"n_greedy_abstain": int(ab.size), "pct_greedy_abstain": 100 * ab.size / len(QIDS),
                           "pct_p_un_below_half": 100 * float((ab < 0.5).mean()), "median_p_un": float(np.median(ab)),
                           "p_un_q25": float(np.percentile(ab, 25)), "p_un_q75": float(np.percentile(ab, 75))}
        print(f"greedy abstention, Tuned RAG seed {s}: {rec[f'seed{s}']}")
    DATA["greedy_abstain_p_un"] = rec


# ------------------------------------------------------------------ Figure 1: main results forest plot
ROWS = [
    ("hdr", "Baselines"),
    ("A", "(A) Base, no passages", C_BASE, "o", True),
    ("B", "(B) Standard RAG", C_STD, "o", True),
    ("hdr", "Proposal, standard retriever"),
    ("C", "(C) QLoRA-ret, no passages", C_RET, "o", True),
    ("D", "(D) QLoRA-ret", C_RET, "o", True),
    ("Cp", "(C\u2032) QLoRA-RAFT, no passages", C_RAFT, "o", True),
    ("Dp", "(D\u2032) QLoRA-RAFT", C_RAFT, "o", True),
    ("hdr", "Better retriever"),
    ("B_mine", "Base", C_BASE, "o", True),
    ("T_ret", "QLoRA-ret", C_RET, "o", True),
    ("T_raft", "QLoRA-RAFT (greedy)", C_RAFT, "o", True),
    ("rag_mean", "Tuned RAG, mean of 2 seeds", C_TUNED, "s", True),
    ("hdr", "Oracle passages (top-3 design)"),
    ("gold", "QLoRA-RAFT + gold passages", "black", "D", "hollow"),
    ("hdr", "Whole-paper reading (QASPER only)"),
    ("b2_mean", "B2 alone, mean of 2 seeds", C_EA, "s", False),
    ("b4_mean", "B4 alone, mean of 2 seeds", C_TEA, "s", False),
    ("wp_mean", "WPR, mean of 2 seeds", C_WPR, "s", False),
    ("control_router", "Router over Tuned RAG seeds (control)", C_BASE, "o", "hollowq"),
]
QKEY = {"B_mine": "B_mine", "rag_mean": "rag_mean", "gold": "gold"}


def fig_main():
    fig = plt.figure(figsize=(W2, 3.2))
    x0, pw, dw = 2.2, 1.75, 0.66
    xa = x0 / W2
    ax_a = fig.add_axes([xa, 0.11, pw / W2, 0.83])
    xb = (x0 + pw + dw + 0.12) / W2
    ax_b = fig.add_axes([xb, 0.11, pw / W2, 0.83], sharey=ax_a)
    ypos, y = [], 0.0
    for r in ROWS:
        if r[0] == "hdr":
            y += 0.35
            ypos.append((r, y)); y += 0.92
        else:
            ypos.append((r, y)); y += 1.0
    ymax = y
    rec = {"obqa": {}, "qasper": {}}
    for ax, ds, xl, step in ((ax_a, "obqa", (75, 98), 5), (ax_b, "qasper", (15, 71), 10)):
        pad = 0.55 if ds == "obqa" else 1.0
        bscore = None
        for r, yy in ypos:
            if r[0] == "hdr":
                continue
            k = r[0]
            if ds == "obqa" and k in ("b2_mean", "b4_mean", "wp_mean", "control_router"):
                continue
            if ds == "obqa":
                mean, lo, hi = o_ci(k)
                if k == "B":
                    dd = None
                else:
                    dd = o_diff(k)
                src = "per-question bootstrap (computed)"
            else:
                mean, lo, hi, src = q_ci(k)
                dd = None if k == "B" else q_diff(k)
            if k == "B":
                bscore = mean
            col, mk, fill = r[2], r[3], r[4]
            ec = col
            fc = "white" if fill in ("hollow", "hollowq") else col
            hl = k in ("rag_mean", "wp_mean")
            if hl:
                ax.axhspan(yy - 0.5, yy + 0.5, color=col, alpha=0.10, lw=0, zorder=0)
            ax.plot([lo, hi], [yy, yy], color=col, lw=1.0 if not hl else 1.4, solid_capstyle="butt", zorder=2)
            for e in (lo, hi):
                ax.plot([e, e], [yy - 0.16, yy + 0.16], color=col, lw=0.7, zorder=2)
            ax.plot([mean], [yy], mk, ms=4.2 if mk != "s" else 4.8, mfc=fc, mec=ec, mew=0.9, zorder=3)
            ax.text(hi + pad, yy, f"{mean:.1f}", va="center", ha="left", fontsize=7.5, color="black",
                    fontweight="bold" if hl else "normal", zorder=4,
                    bbox=dict(fc="white", ec="none", pad=0.6) if k == "A" else None)
            ent = {"mean": mean, "lo": lo, "hi": hi, "source": src}
            if dd is not None:
                dif, dlo, dhi, p = dd[:4]
                ent["delta_vs_B"] = {"diff": dif, "lo": dlo, "hi": dhi, "p": p,
                                     "source": dd[4] if len(dd) > 4 else "paired bootstrap (stats.py)"}
                s = stars(p)
                ax.text(1.035, yy, f"{sg(dif)}{'' if s == 'n.s.' else s}" + (" n.s." if s == "n.s." else ""),
                        transform=ax.get_yaxis_transform(), va="center", ha="left", fontsize=7.5,
                        fontweight="bold" if hl else "normal", clip_on=False)
            else:
                ax.text(1.035, yy, "ref.", transform=ax.get_yaxis_transform(), va="center", ha="left", fontsize=7,
                        color="gray", clip_on=False)
            rec[ds][k] = ent
        ax.axvline(bscore, color=C_STD, ls="--", lw=0.7, zorder=1)
        ax.set_xlim(*xl)
        ax.set_xticks(np.arange(xl[0], xl[1] - (0 if ds == "qasper" else 2), step))
        ax.grid(axis="x")
        ax.set_axisbelow(True)
        ax.text(1.035, -0.4 / 1, "", transform=ax.transAxes)
        ax.set_xlabel("accuracy (%), 95% CI" if ds == "obqa" else "F1 (%), 95% CI")
        ax.text(1.035, 1.0, "\u0394 vs (B)", transform=ax.transAxes, ha="left", va="bottom", fontsize=8,
                fontweight="bold")
        panel_letter(ax, "(a) OpenBookQA" if ds == "obqa" else "(b) QASPER", dx=0.0, dy=1.0)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    ax_a.set_ylim(ymax - 0.3, -0.2)
    ax_a.set_yticks([yy for r, yy in ypos if r[0] != "hdr"])
    ax_a.set_yticklabels([r[1] for r, yy in ypos if r[0] != "hdr"])
    plt.setp(ax_b.get_yticklabels(), visible=False)
    for r, yy in ypos:
        if r[0] == "hdr":
            ax_a.text(-x0 / pw + 0.01, yy, r[1], transform=ax_a.get_yaxis_transform(), ha="left", va="center",
                      fontsize=8, style="italic", color="#333333", clip_on=False)
    for r, yy in ypos:
        if r[0] in ("rag_mean", "wp_mean"):
            ax_a.get_yticklabels()  # bold highlighted labels set below
    for t, (r, yy) in zip(ax_a.get_yticklabels(), [x for x in ypos if x[0][0] != "hdr"]):
        if r[0] in ("rag_mean", "wp_mean"):
            t.set_fontweight("bold")
    ax_a.text(0.5, 0.5, "", transform=ax_a.transAxes)
    DATA["fig_main_results"] = rec
    save(fig, "fig_main_results.pdf")


# ------------------------------------------------------------------ Figure 2: abstention curves
def fig_abstain():
    AB = A.AB
    taus = AB["taus"]
    C_T1 = "#E8A07C"
    series = [("(B) Standard RAG", C_STD, AB["runs"]["base|best@3"], "-"),
              ("(D) QLoRA-ret", C_RET, AB["runs"][f"{RET}|best@3"], "-"),
              ("(D\u2032) QLoRA-RAFT", C_RAFT, AB["runs"][f"{RAFT}|best@3"], "-"),
              ("Tuned RAG, seed 0", C_TUNED, A.FIN, "-"),
              ("Tuned RAG, seed 1", C_T1, A.FIN1, ":")]
    fig = plt.figure(figsize=(W1, 3.22))
    gs = fig.add_gridspec(4, 1, height_ratios=[1.0, 1.0, 0.42, 0.8], hspace=0.1)
    axs = [fig.add_subplot(gs[0])]
    axs.append(fig.add_subplot(gs[1], sharex=axs[0]))
    ac = fig.add_subplot(gs[3])
    plt.setp(axs[0].get_xticklabels(), visible=False)
    rec = {}
    XG = 1.1
    JIT = dict(zip([s[0] for s in series], np.linspace(-0.04, 0.04, len(series))))   # keep coincident circles visible
    for lab, col, r, ls in series:
        assert len(r["test_curve"]) == len(taus)
        f1 = [100 * c[0] for c in r["test_curve"]]
        rate = [100 * c[2] for c in r["test_curve"]]
        mk = "o"
        for ax, v, g in ((axs[0], f1, 100 * r["greedy"]["f1"]), (axs[1], rate, 100 * r["greedy"]["abstain"])):
            ax.plot(taus, v, color=col, lw=1.3 if ls == "-" else 1.6, ls=ls, zorder=3)
            ax.plot([XG + JIT[lab]], [g], "o", mfc="white", mec=col, mew=1.1, ms=4.5, clip_on=False, zorder=5)
        i = taus.index(r["tau"])
        axs[0].plot([r["tau"]], [f1[i]], "s", mfc=col, mec="white", mew=0.5, ms=4.8, zorder=5)
        axs[1].plot([r["tau"]], [rate[i]], "s", mfc=col, mec="white", mew=0.5, ms=4.8, zorder=5)
        rec[lab] = {"taus": taus, "f1": f1, "unanswerable_pct": rate, "dev_tau": r["tau"], "f1_at_dev_tau": f1[i],
                    "unans_at_dev_tau": rate[i], "greedy_f1": 100 * r["greedy"]["f1"],
                    "greedy_unans_pct": 100 * r["greedy"]["abstain"]}
    check("abstain: Tuned RAG s0 F1 at dev tau", rec["Tuned RAG, seed 0"]["f1_at_dev_tau"], MAIN[11][1])
    check("abstain: Tuned RAG s1 F1 at dev tau", rec["Tuned RAG, seed 1"]["f1_at_dev_tau"], MAIN[12][1])
    fu = EV["seed0"]["fused"]                                   # questions all / any annotators call unanswerable
    band = (100 * fu["n_all_un"] / fu["n"], 100 * fu["n_any_un"] / fu["n"])
    assert fu["n"] == FN["n_questions"]
    axs[1].axhspan(*band, xmin=0, xmax=1, color="0.5", alpha=0.18, lw=0, zorder=0)
    rec["annotator_band_all_any_pct"] = band
    axs[0].set_ylabel("F1 (%)")
    axs[1].set_ylabel("abstain (%)")
    axs[1].set_xlabel(r"abstention threshold $\tau$")
    axs[0].set_ylim(36, 57)
    axs[1].set_ylim(0, 100)
    axs[1].set_xlim(0, 1.17)
    axs[1].set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0, XG])
    axs[1].set_xticklabels(["0", "0.2", "0.4", "0.6", "0.8", "", "greedy"])
    for ax in axs:
        ax.grid(axis="y")
        ax.axvline(1.05, color="0.6", lw=0.5, ls=":")
    axs[0].yaxis.set_label_coords(-0.14, 0.5); axs[1].yaxis.set_label_coords(-0.14, 0.5)
    panel_letter(axs[0], "(a)", dx=-0.28, dy=0.95)
    panel_letter(axs[1], "(b)", dx=-0.28, dy=0.95)
    h = [Line2D([], [], color=c, ls=ls, lw=1.3, label=l) for l, c, _, ls in series]
    h += [Line2D([], [], color="0.4", marker="s", ls="none", ms=4.8, label=r"val-chosen $\tau$"),
          Line2D([], [], color="0.4", marker="o", mfc="white", ls="none", ms=4.5, label="greedy decoding"),
          Patch(color="0.5", alpha=0.18, lw=0, label=f"annotators: {band[0]:.0f}\u2013{band[1]:.0f}%")]
    axs[0].legend(handles=h, frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.45, 1.01), columnspacing=0.8,
                  handlelength=1.6, labelspacing=0.25, borderaxespad=0)
    # (c) teacher-forced p_un on the questions where Tuned RAG's reader abstains under greedy decoding (Eq. greedy)
    bins = np.linspace(0, 1, 21)
    rc, ymax = {}, 0
    for s, tag, col, ls in ((0, RAFT, C_TUNED, "-"), (1, RAFT + "_s1", C_T1, ":")):
        R = {r["id"]: r for r in load_jsonl(fname(tag, "test", "w3best@3"))}
        P = A.preds(tag, "qasper", "w3best@3")
        ab = np.array([R[i]["p_un"] for i in QIDS if P[i]["pred"].strip().lower().startswith("unanswerable")], float)
        cnt, _ = np.histogram(ab, bins=bins)
        ymax = max(ymax, cnt.max())
        if s == 0:
            ac.stairs(cnt, bins, color=col, alpha=0.16, fill=True, lw=0, zorder=1)
        ac.stairs(cnt, bins, color=col, lw=1.3 if ls == "-" else 1.6, ls=ls, zorder=3)
        rc[f"seed{s}"] = {"n_greedy_abstain": int(ab.size), "pct_p_un_below_half": 100 * float((ab < 0.5).mean()),
                          "median_p_un": float(np.median(ab)), "bins": bins.tolist(), "counts": cnt.tolist()}
    ac.axvline(0.5, color="0.35", lw=0.7, ls="--", zorder=2)
    ac.text(0.63, 0.95, "$p_{\\mathrm{un}}<0.5$:\n" + f"{rc['seed0']['pct_p_un_below_half']:.0f}% (seed 0, n={rc['seed0']['n_greedy_abstain']})\n"
            f"{rc['seed1']['pct_p_un_below_half']:.0f}% (seed 1, n={rc['seed1']['n_greedy_abstain']})",
            transform=ac.get_xaxis_transform(), ha="left", va="top", fontsize=7.5, color="0.15", linespacing=1.1)
    ac.set_xlim(0, 1.17)
    ac.set_ylim(0, ymax * 1.12)
    ac.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ac.set_xticklabels(["0", "0.2", "0.4", "0.6", "0.8", "1"])
    ac.set_xlabel(r"$p_{\mathrm{un}}$ of the questions where greedy decoding abstains")
    ac.set_ylabel("questions")
    ac.yaxis.set_label_coords(-0.14, 0.5)
    ac.grid(axis="y")
    panel_letter(ac, "(c)", dx=-0.28, dy=0.92)
    rec["panel_c_greedy_abstentions_tuned_rag"] = rc
    print("abstain (c):", {k: (v["n_greedy_abstain"], round(v["pct_p_un_below_half"], 1), round(v["median_p_un"], 3))
                           for k, v in rc.items()})
    DATA["fig_abstain"] = rec
    save(fig, "fig_abstain.pdf")


# ------------------------------------------------------------------ Figure 3: gains by subset
def fig_gains():
    SS = FN["subsets"]
    rows = [("standard_hit", "gold in standard top 3"), ("standard_miss", "gold missed by standard"), None,
            ("mine_hit", "gold in better retriever's top 3"), ("mine_miss", "gold missed by better retriever"), None,
            ("type_extractive", "extractive"), ("type_abstractive", "abstractive"), ("type_boolean", "yes/no"),
            ("type_none", "unanswerable")]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.2, 2.25), gridspec_kw={"width_ratios": [1.2, 1], "wspace": 0.05})
    y, labs, ys, rec = 0.0, [], [], {}
    sty = (("B", -0.25, C_STD, "o", "(B) Standard RAG"), ("rag_mean", 0.0, C_TUNED, "s", "Tuned RAG"),
           ("wp_mean", 0.25, C_WPR, "s", "WPR"))
    FADE = {C_WPR: "#b08aa0", C_TUNED: "#eab79a"}
    for r in rows:
        if r is None:
            y += 0.45
            continue
        k, lab = r
        s = SS[k]
        for key, off, col, mk, _ in sty:
            v = s[key]
            a1.plot([v["lo"], v["hi"]], [y + off] * 2, color=col, lw=1.0, solid_capstyle="butt")
            a1.plot([v["mean"]], [y + off], mk, color=col, ms=3.8 if mk == "o" else 3.6, mec=col)
        labs.append(f"{lab} ({s['n']})")
        ys.append(y)
        for key, off, col, xt, hd in (("wp-B", -0.13, C_WPR, 1.02, "B"), ("wp-rag", 0.13, C_TUNED, 1.23, "T")):
            d = s[key]
            sig = d["p"] < 0.05
            c2 = col if sig else FADE[col]
            a2.plot([d["lo"], d["hi"]], [y + off] * 2, color=c2, lw=1.0, solid_capstyle="butt")
            a2.plot([d["diff"]], [y + off], "s", mfc=c2 if key == "wp-B" else "white", mec=c2, mew=1.0, ms=3.8)
            st = stars(d["p"])
            a2.text(xt, y, f"{sg(d['diff'])}{'' if st == 'n.s.' else st}" + (" n.s." if st == "n.s." else ""),
                    transform=a2.get_yaxis_transform(), va="center", ha="left", fontsize=7.5, color=col)
        rec[k] = {"n": s["n"], "B": s["B"], "tuned_rag": s["rag_mean"], "WPR": s["wp_mean"],
                  "WPR_minus_B": s["wp-B"], "WPR_minus_TunedRAG": s["wp-rag"], "source": "final_numbers.json subsets"}
        y += 1.0
    for a in (a1, a2):
        a.set_ylim(y - 0.4, -0.65)
        a.set_yticks(ys)
        a.grid(axis="x")
        a.set_axisbelow(True)
        a.tick_params(axis="y", length=0)
        a.spines["left"].set_visible(False)
    a1.set_yticklabels(labs)
    a2.set_yticklabels([])
    lo_all = min(SS[k][m]["lo"] for k, _ in [r for r in rows if r] for m in ("B", "rag_mean", "wp_mean"))
    hi_all = max(SS[k][m]["hi"] for k, _ in [r for r in rows if r] for m in ("B", "rag_mean", "wp_mean"))
    a1.set_xlim(np.floor(lo_all / 5) * 5 - 2, np.ceil(hi_all / 5) * 5 + 1)
    a1.set_xlabel("QASPER test F1 (%), 95% CI")
    a2.axvline(0, color="0.4", lw=0.7)
    a2.set_xlim(-6, 40)
    a2.set_xlabel("F1 difference (points), 95% CI")
    h = [Line2D([], [], color=c, marker=m, ms=3.8, lw=1.0, label=l) for _, _, c, m, l in sty]
    a1.legend(handles=h, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3, frameon=False, handletextpad=0.4,
              columnspacing=1.0, borderaxespad=0.1)
    h2 = [Line2D([], [], color=C_WPR, marker="s", ms=3.8, lw=1.0, label=r"WPR $-$ (B)"),
          Line2D([], [], color=C_TUNED, marker="s", mfc="white", ms=3.8, lw=1.0, label=r"WPR $-$ Tuned RAG")]
    a2.legend(handles=h2, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, frameon=False, handletextpad=0.4,
              columnspacing=1.0, borderaxespad=0.1)
    a2.text(1.02, 1.02, "faded = n.s.", transform=a2.transAxes, fontsize=7, color="0.4", ha="left", va="bottom")
    panel_letter(a2, "(b)", dx=-0.03, dy=1.12)
    panel_letter(a1, "(a)", dx=-0.42, dy=1.02)
    DATA["fig_wp_gains"] = rec
    save(fig, "fig_wp_gains.pdf")
    print("\nWPR - Tuned RAG (paired cluster bootstrap, final_numbers.json subsets):")
    for k, _ in [r for r in rows if r]:
        d = SS[k]["wp-rag"]
        print(f"  {k:18s} n={SS[k]['n']:3d}  {d['diff']:+.1f} [{d['lo']:+.1f}, {d['hi']:+.1f}]  p={d['p']:.4f}")


# ------------------------------------------------------------------ Figure: RQ3 controls (paired differences)
def fig_controls():
    V = FN["vs"]
    PH = os.path.join(WPR_RES, "posthoc")

    def vs(k):
        v = V[k]
        return v["diff"], v["lo"], v["hi"], v["p"], f"final_numbers.json vs[{k}]"

    def ph(f):
        j = json.load(open(os.path.join(PH, f), encoding="utf-8"))
        assert j["a"].endswith("c4_seedmean.json:fused") and abs(j["mean_a"] - FN["systems"]["wp_mean"]["mean"]) < 1e-6
        return j["diff"], j["ci95"][0], j["ci95"][1], j["p_two_sided"], f"posthoc/{f}"

    rows = [("hdr", "Is the gain real?"),
            ("WPR \u2212 Tuned RAG", vs("wp_mean - rag_mean"), C_WPR, True),
            ("WPR \u2212 routing control", vs("wp_mean - control_router"), C_WPR, True),
            ("hdr", "Can reading replace retrieval?"),
            ("WPR \u2212 gold-passage reader", vs("wp_mean - gold"), C_WPR, True),
            ("B2 alone \u2212 Tuned RAG", vs("b2_mean - rag_mean"), C_EA, True),
            ("hdr", "Does pairing two readers help?"),
            ("WPR \u2212 B2 alone", vs("wp_mean - b2_mean"), C_WPR, True),
            ("WPR \u2212 B4 alone", vs("wp_mean - b4_mean"), C_WPR, True),
            ("WPR \u2212 two B2 seeds fused\u2020", ph("boot_seedmean_c4_vs_same_b2.json"), C_WPR, False),
            ("WPR \u2212 two B4 seeds fused\u2020", ph("boot_seedmean_c4_vs_same_b4.json"), C_WPR, False)]
    H = 2.2
    fig = plt.figure(figsize=(W1, H))
    ax = fig.add_axes([0.445, 0.36 / H, 0.385, (H - 0.42) / H])
    y, ys, labs, rec = 0.0, [], [], {}
    for r in rows:
        if r[0] == "hdr":
            y += 0.25
            ax.text(-1.16, y, r[1], transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=7.5,
                    style="italic", color="#333333", clip_on=False)
            y += 0.85
            continue
        lab, (d, lo, hi, p, src), col, conf = r
        ax.plot([lo, hi], [y, y], color=col, lw=1.1, solid_capstyle="butt", zorder=2)
        for e in (lo, hi):
            ax.plot([e, e], [y - 0.17, y + 0.17], color=col, lw=0.7, zorder=2)
        ax.plot([d], [y], "s", ms=4.6, mfc=col if conf else "white", mec=col, mew=1.0, zorder=3)
        st = stars(p)
        ax.text(1.03, y, f"{sg(d)}{'' if st == 'n.s.' else st}" + (" n.s." if st == "n.s." else ""),
                transform=ax.get_yaxis_transform(), va="center", ha="left", fontsize=7.5, clip_on=False)
        ys.append(y); labs.append(lab)
        rec[lab] = {"diff": d, "lo": lo, "hi": hi, "p": p, "source": src}
        y += 1.0
    ax.axvline(0, color="0.4", lw=0.7, zorder=1)
    ax.set_ylim(y - 0.35, -0.1)
    ax.set_yticks(ys)
    ax.set_yticklabels(labs)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(-3, 10)
    ax.set_xticks([-2, 0, 2, 4, 6, 8, 10])
    ax.set_xlabel("QASPER F1 difference (points), 95% CI")
    ax.grid(axis="x"); ax.set_axisbelow(True)
    check("controls: WPR - Tuned RAG", rec["WPR \u2212 Tuned RAG"]["diff"], 5.3)
    check("controls: WPR - routing control", rec["WPR \u2212 routing control"]["diff"], 4.0)
    check("controls: WPR - gold", rec["WPR \u2212 gold-passage reader"]["diff"], 2.6)
    check("controls: B2 - Tuned RAG", rec["B2 alone \u2212 Tuned RAG"]["diff"], 3.7)
    check("controls: WPR - B2", rec["WPR \u2212 B2 alone"]["diff"], 1.5)
    check("controls: WPR - B4", rec["WPR \u2212 B4 alone"]["diff"], 2.4)
    for k, v in rec.items():
        print(f"controls  {k:32s} {v['diff']:+.2f} [{v['lo']:+.2f}, {v['hi']:+.2f}] p={v['p']:.4f}  ({v['source']})")
    DATA["fig_controls"] = rec
    save(fig, "fig_controls.pdf")


# ------------------------------------------------------------------ Figure 4: evidence and errors
def fig_evidence_errors():
    P = EV["pooled"]
    sm = EV["seed_mean_alone"]
    bars = [("Standard retr., top-$n$", C_STD, P["standard_n"]["mean"], P["standard_n"]["lo"], P["standard_n"]["hi"], "evidence.json pooled"),
            ("Better retr., top-$n$", C_TUNED, P["upgraded_n"]["mean"], P["upgraded_n"]["lo"], P["upgraded_n"]["hi"], "evidence.json pooled"),
            ("B2 reader", C_EA, sm["B2"]["hit"], None, None, "evidence.json seed_mean_alone (no CI stored)"),
            ("B4 reader", C_TEA, sm["B4"]["hit"], None, None, "evidence.json seed_mean_alone (no CI stored)"),
            ("WPR", C_WPR, P["reader_hit"]["mean"], P["reader_hit"]["lo"], P["reader_hit"]["hi"], "evidence.json pooled")]
    for lab, exp in (("Standard", 44.0), ("Better", 60.0), ("B2", 70.2), ("B4", 72.3), ("WPR", 72.7)):
        pass
    for (lab, _, v, *_), exp in zip(bars, (44.0, 60.0, 70.2, 72.3, 72.7)):
        check(f"evidence: {lab}", v, exp)
    # error labels
    lab_j = json.load(open(os.path.join(WPR_RES, "posthoc", "error_labels.json"), encoding="utf-8"))["labels"]
    cnt = {}
    for x in lab_j:
        cnt[x["category"]] = cnt.get(x["category"], 0) + 1
    assert sum(cnt.values()) == 30
    cats_ok = [("reworded", "reworded"), ("incomplete", "incomplete"),
               ("overlong", "over-long"), ("defensible", "refs differ")]
    err = [("wrong_span", "wrong span/paragraph", cnt["wrong_span"]), ("wrong_yesno", "wrong yes/no", cnt["wrong_yesno"]),
           ("abst", "abstention errors", cnt["wrong_abstain"] + cnt["missed_abstain"]),
           ("table_only", "answer in a table", cnt["table_only"]), ("format", "broken output", cnt["format"])]
    exp = {"reworded": 4, "incomplete": 4, "overlong": 3, "defensible": 4, "wrong_span": 6, "wrong_yesno": 3,
           "abst": 4, "table_only": 1, "format": 1}
    got = {**{k: cnt[k] for k, _ in cats_ok}, **{k: n for k, _, n in err}}
    assert got == exp, got
    # (b) F1 of WPR's answered questions with gold evidence, split by whether a cited paragraph is gold (both seeds pooled)
    fb = [("cites a gold\nparagraph", C_WPR, P["f1_hit"]), ("cites no gold\nparagraph", "#C9A3BB", P["f1_miss"])]
    assert P["f1_hit"]["n"] == EV["seed0"]["fused"]["n_hit"] + EV["seed1"]["fused"]["n_hit"]
    assert P["f1_miss"]["n"] == EV["seed0"]["fused"]["n_miss"] + EV["seed1"]["fused"]["n_miss"]
    rec = {"panel_a": {}, "panel_b": {}, "panel_c": {"counts": got, "abstention_errors_split": {
        "wrong_abstain": cnt["wrong_abstain"], "missed_abstain(answered an unanswerable)": cnt["missed_abstain"]}}}
    for lab, _, v in fb:
        rec["panel_b"][lab.replace("\n", " ")] = {**v, "source": "evidence.json pooled (both seeds)"}
    LIGHT = ["#cfe3f1", "#b9d6ea", "#a3c8e2", "#8dbad9"]
    items = sorted([(n, got[k], "ok") for k, n in cats_ok], key=lambda t: -t[1]) + \
        sorted([(n, c, "err") for _, n, c in err], key=lambda t: -t[1])

    def draw_a(a):
        for i, (lab, col, v, lo, hi, src) in enumerate(bars):
            a.barh(i, v, color=col, height=0.62, zorder=2)
            if lo is not None:
                a.plot([lo, hi], [i, i], color="black", lw=0.8, zorder=3)
                for e in (lo, hi):
                    a.plot([e, e], [i - 0.12, i + 0.12], color="black", lw=0.7, zorder=3)
            a.text((hi if hi is not None else v) + 2.2, i, f"{v:.1f}", va="center", ha="left", fontsize=7.5)
            rec["panel_a"][lab] = {"value": v, "lo": lo, "hi": hi, "source": src}
        a.set_yticks(np.arange(len(bars)))
        a.set_yticklabels([x[0] for x in bars])
        a.invert_yaxis()
        a.set_xlim(0, 100)
        a.set_xlabel("answers citing a gold paragraph (%)")
        a.grid(axis="x"); a.set_axisbelow(True)
        a.tick_params(axis="y", length=0)

    def draw_b(b):
        for i, (lab, col, v) in enumerate(fb):
            b.barh(i, v["mean"], color=col, height=0.6, zorder=2)
            b.plot([v["lo"], v["hi"]], [i, i], color="black", lw=0.8, zorder=3)
            for e in (v["lo"], v["hi"]):
                b.plot([e, e], [i - 0.12, i + 0.12], color="black", lw=0.7, zorder=3)
            b.text(v["hi"] + 2.5, i, f"{v['mean']:.1f}", va="center", ha="left", fontsize=7.5)
        b.set_yticks([0, 1])
        b.set_yticklabels([f"{lab} ({v['n']})" for lab, _, v in fb], linespacing=0.95)
        b.invert_yaxis()
        b.set_ylim(1.55, -0.55)
        b.set_xlim(0, 85)
        b.set_xticks([0, 20, 40, 60, 80])
        b.set_xlabel("F1 of WPR's answers (%)")
        b.grid(axis="x"); b.set_axisbelow(True)
        b.tick_params(axis="y", length=0)

    def draw_c(c):
        yb = []
        for i, (n, k, g) in enumerate(items):
            j = i + (0.5 if g == "err" else 0)
            yb.append(j)
            c.barh(j, k, color="#bdbdbd" if g == "ok" else C_WPR, height=0.7, zorder=2)
            c.text(k + 0.12, j, str(k), va="center", ha="left", fontsize=7.5)
        c.set_yticks(yb)
        c.set_yticklabels([t[0] for t in items])
        c.invert_yaxis()
        c.set_xlim(0, 12.5)
        c.set_xticks([0, 2, 4, 6, 8, 10])
        c.set_xlabel("inspected WPR failures (of 30)")
        c.grid(axis="x"); c.set_axisbelow(True)
        c.tick_params(axis="y", length=0)
        n_ok, n_err = sum(t[1] for t in items if t[2] == "ok"), sum(t[1] for t in items if t[2] == "err")
        c.legend(handles=[Patch(color="#bdbdbd", label=f"under-rated by F1 ({n_ok})"),
                          Patch(color=C_WPR, label=f"real errors ({n_err})")],
                 loc="lower right", frameon=False, borderaxespad=0.1, handlelength=1.0)

    H = 2.04
    fig = plt.figure(figsize=(W2, H))
    a = fig.add_axes([0.145, 0.33 / H, 0.19, 1.61 / H])
    b = fig.add_axes([0.475, 0.33 / H, 0.135, 1.61 / H])
    c = fig.add_axes([0.76, 0.33 / H, 0.225, 1.61 / H])
    draw_a(a); draw_b(b); draw_c(c)
    b.set_ylim(1.75, -0.75)
    for ax, l, dx in ((a, "(a)", -0.70), (b, "(b)", -0.95), (c, "(c)", -0.55)):
        panel_letter(ax, l, dx=dx, dy=1.02)
    DATA["fig_evidence_errors"] = rec
    save(fig, "fig_evidence_errors.pdf")


def fig_recall():
    rows, names = A.recall_rows()
    KS = [1, 3, 5, 10, 20]
    TXT = {}
    for l in tex_rows("recall.tex"):
        c = [x.strip().rstrip("\\").strip() for x in l.split("&")]
        if len(c) == 7 and all(c[1:]) and re.fullmatch(r"(\\textbf\{)?\d+\.\d(\})?", c[1]):
            TXT[c[0]] = [float(re.sub(r"[^\d.]", "", x)) for x in c[1:]]
    tex_name = {"BM25": "BM25", "BGE": "BGE-small (dense)", "Hybrid + rerank": "Hybrid + rerank",
                "Stage 1": "Stage 1: + LLM judge (no training)", "Stage 2": "Stage 2: + fine-tuned models (\\textbf{final})"}
    tn = {k: next(t for t in TXT if t.startswith(v.split(" (\\")[0])) for k, v in tex_name.items()}
    H = 2.95
    fig = plt.figure(figsize=(W1, H))
    axs = [fig.add_axes([0.125, 1.40 / H, 0.415, 1.22 / H])]
    axs.append(fig.add_axes([0.565, 1.40 / H, 0.415, 1.22 / H], sharey=axs[0]))
    plt.setp(axs[1].get_yticklabels(), visible=False)
    ac = fig.add_axes([0.40, 0.30 / H, 0.58, 0.70 / H])
    rec = {}
    for ax, (ds, title) in zip(axs, (("obqa", "OpenBookQA"), ("qasper", "QASPER"))):
        if ds == "obqa":
            ser = [("BM25", "BM25", "#bdbdbd", "-", 0.9), ("BGE", "BGE-small, per-option (standard)", C_STD, "-", 1.3),
                   ("Hybrid + rerank", "Hybrid + rerank", "#7f7f7f", ":", 0.9)]
        else:
            ser = [("BM25", "BM25", "#bdbdbd", "-", 0.9), ("BGE", "BGE-small", "#7f7f7f", "--", 0.9),
                   ("Hybrid + rerank", "Hybrid + rerank (standard)", C_STD, "-", 1.3)]
        ser += [("Stage 1", "Stage 1: untrained (+ LLM judge)", "#E8A07C", "-", 1.0), ("Stage 2", "Stage 2: + fine-tuned (final)", C_TUNED, "-", 1.5)]
        for key, lab, col, ls, lw in ser:
            row = {"BM25": "BM25", "BGE": "BGE-small (dense)", "Hybrid + rerank": "Hybrid + rerank",
                   "Stage 1": "s1", "Stage 2": "s2"}[key]
            r = rows[row][ds]
            v = [100 * r[f"R@{k}"] for k in KS]
            ax.plot(KS, v, color=col, ls=ls, lw=lw, marker="o", ms=2.5, label=lab)
            off = 0 if ds == "obqa" else 3
            for j, k in enumerate((1, 3, 5)):
                check(f"recall {ds} {key} R@{k} vs recall.tex", v[j], TXT[tn[key]][off + j])
            rec.setdefault(ds, {})[lab] = dict(zip([f"R@{k}" for k in KS], v))
        s0 = rec[ds][[l for l in rec[ds] if l.endswith("(standard)")][0]]["R@3"]
        s2 = rec[ds]["Stage 2: + fine-tuned (final)"]["R@3"]
        ax.axvline(3, color="0.85", lw=0.6, zorder=0)
        ax.text(0.97, 0.04, f"R@3: {s0:.1f} $\\rightarrow$ {s2:.1f} (+{round(s2, 1) - round(s0, 1):.1f})", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=6.5)
        print(f"recall {ds}: R@3 standard {s0:.3f} -> stage 2 {s2:.3f}, gain {s2 - s0:.3f}")
        check(f"recall {ds} R@3 standard (label)", s0, {"obqa": 70.4, "qasper": 63.0}[ds])
        check(f"recall {ds} R@3 stage 2 (label)", s2, {"obqa": 83.0, "qasper": 80.7}[ds])
        ax.set_xscale("log")
        ax.set_xticks(KS); ax.set_xticklabels(KS); ax.minorticks_off()
        ax.set_xlabel("$k$")
        ax.set_title(title, fontsize=8)
        ax.set_ylim(20, 100)
        ax.grid(axis="y")
    axs[0].set_ylabel("Recall@$k$ (%)")
    hs = [Line2D([], [], color=c, ls=ls, lw=lw, marker="o", ms=2.5, label=l) for (_, l, c, ls, lw) in
          [("BM25", "BM25", "#bdbdbd", "-", 0.9), ("", "BGE-small (dense)", "#7f7f7f", "--", 0.9),
           ("", "Hybrid + rerank", "#7f7f7f", ":", 0.9), ("", "Standard retriever (best)", C_STD, "-", 1.3),
           ("", "Stage 1: untrained (+ LLM judge)", "#E8A07C", "-", 1.0), ("", "Stage 2: + fine-tuned (final)", C_TUNED, "-", 1.5)]]
    fig.legend(handles=hs, ncol=2, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 0.99), columnspacing=0.8,
               handlelength=1.6, labelspacing=0.2, fontsize=7)
    panel_letter(axs[0], "(a)", dx=-0.30, dy=1.02)
    panel_letter(axs[1], "(b)", dx=-0.04, dy=1.02)
    # (c) ablation of the final fusion (Eq. rrf), R@3 on the questions with a gold passage. src/retrieval_v2.py builds
    # llm+ce2 = RRF(llm, ce2-pool) (QASPER final) and llm+ce2+fused2 = RRF(llm, ce2-pool, fused2) (OpenBookQA final), so
    # "without the judge" = ce2-pool (QASPER) / ce2+fused2 (OpenBookQA); "judge only" = llm. All rank the same pool2.
    import ast
    from math import comb
    from common import load_split, load_json, INDEX
    RW = json.load(open(os.path.join(PROJ, "results", "recall_w3_test.json"), encoding="utf-8"))
    RV = json.load(open(os.path.join(PROJ, "results", "analysis_2ds.json"), encoding="utf-8"))["recall_variants"]
    assert RV["s2"] == {"obqa": "w3-llm+ce2+fused2", "qasper": "w3-llm+ce2"}, RV["s2"]
    comp = [("final fusion", {"obqa": "w3-llm+ce2+fused2", "qasper": "w3-llm+ce2"}),
            ("without the LLM judge", {"obqa": "w3-ce2+fused2", "qasper": "w3-ce2-pool"}),
            ("LLM judge only", {"obqa": "w3-llm", "qasper": "w3-llm"})]

    def top3_hits(ds, name):
        rows = {ex["id"]: ex for ex in load_split(ds, "test")}
        ret = load_json(f"{INDEX}/ret_{ds}_test_{name}.json")
        out = []
        for i in sorted(A.FINAL[ds]):
            g = rows[i]["gold_pids"]
            g = set(ast.literal_eval(g) if isinstance(g, str) else g)
            if g:
                out.append(bool(g & {x if isinstance(x, str) else x[0] for x in ret[i][:3]}))
        return np.array(out)

    def mcnemar_exact(a, b):
        n10, n01 = int((a & ~b).sum()), int((~a & b).sum())
        n = n10 + n01
        return (1.0 if n == 0 else min(1.0, 2 * sum(comb(n, k) for k in range(min(n10, n01) + 1)) / 2 ** n)), n10, n01

    C_OB, C_QA = "#F2B48C", C_TUNED
    rc = {}
    for ds in ("obqa", "qasper"):
        fin = top3_hits(ds, comp[0][1][ds])
        for j, (lab, keys) in enumerate(comp):
            h = top3_hits(ds, keys[ds])
            v = 100 * h.mean()
            assert abs(v - 100 * RW[ds][keys[ds].replace("w3-", "")]["R@3"]) < 1e-9, (ds, keys[ds])
            p, n10, n01 = mcnemar_exact(fin, h) if j else (None, 0, 0)
            rc.setdefault(lab, {})[ds] = {"variant": keys[ds], "R@3": v, "n": int(h.size),
                                          "mcnemar_vs_final": None if p is None else {"p": p, "final_only": n10,
                                                                                       "this_only": n01}}
            off, col = (-0.2, C_OB) if ds == "obqa" else (0.2, C_QA)
            ac.barh(j + off, v, height=0.38, color=col, lw=0, zorder=2)
            ac.text(v + 1.2, j + off, f"{v:.1f}" + ("" if p is None else ("" if stars(p) == "n.s." else stars(p))),
                    va="center", ha="left", fontsize=7, color="0.15")
        check(f"recall (c) {ds} final = stage-2 curve", rc["final fusion"][ds]["R@3"],
              rec[ds]["Stage 2: + fine-tuned (final)"]["R@3"])
    print("recall (c):", {l: {d: (round(x["R@3"], 1), None if x["mcnemar_vs_final"] is None else
                                  round(x["mcnemar_vs_final"]["p"], 4)) for d, x in v.items()} for l, v in rc.items()})
    ac.set_yticks(range(len(comp)))
    ac.set_yticklabels([c[0] for c in comp])
    ac.get_yticklabels()[0].set_fontweight("bold")
    ac.invert_yaxis()
    ac.set_xlim(0, 110)
    ac.set_xticks([0, 20, 40, 60, 80, 100])
    ac.spines["bottom"].set_bounds(0, 100)
    ac.set_xlabel("R@3 (%)")
    ac.grid(axis="x"); ac.set_axisbelow(True)
    ac.tick_params(axis="y", length=0)
    ac.spines["left"].set_visible(False)
    ac.legend(handles=[Patch(color=C_OB, label="OpenBookQA"), Patch(color=C_QA, label="QASPER")], loc="upper right",
              bbox_to_anchor=(0.39, 0.105), bbox_transform=fig.transFigure, frameon=False, fontsize=7,
              handlelength=1.0, handletextpad=0.4, borderaxespad=0.0, labelspacing=0.3)
    panel_letter(ac, "(c)", dx=-0.70, dy=1.0)
    rec["panel_c_components_R@3"] = rc
    DATA["fig_recall"] = rec
    save(fig, "fig_recall.pdf")


# ------------------------------------------------------------------ Table: robustness checks 
def tab_robust():
    PH = os.path.join(WPR_RES, "posthoc")
    jl = lambda f: json.load(open(f, encoding="utf-8"))
    sb, sr = jl(os.path.join(PH, "boot_singleref_fused_vs_B.json")), jl(os.path.join(PH, "boot_singleref_fused_vs_cur_mean_tau.json"))
    assert abs(sb["mean_a"] - sr["mean_a"]) < 1e-9
    # val: cross-validated decision layer over {Unanswerable, B2, B4}, one per training seed
    dv = [jl(os.path.join(WPR_RES, f))["dev_cv"]["fused"] for f in ("fuse_dev_both_nocur.json", "fuse_dev_s1_both_nocur.json")]
    for f in ("fuse_dev_both_nocur.json", "fuse_dev_s1_both_nocur.json"):
        assert jl(os.path.join(WPR_RES, f))["no_cur"] is True
    val, test = float(np.mean(dv)), FN["systems"]["wp_mean"]["mean"]
    w0, w1 = FN["systems"]["wp_s0"]["mean"], FN["systems"]["wp_s1"]["mean"]
    _, _, _, wp_p = cluster_bootstrap(QV["wp_s1"] - QV["wp_s0"], GROUPS, NB, SEED)
    o = paired_bootstrap(OV["rag_s0"], OV["rag_s1"], NB, SEED)
    # training contexts: RAFT-style (mean of its two seeds) minus retrieved-context, standard retriever, k = 3
    raft_s1 = q_scores(RAFT + "_s1", "qasper", "best@3", QIDS)
    tc, tclo, tchi, tcp = cluster_bootstrap((QV["Dp"] + raft_s1) / 2 - QV["D"], GROUPS, NB, SEED)
    # the same comparison with each reader at its val-chosen tau (seed 0; QLoRA-ret has one seed)
    tau_sc = {}
    for tag in (RAFT, RET):
        run = A.AB["runs"][f"{tag}|best@3"]
        R = {r["id"]: r for r in load_jsonl(fname(tag, "test", "best@3"))}
        tau_sc[tag] = per_item([R[i] for i in QIDS], run["tau"])
        assert abs(tau_sc[tag].mean() - run["test_curve"][A.AB["taus"].index(run["tau"])][0]) < 1e-9, tag
    tt, ttlo, tthi, ttp = cluster_bootstrap(tau_sc[RAFT] - tau_sc[RET], GROUPS, NB, SEED)
    # passage count: share of the k=3 gain over no passages that k=1 already gives (QASPER, three readers)
    fr = {}
    for tag in ("base", RET, RAFT):
        k0, k1, k3 = (q_scores(tag, "qasper", c, QIDS).mean() for c in ("none", "best@1", "best@3"))
        fr[tag] = 100 * (k1 - k0) / (k3 - k0)
    f = lambda x: f"{x:.1f}"
    sgn = lambda x: f"${x:+.1f}$"
    ci = lambda lo, hi: "\\mbox{" + f"[{lo:.1f}, {hi:.1f}]".replace("-", "$-$") + "}"   # keep an interval on one line
    pv = lambda p: f"$p={p:.2f}$"
    rec = {"single_ref": {"wpr": sb["mean_a"], "B": sb["mean_b"], "vs_B": [sb["diff"], *sb["ci95"], sb["p_two_sided"]],
                          "tuned_rag": sr["mean_b"], "vs_tuned_rag": [sr["diff"], *sr["ci95"], sr["p_two_sided"]]},
           "val": {"wpr_val_by_seed": dv, "wpr_val_mean": val, "wpr_test": test},
           "seeds": {"wpr": [w0, w1, wp_p], "tuned_rag_obqa": [100 * OV["rag_s0"].mean(), 100 * OV["rag_s1"].mean(), o["p"]]},
           "training_contexts_raft_mean_minus_ret_greedy": [100 * tc, 100 * tclo, 100 * tchi, tcp],
           "training_contexts_raft_minus_ret_val_tau_seed0": [100 * tt, 100 * ttlo, 100 * tthi, ttp],
           "k1_share_of_k3_gain": fr}
    en = [r"\toprule",
          r"\textbf{Check} & \textbf{Result} \\",
          r"\midrule",
          rf"One random reference & WPR {f(sb['mean_a'])} vs.\ (B) {f(sb['mean_b'])}: {sgn(sb['diff'])} "
          rf"{ci(*sb['ci95'])}; vs.\ Tuned RAG {sgn(sr['diff'])} {ci(*sr['ci95'])} \\",
          rf"Val, not test & WPR {f(val)} (test {f(test)}); val questions carry fewer references "
          rf"(Table~\ref{{tab:data}}) \\",
          rf"Second seed & WPR {f(w0)} vs.\ {f(w1)} ({pv(wp_p)}); Tuned RAG on OpenBookQA "
          rf"{f(100 * OV['rag_s0'].mean())} vs.\ {f(100 * OV['rag_s1'].mean())} ({pv(o['p'])}) \\",
          rf"Training context & (D$'$)~$-$~(D), greedy: {sgn(100 * tc)} {ci(100 * tclo, 100 * tchi)} "
          rf"(two (D$'$) seeds, one (D) seed); val $\tau$, seed 0: {sgn(100 * tt)} {ci(100 * ttlo, 100 * tthi)} \\",
          rf"One passage, not three & keeps {min(fr.values()):.0f}--{max(fr.values()):.0f}\% of the gain over "
          rf"no passages (three readers) \\",
          r"\bottomrule"]
    head = (r"\begin{tabular}{@{}>{\raggedright\arraybackslash}p{0.25\columnwidth}"
            r">{\raggedright\arraybackslash}p{0.70\columnwidth}@{}}")
    rows = "\\addlinespace[2pt]\n".join(x + "\n" for x in en[3:-1])
    with open(os.path.join(TAB, "robust_en.tex"), "w", encoding="utf-8") as fh:
        fh.write("% generated by src/report_figures.py (tab_robust)\n" + head + "\n" + "\n".join(en[:3]) + "\n" + rows
                 + en[-1] + "\n\\end{tabular}\n")
    print("wrote", os.path.join(TAB, "robust_en.tex"))
    print("robust:", json.dumps(rec, default=float)[:900])
    DATA["tab_robust"] = rec


if __name__ == "__main__":
    os.makedirs(FIG, exist_ok=True)
    os.makedirs(TAB, exist_ok=True)
    fig_main()
    # checks for figure 1 (after data computed)
    R = DATA["fig_main_results"]
    for ds, ci_idx in (("obqa", 0), ("qasper", 1)):
        for k, idx in MAIN_IDX.items():
            if k in R[ds]:
                check(f"{ds} {k} vs main.tex row {idx}", R[ds][k]["mean"], MAIN[idx][ci_idx])
    check("obqa Tuned RAG mean of 2 seeds vs best.tex", R["obqa"]["rag_mean"]["mean"], float(BEST.group(1)))
    for k, (m, lo, hi) in WPA.items():
        e = R["qasper"].get(k)
        if e:
            check(f"qasper {k} point vs wp_ablation", e["mean"], m)
            check(f"qasper {k} CI lo vs wp_ablation", e["lo"], lo)
            check(f"qasper {k} CI hi vs wp_ablation", e["hi"], hi)
    fig_abstain()
    greedy_abstain_mass()
    fig_diagnosis()
    fig_gains()
    fig_controls()
    fig_evidence_errors()
    fig_recall()
    tab_robust()
    json.dump(DATA, open(os.path.join(FIG, "fig_data.json"), "w", encoding="utf-8"), indent=1, default=float)
    print("\nCHECK (plotted point estimate rounded to 1 decimal vs report tables)")
    for lab, p, e, ok in CHECKS:
        print(f"  {'PASS' if ok else 'FAIL'}  {lab:55s} plotted {p:6.1f}  report {e:6.1f}")
    nfail = sum(not c[3] for c in CHECKS)
    print(f"{len(CHECKS) - nfail} PASS, {nfail} FAIL")
    for ds in ("obqa", "qasper"):
        print("\n", ds)
        for k, e in R[ds].items():
            d = e.get("delta_vs_B")
            print(f"  {k:15s} {e['mean']:5.1f} [{e['lo']:.1f}, {e['hi']:.1f}]" +
                  (f"  d={d['diff']:+.1f} [{d['lo']:+.1f},{d['hi']:+.1f}] p={d['p']:.4f}" if d else ""))
    sys.exit(1 if nfail else 0)
