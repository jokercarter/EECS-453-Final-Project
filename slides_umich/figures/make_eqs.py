"""Typeset the deck's equations with XeLaTeX (unicode-math, Cambria Math, matching the deck's Cambria headings) and
render each to a transparent 600-dpi PNG at its natural size, so the point size here is the size on the slide.
Notation follows the report (report/sections/method.tex).
Usage: python make_eqs.py <out_dir>   (needs xelatex and PyMuPDF)
"""
import json
import os
import subprocess
import sys
import tempfile

import fitz

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
INK, MUTED = "1B2533", "5B6576"
DPI = 600

# name: (LaTeX math, point size, colour)
EQS = {
    # slide 5: fix 1, retriever scorers
    "eq_bm25": (r"\begin{gathered}s(q,d)=\sum_{t\in q}\mathrm{IDF}(t)\,\frac{(k_1+1)\,f_{t,d}}{f_{t,d}+k_1 B_d}\\[1pt]\text{\fontsize{11}{13}\selectfont\color[HTML]{5B6576}$B_d=1-b+b\,|d|/\overline{|d|}$}\end{gathered}", 12.5, INK),
    "eq_bm25_par": (r"k_1=1.5,\quad b=0.75", 11.5, MUTED),
    "eq_bi": (r"\mathcal{L}_{\mathrm{bi}}=-\log\frac{e^{20\cos(q,\,d^{+})}}"
              r"{\sum_{d\in\mathcal{B}(q)}e^{20\cos(q,\,d)}}", 13.5, INK),
    "eq_ce": (r"\begin{aligned}\mathcal{L}_{\mathrm{ce}}&=-y\log\sigma(s)\\[-1pt]"
              r"&\phantom{=}\;-(1-y)\log\bigl(1-\sigma(s)\bigr)\end{aligned}", 12.5, INK),
    "eq_bi_note": (r"d^{+}\T{: gold;\ }\mathcal{B}(q)\T{: passages in the batch}", 11.5, MUTED),
    "eq_ce_note": (r"y=1\T{\ gold, }y=0\T{\ hard negative (1 : 7)}", 11.5, MUTED),
    "eq_llm_note": (r"z\T{: next-token logit; one 4B pass}", 11.5, MUTED),
    "eq_llm": (r"s(q,d)=z_{\mathrm{Yes}}-z_{\mathrm{No}}", 13, INK),
    "eq_rrf": (r"s(d)=\sum_{m\in\mathcal{M}}\frac{1}{60+\mathrm{rank}_m(d)}", 15, INK),
    "eq_rrf_set": (r"\mathcal{M}=\{\text{LLM judge},\ \text{cross-encoder}\}", 12.5, MUTED),
    # slide 6: fix 2, QLoRA reader
    "eq_lora": (r"h=W_0\,x+\frac{\alpha}{r}\,B A\,x", 22, INK),
    "eq_W0dim": (r"W_0\in\mathbb{R}^{d\times m}", 13, MUTED),
    "eq_Bdim": (r"B\in\mathbb{R}^{d\times r}", 13, MUTED),
    "eq_Adim": (r"A\in\mathbb{R}^{r\times m},\ \ r=16", 13, MUTED),
    "eq_mc": (r"\hat{y}=\operatorname*{arg\,max}_{\ell\in\{\mathrm{A},\mathrm{B},\mathrm{C},\mathrm{D}\}}"
              r"\,p_\theta(\ell\mid x)", 13, INK),
    "eq_gen": (r"y_t=\operatorname*{arg\,max}_{v}\,p_\theta(v\mid x,\,y_{<t})", 13, INK),
    # slide 7: fix 3, decision layer
    "eq_dl_pred": (r"\hat{F}_a(q)=\hat{w}_a^{\top}\phi(q)+\hat{b}_a", 13.5, INK),
    "eq_dl_arg": (r"\hat{a}(q)=\operatorname*{arg\,max}_{a\in\mathcal{A}}\,\hat{F}_a(q)", 13.5, INK),
    "eq_dl_set": (r"\mathcal{A}=\{\text{Unanswerable},\ \text{B2's answer},\ \text{B4's}\}", 11, MUTED),
    "eq_dl_sig": (r"\text{\fontspec{Calibri}\bfseries 29 features }\symbf{\phi}(q)"
                  r"\text{\fontspec{Calibri}\bfseries\ from one pass}", 13, "FFCB05"),
}

TEX = r"""\documentclass[border=1.2pt]{standalone}
\usepackage{amsmath}
\usepackage{fontspec}
\usepackage{unicode-math}
\setmainfont{Cambria}
\setmathfont{Cambria Math}
\usepackage{xcolor}
\newcommand{\T}[1]{\text{\fontspec{Calibri}#1}}
\begin{document}
\fontsize{%(pt)s}{%(lead)s}\selectfont\color[HTML]{%(col)s}$\displaystyle %(math)s$
\end{document}
"""


def render(name, math, pt, col, tmp):
    tex = os.path.join(tmp, f"{name}.tex")
    open(tex, "w", encoding="utf-8").write(TEX % {"pt": pt, "lead": round(pt * 1.2, 1), "col": col, "math": math})
    r = subprocess.run(["xelatex", "-interaction=nonstopmode", "-halt-on-error", f"{name}.tex"], cwd=tmp,
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        tail = "\n".join(r.stdout.splitlines()[-25:])
        raise RuntimeError(f"{name}: xelatex failed\n{tail}")
    doc = fitz.open(os.path.join(tmp, f"{name}.pdf"))
    page = doc[0]
    w_in, h_in = page.rect.width / 72, page.rect.height / 72
    page.get_pixmap(dpi=DPI, alpha=True).save(os.path.join(OUT, f"{name}.png"))
    return {"w": w_in, "h": h_in, "pt": pt, "latex": math}


def main():
    names = sys.argv[2:] or list(EQS)
    sizes_path = os.path.join(OUT, "eq_sizes.json")
    sizes = json.load(open(sizes_path)) if os.path.exists(sizes_path) else {}
    with tempfile.TemporaryDirectory() as tmp:
        for n in names:
            math, pt, col = EQS[n]
            sizes[n] = render(n, math, pt, col, tmp)
            print(f"{n}: {sizes[n]['w']:.2f} x {sizes[n]['h']:.2f} in")
    json.dump(sizes, open(sizes_path, "w"), indent=1)


if __name__ == "__main__":
    main()
