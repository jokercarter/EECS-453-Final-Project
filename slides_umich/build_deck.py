"""Build the EECS 453 talk on the official U-M Michigan Commons template (MCOMMONS_V5).

Usage: python -I build_deck_v2.py <template.pptx> <out.pptx> <outline.md> <figure_dir>
Every number on the slides is copied from the report tables / results JSON that were
checked earlier in this session; nothing is computed here except chart geometry.
"""
import re
import sys

from lxml import etree
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION, XL_TICK_LABEL_POSITION, XL_TICK_MARK
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

TEMPLATE, OUT, OUTLINE, FIGDIR = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]

# ---------------------------------------------------------------- palette (U-M brand)
BLUE = "00274C"      # Michigan Blue
MAIZE = "FFCB05"     # Maize
MAIZE_T = "FFF3C4"   # maize tint for highlights
INK = "1B2533"
BODY = "364152"
MUTED = "5B6576"
CARD = "F2F4F7"
PANEL = "E4EBF5"
WHITE = "FFFFFF"
GRAY = "B9C1CC"      # baselines
TRACK = "D9DEE5"
ARROW = "8C97A8"
RED = "9A3324"       # Tappan Red, used only next to the word "Wrong"
RAMP3 = ["AFC4E6", "2F5E9E", "00274C"]            # ordinal stages, validated
RAMP4 = ["AFC4E6", "6F93CF", "2F5E9E", "00274C"]  # ordinal stages, validated
CAT4 = ["2F65A7", "D86018", "00B2A9", "E0A000"]   # answer types, validated (labels on)

SECTIONS = ["Problem", "Method", "Testing", "Results", "Discussion"]
X0, X1 = 0.6, 12.73
CW = X1 - X0


def rgb(h):
    return RGBColor.from_string(h)


# ---------------------------------------------------------------- template surgery
prs = Presentation(TEMPLATE)

# 1) fonts: the template asks for Playfair/Montserrat, which are not installed here or on
#    most classroom PCs. Use the safe serif/sans pair Cambria (titles) + Calibri (body).
master = prs.slide_masters[0]
theme_part = master.part.part_related_by("http://schemas.openxmlformats.org/officeDocument/2006/relationships/theme")
tx = theme_part.blob.decode("utf-8")
tx = re.sub(r'(<a:majorFont><a:latin typeface=")[^"]*"', r'\1Cambria"', tx)
tx = re.sub(r'(<a:minorFont><a:latin typeface=")[^"]*"', r'\1Calibri"', tx)
theme_part._blob = tx.encode("utf-8")
for el in master.element.iter(qn("a:latin")):
    if el.get("typeface", "").startswith("Playfair"):
        el.set("typeface", "+mj-lt")
for layout in master.slide_layouts:
    for tag in ("a:latin", "a:cs"):
        for el in layout.element.iter(qn(tag)):
            if el.get("typeface", "").startswith("Playfair") or el.get("typeface", "").startswith("Montserrat"):
                el.set("typeface", "+mj-lt" if tag == "a:latin" else "+mj-cs")
                for a in ("panose", "pitchFamily", "charset"):
                    el.attrib.pop(a, None)

LAY_TITLE = master.slide_layouts[0]   # 'Title Slide'
LAY_BODY = master.slide_layouts[1]    # 'Title and Content' (carries the U-M logo)

# 2) content slides: title sits inside the blue band, white Cambria bold 28 pt.
for sp in LAY_BODY.placeholders:
    if sp.placeholder_format.type is not None and sp.placeholder_format.idx == 0:
        sp.left, sp.top, sp.width, sp.height = Inches(0.6), Inches(0.08), Inches(12.13), Inches(0.74)
        txBody = sp._element.find(qn("p:txBody"))
        bodyPr = txBody.find(qn("a:bodyPr"))
        bodyPr.set("anchor", "ctr")
        for k in ("lIns", "rIns", "tIns", "bIns"):
            bodyPr.set(k, "0")
        lst = txBody.find(qn("a:lstStyle"))
        lst.clear()
        lst.append(etree.fromstring(
            '<a:lvl1pPr xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" algn="l">'
            '<a:lnSpc><a:spcPct val="90000"/></a:lnSpc>'
            '<a:defRPr sz="2800" b="1"><a:solidFill><a:srgbClr val="FFFFFF"/></a:solidFill>'
            '<a:latin typeface="+mj-lt"/></a:defRPr></a:lvl1pPr>'))

# 3) drop the template's four sample slides (guide, title, two blanks)
sldIdLst = prs.slides._sldIdLst
for sldId in list(sldIdLst):
    prs.part.drop_rel(sldId.rId)
    sldIdLst.remove(sldId)


# ---------------------------------------------------------------- drawing helpers
def _strip_style(shape):
    st = shape._element.find(qn("p:style"))
    if st is not None:
        shape._element.remove(st)


def box(slide, x, y, w, h, fill=None, line=None, lw=1.0, shape=MSO_SHAPE.RECTANGLE, radius=None,
        dash=None, name=None):
    shp = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    _strip_style(shp)
    if fill:
        shp.fill.solid()
        shp.fill.fore_color.rgb = rgb(fill)
    else:
        shp.fill.background()
    if line:
        shp.line.color.rgb = rgb(line)
        shp.line.width = Pt(lw)
        if dash:
            shp.line.dash_style = dash
    else:
        shp.line.fill.background()
    if radius is not None and shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        shp.adjustments[0] = radius
    if name:
        shp.name = name
    return shp


def card(slide, x, y, w, h, fill=CARD, name=None):
    r = min(0.12 / min(w, h), 0.5)
    return box(slide, x, y, w, h, fill=fill, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=r, name=name)


MARK = re.compile(r"(\*\*(?=\S).+?(?<=\S)\*\*|_\{.+?\}|\^\{.+?\}|~\{.+?\})")   # bold: **text**, no space inside the marks


NBSP = " "


def _keep_together(text):
    text = re.sub(r"\bp ([<≤]) ", "p" + NBSP + r"\1" + NBSP, text)
    text = re.sub(r"(\d) GB\b", r"\1" + NBSP + "GB", text)
    text = text.replace("top 3", "top" + NBSP + "3").replace("8 GB GPU", "8 GB GPU")
    return text


def _runs(text):
    text = _keep_together(text)
    out = []
    for part in MARK.split(text):
        if not part:
            continue
        if part.startswith("**"):
            out.append((part[2:-2], {"bold": True}))
        elif part.startswith("_{"):
            out.append((part[2:-1], {"base": -25000}))
        elif part.startswith("^{"):
            out.append((part[2:-1], {"base": 30000}))
        elif part.startswith("~{"):
            out.append((part[2:-1], {"math": True}))
        else:
            out.append((part, {}))
    return out


def _fill_para(p, text, size, color, bold, italic, font):
    for t, o in _runs(text):
        r = p.add_run()
        r.text = t
        f = r.font
        f.size = Pt(size)
        f.color.rgb = rgb(color)
        f.bold = bold or o.get("bold", False)
        f.italic = italic or o.get("math", False)
        if font:
            f.name = font
        if o.get("math"):
            f.name = "Cambria"
        if "base" in o:
            r._r.get_or_add_rPr().set("baseline", str(o["base"]))


def _bullet(p, indent=0.22):
    pPr = p._p.get_or_add_pPr()
    pPr.set("marL", str(int(Inches(indent))))
    pPr.set("indent", str(-int(Inches(indent))))
    for tag in ("a:buNone", "a:buChar", "a:buFont"):
        for e in pPr.findall(qn(tag)):
            pPr.remove(e)
    buFont = etree.SubElement(pPr, qn("a:buFont"))
    buFont.set("typeface", "Arial")
    buChar = etree.SubElement(pPr, qn("a:buChar"))
    buChar.set("char", "•")


def text(slide, x, y, w, h, paras, size=14, color=BODY, bold=False, italic=False, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, font=None, bullets=False, space_after=0, line=None, name=None):
    """paras: str or list of str / (str, overrides dict)."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.auto_size = MSO_AUTO_SIZE.NONE
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    if isinstance(paras, str):
        paras = [paras]
    for i, item in enumerate(paras):
        t, o = (item, {}) if isinstance(item, str) else item
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = o.get("align", align)
        if space_after:
            p.space_after = Pt(space_after)
        if line:
            p.line_spacing = line
        _fill_para(p, t, o.get("size", size), o.get("color", color), o.get("bold", bold),
                   o.get("italic", italic), o.get("font", font))
        if o.get("bullet", bullets):
            _bullet(p)
    return tb


def label_in(shp, t, size=13, color=INK, bold=False, align=PP_ALIGN.CENTER, italic=False, font=None):
    tf = shp.text_frame
    tf.word_wrap = True
    tf.auto_size = MSO_AUTO_SIZE.NONE
    tf.margin_left = tf.margin_right = Inches(0.06)
    tf.margin_top = tf.margin_bottom = Inches(0.02)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    for i, line in enumerate(t.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        _fill_para(p, line, size, color, bold, italic, font)
    return shp


def chip(slide, x, y, w, h, t, fill=CARD, color=INK, size=12, bold=False, line=None):
    shp = box(slide, x, y, w, h, fill=fill, line=line, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.25)
    return label_in(shp, t, size=size, color=color, bold=bold)


def badge(slide, x, y, d, t, fill=MAIZE, color=BLUE, size=13):
    shp = box(slide, x, y, d, d, fill=fill, shape=MSO_SHAPE.OVAL)
    tf = shp.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    _fill_para(p, t, size, color, True, False, None)
    return shp


def rarrow(slide, x, y, w=0.36, h=0.24, color=ARROW):
    return box(slide, x, y, w, h, fill=color, shape=MSO_SHAPE.RIGHT_ARROW)


def darrow(slide, x, y, w=0.2, h=0.22, color=ARROW):
    return box(slide, x, y, w, h, fill=color, shape=MSO_SHAPE.DOWN_ARROW)


def legend_row(slide, x, y, items, size=12, gap=0.28, sw=0.16):
    """items: (label, fill or ('dash', color) or ('outline', color))."""
    cx = x
    for lab, kind in items:
        if isinstance(kind, tuple) and kind[0] == "dash":
            ln = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(cx + sw / 2), Inches(y + 0.01),
                                            Inches(cx + sw / 2), Inches(y + 0.23))
            ln.line.color.rgb = rgb(kind[1])
            ln.line.width = Pt(1.75)
            ln.line.dash_style = MSO_LINE_DASH_STYLE.DASH
        elif isinstance(kind, tuple) and kind[0] == "outline":
            box(slide, cx, y + 0.04, sw, sw, fill=WHITE, line=kind[1], lw=1.25, dash=MSO_LINE_DASH_STYLE.DASH)
        else:
            box(slide, cx, y + 0.04, sw, sw, fill=kind)
        wlab = 0.075 * len(lab) * size / 12 + 0.1
        text(slide, cx + sw + 0.08, y, wlab, 0.26, lab, size=size, color=BODY)
        cx += sw + 0.08 + wlab + gap
    return cx


def set_plot_layout(chart, x, y, w, h):
    plotArea = chart._chartSpace.find(qn("c:chart")).find(qn("c:plotArea"))
    layout = plotArea.find(qn("c:layout"))
    if layout is None:
        layout = etree.Element(qn("c:layout"))
        plotArea.insert(0, layout)
    for c in list(layout):
        layout.remove(c)
    ml = etree.SubElement(layout, qn("c:manualLayout"))
    for tag, val in (("layoutTarget", "inner"), ("xMode", "edge"), ("yMode", "edge"),
                     ("x", x), ("y", y), ("w", w), ("h", h)):
        etree.SubElement(ml, qn("c:" + tag)).set("val", str(val))


def chart(slide, x, y, w, h, kind, cats, series, colors, alt, fmt="0.0", label_pos=XL_LABEL_POSITION.OUTSIDE_END,
          label_size=12, label_colors=None, vmax=100, gap=60, overlap=None, legend=False, cat_labels=True,
          cat_size=13, reverse=False, layout=None, label_bold=None):
    cd = CategoryChartData()
    cd.categories = cats
    for nm, vals in series:
        cd.add_series(nm, vals)
    gf = slide.shapes.add_chart(kind, Inches(x), Inches(y), Inches(w), Inches(h), cd)
    gf._element.nvGraphicFramePr.cNvPr.set("descr", alt)
    ch = gf.chart
    ch.has_title = False
    ch.font.size = Pt(12)
    ch.font.name = "Calibri"
    ch.font.color.rgb = rgb(BODY)
    plot = ch.plots[0]
    plot.gap_width = gap
    if overlap is not None:
        plot.overlap = overlap
    plot.vary_by_categories = False
    va = ch.value_axis
    if vmax is not None:            # 100%-stacked charts keep their own 0-1 scale
        va.minimum_scale = 0
        va.maximum_scale = vmax
    va.has_major_gridlines = False
    va.has_minor_gridlines = False
    va.major_tick_mark = XL_TICK_MARK.NONE
    va.minor_tick_mark = XL_TICK_MARK.NONE
    va.tick_label_position = XL_TICK_LABEL_POSITION.NONE
    va.format.line.fill.background()
    va.visible = False
    ca = ch.category_axis
    ca.major_tick_mark = XL_TICK_MARK.NONE
    ca.minor_tick_mark = XL_TICK_MARK.NONE
    ca.format.line.color.rgb = rgb(ARROW)
    ca.tick_labels.font.size = Pt(cat_size)
    ca.tick_labels.font.color.rgb = rgb(INK)
    if not cat_labels:
        ca.tick_label_position = XL_TICK_LABEL_POSITION.NONE
        ca.format.line.fill.background()
        ca.visible = False
    if reverse:
        ca.reverse_order = True
    for i, s in enumerate(plot.series):
        c = colors[i]
        if c is None:   # outline-only series (e.g. gold-passage ceiling)
            s.format.fill.background()
            s.format.line.color.rgb = rgb(MUTED)
            s.format.line.width = Pt(1.5)
            s.format.line.dash_style = MSO_LINE_DASH_STYLE.DASH
        else:
            s.format.fill.solid()
            s.format.fill.fore_color.rgb = rgb(c)
        dl = s.data_labels
        dl.show_value = True
        dl.number_format = fmt
        dl.number_format_is_linked = False
        dl.position = label_pos[i] if isinstance(label_pos, (list, tuple)) else label_pos
        dl.font.size = Pt(label_size)
        dl.font.color.rgb = rgb(label_colors[i] if label_colors else INK)
        if label_bold and label_bold[i]:
            dl.font.bold = True
    ch.has_legend = legend
    if legend:
        ch.legend.position = XL_LEGEND_POSITION.TOP
        ch.legend.include_in_layout = False
        ch.legend.font.size = Pt(12)
        ch.legend.font.color.rgb = rgb(BODY)
    if layout:
        set_plot_layout(ch, *layout)
    return ch


def new_slide(title, section, notes, layout=None):
    s = prs.slides.add_slide(layout or LAY_BODY)
    for ph in list(s.placeholders):
        if ph.placeholder_format.idx != 0:
            ph._element.getparent().remove(ph._element)
    s.shapes.title.text = title
    if section:
        tracker(s, section)
        slide_no(s)
    s.notes_slide.notes_text_frame.text = notes
    return s


def tracker(s, section):
    tb = s.shapes.add_textbox(Inches(4.55), Inches(6.79), Inches(6.6), Inches(0.36))
    tb.name = "Section tracker"
    tf = tb.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    for i, sec in enumerate(SECTIONS):
        if i:
            r = p.add_run()
            r.text = "   ·   "
            r.font.size = Pt(12)
            r.font.color.rgb = rgb("9FB1CC")
        r = p.add_run()
        r.text = sec
        r.font.size = Pt(13)
        on = sec == section
        r.font.bold = on
        r.font.color.rgb = rgb(MAIZE if on else "9FB1CC")


def slide_no(s):
    tb = s.shapes.add_textbox(Inches(11.73), Inches(6.79), Inches(1.0), Inches(0.36))
    tb.name = "Slide number"
    tf = tb.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.RIGHT
    fld = etree.SubElement(p._p, qn("a:fld"))
    fld.set("id", "{B6F15528-21DE-4FAA-801E-634DDDAF4B2B}")
    fld.set("type", "slidenum")
    rPr = etree.SubElement(fld, qn("a:rPr"))
    rPr.set("lang", "en-US")
    rPr.set("sz", "1300")
    sf = etree.SubElement(rPr, qn("a:solidFill"))
    etree.SubElement(sf, qn("a:srgbClr")).set("val", "FFFFFF")
    etree.SubElement(fld, qn("a:t")).text = str(len(prs.slides._sldIdLst))


OUTLINE_ROWS = []


def outline(n, section, title, message, visual):
    OUTLINE_ROWS.append((n, section, title, message, visual))


def picture(slide, name, x, y, w, alt):
    """Insert figures/<name>.png at width w (inches); height follows the image, which was drawn at slide size."""
    from PIL import Image
    path = f"{FIGDIR}/{name}.png"
    with Image.open(path) as im:
        pw, ph = im.size
    hh = w * ph / pw
    pic = slide.shapes.add_picture(path, Inches(x), Inches(y), Inches(w), Inches(hh))
    pic.name = name
    pic._element.nvPicPr.cNvPr.set("descr", alt)
    return pic, hh


def equation(slide, name, x, y, w, h, alt, align="center"):
    """Insert a typeset equation (figures/<name>.png, from figures/make_eqs.py) at its natural size, so its point size
    is the size set in make_eqs.py, centred vertically in the box (x, y, w, h); shrunk only if it would not fit."""
    import json
    e = json.load(open(f"{FIGDIR}/eq_sizes.json"))[name]
    sc = min(1.0, w / e["w"], h / e["h"])
    if sc < 0.98:
        print(f"warning: {name} shrunk to {sc:.2f} ({e['pt'] * sc:.1f} pt) to fit {w:.2f} x {h:.2f} in")
    ew, eh = e["w"] * sc, e["h"] * sc
    ex = x + (w - ew) / 2 if align == "center" else x
    pic = slide.shapes.add_picture(f"{FIGDIR}/{name}.png", Inches(ex), Inches(y + (h - eh) / 2), Inches(ew),
                                   Inches(eh))
    pic.name = name
    pic._element.nvPicPr.cNvPr.set("descr", alt)
    return pic


def table(slide, x, y, colw, rows, size=13, row_h=0.4, name=None):
    """Plain native table: navy header row, light banding, no grid lines."""
    gf = slide.shapes.add_table(len(rows), len(colw), Inches(x), Inches(y), Inches(sum(colw)),
                                Inches(row_h * len(rows)))
    if name:
        gf.name = name
    tbl = gf.table
    tblPr = tbl._tbl.tblPr
    sid = tblPr.find(qn("a:tableStyleId"))
    if sid is None:
        sid = etree.SubElement(tblPr, qn("a:tableStyleId"))
    sid.text = "{2D5ABB26-0587-4C30-8999-92F81FD0307C}"      # "No Style, No Grid"
    for a in ("firstRow", "bandRow"):
        tblPr.set(a, "0")
    for j, wd in enumerate(colw):
        tbl.columns[j].width = Inches(wd)
    for i, row in enumerate(rows):
        tbl.rows[i].height = Inches(row_h)
        for j, val in enumerate(row):
            c = tbl.cell(i, j)
            c.margin_left = c.margin_right = Inches(0.08)
            c.margin_top = c.margin_bottom = Inches(0.03)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            hdr = i == 0
            c.fill.solid()
            c.fill.fore_color.rgb = rgb(BLUE if hdr else (CARD if i % 2 == 0 else WHITE))
            tf = c.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT
            _fill_para(p, val, size, WHITE if hdr else (INK if j == 0 else BODY), hdr or j == 0, False, None)
    return tbl


# ================================================================ slide 1: title
NOTES = {}
NOTES[1] = ("Hi everyone, I’m Yuhe Chen. My EECS 453 project answers questions from evidence, a book of science facts"
            " or a research paper, with a small 4-billion-parameter model that needs little GPU memory. I’ll show "
            "where standard retrieval-augmented generation, or RAG, loses points, three improvements that target "
            "those losses, how I tested them, and what they achieved.")
s = prs.slides.add_slide(LAY_TITLE)
for ph in list(s.placeholders):
    ph._element.getparent().remove(ph._element)
text(s, 1.0, 1.45, 11.33, 1.75, "Evidence-Grounded Question Answering with a 4B Model", size=40, color=BLUE,
     bold=True, font="+mj-lt", anchor=MSO_ANCHOR.BOTTOM, name="Title")
text(s, 1.0, 3.38, 11.33, 0.9, "A fine-tuned retriever, a QLoRA-tuned reader, and whole-paper reading",
     size=22, color=BODY, name="Subtitle")
text(s, 1.0, 4.3, 11.33, 0.45, "Yuhe Chen   ·   EECS 453 Final Project   ·   Fall 2026", size=16,
     color=MUTED, name="Byline")
# repository link (clickable): code, results, slides and the recorded talk
REPO = "https://github.com/jokercarter/EECS-453-Final-Project"
gh = text(s, 1.0, 4.74, 11.33, 0.4, "Code and results:  ", size=16, color=MUTED, name="Repository link")
r = gh.text_frame.paragraphs[0].add_run()
r.text = REPO.replace("https://", "")
r.font.size = Pt(16)
r.font.color.rgb = rgb(BLUE)
r.font.underline = True
r.hyperlink.address = REPO
cx = 1.0
for t in ("OpenBookQA", "QASPER", "Qwen3-4B + QLoRA", "Low GPU memory"):
    w = 0.12 * len(t) * 0.92 + 0.45
    chip(s, cx, 5.36, w, 0.42, t, fill=PANEL, color=BLUE, size=13, bold=True)
    cx += w + 0.18
s.notes_slide.notes_text_frame.text = NOTES[1]
outline(1, "-", "Evidence-Grounded Question Answering with a 4B Model",
        "What the project is and the order of the talk.", "U-M title slide; repository link; four topic chips.")

# ================================================================ slide 2: problem + RQs
NOTES[2] = ("Why this problem? As students, we ask AI about papers and science facts, so we need answers we can "
            "check, from a model that needs little GPU memory. The usual approach is standard RAG: a retriever finds "
            "passages, a reader answers from them, and both steps lose points. Width is the share of test questions; "
            "orange is the points lost. The retriever misses the gold passage for 30 percent of OpenBookQA and 37 "
            "percent of QASPER questions, yet over half of the lost points happen with the right passage in view. So "
            "I ask three questions: can a fine-tuned retriever find the evidence more often; can a QLoRA-tuned reader"
            " use it better; and, for papers, can the reader skip retrieval, read the whole paper, and decide when to"
            " answer? First, the data.")
s = new_slide("Where standard RAG loses points", "Problem", NOTES[2])
bw, by, bh = 1.95, 1.3, 0.46
g = (CW - 5 * bw) / 4
labels = ["Question", "Retriever", "Top-3 passages", "Reader (Qwen3-4B)", "Answer"]
for i, lab in enumerate(labels):
    bx = X0 + i * (bw + g)
    hot = i in (1, 3)
    shp = box(s, bx, by, bw, bh, fill=MAIZE_T if hot else CARD, line=MAIZE if hot else None, lw=1.75,
              shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.18)
    label_in(shp, lab, size=14, color=INK, bold=hot)
    if hot:
        badge(s, bx + bw - 0.2, by - 0.15, 0.32, "1" if i == 1 else "2", size=12)
    if i < 4:
        rarrow(s, bx + bw + (g - 0.36) / 2, by + (bh - 0.24) / 2)
fy = 1.94
_, fh = picture(s, "fig_problem_mosaic", X0, fy, 7.6,
                "Mosaic charts of the standard retriever on the test set, untuned reader. OpenBookQA: a gold fact is in "
                "the top 3 for 70.4% of questions (n = 352, accuracy 86.6%) and missed for 29.6% (n = 148, accuracy "
                "77.7%); 59% of all errors happen with the gold fact retrieved. QASPER, 467 questions with a gold "
                "passage: found for 63.0% (n = 294, F1 51.1), missed for 37.0% (n = 173, F1 25.1); 53% of all lost "
                "F1 happens with the gold passage retrieved.")
rx = X0 + 7.6 + 0.25
rw = X1 - rx
gc = 0.14
ch3 = (fh - 2 * gc) / 3
for k, (head, rq) in enumerate([
        ("Finding the evidence", "**RQ1:** Can a fine-tuned retriever put a gold passage in the top 3 more often?"),
        ("Using the evidence", "**RQ2:** Can a QLoRA-tuned 4B reader beat standard RAG on both datasets?"),
        ("Skipping retrieval (QASPER)", "**RQ3:** Can the reader read the whole paper instead, and decide when to "
         "answer?")]):
    yy = fy + k * (ch3 + gc)
    card(s, rx, yy, rw, ch3, fill=MAIZE_T if k == 2 else CARD)
    badge(s, rx + 0.18, yy + 0.12, 0.33, str(k + 1), size=13)
    text(s, rx + 0.62, yy + 0.1, rw - 0.8, 0.37, head, size=15, color=BLUE, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    text(s, rx + 0.18, yy + 0.52, rw - 0.36, ch3 - 0.56, rq, size=13, color=INK)
gb = box(s, X0, 5.48, CW, 0.46, fill=BLUE, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.2)
label_in(gb, "Why: students asking AI about papers need checkable answers from a low-memory model   ·   "
         "Goal: beat standard RAG (84.0% / 42.6 F1)", size=14, color=WHITE, bold=True)
outline(2, "Problem", "Where standard RAG loses points",
        "Finding (gold passage missed for 30% / 37%) and using (59% / 53% of lost points come with the passage in "
        "view) are the two gaps; RQ1, RQ2, and RQ3: skip retrieval by reading the whole paper.",
        "Slim RAG pipeline; mosaic of found/missed × earned/lost score for each dataset; three RQ cards; goal banner.")

# ================================================================ slide 3: data
NOTES[3] = ("OpenBookQA is four-option science multiple choice over a book of 1,326 short facts, scored by accuracy. "
            "QASPER asks about NLP papers, scored by token F1. Its passages are six times longer, but a whole paper "
            "is only about 5,000 tokens at the median, short enough to read at once; that makes question three "
            "possible. Matching 96 percent of the annotated evidence to passages gives me gold passage IDs. They let "
            "me score the retriever alone, give the reader an upper bound, and teach the whole-paper reader to cite. "
            "Now, how the pieces fit.")
s = new_slide("Two datasets with labeled evidence", "Problem", NOTES[3])
table(s, X0, 1.3, [1.5, 1.95, 2.4],
      [("", "OpenBookQA", "QASPER"),
       ("Questions", "science, 4 options", "about 1,585 NLP papers"),
       ("Evidence", "1,326 facts", "92,914 passages"),
       ("Gold label", "1 fact per question", "annotated evidence"),
       ("Metric", "accuracy", "token F1"),
       ("Train/val/test", "4,957 / 500 / 500", "2,593 / 1,005 / 1,451"),
       ("Test set used", "all 500", "500 of 1,451, sampled"),
       ("Whole source", "book: 15.0k tokens", "paper: median 5.0k tokens")], size=13, row_h=0.37,
      name="Dataset table")
text(s, X0, 4.36, 5.85, 0.55, "Short facts rarely share words with the question, so word matching struggles; "
     "QASPER passages are long and come from one paper.", size=13, color=BODY, italic=True)
picture(s, "fig_data", 6.70, 1.3, 6.02,
        "Top: words per passage on a log scale; OpenBookQA facts have a median of 9 words, QASPER passages a median "
        "of 54. Bottom: the 500 QASPER test questions by answer type: 268 extractive, 111 abstractive (1 without a "
        "gold passage), 76 yes/no "
        "(7 without a gold passage) and 45 unanswerable (25 without a gold passage); the 33 questions without a "
        "gold passage are left out of Recall@k.")
fy, fh = 4.98, 0.48
widths = [1.2, 2.75, 3.3, 3.47]
fl = ["Paper", "Median 52 passages each", "Match annotated evidence: 96.1%", "Gold passage IDs per question"]
fx = X0
for i, (wd, lab) in enumerate(zip(widths, fl)):
    last = i == 3
    shp = box(s, fx, fy, wd, fh, fill=BLUE if last else WHITE, line=None if last else "C9D1DC", lw=1.25,
              shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.2)
    label_in(shp, lab, size=14, color=WHITE if last else INK, bold=last)
    fx += wd
    if i < 3:
        rarrow(s, fx + 0.055, fy + 0.12)
        fx += 0.47
text(s, X0, 5.62, CW, 0.36, "Gold passage IDs score the retriever alone (RQ1), give the reader a gold-passage "
     "ceiling (RQ2), and teach the whole-paper reader to cite evidence (RQ3).", size=14, color=INK)
outline(3, "Problem", "Two datasets with labeled evidence",
        "Both datasets label the gold passage, so the retriever (RQ1) and the reader (RQ2) can be scored apart; a "
        "QASPER paper (median 5.0k tokens) fits in the reader's context (RQ3).",
        "Dataset table; passage-length distributions and QASPER answer-type bars; preprocessing flow.")

# ================================================================ slide 4: end-to-end data flow
NOTES[4] = ("This map shows the whole project: one row per improvement, data moving left to right, each ending in the"
            " score for one question. The better retriever is fine-tuned, reranks with an LLM judge, and passes its "
            "top 3 to the reader. The tuned reader adds a QLoRA adapter to Qwen3-4B. Together they form my tuned RAG,"
            " my best system on OpenBookQA. Whole-paper reading trains two readers on full papers, plus a decision "
            "layer fitted on the validation set that also uses my tuned RAG’s signals. That’s my best on QASPER. "
            "Let’s go row by row.")
s = new_slide("Overview: three improvements, end to end", "Method", NOTES[4])
FLOW = "2F65A7"                                  # data passed between fixes at test time
LW4, G4, AG4 = 1.48, 0.06, 0.28                   # label column, gap after it, arrow gap between columns
cols4 = [2.9, 2.3, 3.1]                          # train, val, test
cols4.append(CW - LW4 - G4 - 3 * AG4 - sum(cols4) - 0.1)   # score; inset from the band edge
cx4 = [X0 + LW4 + G4]
for wd in cols4[:-1]:
    cx4.append(cx4[-1] + wd + AG4)
text(s, X0, 1.16, LW4 + G4 - 0.04, 0.6, [("Data", {"bold": True, "color": BLUE, "size": 15}),
                                         ("OpenBookQA · QASPER", {"size": 11, "color": MUTED})], anchor=MSO_ANCHOR.MIDDLE)
for (num, hd, sub), x_, wd in zip([("1", "Train: learn", "4,957 · 2,593 questions"),
                                   ("2", "Val: choose", "500 · 1,005 questions"),
                                   ("3", "Test: once per seed", "500 · 500 sampled from 1,451"),
                                   (None, "Score", "vs gold labels")], cx4, cols4):
    tx = x_
    if num:
        badge(s, x_, 1.29, 0.34, num, size=13)
        tx = x_ + 0.44
    text(s, tx, 1.16, x_ + wd - tx, 0.6, [(hd, {"bold": True, "color": BLUE, "size": 15}),
                                        (sub, {"size": 11, "color": MUTED})], anchor=MSO_ANCHOR.MIDDLE)
rows4 = [  # label, sub-label, note, lane colour, lane height, cells: train, val, test (head, body); score (head, RQ)
    ("Better\nretriever", None, None, PANEL, 1.0,
     [("7,194 queries + gold passage IDs", "mined hard negatives → fine-tune bge-small, bge-base, cross-encoder"),
      ("Choose the fusion", "which rankers RRF merges, per dataset"),
      ("Question → top 3 passages", ("BM25 + bi-encoders: top 20 each", "cross-encoder + LLM judge rerank, RRF")),
      ("Recall@k", "RQ1")]),
    ("Tuned\nreader", None, "best on OpenBookQA\nwith my retriever", PANEL, 1.12,
     [("2,400 RAFT examples", ("1,200 per dataset;", "gold + standard-retriever distractors", "→ QLoRA adapter on Qwen3-4B")),
      ("Choose prompt, ~{τ}", ("QASPER: “Unanswerable” if", "~{p}_{un} ≥ ~{τ}; one ~{τ} per seed")),
      ("Question + top 3 → answer", ("OpenBookQA: a letter", "QASPER: short answer or “Unanswerable”")),
      ("Accuracy · F1", "RQ2")]),
    ("Whole-paper\nreading", None, "best on QASPER", MAIZE_T, 1.12,
     [("1,200 QASPER questions", ("whole paper, up to 12k tokens;", "targets cite the gold paragraphs", "→ readers B2 and B4")),
      ("Fit decision layer", ("one ridge per option;", "5-fold CV by paper picks", "1 of 4 by a pre-set rule")),
      ("Question + paper → answer", ("B2, B4 (B4: + standard top 3 as hint)", "→ decision layer → answer + citations")),
      ("F1 · citation hit", "RQ3")])]
GAP4 = 0.25
ry4 = 1.86
lanes4 = []
for lab, sub, note, band, hh, cells in rows4:
    box(s, X0, ry4, CW, hh, fill=band, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.08, name=f"{lab.replace(chr(10), ' ')} lane")
    paras = [(ln, {"bold": True, "color": BLUE, "size": 15, "font": "+mj-lt"}) for ln in lab.split("\n")]
    if sub:
        paras.append((sub, {"bold": True, "color": INK, "size": 13}))
    if note:
        paras += [(ln, {"italic": True, "color": MUTED, "size": 11}) for ln in note.split("\n")]
    text(s, X0 + 0.12, ry4, LW4 - 0.1, hh, paras, anchor=MSO_ANCHOR.MIDDLE)
    cy, ch = ry4 + 0.08, hh - 0.16
    for j, (x_, wd, cell) in enumerate(zip(cx4, cols4, cells)):
        dark = j == 2
        card(s, x_, cy, wd, ch, fill=BLUE if dark else WHITE, name=f"{lab.replace(chr(10), ' ')} {['train', 'val', 'test', 'score'][j]}")
        if j < 3:
            text(s, x_ + 0.14, cy + 0.04, wd - 0.28, ch - 0.08,
                 [(cell[0], {"bold": True, "size": 13, "color": WHITE if dark else INK})]
                 + [(b, {"size": 12, "color": WHITE if dark else BODY})
                    for b in (cell[1] if isinstance(cell[1], tuple) else (cell[1],))], anchor=MSO_ANCHOR.MIDDLE)
            rarrow(s, x_ + wd + (AG4 - 0.26) / 2, ry4 + hh / 2 - 0.11, w=0.26, h=0.22)
        else:
            text(s, x_ + 0.1, cy + 0.04, wd - 0.2, ch - 0.42, cell[0], size=13, bold=True, color=INK,
                 align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
            chip(s, x_ + (wd - 0.62) / 2, cy + ch - 0.34, 0.62, 0.27, cell[1], fill=MAIZE, color=BLUE, size=12,
                 bold=True)
    lanes4.append((ry4, hh))
    ry4 += hh + GAP4
# test time: what one fix hands to the next (drawn across the gap between lanes)
for (ya, ha), lab in zip(lanes4[:-1], ["its top 3 passages go to the reader: together, my tuned RAG",
                                       "its ~{p}_{un} and answer feed the decision layer"]):
    for ax in (cx4[1] + 0.3, cx4[2] + 0.3):     # the same hand-off on val (choices, fitting) and at test
        darrow(s, ax, ya + ha - 0.06, w=0.22, h=GAP4 + 0.12, color=FLOW)
    text(s, ax + 0.32, ya + ha, X1 - ax - 0.32, GAP4, lab, size=12, color=FLOW, bold=True, anchor=MSO_ANCHOR.MIDDLE)
yc = ry4 - GAP4 + 0.12
rarrow(s, X0, yc + 0.05, w=0.26, h=0.18)
text(s, X0 + 0.34, yc, 3.7, 0.28, "trained models and val choices move right", size=12, color=MUTED,
     anchor=MSO_ANCHOR.MIDDLE)
darrow(s, X0 + 4.05, yc + 0.02, w=0.18, h=0.24, color=FLOW)
text(s, X0 + 4.31, yc, 3.6, 0.28, "data passed between parts (val and test)", size=12, color=MUTED,
     anchor=MSO_ANCHOR.MIDDLE)
text(s, X0 + 7.9, yc, CW - 7.9, 0.28, "Baselines: the base model alone; standard RAG", size=12, color=MUTED,
     anchor=MSO_ANCHOR.MIDDLE, align=PP_ALIGN.RIGHT)
outline(4, "Method", "Overview: three improvements, end to end",
        "A better retriever and a tuned reader (together: my tuned RAG, best on OpenBookQA); whole-paper reading "
        "(best on QASPER); each learns on train, is set on val and runs once on test.",
        "End-to-end data flow: one lane per improvement, columns train → val → test → score (with the RQ each score answers); "
        "blue arrows for what one part passes to the next on val and at test.")

# ================================================================ slide 5: scoring
NOTES[5] = ("Question one is about finding the evidence, and my retriever works in two stages. First, fast scorers "
            "collect candidates: BM25 matches words, and a bi-encoder embeds question and passage separately; a "
            "contrastive loss trains it to score the gold passage above a hard negative and the rest of the batch. "
            "Each returns its top 20. Then slower scorers rerank them: a cross-encoder reads both together, trained "
            "as a yes-or-no classifier, and an untrained LLM judge, Qwen3-4B itself, says whether the passage helps. "
            "Reciprocal rank fusion merges their rankings into the top 3. But finding the passage is only half the "
            "problem.")
s = new_slide("Better retriever (RQ1): find the evidence", "Method", NOTES[5])
cw4 = (CW - 3 * 0.25) / 4
pw = 2 * cw4 + 0.25
st1 = box(s, X0, 1.24, pw, 0.36, fill="D5DCE6", shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.5,
          name="Stage: candidate search")
label_in(st1, "Candidate search: top 20 from each", size=14, color=INK, bold=True)
st2 = box(s, X0 + pw + 0.25, 1.24, pw, 0.36, fill=BLUE, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.5,
          name="Stage: reranking")
label_in(st2, "Reranking: score every candidate, then fuse", size=14, color=WHITE, bold=True)
scorers = [("BM25", "Word overlap; no training", ["~{q} words", "~{d} words"], "rare shared words count more",
            ("eq_bm25", "BM25 score: s of q and d equals the sum over query words t of IDF of t times (k1 + 1) times "
                        "f of t in d, divided by f of t in d plus k1 times B_d, where B_d = 1 − b + b times the "
                        "passage length over the average length"),
            ("eq_bm25_par", "k1 = 1.5, b = 0.75")),
           ("Bi-encoder", "Separate vectors: fast", ["~{E}(~{q})", "~{E}(~{d})"], "cosine similarity",
            ("eq_bi", "Contrastive loss: minus log of e to the 20 cos(q, d plus) over the sum over d in the batch "
                      "B(q) of e to the 20 cos(q, d)"), ("eq_bi_note", "d plus: gold passage; B(q): passages in the batch")),
           ("Cross-encoder", "Reads ~{q} and ~{d} together", ["[ ~{q} ; ~{d} ]"], "MiniLM → relevance ~{s}",
            ("eq_ce", "Binary cross-entropy: minus y log sigma(s) minus (1 − y) log(1 − sigma(s))"),
            ("eq_ce_note", "y = 1 for the gold passage, 0 for a hard negative, 1 : 7")),
           ("LLM judge", "“Does this passage help?”", ["~{q} + ~{d} + “Yes or No?”"], "Qwen3-4B, untrained",
            ("eq_llm", "s of q and d equals the Yes logit minus the No logit"), ("eq_llm_note", "z: next-token logit; one 4B pass"))]
for k, (hd, desc, ins, outp, fx_, note) in enumerate(scorers):
    cx, cy = X0 + k * (cw4 + 0.25), 1.75
    card(s, cx, cy, cw4, 3.34)
    text(s, cx + 0.16, cy + 0.14, cw4 - 0.32, 0.36, hd, size=17, bold=True, color=BLUE, font="+mj-lt")
    text(s, cx + 0.16, cy + 0.52, cw4 - 0.32, 0.3, desc, size=13, color=BODY)
    iw = [0.12 * len(t) * 0.75 + 0.3 for t in ins]
    tot = sum(iw) + 0.08 * (len(iw) - 1)
    ix = cx + (cw4 - tot) / 2
    for t, wdt in zip(ins, iw):
        chip(s, ix, cy + 0.92, wdt, 0.32, t, fill=WHITE, size=12)
        ix += wdt + 0.08
    darrow(s, cx + cw4 / 2 - 0.1, cy + 1.29)
    ow = min(0.12 * len(outp) * 0.72 + 0.35, cw4 - 0.3)
    chip(s, cx + (cw4 - ow) / 2, cy + 1.54, ow, 0.34, outp, fill=BLUE, color=WHITE, size=12, bold=True)
    fb = box(s, cx + 0.14, cy + 1.98, cw4 - 0.28, 1.0, fill=WHITE, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.08)
    equation(s, fx_[0], cx + 0.18, cy + 2.07, cw4 - 0.36, 0.82, fx_[1])
    if isinstance(note, tuple):
        equation(s, note[0], cx + 0.16, cy + 3.02, cw4 - 0.32, 0.26, note[1], align="left")
    else:
        text(s, cx + 0.16, cy + 3.01, cw4 - 0.32, 0.3, note, size=12, color=MUTED)
rb = box(s, X0, 5.32, 4.9, 0.56, fill=BLUE, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.2)
label_in(rb, "Reciprocal rank fusion → top 3", size=15, color=WHITE, bold=True)
equation(s, "eq_rrf", 5.75, 5.22, 2.6, 0.72, "Reciprocal rank fusion: s of d equals the sum over rankers m in M of "
         "1 over (60 + the rank of d by m)", align="left")
equation(s, "eq_rrf_set", 8.6, 5.22, 4.13, 0.3, "M = {LLM judge, cross-encoder}", align="left")
text(s, 8.6, 5.54, 4.13, 0.36, "OpenBookQA also fuses the first-stage list (chosen on val)", size=12, color=MUTED)
outline(5, "Method", "Better retriever (RQ1): find the evidence",
        "Fast scorers build the candidate pool, slow ones rerank it; RRF fuses the rerankers.",
        "Two stage headers over four scorer cards with a schematic and the loss/score; RRF formula and what "
        "it fuses per dataset.")

# ================================================================ slide 6: reader
NOTES[6] = ("Over half of the lost points happen with the right passage in view, so question two tunes the reader "
            "with QLoRA. The 4B weights stay frozen in 4-bit; in every attention and MLP layer I train only a low-"
            "rank update of rank 16: 33 million weights, 0.8 percent of the model. It learns from 2,400 RAFT-style "
            "examples that mix the gold passage with distractors. Open answers are greedy, but “Unanswerable” wins "
            "only if its probability passes a threshold τ, chosen on the validation set as the chart shows. Still, on"
            " QASPER this reader only sees what retrieval gives it.")
s = new_slide("Tuned reader (RQ2): use the evidence", "Method", NOTES[6])
equation(s, "eq_lora", X0, 1.22, 6.3, 0.66, "LoRA: h = W0 x + (alpha over r) B A x", align="left")
w0 = box(s, X0, 1.95, 1.75, 1.75, fill="C9D1DC", shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.05, name="W0 frozen")
tf = w0.text_frame
tf.vertical_anchor = MSO_ANCHOR.MIDDLE
p = tf.paragraphs[0]
p.alignment = PP_ALIGN.CENTER
_fill_para(p, "frozen", 16, INK, True, False, None)
p2 = tf.add_paragraph()
p2.alignment = PP_ALIGN.CENTER
_fill_para(p2, "4-bit NF4", 13, BODY, False, False, None)
text(s, 2.42, 2.55, 0.42, 0.55, "+", size=28, color=INK, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
box(s, 2.95, 1.95, 0.32, 1.75, fill=BLUE, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.3, name="B")
text(s, 3.35, 2.55, 0.42, 0.55, "×", size=28, color=INK, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
box(s, 3.88, 2.66, 1.75, 0.32, fill=BLUE, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.3, name="A")
equation(s, "eq_W0dim", X0, 3.8, 1.75, 0.3, "W0 in R to the d by m")
equation(s, "eq_Bdim", 2.6, 3.8, 1.02, 0.3, "B in R to the d by r")
equation(s, "eq_Adim", 3.75, 3.8, 2.0, 0.3, "A in R to the r by m, r = 16")
legend_row(s, 5.85, 2.0, [("frozen", "C9D1DC")], size=12)
legend_row(s, 5.85, 2.35, [("trained", BLUE)], size=12)
text(s, X0, 4.27, 6.3, 0.32, "Trainable weights: 33.0M of 4.0B (0.8%)", size=14, color=INK, bold=True)
box(s, X0, 4.63, 6.3, 0.26, fill=TRACK, name="Frozen share")
box(s, X0, 4.63, 0.07, 0.26, fill=BLUE, name="Trained share")
text(s, X0, 5.02, 6.3, 0.85, "~{B} starts at 0, so training starts from the base model. Example: an MLP up-projection "
     "(9,728 × 2,560) has 24.9M weights; its update has 197K.", size=13, color=BODY)
rx, rw = 7.25, X1 - 7.25
text(s, rx, 1.28, rw, 0.36, "How it answers", size=17, bold=True, color=BLUE, font="+mj-lt")
for k, (hd, fx_) in enumerate([("Multiple choice: no text generated",
                                ("eq_mc", "y hat = argmax over letters l in A to D of p theta of l given x")),
                               ("Open answers: greedy decoding",
                                ("eq_gen", "y t = argmax over tokens v of p theta of v given x and the earlier tokens"))]):
    yy = 1.72 + k * 1.08
    card(s, rx, yy, rw, 0.95)
    text(s, rx + 0.18, yy + 0.08, rw - 0.36, 0.32, hd, size=15, bold=True, color=INK)
    box(s, rx + 0.18, yy + 0.44, rw - 0.36, 0.44, fill=WHITE, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.15)
    equation(s, fx_[0], rx + 0.32, yy + 0.45, rw - 0.64, 0.42, fx_[1], align="left")
yy = 3.88
card(s, rx, yy, rw, 1.98)
text(s, rx + 0.18, yy + 0.1, rw - 0.36, 0.32, "“Unanswerable” only if ~{p}_{un} ≥ ~{τ}; else the best other answer", size=15, bold=True, color=INK)
picture(s, "fig_tau", rx + 0.18, yy + 0.43, 5.1,
        "Seed 0: val F1 against the threshold τ on P(Unanswerable): 13.5 when the reader always answers Unanswerable and "
        "42.5 when it never does; the best val F1, 43.6, is at τ = 0.28 (shaded: middle 50% of bootstrap re-picks).")
outline(6, "Method", "Tuned reader (RQ2): use the evidence",
        "Only a rank-16 update (0.8% of weights) is trained; answers follow two decoding rules plus a val-set threshold.",
        "LoRA diagram (frozen W0 + B×A); trainable-share bar; val F1 against the threshold τ.")

# ================================================================ slide 7: fix 3, whole-paper reading (QASPER)
NOTES[7] = ("So question three skips retrieval and gives the reader the whole paper: one numbered paragraph per line,"
            " up to 12,000 tokens. Two readers share the QLoRA recipe. B2 cites paragraphs, then answers. B4 also "
            "gets the standard retriever’s top paragraphs as a hint and names the answer type first. Neither is "
            "always right, so a decision layer picks “Unanswerable”, B2’s answer or B4’s: for each option, a ridge "
            "regression predicts its F1 from 29 features of one pass, none using gold labels, and I take the highest."
            " That’s the method; now, how I tested it.")
s = new_slide("Whole-paper reading (RQ3): skip retrieval", "Method", NOTES[7])
lw7, ty7, th7 = 4.6, 1.3, 4.55
card(s, X0, ty7, lw7, th7)
text(s, X0 + 0.2, ty7 + 0.12, lw7 - 0.4, 0.36, "Input: the whole paper, not 3 passages", size=16, bold=True,
     color=BLUE, font="+mj-lt")
pb7 = box(s, X0 + 0.2, ty7 + 0.58, lw7 - 0.4, 2.35, fill=WHITE, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.04,
          name="Prompt mock-up")
text(s, X0 + 0.32, ty7 + 0.58, lw7 - 0.64, 2.35, anchor=MSO_ANCHOR.MIDDLE, paras=
     ["Paper: <title>", "[P1] (Abstract) <paragraph>", "[P2] (Introduction) <paragraph>", "   ⋮", "[P17] (<section>) <paragraph>",
      "   ⋮", "[Pn] (Figure/Table) <caption>",
      ("B4 only: hint “P·, P·, P· may be relevant”", {"color": "2F65A7"}),
      ("Question: What is the size of the dataset?", {"bold": True})],
     size=11.5, color=INK, font="Consolas", space_after=1)
text(s, X0 + 0.2, ty7 + 3.07, lw7 - 0.4, 1.35,
     ["Median test paper: 5.0k tokens; a 12k cap keeps the whole paper for 95% of training questions",
      "Longer papers: keep captions, drop the end of the body",
      "16 GB T4: fp16, expanded attention heads to fit 12k"],
     size=12.5, color=BODY, bullets=True, space_after=3)
mx7, mw7 = X0 + lw7 + 0.3, 3.35
text(s, mx7, ty7 + 0.12, mw7, 0.36, "Two QLoRA readers", size=16, bold=True, color=BLUE, font="+mj-lt")
for k, (hd, out_lines, hh) in enumerate([
        ("B2 · cite, then answer", ["Evidence: P17", "Answer: 3857 speech segments"], 1.28),
        ("B4 · hint; type first", ["Type: extractive", "Evidence: P17", "Answer: 3857 speech segments"], 1.55)]):
    yy = ty7 + 0.56 + k * 1.43
    card(s, mx7, yy, mw7, hh)
    text(s, mx7 + 0.18, yy + 0.1, mw7 - 0.36, 0.3, hd, size=14, bold=True, color=INK)
    ob = box(s, mx7 + 0.18, yy + 0.45, mw7 - 0.36, hh - 0.6, fill=WHITE, shape=MSO_SHAPE.ROUNDED_RECTANGLE,
             radius=0.08)
    text(s, mx7 + 0.3, yy + 0.52, mw7 - 0.6, hh - 0.7, out_lines, size=12, color=INK, font="Consolas")
text(s, mx7, ty7 + 3.63, mw7, 0.9,
     ["Real test outputs; gold evidence P17, P18, P60. References: “3857 speech segments”, …",
      "Same recipe as the tuned reader · 1,200 QASPER training questions · 2 seeds each"], size=12, color=MUTED,
     space_after=4)
rx7 = mx7 + mw7 + 0.3
rw7 = X1 - rx7
card(s, rx7, ty7, rw7, th7, fill=BLUE)
text(s, rx7 + 0.2, ty7 + 0.12, rw7 - 0.4, 0.36, "Decision layer", size=16, bold=True, color=WHITE, font="+mj-lt")
equation(s, "eq_dl_sig", rx7 + 0.2, ty7 + 0.55, rw7 - 0.4, 0.3, "Signals phi(q) from one pass", align="left")
text(s, rx7 + 0.2, ty7 + 0.88, rw7 - 0.4, 1.5,
     ["each reader’s ~{p}_{abs}", "B4’s answer-type probabilities", "agreement between the answers",
      "answer length, cited paragraphs", "retrieval system’s ~{p}_{un}"], size=12.5, color=WHITE, bullets=True,
     space_after=2)
fb7 = box(s, rx7 + 0.2, ty7 + 2.45, rw7 - 0.4, 1.2, fill=WHITE, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.08)
lx7 = rx7 + 0.32
text(s, lx7, ty7 + 2.52, 1.0, 0.3, "predicted F1", size=12, color=MUTED, anchor=MSO_ANCHOR.MIDDLE)
equation(s, "eq_dl_pred", lx7 + 1.0, ty7 + 2.52, rw7 - 1.64, 0.3,
         "F hat a of q = w hat a transposed times phi of q plus b hat a", align="left")
text(s, lx7, ty7 + 2.84, 1.0, 0.42, "answer", size=12, color=MUTED, anchor=MSO_ANCHOR.MIDDLE)
equation(s, "eq_dl_arg", lx7 + 1.0, ty7 + 2.84, rw7 - 1.64, 0.42, "a hat of q = argmax over a in A of F hat a of q",
         align="left")
equation(s, "eq_dl_set", lx7, ty7 + 3.3, rw7 - 0.64, 0.28, "A = {Unanswerable, B2's answer, B4's}", align="left")
text(s, rx7 + 0.2, ty7 + 3.74, rw7 - 0.4, 0.75,
     "One ridge regression per option, fitted on val; λ by 5-fold cross-validation over papers", size=12,
     color="C9D6EA")
outline(7, "Method", "Whole-paper reading (RQ3): skip retrieval",
        "Two QLoRA readers see the whole paper (≤ 12k tokens) and cite evidence; a ridge-regression decision layer "
        "picks Unanswerable, B2's or B4's answer.",
        "Prompt mock-up; two reader cards with real test outputs; decision-layer card with signals and formula.")

# ================================================================ slide 8: training + testing
NOTES[8] = ("To keep the test honest, I used three splits. Every model learns only from the training split. Every "
            "choice, including τ and the decision layer, was made on the validation set; for whole-paper reading, I "
            "fixed four candidate decision layers and the selection rule before any test score, though earlier test "
            "analyses did motivate it. Each test setting ran once per seed, and I compare with two baselines, the "
            "base model alone and standard RAG, using paired bootstrap tests. Now, the results, starting with "
            "question one.")
s = new_slide("Testing: train, choose on val, test once", "Testing", NOTES[8])
fw3 = (CW - 0.6) / 3          # shared three-column width, used by later slides
tw, ty_, th_ = 6.1, 1.3, 4.6
card(s, X0, ty_, tw, th_)
badge(s, X0 + 0.2, ty_ + 0.15, 0.36, "1", size=14)
text(s, X0 + 0.66, ty_ + 0.13, tw - 0.85, 0.4, "Train split: every model learns here", size=17, bold=True, color=BLUE,
     anchor=MSO_ANCHOR.MIDDLE)
ix0, iw = X0 + 0.22, tw - 0.44
y = ty_ + 0.66
text(s, ix0, y, iw, 0.3, "Retriever: 7,194 training queries with gold passage IDs", size=14, bold=True, color=INK)
text(s, ix0, y + 0.31, iw, 0.45, "Negatives: BM25 + bge-small top 20 minus gold, near-copies and likely unlabeled "
     "positives; cross-encoder 7 per query, bi-encoders 1 + in-batch. 1 epoch, lr 2×10^{−5}.", size=12, color=BODY)
cy_ = y + 0.8
ix = ix0
chip(s, ix, cy_, 0.72, 0.34, "query", fill=INK, color=WHITE, bold=True)
ix += 0.78
rarrow(s, ix, cy_ + 0.05, w=0.28, h=0.24)
ix += 0.34
chip(s, ix, cy_, 0.58, 0.34, "gold", fill=BLUE, color=WHITE, bold=True)
ix += 0.64
for _ in range(7):
    chip(s, ix, cy_, 0.46, 0.34, "neg", fill="D5DCE6", color=BODY)
    ix += 0.52
y2 = cy_ + 0.54
text(s, ix0, y2, iw, 0.3, "Reader: 2,400 examples, RAFT-style (3 passages, standard retriever)", size=14, bold=True, color=INK)
chart(s, ix0 - 0.02, y2 + 0.34, iw + 0.04, 0.38, XL_CHART_TYPE.BAR_STACKED_100, [""],
      [("question only", (50,)), ("gold + distractors", (40,)), ("distractors only", (10,))],
      [GRAY, "2F65A7", "AFC4E6"], "RAFT sampling probabilities: 50% question only, 40% gold passage(s) plus distractors, "
      "10% distractors only; questions without a gold passage always get distractors only.", fmt='0"%"', label_pos=XL_LABEL_POSITION.CENTER,
      label_colors=[INK, WHITE, INK], label_size=12, gap=8, cat_labels=False, layout=(0.0, 0.0, 1.0, 1.0), vmax=None)
legend_row(s, ix0, y2 + 0.78, [("question only", GRAY), ("gold + distractors", "2F65A7"),
                               ("distractors only", "AFC4E6")], size=12, gap=0.2)
text(s, ix0, y2 + 1.08, iw, 0.28, "~{r} = 16 · ~{α} = 32 · AdamW 2×10^{−4} · batch 16 · loss on answer tokens", size=12,
     color=BODY)
y3 = y2 + 1.46
sep = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(ix0), Inches(y3 - 0.06), Inches(ix0 + iw), Inches(y3 - 0.06))
sep.line.color.rgb = rgb(TRACK)
sep.line.width = Pt(1)
text(s, ix0, y3, iw, 0.26, "Measured training time", size=12, bold=True, color=MUTED)
tw5 = (iw - 4 * 0.08) / 5
for k, (num, lab) in enumerate([("4.8 min", "bge-small"), ("4.6 min", "cross-encoder"), ("32 min", "bge-base"),
                                ("1.2–1.9 h", "QLoRA reader"), ("6.7–9.1 h", "whole-paper")]):
    bxk = ix0 + k * (tw5 + 0.08)
    card(s, bxk, y3 + 0.29, tw5, 0.56, fill=WHITE)
    text(s, bxk, y3 + 0.31, tw5, 0.28, num, size=15, bold=True, color=BLUE, align=PP_ALIGN.CENTER)
    text(s, bxk, y3 + 0.57, tw5, 0.24, lab, size=11.5, color=BODY, align=PP_ALIGN.CENTER)
text(s, ix0, y3 + 0.88, iw, 0.22, "Laptop: RTX 4060, 8 GB (reader peak 4.4 GB); it throttled mid-run.",
     size=12, color=MUTED)
rarrow(s, X0 + tw + 0.07, 1.63)
rx, rw = X0 + tw + 0.5, X1 - (X0 + tw + 0.5)
for k, (hd, bd, dark, yy) in enumerate([("Val split", "Choose retriever, prompt, ~{τ} and the decision layer",
                                         False, 1.3),
                                        ("Test split", "Same 500 questions per dataset; each setting run once per seed",
                                         True, 2.47)]):
    card(s, rx, yy, rw, 0.9, fill=BLUE if dark else CARD)
    badge(s, rx + 0.2, yy + 0.12, 0.34, str(k + 2), size=13)
    text(s, rx + 0.64, yy + 0.1, rw - 0.85, 0.38, hd, size=16, bold=True, color=WHITE if dark else BLUE,
         anchor=MSO_ANCHOR.MIDDLE)
    text(s, rx + 0.2, yy + 0.5, rw - 0.4, 0.36, bd, size=13, color=WHITE if dark else BODY)
darrow(s, rx + rw / 2 - 0.1, 2.23)
ey = 3.52
card(s, rx, ey, rw, 5.9 - ey)
text(s, rx + 0.2, ey + 0.1, rw - 0.4, 0.34, "How I score and compare", size=16, bold=True, color=BLUE, font="+mj-lt")
text(s, rx + 0.2, ey + 0.5, rw - 0.4, 5.84 - ey - 0.5,
     ["**Metrics:** OpenBookQA accuracy; QASPER token F1, best over annotators (partial credit, but misses rewordings)",
      "**Basic baselines:** (A) the base model alone · (B) standard RAG: the base model with the best untrained "
      "retriever (dense on OpenBookQA, reranked hybrid on QASPER), top 3",
      "**Significance:** paired bootstrap, 10,000 resamples of the test questions (QASPER: of papers); exact "
      "McNemar test for recall; my best systems: mean of 2 training seeds"], size=12, color=BODY, space_after=5)
outline(8, "Testing", "Testing: train, choose on val, test once",
        "Every model learns only from training data, tuning and final choices are made on val (decision layer: by a rule fixed "
        "before test), "
        "and the test set is run once per seed against two basic baselines with paired tests.",
        "Train card (negative-sampling chips, RAFT mix bar, training-cost tiles) → val → test flow; scoring card.")

# ================================================================ slide 9: RQ1 recall
NOTES[9] = ("Can a fine-tuned retriever find the evidence more often? Yes. Thin gray lines are untrained retrievers; "
            "the thick gray one, the best, is my standard baseline. Blue adds the untrained LLM judge, and navy adds "
            "the fine-tuned models: my final retriever. At k equals 3, what the reader sees, recall rises from 70 to "
            "83 on OpenBookQA and from 63 to 81 on QASPER. On QASPER most of that gain comes from the judge: without "
            "it, the orange dashed line, recall drops. But does better retrieval mean better answers?")
s = new_slide("RQ1: my retriever finds more evidence", "Results", NOTES[9])
_, fh = picture(s, "fig_recall", X0, 1.25, CW,
                "Recall@k for k = 1, 3, 5, 10 and 20 on OpenBookQA (500 test questions) and QASPER (467 with a gold "
                "passage). At k = 3: OpenBookQA standard 70.4, + LLM judge 76.8 (+6.4, p = 0.001), + fine-tuned "
                "models 83.0 (+6.2, p = 1e-5), total +12.6 (p = 5e-12); QASPER standard 63.0, + LLM judge 76.2 "
                "(+13.2, p = 3e-7), + fine-tuned 80.7 (+4.5, p = 0.026), total +17.7 (p = 4e-16). Without the LLM "
                "judge the final retriever reaches 79.8 and 74.5.")
text(s, X0, 1.25 + fh + 0.1, CW, 0.3, "Recall@k: share of test questions with a gold passage among the top k   ·   "
     "p: exact McNemar test on the same questions", size=12, color=MUTED)
outline(9, "Results", "RQ1: my retriever finds more evidence",
        "Recall@3 +12.6 / +17.7 (McNemar p < 10^-11); the untrained LLM judge matters most on QASPER, the "
        "fine-tuned models on OpenBookQA.",
        "Recall@k curves: five untrained retrievers, both stages and the no-judge ablation; inset table of gains.")

# ================================================================ slide 10: RQ2 + RQ3, best system vs basic baselines
NOTES[10] = ("This chart answers questions two and three. On OpenBookQA, the base model gets 78.8 percent and standard"
             " RAG 84.0; my retriever plus the QLoRA reader reaches 91.3, averaged over two seeds, 7.3 points higher. "
             "To be honest, that gain comes from the tuned reader: with it, my retriever adds nothing over the "
             "standard one, in seed 0. On QASPER, the base model gets only 21.2 F1 and standard RAG 42.6; whole-paper "
             "reading reaches 59.6, 17 points higher and 5.3 above my tuned RAG. Panel b shows where: the gain is 10 "
             "points where standard retrieval found the gold passage, but 30 where it missed. But are the answers "
             "based on the right evidence?")
s = new_slide("RQ2 + RQ3: my best systems beat standard RAG", "Results", NOTES[10])
_, fh = picture(s, "fig_final", X0, 1.22, CW,
                "Left: test scores with 95% bootstrap intervals. OpenBookQA accuracy: (A) base model, no passages 78.8; "
                "(B) standard RAG 84.0; mine (my retriever + QLoRA reader, mean of two training seeds 90.8 and 91.8) "
                "91.3, which is +12.5 [9.0, 15.9] over A and +7.3 [4.4, 10.2] over B, both p < 0.001. QASPER token F1: "
                "(A) 21.2; (B) 42.6; mine (whole paper + decision layer, seeds 59.5 and 59.7) 59.6, which is +38.4 "
                "[34.2, 42.6] over A and +17.0 [13.6, 20.4] over B, both p < 0.001. Right: QASPER gain over standard "
                "RAG when the standard retriever found the gold passage, 51.1 to 61.1 (+9.9, n = 294), and when it "
                "missed, 25.1 to 55.5 (+30.4, n = 173); by answer type: extractive +22.4, abstractive +8.0, yes/no "
                "+8.6 (not significant), unanswerable +21.7.")
text(s, X0, 1.22 + fh + 0.04, CW, 0.5, ["Paired bootstrap, 10,000 resamples: over questions (OpenBookQA) and over "
     "papers (QASPER) · *** p < 0.001 · ** p < 0.01 · * p < 0.05", "QASPER test questions carry more reference answers "
     "than val (2.47 vs 1.76), which likely raises every system’s F1."], size=12, color=MUTED, space_after=2)
outline(10, "Results", "RQ2 + RQ3: my best systems beat standard RAG",
        "OpenBookQA 91.3 vs 84.0 (+7.3) and QASPER 59.6 vs 42.6 (+17.0), both p < 0.001; on QASPER the gain is "
        "+30 F1 where standard retrieval missed the gold passage.",
        "Forest plot of the basic baselines and my best system per dataset with 95% CIs and gains; QASPER gains by "
        "retrieval hit/miss and answer type.")

# ================================================================ slide 11: fix 3's evidence and failures
NOTES[11] = ("Every whole-paper answer cites paragraphs, so I can check them. Its citations, 1.3 paragraphs on "
             "average, include a gold paragraph 73 percent of the time; given as many paragraphs, my retriever finds "
             "one 60 percent of the time and the standard retriever 44. And right evidence goes with better answers: "
             "65 versus 49 F1. I also read 30 random failures by hand: half are right or defensible answers that token"
             " F1 underrates, and the most common real error picks the wrong span or paragraph. Let me wrap up.")
s = new_slide("Whole-paper reading cites the right evidence", "Results", NOTES[11])
_, fh = picture(s, "fig_evidence", X0, 1.22, CW,
                "Post-hoc analysis on QASPER test. (a) Share of answered questions with gold evidence (853 over two "
                "seeds) where the paragraphs whole-paper reading cites (1.3 on average) include a gold one: 72.7 [68.6, 76.7]; my "
                "retriever given as many paragraphs 60.0 [55.1, 64.7] (top 3: 81.8); the standard retriever 44.0 "
                "[39.2, 48.9] (top 3: 65.1). Whole-paper reading minus my retriever: +12.4 and +12.9 points for the two seeds; minus "
                "the standard retriever +27.8 and +29.6; all p < 0.001. (b) Answer F1 65.2 [61.5, 68.8] when the "
                "citations include a gold paragraph (620) and 48.9 [41.9, 56.0] when not (233). (c) 30 random "
                "failures of seed 0 (201 of 500 have F1 below 0.5), one category each: right or defensible but low F1, "
                "15 (correct but reworded 4, incomplete 4, over-long 3, defensible with disagreeing references 4); "
                "errors, 15 (wrong span or paragraph 6, wrong yes/no 3, abstained although the answer is in the text "
                "3, answered an unanswerable question 1, answer only in a table 1, broken output 1). For 26% of all "
                "201 failures another option of the decision layer scores at least 0.5.")
text(s, X0, 1.22 + fh + 0.04, CW, 0.3, "Post hoc (used for no choice) · intervals and *** p < 0.001: paired "
     "bootstrap over papers, 10,000 resamples", size=12, color=MUTED)
outline(11, "Results", "Whole-paper reading cites the right evidence",
        "Whole-paper reading's citations include a gold paragraph for 72.7% of answers vs 60.0% for my retriever with as many "
        "paragraphs (+12.4 / +12.9, p < 0.001); right evidence goes with better answers (65.2 vs 48.9 F1); half of "
        "30 failures are right or defensible answers.",
        "Dot plots with 95% CIs (citation hit rate vs retrievers; F1 by citation correctness); bar chart of 30 "
        "hand-labelled failures.")

# ================================================================ slide 12: takeaways
# Numbers: figures/deck_data.json (recall, mcnemar, obqa_best, wholepaper.vs, evidence) and results/summary_2ds.json.
NOTES[12] = ("So, my three answers. One: my retriever, with the LLM judge, finds the gold passage 13 to 18 points more"
             " often. Two: the tuned reader brings OpenBookQA to 91.3 percent, 7.3 above standard RAG. Three: whole-"
             "paper reading gets 59.6 F1 on QASPER, 17 above standard RAG and 5.3 above my tuned RAG, and with as many"
             " paragraphs, its citations hit a gold paragraph more often than my retriever. The hard parts were noisy "
             "evidence labels, deciding when to abstain, and scoring answers fairly. The main limits: whole-paper "
             "reading needs the right paper in hand, my test questions also guided the design, and OpenBookQA test "
             "facts overlap with training. Next, I’d confirm on the 951 unused QASPER questions. Thank you; I’m happy "
             "to take questions.")
s = new_slide("Summary: what each improvement achieved", "Discussion", NOTES[12])
tw4 = (CW - 3 * 0.25) / 4
for k, (tag, head, num, lab, fill, avg) in enumerate([
        ("RQ1", "Better retriever", "+12.6 / +17.7",
         ["Recall@3 points over standard:", "OpenBookQA 70.4 → 83.0", "QASPER 63.0 → 80.7 (p < 10^{−11})", "LLM judge’s share: +6.4 / +13.2"], CARD, None),
        ("RQ2", "Tuned reader", "91.3%",
         ["OpenBookQA, with my retriever", "+7.3 over standard RAG (84.0)", "95% CI [4.4, 10.2]", "QASPER: 54.4 vs 42.6 F1 (+11.8)"], CARD, "2-seed mean"),
        ("RQ3", "Whole-paper reading", "59.6 F1",
         ["QASPER", "+17.0 over standard RAG (42.6)", "95% CI [13.6, 20.4]", "+5.3 over my tuned RAG (54.4)"], MAIZE_T, "2-seed mean"),
        ("RQ3", "Evidence check", "72.7%",
         ["answers citing a gold paragraph", "vs 60.0% for my retriever", "given as many paragraphs"], CARD, "2-seed mean")]):
    tx_ = X0 + k * (tw4 + 0.25)
    card(s, tx_, 1.28, tw4, 2.16, fill=fill, name=f"{tag} result")
    chip(s, tx_ + 0.2, 1.46, 0.62, 0.32, tag, fill=MAIZE, color=BLUE, size=13, bold=True)
    text(s, tx_ + 0.92, 1.46, tw4 - 1.04, 0.32, head, size=14, bold=True, color=BLUE, anchor=MSO_ANCHOR.MIDDLE)
    text(s, tx_ + 0.2, 1.88, tw4 - 0.4, 0.5, num, size=28, bold=True, color=BLUE, anchor=MSO_ANCHOR.MIDDLE)
    if avg:
        text(s, tx_ + 0.2, 1.88, tw4 - 0.4, 0.42, avg, size=12, color=MUTED, align=PP_ALIGN.RIGHT,
             anchor=MSO_ANCHOR.BOTTOM, name=f"{tag} {head} averaging note")
    text(s, tx_ + 0.2, 2.44, tw4 - 0.4, 0.92, lab, size=13, color=BODY)
cw3 = (CW - 2 * 0.25) / 3
for k, (head, items, dark) in enumerate([
        ("Challenges", ["**Noisy labels:** 4% of the evidence matched no passage; some negatives were likely "
                        "positives",
                        "**Abstaining:** two runs said “Unanswerable” on 24% vs 44% of questions; each needs its "
                        "own ~{τ}",
                        "**Scoring:** token F1 misses rewordings; half of 30 failures were right or defensible"], False),
        ("Limitations", ["**Scope:** whole-paper reading needs the right paper in hand, under 12k tokens",
                         "**Test reuse:** the same 500 QASPER test questions also guided the design",
                         "**Leakage:** 395 of 417 OpenBookQA test facts were positives in retriever training"], False),
        ("Next steps", ["Confirm on 951 unused QASPER questions",
                        "Open-domain QA: retrieve the right paper first",
                        "Keep one whole-paper reader: two did not beat one (59.6 vs 59.8)",
                        "Score answers by meaning, not word overlap"], True)]):
    cx_ = X0 + k * (cw3 + 0.25)
    card(s, cx_, 3.69, cw3, 2.16, fill=BLUE if dark else CARD, name=f"{head} card")
    text(s, cx_ + 0.2, 3.81, cw3 - 0.4, 0.36, head, size=17, bold=True, color=WHITE if dark else BLUE, font="+mj-lt")
    text(s, cx_ + 0.2, 4.25, cw3 - 0.4, 1.54, items, size=12, color=WHITE if dark else BODY, bullets=True,
         space_after=8)
outline(12, "Discussion", "Summary: what each improvement achieved",
        "One result per piece of work: better retriever +12.6 / +17.7 Recall@3 (RQ1), tuned reader 91.3% on OpenBookQA (RQ2), whole-paper reading "
        "59.6 QASPER F1 (RQ3), and its citations hit gold more often than my retriever; method-level challenges "
        "(noisy labels, abstention, scoring), limitations (scope, test reuse, leakage) and next steps.",
        "Four result tiles (one per improvement plus the evidence check); challenges, limitations and next-steps cards; "
        "no closing banner.")


# ================================================================ slide 13: references (after "Thank you")
NOTES[13] = ("References for the datasets, models and methods used (after “Thank you”; not part of the talk).")
s = new_slide("References", None, NOTES[13])
slide_no(s)
refs = [
    "Mihaylov et al. Can a suit of armor conduct electricity? A new dataset for open book question answering. EMNLP 2018.",
    "Dasigi et al. A dataset of information-seeking questions and answers anchored in research papers. NAACL 2021.",
    "Lewis et al. Retrieval-augmented generation for knowledge-intensive NLP tasks. NeurIPS 2020.",
    "Robertson & Zaragoza. The probabilistic relevance framework: BM25 and beyond. Found. Trends IR 2009.",
    "Xiao et al. C-Pack: Packed resources for general Chinese embeddings (BGE models). SIGIR 2024.",
    "Wang et al. MiniLM: Deep self-attention distillation for task-agnostic compression. NeurIPS 2020.",
    "Cormack, Clarke & Büttcher. Reciprocal rank fusion outperforms Condorcet and individual rank learning. SIGIR 2009.",
    "Hu et al. LoRA: Low-rank adaptation of large language models. ICLR 2022.",
    "Dettmers et al. QLoRA: Efficient finetuning of quantized LLMs. NeurIPS 2023.",
    "Zhang et al. RAFT: Adapting language model to domain specific RAG. COLM 2024.",
    "Yang et al. Qwen3 technical report. arXiv:2505.09388, 2025.",
]
text(s, X0, 1.3, CW, 4.6, refs, size=14, color=BODY, bullets=True, space_after=9)
outline(13, "After the talk", "References", "Sources of datasets, models and methods.", "Reference list.")

prs.core_properties.title = "Evidence-Grounded Question Answering with a 4B Model"
prs.core_properties.author = "Yuhe Chen"
prs.save(OUT)

# ---------------------------------------------------------------- outline + notes word count
words = {k: len(v.split()) for k, v in NOTES.items()}
with open(OUTLINE, "w", encoding="utf-8") as f:
    f.write("# EECS 453 talk: storyline (U-M template)\n\n")
    f.write("Logic: three research questions are posed on slide 2; slides 3-8 build what is needed to answer them "
            "(data, an end-to-end data-flow map, the three improvements, the test protocol); slide 9 answers RQ1; slide 10 "
            "answers RQ2 and RQ3 by comparing my best system on each dataset (my tuned RAG on OpenBookQA, whole-paper reading on "
            "QASPER) with the two basic baselines only; slide 11 checks the whole-paper reader's evidence; slide 12 sums up every "
            "piece of work, with challenges, limits and next steps; slide 13 lists the references. Each speaker "
            "note ends with a bridge to the next slide. The charts are 300-dpi images drawn by figures/make_figs.py "
            "from figures/deck_data.json (built by figures/deck_data.py from the project's result files and "
            "experiments/whole_paper/results/final_numbers.json).\n\n")
    f.write("| # | Section | Title | One message | Visual | Notes (words) |\n|---|---|---|---|---|---|\n")
    for n, sec, t, msg, vis in OUTLINE_ROWS:
        f.write(f"| {n} | {sec} | {t} | {msg} | {vis} | {words[n]} |\n")
    tot = sum(v for k, v in words.items() if k <= 12)
    f.write(f"\nSpeaker notes (talk, slides 1-12): {tot} words, about {tot / 120:.1f} min at 120 words per minute. Slide 13 (references) is not presented.\n\n")
    f.write("## Speaker notes\n\n")
    for n in sorted(NOTES):
        f.write(f"**{n}. {OUTLINE_ROWS[n - 1][2]}**\n\n{NOTES[n]}\n\n")
print("saved", OUT, "slides:", len(prs.slides), "talk notes words (1-12):", sum(v for k, v in words.items() if k <= 12))


