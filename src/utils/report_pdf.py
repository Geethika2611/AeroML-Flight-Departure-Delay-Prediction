"""Minimal Markdown -> PDF renderer (ReportLab Platypus) for the project report.

Supported Markdown subset: ``#``/``##``/``###`` headings (numbered, in the table of
contents), paragraphs with ``**bold**``, ``*italic*`` and ``code``, bullet and numbered
lists, pipe tables, images ``![caption](path)``, block quotes ``>``, and the
page-break marker ``<!-- pagebreak -->``.
"""
from __future__ import annotations

import re
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, KeepTogether, ListFlowable, ListItem, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)
from reportlab.platypus.tableofcontents import TableOfContents

ACCENT = colors.HexColor("#1f4e8c")
LIGHT = colors.HexColor("#eef3fa")
RULE = colors.HexColor("#c9d3e0")

ss = getSampleStyleSheet()
BODY = ParagraphStyle("body", parent=ss["BodyText"], fontName="Helvetica", fontSize=9.6, leading=13.4,
                      alignment=TA_JUSTIFY, spaceAfter=5)
H1 = ParagraphStyle("h1", parent=ss["Heading1"], fontName="Helvetica-Bold", fontSize=15, leading=19,
                    textColor=ACCENT, spaceBefore=6, spaceAfter=8)
H2 = ParagraphStyle("h2", parent=ss["Heading2"], fontName="Helvetica-Bold", fontSize=11.5, leading=15,
                    textColor=ACCENT, spaceBefore=8, spaceAfter=4)
H3 = ParagraphStyle("h3", parent=ss["Heading3"], fontName="Helvetica-Bold", fontSize=10, leading=13,
                    textColor=colors.HexColor("#333333"), spaceBefore=6, spaceAfter=3)
CAP = ParagraphStyle("cap", parent=BODY, fontSize=8.4, leading=11, alignment=TA_CENTER,
                     textColor=colors.HexColor("#444444"), spaceAfter=10)
CELL = ParagraphStyle("cell", parent=BODY, fontSize=7.3, leading=9.2, alignment=0, spaceAfter=0)
CELLB = ParagraphStyle("cellb", parent=CELL, fontName="Helvetica-Bold", textColor=colors.white)
QUOTE = ParagraphStyle("quote", parent=BODY, leftIndent=12, textColor=colors.HexColor("#333333"),
                       backColor=LIGHT, borderPadding=6, spaceBefore=4, spaceAfter=8)


def inline(text: str) -> str:
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    text = re.sub(r"`([^`]+)`", r'<font face="Courier" size="8.6">\1</font>', text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"(?<![\w*])\*([^*\n]+)\*(?!\w)", r"<i>\1</i>", text)
    text = re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)", r'<link href="\2" color="#1f4e8c">\1</link>', text)
    return text


class _Doc(SimpleDocTemplate):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self._h = [0, 0, 0]

    def afterFlowable(self, f):
        if isinstance(f, Paragraph) and getattr(f, "_toc_level", None) is not None:
            lvl = f._toc_level
            key = f"h{id(f)}"
            self.canv.bookmarkPage(key)
            self.notify("TOCEntry", (lvl, f.getPlainText(), self.page, key))


def _footer(title):
    def draw(canvas, doc):
        if doc.page == 1:
            return
        canvas.saveState()
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(colors.HexColor("#666666"))
        canvas.drawString(2 * cm, 1.2 * cm, title)
        canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {doc.page}")
        canvas.setStrokeColor(RULE)
        canvas.line(2 * cm, 1.5 * cm, A4[0] - 2 * cm, 1.5 * cm)
        canvas.restoreState()
    return draw


def _table(rows: list[list[str]], width: float) -> Table:
    ncol = len(rows[0])
    lens = [max(len(re.sub(r"[*`]", "", r[i])) if i < len(r) else 0 for r in rows) for i in range(ncol)]
    lens = [min(max(l, 4), 60) for l in lens]
    tot = sum(lens)
    widths = [width * l / tot for l in lens]
    data = [[Paragraph(inline(c), CELLB if i == 0 else CELL) for c in r] + [""] * (ncol - len(r))
            for i, r in enumerate(rows)]
    t = Table(data, colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), ACCENT),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]),
        ("GRID", (0, 0), (-1, -1), 0.3, RULE),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
        ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3),
    ]))
    return t


def markdown_to_pdf(md: str, out: Path, base: Path, title: str, title_page: list) -> None:
    """Render ``md`` (body) after the given title-page flowables, with a table of contents."""
    doc = _Doc(str(out), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm,
               bottomMargin=2 * cm, title=title, author="Flight delay project team")
    width = A4[0] - 4 * cm
    story = list(title_page)
    toc = TableOfContents()
    toc.levelStyles = [ParagraphStyle("t1", fontName="Helvetica-Bold", fontSize=9.5, leading=13, leftIndent=0),
                       ParagraphStyle("t2", fontName="Helvetica", fontSize=8.8, leading=11.5, leftIndent=14)]
    story += [Paragraph("Contents", H1), toc, PageBreak()]
    lines = md.splitlines()
    i, para, counters = 0, [], [0, 0]

    def flush():
        if para:
            story.append(Paragraph(inline(" ".join(para)), BODY))
            para.clear()

    while i < len(lines):
        ln = lines[i].rstrip()
        if not ln.strip():
            flush()
            i += 1
            continue
        if ln.strip() == "<!-- pagebreak -->":
            flush()
            story.append(PageBreak())
            i += 1
            continue
        m = re.match(r"^(#{1,3})\s+(.*)", ln)
        if m:
            flush()
            lvl = len(m.group(1))
            txt = m.group(2)
            if lvl == 1:
                counters[0] += 1
                counters[1] = 0
                txt = f"{counters[0]}. {txt}"
                p = Paragraph(inline(txt), H1)
                p._toc_level = 0
            elif lvl == 2:
                counters[1] += 1
                txt = f"{counters[0]}.{counters[1]} {txt}"
                p = Paragraph(inline(txt), H2)
                p._toc_level = 1
            else:
                p = Paragraph(inline(txt), H3)
                p._toc_level = None
            story.append(p)
            i += 1
            continue
        m = re.match(r"^!\[(.*)\]\((.*)\)", ln)
        if m:
            flush()
            path = (base / m.group(2)).resolve()
            from reportlab.lib.utils import ImageReader

            iw, ih = ImageReader(str(path)).getSize()
            w = min(width, iw * 0.5)
            h = w * ih / iw
            if h > 19 * cm:
                h = 19 * cm
                w = h * iw / ih
            story.append(KeepTogether([Image(str(path), width=w, height=h), Paragraph(inline(m.group(1)), CAP)]))
            i += 1
            continue
        if ln.startswith("|"):
            flush()
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-{2,}:?", c) for c in cells):
                    rows.append(cells)
                i += 1
            story += [_table(rows, width), Spacer(1, 8)]
            continue
        if re.match(r"^\s*([-*]|\d+\.)\s+", ln):
            flush()
            items, numbered = [], bool(re.match(r"^\s*\d+\.", ln))
            while i < len(lines) and re.match(r"^\s*([-*]|\d+\.)\s+", lines[i]):
                txt = re.sub(r"^\s*([-*]|\d+\.)\s+", "", lines[i])
                i += 1
                while i < len(lines) and lines[i].startswith("  ") and lines[i].strip() and \
                        not re.match(r"^\s*([-*]|\d+\.)\s+", lines[i]):
                    txt += " " + lines[i].strip()
                    i += 1
                items.append(ListItem(Paragraph(inline(txt), BODY), leftIndent=12))
            story.append(ListFlowable(items, bulletType="1" if numbered else "bullet", start="1" if numbered else None,
                                      leftIndent=14, bulletFontSize=8))
            continue
        if ln.startswith(">"):
            flush()
            q = []
            while i < len(lines) and lines[i].startswith(">"):
                q.append(lines[i].lstrip("> ").strip())
                i += 1
            story.append(Paragraph(inline(" ".join(q)), QUOTE))
            continue
        para.append(ln.strip())
        i += 1
    flush()
    doc.multiBuild(story, onFirstPage=_footer(title), onLaterPages=_footer(title))
