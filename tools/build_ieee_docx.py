"""Generate the IEEE Access template-formatted Word manuscript from results/paper/draft.md.

Prerequisite: download the official template first (not distributed with the repository):
  https://ieeeaccess.ieee.org/wp-content/uploads/2025/08/Access-Template-2024.docx
Usage:
  python3 tools/build_ieee_docx.py [--template /path/to/Access-Template-2024.docx]

- Uses the official template as the base, clears the sample body but keeps its styles (Paper Title/AU/PI/Abstract/IT/
  H1_List/PARA/H2_First/H2_Cont/Table Caption/Table Title/Fig Caption/Figure Caption/Ref_1).
- Title/authors/abstract/index terms occupy the single-column first page; the body switches to the template's
  two-column continuous section from "I. INTRODUCTION" onward.
- Wide tables and Fig. 5 temporarily switch to single column (spanning), then return to two columns afterwards.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

from build_docx import CAPTIONS, FIG_FILES, INSERT, TABLE_FILES

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "results" / "paper"
DRAFT = PAPER / "draft.md"
OUT = PAPER / "manuscript_ieeeaccess.docx"
COL_WIDTH_CM = 8.2
FULL_WIDTH_CM = 17.0
ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII"]

AUTHOR = "Ancai Liang"
AUTHORS_META = "Ancai Liang"
CORRESPONDING = "Ancai Liang"
AFFILIATION = "Department of Electronic Information Engineering, Rizhao Polytechnic University, Rizhao, Shandong, China"
EMAIL = "ancaiu9@gmail.com"
ORCID = "0009-0002-5396-7875"


def clean_heading(text: str) -> str:
    """Strip layout markers such as "(Table 1, Fig. 1)" inserted into headings."""
    return re.sub(r"\s*\((?:Table|Fig)[^)]*\)\s*$", "", text).strip()


# ---------- Template and columns ----------
def load_template(path: Path) -> Document:
    if not path.exists():
        raise SystemExit(f"template not found: {path}\nDownload: "
                         "https://ieeeaccess.ieee.org/wp-content/uploads/2025/08/Access-Template-2024.docx")
    doc = Document(str(path))
    body = doc.element.body
    sect_pr = body.find(qn("w:sectPr"))
    for child in list(body):
        if child is not sect_pr:
            body.remove(child)
    for section in doc.sections:
        for part in (section.header, section.footer):
            for p in part.paragraphs:
                for run in list(p.runs):
                    run._r.getparent().remove(run._r)
        set_cols(section, 1)
    return doc


def set_cols(section, num: int, space: int = 400) -> None:
    sect_pr = section._sectPr
    cols = sect_pr.find(qn("w:cols"))
    if cols is None:
        cols = OxmlElement("w:cols")
        sect_pr.append(cols)
    cols.set(qn("w:num"), str(num))
    cols.set(qn("w:equalWidth"), "1")
    if num > 1:
        cols.set(qn("w:space"), str(space))


def switch(doc: Document, num: int):
    section = doc.add_section(WD_SECTION.CONTINUOUS)
    set_cols(section, num)
    return section


# ---------- Inline markup ----------
def add_runs(paragraph, text: str) -> None:
    for token in re.split(r"(`[^`]+`|\*\*[^*]+\*\*|\*[^*]+\*)", text):
        if not token:
            continue
        if token.startswith("`") and token.endswith("`"):
            run = paragraph.add_run(token[1:-1])
            run.font.name = "Courier New"
        elif token.startswith("**") and token.endswith("**"):
            paragraph.add_run(token[2:-2]).bold = True
        elif token.startswith("*") and token.endswith("*") and len(token) > 2:
            paragraph.add_run(token[1:-1]).italic = True
        else:
            paragraph.add_run(token)


def para(doc: Document, text: str, style: str = "PARA"):
    p = doc.add_paragraph(style=style)
    add_runs(p, text)
    return p


def heading(doc: Document, text: str, style: str):
    p = doc.add_paragraph(style=style)
    p.add_run(text)
    ppr = p._p.get_or_add_pPr()
    num = OxmlElement("w:numPr")
    ilvl = OxmlElement("w:ilvl")
    ilvl.set(qn("w:val"), "0")
    num_id = OxmlElement("w:numId")
    num_id.set(qn("w:val"), "0")  # Disable auto-numbering from the template style; use explicit numbering instead
    num.append(ilvl)
    num.append(num_id)
    ppr.insert(1, num)  # after pStyle, matching OOXML child element order
    return p


# ---------- Tables and figures ----------
def set_cell_border(cell, **kwargs) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    borders = OxmlElement("w:tcBorders")
    for edge in ("top", "bottom"):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), str(kwargs.get(edge, 4)))
        el.set(qn("w:color"), "000000")
        borders.append(el)
    tc_pr.append(borders)


def format_table_pagination(table, keep_together: bool = False) -> None:
    row_count = len(table.rows)
    for r, row in enumerate(table.rows):
        tr_pr = row._tr.get_or_add_trPr()
        if tr_pr.find(qn("w:cantSplit")) is None:
            tr_pr.append(OxmlElement("w:cantSplit"))
        if keep_together and r < row_count - 1:
            for cell in row.cells:
                for p in cell.paragraphs:
                    p.paragraph_format.keep_with_next = True


def add_table(doc: Document, key: str, number: int) -> None:
    _, caption = CAPTIONS[key]
    cap = doc.add_paragraph(style="Table Caption")
    cap.paragraph_format.keep_with_next = True
    if number == 5:
        # WPS may otherwise leave this label alone at the preceding page bottom.
        cap.paragraph_format.page_break_before = True
    cap.add_run(f"TABLE {number}")
    title_para = doc.add_paragraph(caption, style="Table Title")
    title_para.paragraph_format.keep_with_next = True

    lines = TABLE_FILES[key].read_text(encoding="utf-8").splitlines()
    notes: list[str] = []
    i = 0
    while i < len(lines):
        stripped = lines[i].strip()
        if stripped.startswith("###"):
            subhead = doc.add_paragraph(stripped.lstrip("#").strip(), style="Table Title")
            subhead.paragraph_format.keep_with_next = True
            i += 1
            continue
        if stripped.startswith("|"):
            block = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                block.append(lines[i].strip())
                i += 1
            rows = [[c.strip() for c in row.strip().strip("|").split("|")] for row in block]
            rows = [r for r in rows if not all(re.fullmatch(r":?-{2,}:?", c) for c in r)]
            if not rows:
                continue
            table = doc.add_table(rows=len(rows), cols=len(rows[0]))
            table.alignment = WD_TABLE_ALIGNMENT.CENTER
            table.autofit = True
            for r, row in enumerate(rows):
                for c, value in enumerate(row):
                    cell = table.cell(r, c)
                    cell.text = ""
                    p = cell.paragraphs[0]
                    p.alignment = WD_ALIGN_PARAGRAPH.LEFT if c == 0 else WD_ALIGN_PARAGRAPH.CENTER
                    p.paragraph_format.space_after = Pt(0)
                    add_runs(p, value)
                    for run in p.runs:
                        run.font.size = Pt(7)
                        if r == 0:
                            run.bold = True
                    if r == 0:
                        set_cell_border(cell, top=8, bottom=6)
                    if r == len(rows) - 1:
                        set_cell_border(cell, top=0, bottom=8)
            format_table_pagination(table)
            continue
        if stripped.startswith("*") and stripped.endswith("*") and len(stripped) > 2:
            notes.append(stripped.strip("*"))
        i += 1
    for note in notes:
        p = doc.add_paragraph(style="Table Title")
        add_runs(p, note)
        for run in p.runs:
            run.font.size = Pt(7)


def add_figure(doc: Document, key: str) -> None:
    img = doc.add_paragraph(style="Figure Caption")
    img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    img.paragraph_format.keep_with_next = True
    width = Cm(FULL_WIDTH_CM if key == "fig5" else COL_WIDTH_CM)
    img.add_run().add_picture(str(FIG_FILES[key]), width=width)
    _, caption = CAPTIONS[key]
    cap = doc.add_paragraph(caption, style="Fig Caption")
    cap.paragraph_format.keep_together = True


def flush(doc: Document, keys: list[str] | None) -> None:
    for key in keys or []:
        if key.startswith("table"):
            switch(doc, 1)
            add_table(doc, key, int(key[-1]))
            switch(doc, 2)
        elif key == "fig5":
            switch(doc, 1)
            add_figure(doc, key)
            switch(doc, 2)
        else:
            add_figure(doc, key)


# ---------- Main flow ----------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--template", default="/tmp/Access-Template-2024.docx")
    args = ap.parse_args()

    doc = load_template(Path(args.template))
    lines = DRAFT.read_text(encoding="utf-8").splitlines()

    title = ""
    abstract_paragraphs: list[str] = []
    index_terms = ""
    start = 0
    in_abstract = False
    for i, line in enumerate(lines):
        s = line.strip()
        if s.startswith("# ") and not title:
            title = s[2:].strip()
        elif re.match(r"^##\s+\d+\.", s):
            start = i
            break
        elif s.lower() == "## abstract":
            in_abstract = True
        elif s.startswith("**Keywords**") or s.startswith("**Index Terms**"):
            index_terms = re.sub(r"^\*\*(?:Keywords|Index Terms)\*\*:\s*", "", s)
            in_abstract = False
        elif in_abstract and s:
            abstract_paragraphs.append(s)

    p = doc.add_paragraph(title, style="Paper Title")
    doc.add_paragraph(AUTHOR, style="AU")
    doc.add_paragraph(AFFILIATION, style="PI_No Space")
    doc.add_paragraph(f"Corresponding author: {CORRESPONDING} (e-mail: {EMAIL}).", style="PI")
    doc.add_paragraph(f"ORCID: {ORCID}", style="PI")

    for j, block in enumerate(abstract_paragraphs):
        p = doc.add_paragraph(style="Abstract")
        if j == 0:
            p.add_run("ABSTRACT ").bold = True
        add_runs(p, block)
    p = doc.add_paragraph(style="IT")
    p.add_run("KEYWORDS ").bold = True
    p.add_run(index_terms)

    switch(doc, 2)

    h1 = 0
    sub = 0
    refs = 0
    pending: list[str] | None = None
    i = start
    while i < len(lines):
        raw = lines[i].rstrip()
        s = raw.strip()
        if not s or s == "---" or s.startswith("> "):
            i += 1
            continue

        if s.startswith("## "):
            text = s[3:].strip()
            if text.startswith("Appendix B"):
                break
            flush(doc, pending)
            pending = None
            if text.startswith("References"):
                ref_heading = heading(doc, "REFERENCES", "H1_List (Space)")
                ref_heading.paragraph_format.keep_with_next = True
                refs = 1
                i += 1
                continue
            m = re.match(r"^(\d+)\.\s*(.+)$", text)
            if m:
                h1 += 1
                sub = 0
                style = "H1_List (No Space)" if h1 == 1 else "H1_List (Space)"
                name = clean_heading(m.group(2))
                heading(doc, f"{ROMAN[h1 - 1]}. {name.upper()}", style)
                pending = next((v for k, v in INSERT.items() if name.startswith(k.split(" ", 1)[1])), None)
            else:
                heading(doc, text.upper(), "H1_List (Space)")
            i += 1
            continue

        if s.startswith("### "):
            text = s[4:].strip()
            flush(doc, pending)
            pending = None
            sub += 1
            m = re.match(r"^\d+(?:\.\d+)*\.?\s*(.+)$", text)
            name = clean_heading(m.group(1) if m else text)
            style = "H2_First" if sub == 1 else "H2_Cont"
            heading(doc, f"{chr(64 + sub)}. {name.upper()}", style)
            pending = next((v for k, v in INSERT.items() if text.startswith(k)), None)
            i += 1
            continue

        if s.startswith("|"):
            block = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                block.append(lines[i].strip())
                i += 1
            rows = [[c.strip() for c in row.strip().strip("|").split("|")] for row in block]
            rows = [r for r in rows if not all(re.fullmatch(r":?-{2,}:?", c) for c in r)]
            if rows:
                table = doc.add_table(rows=len(rows), cols=len(rows[0]))
                table.alignment = WD_TABLE_ALIGNMENT.CENTER
                for r, row in enumerate(rows):
                    for c, value in enumerate(row):
                        cell = table.cell(r, c)
                        cell.text = ""
                        par = cell.paragraphs[0]
                        par.paragraph_format.space_after = Pt(0)
                        add_runs(par, value)
                        for run in par.runs:
                            run.font.size = Pt(7)
                            if r == 0:
                                run.bold = True
                format_table_pagination(table, keep_together=True)
            continue

        if re.match(r"^\d+\.\s", s) and refs:
            idx = re.match(r"^(\d+)\.\s*(.*)$", s)
            p = doc.add_paragraph(style="Ref_1")
            p.add_run(f"[{idx.group(1)}] ")
            add_runs(p, idx.group(2))
            i += 1
            continue

        if s.startswith("- "):
            para(doc, "• " + s[2:], "PARA_Indent")
            i += 1
            continue

        if re.match(r"^\d+\.\s", s):
            para(doc, s, "PARA_Indent")
            i += 1
            continue

        para(doc, s)
        i += 1

    flush(doc, pending)
    in_appendix = False
    for p in doc.paragraphs:
        if p.text.strip() == "APPENDIX A. REPRODUCIBILITY":
            in_appendix = True
        if in_appendix:
            for run in p.runs:
                if run.font.name == "Courier New":
                    run.font.size = Pt(8)
    props = doc.core_properties
    props.title = title
    props.subject = "IEEE Access research article"
    props.author = AUTHORS_META
    props.last_modified_by = AUTHORS_META
    props.keywords = index_terms
    props.comments = ""
    doc.save(OUT)
    print(f"[saved] {OUT}")


if __name__ == "__main__":
    main()
