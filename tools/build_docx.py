"""Generate the submission Word manuscript from results/paper/draft.md (A4, Times New Roman 11pt, 1.5 line spacing).

- Parses Markdown headings/paragraphs/lists/tables;
- Places Table 1-4 and Fig. 1-5 at the end of the corresponding subsection per Appendix B's insertion map;
- Scales figures to a 16 cm column width; figure captions below, table captions above;
- Three-line table style, 9 pt font inside tables.
"""

from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "results" / "paper"
DRAFT = PAPER / "draft.md"
OUT = PAPER / "manuscript.docx"

FIG_WIDTH_CM = 16.0

CAPTIONS = {
    "table1": ("Table 1.", "Overall detection performance on NEU-DET (mean±std; n = 5 for "
                           "Baseline/EMA/CBAM, n = 3 otherwise). Parentheses give differences from the "
                           "scratch-initialized baseline; the last row is an initialization control."),
    "table2": ("Table 2.", "Per-class AP50 and AP50-95 (mean±std across seeds)."),
    "table3": ("Table 3.", "Model complexity and inference latency (batch = 1 forward only; "
                           "median of 3×200 runs per seed, mean±std across seeds)."),
    "table4": ("Table 4.", "Error decomposition at conf = 0.25 and IoU = 0.5 (360 validation images, "
                           "seed-42 weights), with confidence-band analysis and a conf = 0.5 check."),
    "table5": ("Table 5.", "Cross-dataset comparison of baseline construction and its effect on the "
                           "reported EMA gain (mean±std; n = 5 for NEU-DET, n = 3 for GC10-DET). E−S: "
                           "EMA vs. scratch baseline; E−W: EMA vs. stock COCO-pretrained baseline; "
                           "parentheses: paired t-test p-value."),
    "fig1": ("Figure 1.", "Per-class detection performance (mean±std over five seeds)."),
    "fig2": ("Figure 2.", "Validation AP during training (five-seed mean±std, 7-epoch moving average)."),
    "fig3": ("Figure 3.", "Accuracy–latency trade-off at 640×640 (batch = 1 forward)."),
    "fig4": ("Figure 4.", "Error composition at conf = 0.25: true positives vs. missed defects (left) and "
                          "false-positive decomposition by error type (right)."),
    "fig5": ("Figure 5.", "EMA attention weights on the P3 branch for two representative cases "
                          "(one improved and one unresolved): coordinate gate (middle) and "
                          "cross-spatial weights (right). Maps are contrast-stretched for visualization."),
}

# Subsection heading keyword -> content inserted at the end of that subsection
INSERT = {
    "4.2 Main results": ["table1", "table2", "fig1", "fig2"],
    "4.3 Efficiency": ["table3", "fig3"],
    "4.4 Error analysis": ["table4", "fig4"],
    "4.6 Attention visualization": ["fig5"],
    "4.8 Cross-dataset": ["table5"],
}

TABLE_FILES = {k: PAPER / "tables" / f"{k}_{s}.md" for k, s in {
    "table1": "overall", "table2": "per_class", "table3": "efficiency", "table4": "error_analysis",
    "table5": "cross_dataset",
}.items()}
FIG_FILES = {k: PAPER / "figures" / n for k, n in {
    "fig1": "fig1_per_class_map.png", "fig2": "fig2_training_curves.png",
    "fig3": "fig3_accuracy_latency.png", "fig4": "fig4_error_composition.png",
    "fig5": "fig5_attention_maps.png",
}.items()}


# ---------- Base document styles ----------
def setup(doc: Document) -> None:
    section = doc.sections[0]
    section.page_width, section.page_height = Cm(21), Cm(29.7)
    for attr in ("left_margin", "right_margin"):
        setattr(section, attr, Cm(2.5))
    section.top_margin = section.bottom_margin = Cm(2.5)

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(11)
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "SimSun")
    fmt = normal.paragraph_format
    fmt.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    fmt.space_after = Pt(6)
    fmt.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY


def add_runs(paragraph, text: str) -> None:
    """Handle inline **bold** and *italic* markup."""
    tokens = re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*)", text)
    for token in tokens:
        if not token:
            continue
        if token.startswith("**") and token.endswith("**"):
            run = paragraph.add_run(token[2:-2])
            run.bold = True
        elif token.startswith("*") and token.endswith("*") and len(token) > 2:
            run = paragraph.add_run(token[1:-1])
            run.italic = True
        else:
            paragraph.add_run(token)


def heading(doc: Document, text: str, level: int) -> None:
    p = doc.add_paragraph()
    if level == 1:
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(text)
        run.bold = True
        run.font.size = Pt(15)
    elif level == 2:
        run = p.add_run(text)
        run.bold = True
        run.font.size = Pt(12)
        p.paragraph_format.space_before = Pt(12)
    else:
        run = p.add_run(text)
        run.bold = True
        run.italic = True
        run.font.size = Pt(11)
        p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.keep_with_next = True


def set_cell_border(cell, **kwargs) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    borders = OxmlElement("w:tcBorders")
    for edge in ("top", "bottom"):
        element = OxmlElement(f"w:{edge}")
        element.set(qn("w:val"), "single")
        element.set(qn("w:sz"), str(kwargs.get(edge, 4)))
        element.set(qn("w:color"), "000000")
        borders.append(element)
    tc_pr.append(borders)


def add_table(doc: Document, key: str) -> None:
    label, text = CAPTIONS[key]
    cap = doc.add_paragraph()
    cap.paragraph_format.space_before = Pt(10)
    cap.paragraph_format.keep_with_next = True
    run = cap.add_run(f"{label} ")
    run.bold = True
    run.font.size = Pt(9)
    cap.add_run(text).font.size = Pt(9)

    lines = TABLE_FILES[key].read_text(encoding="utf-8").splitlines()
    subtitle = None
    notes: list[str] = []
    i = 0
    while i < len(lines):
        stripped = lines[i].strip()
        if stripped.startswith("###"):
            subtitle = stripped.lstrip("#").strip()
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
            if subtitle:
                sub = doc.add_paragraph()
                sub.paragraph_format.space_before = Pt(6)
                sub.paragraph_format.space_after = Pt(2)
                sub.paragraph_format.keep_with_next = True
                sub_run = sub.add_run(subtitle)
                sub_run.bold = True
                sub_run.font.size = Pt(9)
            table = doc.add_table(rows=len(rows), cols=len(rows[0]))
            table.alignment = WD_TABLE_ALIGNMENT.CENTER
            table.autofit = True
            for r, row in enumerate(rows):
                for c, value in enumerate(row):
                    cell = table.cell(r, c)
                    cell.text = ""
                    paragraph = cell.paragraphs[0]
                    paragraph.alignment = (WD_ALIGN_PARAGRAPH.LEFT if c == 0
                                           else WD_ALIGN_PARAGRAPH.CENTER)
                    paragraph.paragraph_format.space_after = Pt(0)
                    run = paragraph.add_run(value.replace("**", ""))
                    run.font.size = Pt(9)
                    run.font.name = "Times New Roman"
                    if r == 0:
                        run.bold = True
                        set_cell_border(cell, top=8, bottom=6)
                    if r == len(rows) - 1:
                        set_cell_border(cell, top=0, bottom=8)
            continue
        if stripped.startswith("*") and stripped.endswith("*") and len(stripped) > 2:
            notes.append(stripped.strip("*"))
        i += 1

    for note in notes:
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(3)
        p.paragraph_format.space_after = Pt(0)
        run = p.add_run(note)
        run.font.size = Pt(8)
    doc.add_paragraph()


def add_figure(doc: Document, key: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(FIG_FILES[key]), width=Cm(FIG_WIDTH_CM))
    label, text = CAPTIONS[key]
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    cap.paragraph_format.space_after = Pt(12)
    run = cap.add_run(f"{label} ")
    run.bold = True
    run.font.size = Pt(9)
    cap.add_run(text).font.size = Pt(9)


# ---------- Markdown parsing ----------
def parse_and_build(doc: Document) -> None:
    lines = DRAFT.read_text(encoding="utf-8").splitlines()
    i = 0
    current_section = ""
    pending: list[str] | None = None

    def flush_inserts() -> None:
        for key in pending or []:
            if key.startswith("table"):
                add_table(doc, key)
            else:
                add_figure(doc, key)

    title_done = False
    while i < len(lines):
        raw = lines[i]
        line = raw.rstrip()

        if not line.strip():
            i += 1
            continue
        if line.startswith("> "):  # draft header notes
            i += 1
            continue
        if line.strip() == "---":
            i += 1
            continue

        if line.startswith("# ") and not title_done:
            heading(doc, line[2:].strip(), 1)
            title_done = True
            i += 1
            continue

        if line.startswith("## "):
            if line[3:].strip().startswith("Appendix B"):  # insertion map, not written into the body
                break
            flush_inserts()
            text = line[3:].strip()
            heading(doc, text, 2)
            pending = next((keys for key, keys in INSERT.items() if text.startswith(key)), None)
            current_section = text
            i += 1
            continue

        if line.startswith("### "):
            flush_inserts()
            text = line[4:].strip()
            heading(doc, text, 3)
            pending = next((keys for key, keys in INSERT.items() if text.startswith(key)), None)
            i += 1
            continue

        if line.strip().startswith("|"):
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
                        run = par.add_run(value.replace("**", ""))
                        run.font.size = Pt(9)
                        if r == 0:
                            run.bold = True
                            set_cell_border(cell, top=8, bottom=6)
                        if r == len(rows) - 1:
                            set_cell_border(cell, top=0, bottom=8)
            continue

        if line.startswith("- ") or re.match(r"^\d+\.\s", line):
            text = re.sub(r"^(- |\d+\.\s)", "", line)
            style = "List Bullet" if line.startswith("- ") else "List Number"
            p = doc.add_paragraph(style=style)
            p.paragraph_format.space_after = Pt(3)
            add_runs(p, text)
            i += 1
            continue

        paragraph = doc.add_paragraph()
        add_runs(paragraph, line.strip())
        i += 1

    flush_inserts()


def main() -> None:
    doc = Document()
    setup(doc)
    parse_and_build(doc)
    title = DRAFT.read_text(encoding="utf-8").splitlines()[0].lstrip("# ").strip()
    doc.core_properties.title = title
    doc.core_properties.author = "Ancai Liang"
    doc.core_properties.last_modified_by = "Ancai Liang"
    doc.save(OUT)
    print(f"[saved] {OUT}")


if __name__ == "__main__":
    main()
