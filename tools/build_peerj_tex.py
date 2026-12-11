#!/usr/bin/env python3
"""Generate the PeerJ Computer Science LaTeX manuscript from results/paper/draft.md.

- Uses the official-style wlpeerj.cls template (results/paper/wlpeerj.cls);
- Abstract uses PeerJ-style bold subheadings (Background./Methods./Results./Conclusions.);
- In-text citations are converted from IEEE numeric citations to natbib author-year citations;
- Tables 1-5 and Figures 1-5 use floats; tables use tabularx to fit the column width and avoid page breaks;
- Outputs results/paper/manuscript_peerj.tex and references.bib.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_docx import CAPTIONS, FIG_FILES, INSERT, TABLE_FILES  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "results" / "paper"
DRAFT = PAPER / "draft.md"
OUT = PAPER / "manuscript_peerj.tex"

CITES = {
    1: "Song and Yan 2013",
    2: "Jocher and Qiu 2024",
    3: "Ouyang et al. 2023",
    4: "Woo et al. 2018",
    5: "Hu et al. 2018",
    6: "Hou et al. 2021",
    7: "Cai et al. 2024",
    8: "Tong et al. 2023",
    9: "Wang et al. 2026",
    10: "Chen et al. 2026",
    11: "Chu et al. 2024",
    12: "Liu et al. 2025",
    13: "Zheng et al. 2020",
    14: "Lv et al. 2020",
}

BIB_KEYS = {
    1: "song2013noise",
    2: "jocher2024ultralytics",
    3: "ouyang2023ema",
    4: "woo2018cbam",
    5: "hu2018se",
    6: "hou2021coordinate",
    7: "cai2024pkinnet",
    8: "tong2023wiou",
    9: "wang2026msaf",
    10: "chen2026elg",
    11: "chu2024lightweight",
    12: "liu2025fem",
    13: "zheng2020diou",
    14: "lv2020gc10",
}

REFERENCES = [
    r"Cai X, Lai Q, Wang Y, Wang W, Sun Z, Yao Y. 2024. Poly kernel inception network for remote sensing detection. In: \textit{Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)}. arXiv:2403.06258.",
    r"Chen Z, Fan W, Guo B. 2026. ELG-YOLO: multi-scale feature fusion and attention mechanisms for enhanced steel surface defect detection. \textit{IEEE Access} 14:5660--5674. DOI: 10.1109/ACCESS.2025.3649757.",
    r"Chu Y, Yu X, Rong X. 2024. A lightweight strip steel surface defect detection network based on improved YOLOv8. \textit{Sensors} 24(19):6495. DOI: 10.3390/s24196495.",
    r"Hou Q, Zhou D, Feng J. 2021. Coordinate attention for efficient mobile network design. In: \textit{Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)}. 13713--13722.",
    r"Hu J, Shen L, Sun G. 2018. Squeeze-and-excitation networks. In: \textit{Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)}. 7132--7141.",
    r"Jocher G, Qiu J. 2024. Ultralytics YOLO11. Available at \url{https://github.com/ultralytics/ultralytics}.",
    r"Liu Y, Wang P, Zhang Y. 2025. Finite element method-YOLO: lightweight steel strip surface defect detection algorithm. \textit{Applied Sciences} 15(21):11328. DOI: 10.3390/app152111328.",
    r"Lv X, Duan F, Jiang J, Fu X, Gan L. 2020. Deep metallic surface defect detection: the new benchmark and detection network. \textit{Sensors} 20(6):1562. DOI: 10.3390/s20061562.",
    r"Ouyang D, He S, Zhang G, Luo M, Guo H, Zhan J, Huang Z. 2023. Efficient multi-scale attention module with cross-spatial learning. In: \textit{Proceedings of the IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)}. arXiv:2305.13563.",
    r"Song K, Yan Y. 2013. A noise robust method based on completed local binary patterns for hot-rolled steel strip surface defects. \textit{Applied Surface Science} 285:858--864.",
    r"Tong Z, Chen Y, Xu Z, Yu R. 2023. Wise-IoU: bounding box regression loss with dynamic focusing mechanism. arXiv:2301.10051.",
    r"Wang Z, Zhou W, Li Y. 2026. MSAF-YOLO: an efficient multi-scale attention fusion network for high-precision steel surface defect detection. \textit{Measurement} 257:118640. DOI: 10.1016/j.measurement.2025.118640.",
    r"Woo S, Park J, Lee JY, Kweon IS. 2018. CBAM: convolutional block attention module. In: \textit{Proceedings of the European Conference on Computer Vision (ECCV)}. 3--19.",
    r"Zheng Z, Wang P, Liu W, Li J, Ye R, Ren D. 2020. Distance-IoU loss: faster and better learning for bounding box regression. In: \textit{Proceedings of the AAAI Conference on Artificial Intelligence}. 12993--13000. arXiv:1911.08287.",
]

TABLE_LABELS = {
    "table1": "tab:overall",
    "table2": "tab:per-class",
    "table3": "tab:efficiency",
    "table4": "tab:error",
    "table5": "tab:cross-dataset",
}
FIG_LABELS = {
    "fig1": "fig:per-class",
    "fig2": "fig:training",
    "fig3": "fig:latency",
    "fig4": "fig:error",
    "fig5": "fig:attention",
}
FIG_WIDTHS = {
    "fig1": r"\linewidth",
    "fig2": r"\linewidth",
    "fig3": r"\linewidth",
    "fig4": r"\linewidth",
    "fig5": r"0.95\linewidth",
}
TABLE_FONTS = {
    "table1": r"\footnotesize",
    "table2": r"\scriptsize",
    "table3": r"\footnotesize",
    "table4": r"\scriptsize",
    "table5": r"\scriptsize",
}

MATH_PATTERNS = [
    (r"X ∈ R^{C×H×W}", r"$X \in \mathbb{R}^{C \times H \times W}$"),
    (r"g_h ∈ R^{H×1}", r"$g_h \in \mathbb{R}^{H \times 1}$"),
    (r"g_w ∈ R^{1×W}", r"$g_w \in \mathbb{R}^{1 \times W}$"),
    (r"W ∈ R^{1×H×W}", r"$W \in \mathbb{R}^{1 \times H \times W}$"),
    (r"X ⊙ W", r"$X \odot W$"),
    (r"G = 8", r"$G = 8$"),
    (r"γ = 1.9, δ = 3", r"$\gamma = 1.9$, $\delta = 3$"),
    (r"branch x1", r"branch $x_1$"),
    (r"branch x2", r"branch $x_2$"),
]


def escape_plain(s: str) -> str:
    s = s.replace("\\", "\x01BS\x01")
    s = s.replace("&", r"\&").replace("%", r"\%").replace("#", r"\#").replace("$", r"\$")
    s = s.replace("_", r"\_")
    s = s.replace("{", r"\{").replace("}", r"\}")
    s = s.replace("<", r"\textless{}").replace(">", r"\textgreater{}")
    s = s.replace("^", r"\textasciicircum{}").replace("~", r"\textasciitilde{}")
    return s.replace("\x01BS\x01", r"\textbackslash{}")


def code_tex(s: str) -> str:
    s = s.replace("\\", r"\textbackslash{}")
    s = s.replace("&", r"\&").replace("%", r"\%").replace("#", r"\#").replace("$", r"\$")
    s = s.replace("_", r"\_").replace("{", r"\{").replace("}", r"\}")
    s = s.replace("<", r"\textless{}").replace(">", r"\textgreater{}")
    s = s.replace("^", r"\textasciicircum{}").replace("~", r"\textasciitilde{}")
    # Allow long paths/file names to break at common separators and avoid overflowing the right margin
    for sep in [r"\_", "/", ",", "=", ":"]:
        s = s.replace(sep, sep + r"\allowbreak{}")
    s = re.sub(r"(?<!-)-(?!-)", lambda m: r"-\allowbreak{}", s)
    return r"\texttt{" + s + "}"


def convert_symbols(s: str) -> str:
    s = re.sub(r"(\d+(?:\.\d+)?)\s*±\s*(\d+(?:\.\d+)?)", lambda m: f"${m.group(1)} \\pm {m.group(2)}$", s)
    s = re.sub(r"(\d+(?:\.\d+)?)\s*×\s*(\d+(?:\.\d+)?)", lambda m: f"${m.group(1)} \\times {m.group(2)}$", s)
    s = re.sub(r"(?<![A-Za-z])~(?=\d)", lambda m: r"$\sim$", s)
    s = re.sub(r"−(\d+(?:\.\d+)?)", lambda m: f"$-{m.group(1)}$", s)
    s = s.replace("–", "--").replace("—", "---")
    repl = {
        "±": r"$\pm$", "−": r"$-$", "×": r"$\times$", "→": r"$\rightarrow$",
        "≈": r"$\approx$", "≥": r"$\geq$", "≤": r"$\leq$", "…": r"\ldots{}",
        "·": r"$\cdot$", "Δ": r"$\Delta$", "σ": r"$\sigma$", "γ": r"$\gamma$",
        "δ": r"$\delta$", "∈": r"$\in$", "⊙": r"$\odot$",
    }
    for a, b in repl.items():
        s = s.replace(a, b)
    return s


def inline(s: str, refs: bool = True) -> str:
    tokens: list[str] = []

    def stash(value: str) -> str:
        tokens.append(value)
        return f"\x02{len(tokens) - 1}\x03"

    s = re.sub(r"~(?=\d)", lambda m: stash(r"$\sim$"), s)
    s = re.sub(r"`([^`]+)`", lambda m: stash(code_tex(m.group(1))), s)
    s = re.sub(r"https?://[^\s)]+", lambda m: stash(r"\url{" + m.group(0) + "}"), s)
    for a, b in MATH_PATTERNS:
        if a in s:
            s = s.replace(a, stash(b))
    s = escape_plain(s)
    s = convert_symbols(s)
    s = re.sub(r"\[(\d+)\]", lambda m: rf"\citep{{{BIB_KEYS[int(m.group(1))]}}}", s)
    if refs:
        s = s.replace("Section IV-G", r"Section~\ref{sec:baseline-control}")
        s = s.replace("Section IV-H", r"Section~\ref{sec:cross-dataset}")
        s = s.replace("Section 4.7", r"Section~\ref{sec:baseline-control}")
        s = s.replace("Section 4.8", r"Section~\ref{sec:cross-dataset}")
        for n, label in [
            (1, "tab:overall"), (2, "tab:per-class"), (3, "tab:efficiency"),
            (4, "tab:error"), (5, "tab:cross-dataset"),
        ]:
            s = s.replace(f"Table {n}", rf"Table~\ref{{{label}}}")
        for n, label in [
            (1, "fig:per-class"), (2, "fig:training"), (3, "fig:latency"),
            (4, "fig:error"), (5, "fig:attention"),
        ]:
            s = s.replace(f"Fig. {n}", rf"Fig.~\ref{{{label}}}")
            s = s.replace(f"Figure {n}", rf"Figure~\ref{{{label}}}")
    s = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", s)
    s = re.sub(r"(?<!\*)\*([^*]+?)\*(?!\*)", r"\\emph{\1}", s)
    return re.sub(r"\x02(\d+)\x03", lambda m: tokens[int(m.group(1))], s)


def parse_table_file(path: Path) -> tuple[list[tuple[str | None, list[str], list[list[str]]]], list[str]]:
    panels: list[tuple[str | None, list[str], list[list[str]]]] = []
    notes: list[str] = []
    current_sub: str | None = None
    current_rows: list[list[str]] = []

    def flush() -> None:
        nonlocal current_sub, current_rows
        if current_rows:
            header = current_rows[0]
            body = [r for r in current_rows[1:] if not all(re.fullmatch(r":?-{2,}:?", c) for c in r)]
            panels.append((current_sub, header, body))
        current_sub = None
        current_rows = []

    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            flush()
            continue
        if line.startswith("### "):
            flush()
            current_sub = line[4:].strip()
            continue
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            if all(re.fullmatch(r":?-{2,}:?", c) for c in cells):
                continue
            current_rows.append(cells)
            continue
        flush()
        notes.append(line)
    flush()
    return panels, notes


def table_to_latex(key: str) -> str:
    label = TABLE_LABELS[key]
    caption_label, caption = CAPTIONS[key]
    caption = re.sub(r"^(Table|Figure)\s+\d+\.\s*", "", caption)
    panels, notes = parse_table_file(TABLE_FILES[key])
    out = [
        r"\begin{table}[htbp]",
        r"\centering",
        rf"\caption{{{inline(caption)}}}",
        rf"\label{{{label}}}",
        TABLE_FONTS[key],
        r"\setlength{\tabcolsep}{3pt}",
        r"\renewcommand{\arraystretch}{1.0}",
    ]
    for si, (sub, header, body) in enumerate(panels):
        if si:
            out.append(r"\par\vspace{4pt}")
        if sub:
            out.append(rf"\noindent\textbf{{{inline(sub)}}}\par\vspace{{2pt}}")
        ncols = len(header)
        spec = r">{\raggedright\arraybackslash}p{0.25\linewidth}" + "*{" + str(ncols - 1) + r"}{>{\centering\arraybackslash}X}"
        out.append(rf"\begin{{tabularx}}{{\linewidth}}{{{spec}}}")
        out.append(r"\toprule")
        out.append(" & ".join(rf"\textbf{{{inline(c)}}}" for c in header) + r" \\")
        out.append(r"\midrule")
        for row in body:
            out.append(" & ".join(inline(c) for c in row) + r" \\")
        out.append(r"\bottomrule")
        out.append(r"\end{tabularx}")
    if notes:
        out.append(r"\par\vspace{3pt}")
        out.append(r"\begin{minipage}{\linewidth}\scriptsize\raggedright")
        for note in notes:
            out.append(inline(note) + r"\par")
        out.append(r"\end{minipage}")
    out.append(r"\end{table}")
    return "\n".join(out)


def figure_to_latex(key: str) -> str:
    label = FIG_LABELS[key]
    caption_label, caption = CAPTIONS[key]
    caption = re.sub(r"^(Table|Figure)\s+\d+\.\s*", "", caption)
    return "\n".join([
        r"\begin{figure}[htbp]",
        r"\centering",
        rf"\includegraphics[width={FIG_WIDTHS[key]}]{{{FIG_FILES[key].relative_to(PAPER).as_posix()}}}",
        rf"\caption{{{inline(caption)}}}",
        rf"\label{{{label}}}",
        r"\end{figure}",
    ])


def clean_heading(text: str) -> str:
    text = re.sub(r"^\d+(?:\.\d+)*\.?\s*", "", text).strip()
    return re.sub(r"\s*\((?:Table|Fig)[^)]*\)\s*$", "", text).strip()


def inline_md_table(block: list[str]) -> str:
    rows = [[c.strip() for c in line.strip().strip("|").split("|")] for line in block]
    rows = [r for r in rows if not all(re.fullmatch(r":?-{2,}:?", c) for c in r)]
    if not rows:
        return ""
    ncols = len(rows[0])
    spec = "l" + "c" * (ncols - 1)
    out = [r"\begin{center}", r"\small", rf"\begin{{tabular}}{{{spec}}}", r"\toprule"]
    out.append(" & ".join(rf"\textbf{{{inline(c)}}}" for c in rows[0]) + r" \\")
    out.append(r"\midrule")
    for row in rows[1:]:
        out.append(" & ".join(inline(c) for c in row) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}", r"\end{center}"]
    return "\n".join(out)


def main() -> None:
    lines = DRAFT.read_text(encoding="utf-8").splitlines()
    title = lines[0][2:].strip()
    authors_raw = lines[2].strip()
    affiliation = lines[4].strip().strip("*")
    corr_line = lines[6].strip()
    m = re.match(r"Corresponding author:\s*(.*?)\s*\((.*?)\)", corr_line)
    corrauthor, email = m.group(1), m.group(2)

    # Abstract and keywords
    ai = lines.index("## Abstract")
    abstract_paras: list[str] = []
    keywords = ""
    i = ai + 1
    while i < len(lines):
        s = lines[i].strip()
        if s.startswith("**Keywords**"):
            keywords = re.sub(r"^\*\*Keywords\*\*:\s*", "", s)
            break
        if s:
            abstract_paras.append(s)
        i += 1

    # Body
    start = lines.index("## 1. Introduction")
    end = lines.index("## References")
    body_lines = lines[start:end]

    # References section length check (kept as manual PeerJ bibliography)
    ref_start = end
    decl_start = lines.index("## Declarations")
    ref_items = [l for l in lines[ref_start + 1:decl_start] if re.match(r"^\d+\.\s", l.strip())]
    assert len(ref_items) == len(REFERENCES), (len(ref_items), len(REFERENCES))

    # Declarations and appendix
    app_start = next(i for i, l in enumerate(lines) if l.startswith("## Appendix A"))
    decl_lines = lines[decl_start:app_start]
    app_lines = lines[app_start:]

    def render_section_lines(sec_lines: list[str]) -> list[str]:
        out: list[str] = []
        k = 0
        while k < len(sec_lines):
            raw = sec_lines[k]
            s = raw.strip()
            if not s:
                k += 1
                continue
            if s.startswith("## "):
                text = s[3:].strip()
                if text.startswith("Appendix"):
                    out.append(r"\appendix")
                    out.append(r"\footnotesize")
                    out.append(r"\sloppy")
                    out.append(r"\section{Reproducibility}\label{app:repro}")
                else:
                    out.append(rf"\section*{{{inline(clean_heading(text))}}}")
                k += 1
                continue
            if s.startswith("- ") or re.match(r"^\d+\.\s", s):
                is_bullet = s.startswith("- ")
                env = "itemize" if is_bullet else "enumerate"
                out.append(rf"\begin{{{env}}}[leftmargin=1.6em,itemsep=1pt]")
                while k < len(sec_lines):
                    ss = sec_lines[k].strip()
                    if is_bullet and ss.startswith("- "):
                        out.append(r"\item " + inline(ss[2:]))
                    elif not is_bullet and re.match(r"^\d+\.\s", ss):
                        out.append(r"\item " + inline(re.sub(r"^\d+\.\s+", "", ss)))
                    else:
                        break
                    k += 1
                out.append(rf"\end{{{env}}}")
                continue
            out.append(inline(s))
            k += 1
        return out

    tex: list[str] = []
    tex += [
        r"\documentclass[10pt,lineno]{wlpeerj}",
        r"\usepackage[T1]{fontenc}",
        r"\usepackage{natbib}",
        r"\usepackage{tabularx}",
        r"\usepackage{array}",
        r"\usepackage{url}",
        r"\setlength{\emergencystretch}{2em}",
        r"\title{" + inline(title) + "}",
    ]
    for name in authors_raw.split(" and "):
        tex.append(rf"\author[1]{{{inline(name.strip())}}}")
    tex += [
        rf"\affil[1]{{{inline(affiliation)}}}",
        rf"\corrauthor[1]{{{inline(corrauthor)}}}{{{email}}}",
        r"\begin{document}",
        r"\begin{abstract}",
    ]
    for j, para in enumerate(abstract_paras):
        tex.append(inline(para) + (r"\par" if j < len(abstract_paras) - 1 else ""))
    tex += [r"\end{abstract}", r"\maketitle"]
    tex.append(r"\noindent\textbf{Keywords:} " + inline(keywords))
    tex.append("")

    def emit_inserts(key: str | None) -> None:
        if not key:
            return
        for prefix, keys in INSERT.items():
            if key.startswith(prefix):
                for item in keys:
                    tex.append(table_to_latex(item) if item.startswith("table") else figure_to_latex(item))
                    tex.append("")

    current_key: str | None = None
    para_buf: list[str] = []

    def flush_para() -> None:
        if para_buf:
            tex.append(inline(" ".join(para_buf)))
            tex.append("")
            para_buf.clear()

    k = 0
    while k < len(body_lines):
        raw = body_lines[k]
        s = raw.strip()
        if not s:
            flush_para()
            k += 1
            continue
        if s.startswith("### "):
            flush_para()
            emit_inserts(current_key)
            text = s[4:].strip()
            number = re.match(r"^(\d+\.\d+)", text)
            new_key = f"{number.group(1)} {clean_heading(text)}" if number else clean_heading(text)
            label = ""
            if new_key.startswith("4.7"):
                label = r"\label{sec:baseline-control}"
            elif new_key.startswith("4.8"):
                label = r"\label{sec:cross-dataset}"
            tex.append(r"\subsection{" + inline(clean_heading(text)) + "}" + label)
            tex.append("")
            current_key = new_key
            k += 1
            continue
        if s.startswith("## "):
            flush_para()
            emit_inserts(current_key)
            text = s[3:].strip()
            number = re.match(r"^(\d+)\.\s*(.*)$", text)
            heading_text = clean_heading(text)
            if heading_text == "Method":
                heading_text = "Materials and methods"
            elif heading_text == "Experiments":
                heading_text = "Results"
            elif heading_text == "Conclusion":
                heading_text = "Conclusions"
            tex.append(r"\section{" + inline(heading_text) + "}")
            tex.append("")
            current_key = None
            k += 1
            continue
        if s.startswith("|"):
            flush_para()
            block = []
            while k < len(body_lines) and body_lines[k].strip().startswith("|"):
                block.append(body_lines[k].strip())
                k += 1
            t = inline_md_table(block)
            if t:
                tex.append(t)
                tex.append("")
            continue
        if s.startswith("- ") or re.match(r"^\d+\.\s", s):
            flush_para()
            is_bullet = s.startswith("- ")
            env = "itemize" if is_bullet else "enumerate"
            tex.append(rf"\begin{{{env}}}[leftmargin=1.6em,itemsep=2pt]")
            while k < len(body_lines):
                ss = body_lines[k].strip()
                if is_bullet and ss.startswith("- "):
                    tex.append(r"\item " + inline(ss[2:]))
                elif not is_bullet and re.match(r"^\d+\.\s", ss):
                    tex.append(r"\item " + inline(re.sub(r"^\d+\.\s+", "", ss)))
                else:
                    break
                k += 1
            tex.append(rf"\end{{{env}}}")
            tex.append("")
            continue
        para_buf.append(s)
        k += 1
    flush_para()
    emit_inserts(current_key)

    # References via BibTeX (PeerJ author-year style, references.bib)
    tex += [r"\bibliographystyle{apalike}", r"\bibliography{references}", ""]

    # Declarations and appendix
    tex += render_section_lines(decl_lines)
    tex.append("")
    tex += render_section_lines(app_lines)
    tex.append(r"\end{document}")

    OUT.write_text("\n".join(tex) + "\n", encoding="utf-8")
    print(f"[saved] {OUT}")


if __name__ == "__main__":
    main()
