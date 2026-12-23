"""Estimate the page count of an ICML two-column paper, without a LaTeX run.

No LaTeX toolchain is installed on the machine this project is written on, so
"is it under five pages?" could only be guessed at. This lays the text out
with the real font metrics instead: Times at 10pt on 11pt leading, greedy
line-breaking at the true ICML column width, figures measured from the PNGs
they point at, tables costed by their row count.

The geometry is read off icml2026.sty: textheight 650.43pt, textwidth
487.82pt, columnsep 18pt, \\normalsize = 10pt/11pt.

It is an estimate, not a compile. LaTeX's own line-breaking is better than
greedy, hyphenation buys it a little more, and float placement can leave a
column short. Treat it as accurate to roughly a quarter page, and treat a
result over the limit as over the limit.

    python scripts/estimate_pages.py proposal/milestone.tex
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextPath
from PIL import Image

TEXT_W, GUTTER, TEXT_H = 487.8225, 18.0, 650.43     # points, from icml2026.sty
COL_W = (TEXT_W - GUTTER) / 2
LINE = 11.0                                          # \normalsize leading
LINES_PER_COL = TEXT_H / LINE
BODY_FP = FontProperties(family="Times New Roman", size=10)
CAP_FP = FontProperties(family="Times New Roman", size=9)


def _width(text: str, fp: FontProperties) -> float:
    return TextPath((0, 0), text, prop=fp).get_extents().width if text.strip() else 0.0


def wrap(text: str, fp: FontProperties, col: float = COL_W) -> int:
    """Greedy line count for `text` set in `fp` at width `col`."""
    words = text.split()
    if not words:
        return 0
    space = _width(" x", fp) - _width("x", fp)
    lines, used = 1, 0.0
    for word in words:
        w = _width(word, fp)
        if used and used + space + w > col:
            lines, used = lines + 1, w
        else:
            used = used + space + w if used else w
    return lines


def plain(tex: str) -> str:
    tex = re.sub(r"\\(emph|textbf|texttt|citep|citet|ref|cite)\{([^{}]*)\}", r"\2", tex)
    return re.sub(r"[{}$~\\]", " ", re.sub(r"\\[a-zA-Z]+\*?", " ", tex))


def estimate(path: Path, limit: float = 5.0) -> float:
    src = path.read_text()
    # Commented-out floats and prose cost nothing on the page; drop them first.
    src = "\n".join(ln for ln in src.split("\n") if not ln.lstrip().startswith("%"))
    body = src[src.index("\\begin{abstract}"):]
    for stop in ("\\bibliography{", "{\\fontsize"):
        if stop in body:
            body = body[:body.index(stop)]
            break
    root = path.parent

    rows, floats = [], 0.0
    for m in re.finditer(r"\\begin\{(figure\*?)\}.*?\\end\{\1\}", body, re.S):
        blk, wide = m.group(0), m.group(1).endswith("*")
        img = re.search(r"\\includegraphics\[[^]]*\]\{([^}]*)\}", blk).group(1)
        w, h = Image.open(root / img).size
        draw = (COL_W * 2 + GUTTER) if wide else COL_W
        cap = re.search(r"\\caption\{(.*?)\}\n", blk, re.S).group(1)
        cost = (draw * h / w + wrap(plain(cap), CAP_FP, draw) * 10.5 + 14) * (2 if wide else 1)
        floats += cost
        rows.append((("figure*" if wide else "figure "), img.split("/")[-1], cost / LINE))
    for m in re.finditer(r"\\begin\{table\}.*?\\end\{table\}", body, re.S):
        blk = m.group(0)
        tab = re.search(r"\\begin\{tabular[x*]?\}.*?\\end\{tabular[x*]?\}", blk, re.S).group(0)
        rows_tex = [r for r in tab.split("\\\\") if "&" in r]
        n = len(rows_tex)
        cap = re.search(r"\\caption\{(.*?)\}\n", blk, re.S).group(1)
        if "\\begin{tabularx}" in tab:
            # Wrapped cells: a row is as tall as its tallest cell.  Column widths
            # follow the `{@{}l Y R{0.36\\columnwidth}@{}}` spec used in the paper:
            # a narrow date column, a fixed-width last column, X takes the rest.
            fn = FontProperties(family="Times New Roman", size=8)
            last = 0.36 * COL_W - 7.0
            first = 22.0
            mid = COL_W - last - first - 3 * 7.0
            body_h = 0.0
            for r in rows_tex:
                cells = [c for c in r.split("&")]
                widths = [first, mid, last]
                lines = max(wrap(plain(c), fn, w) for c, w in zip(cells, widths))
                body_h += max(1, lines) * 9.2 + 2.0
            cost = body_h + 14 + wrap(plain(cap), CAP_FP) * 10.5
        else:
            cost = n * 10.0 + 14 + wrap(plain(cap), CAP_FP) * 10.5
        floats += cost
        rows.append(("table  ", f"{n} rows", cost / LINE))

    text = re.sub(r"\\begin\{(figure\*?|table)\}.*?\\end\{\1\}", "", body, flags=re.S)
    lines = 0.0
    for para in (p for p in text.split("\n\n") if p.strip()):
        if para.lstrip().startswith("\\section"):
            lines += 3
        elif "\\item" in para:
            for item in para.split("\\item")[1:]:
                lines += wrap(plain(item), BODY_FP, COL_W - 12) + 0.3
        else:
            lines += wrap(plain(para), BODY_FP) + 0.5

    title = (2.3 * 72 / LINE) * 2 / LINES_PER_COL     # spans both columns
    cols = lines / LINES_PER_COL + floats / LINE / LINES_PER_COL + title
    pages = cols / 2

    for kind, name, cost in rows:
        print(f"  {kind} {name:28s} {cost:5.1f} col-lines")
    print(f"\n  text   {lines:6.0f} lines = {lines / LINES_PER_COL:5.2f} cols")
    print(f"  floats {floats / LINE:6.0f} lines = {floats / LINE / LINES_PER_COL:5.2f} cols")
    print(f"  title                 = {title:5.2f} cols")
    print(f"\n  TOTAL {pages:.2f} pages (limit {limit:g})", end="  ")
    if pages > limit:
        print(f"-> OVER by {(pages - limit) * 2 * LINES_PER_COL:.0f} column-lines")
    else:
        print(f"-> fits, {(limit - pages) * 2 * LINES_PER_COL:.0f} column-lines spare")
    return pages


if __name__ == "__main__":
    target = Path(sys.argv[1] if len(sys.argv) > 1 else "proposal/milestone.tex")
    raise SystemExit(0 if estimate(target) <= 5.0 else 1)
