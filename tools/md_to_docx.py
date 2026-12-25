"""把 课题描述.md 转成排版规范的 Word 文档（中文论文/申请表常用格式）。

格式约定：
  - 正文：宋体 / Times New Roman，小四（12pt），1.5 倍行距，首行缩进 2 字符
  - 标题：黑体
  - 表格：Table Grid 边框，表头加粗并浅灰底纹
  - 代码块：Consolas，浅灰底纹
  - 中文必须显式设置 w:eastAsia 字体，否则字形不生效
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

SRC = Path(r"D:\bishe\uav_restore_project\课题描述.md")
OUT = Path(r"D:\bishe\uav_restore_project\课题描述.docx")


def _resolve_out() -> Path:
    """输出路径：可用命令行第一个参数覆盖。

    如果目标文件被 Word 占用，自动退回 *_v2.docx，避免整个转换白跑。
    """
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT
    if out.exists():
        try:                                  # 试探是否被占用
            with open(out, "ab"):
                pass
        except PermissionError:
            alt = out.with_name(out.stem + "_v2" + out.suffix)
            print(f"  ⚠️ {out.name} 正被其它程序占用（多半是 Word 开着），"
                  f"改存为 {alt.name}")
            return alt
    return out

EA_BODY = "宋体"
EA_HEAD = "黑体"
LATIN = "Times New Roman"
MONO = "Consolas"


def set_font(run, ea=EA_BODY, latin=LATIN, size=None, bold=None, mono=False):
    if mono:
        latin, ea = MONO, MONO
    run.font.name = latin
    rpr = run._element.get_or_add_rPr()
    rf = rpr.find(qn("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts")
        rpr.append(rf)
    rf.set(qn("w:ascii"), latin)
    rf.set(qn("w:hAnsi"), latin)
    rf.set(qn("w:eastAsia"), ea)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.font.bold = bold


# OOXML 要求 pPr / tcPr 的子元素按固定顺序排列；顺序错误时
# Word 通常容忍，但其它渲染器可能排版异常。这里按规范插入。
PPR_ORDER = [
    "w:pStyle", "w:keepNext", "w:keepLines", "w:pageBreakBefore", "w:framePr",
    "w:widowControl", "w:numPr", "w:suppressLineNumbers", "w:pBdr", "w:shd",
    "w:tabs", "w:suppressAutoHyphens", "w:kinsoku", "w:wordWrap",
    "w:overflowPunct", "w:topLinePunct", "w:autoSpaceDE", "w:autoSpaceDN",
    "w:bidi", "w:adjustRightInd", "w:snapToGrid", "w:spacing", "w:ind",
    "w:contextualSpacing", "w:mirrorIndents", "w:suppressOverlap", "w:jc",
    "w:textDirection", "w:textAlignment", "w:textboxTightWrap",
    "w:outlineLvl", "w:divId", "w:cnfStyle", "w:rPr", "w:sectPr", "w:pPrChange",
]
TCPR_ORDER = [
    "w:cnfStyle", "w:tcW", "w:gridSpan", "w:hMerge", "w:vMerge",
    "w:tcBorders", "w:shd", "w:noWrap", "w:tcMar", "w:textDirection",
    "w:tcFitText", "w:vAlign", "w:hideMark",
]
TBLPR_ORDER = [
    "w:tblStyle", "w:tblpPr", "w:tblOverlap", "w:bidiVisual",
    "w:tblStyleRowBandSize", "w:tblStyleColBandSize", "w:tblW", "w:jc",
    "w:tblCellSpacing", "w:tblInd", "w:tblBorders", "w:shd", "w:tblLayout",
    "w:tblCellMar", "w:tblLook", "w:tblCaption", "w:tblDescription",
]
TWIPS_PER_CM = 1440 / 2.54


def set_table_width(t, col_cm: list[float]) -> None:
    """固定表格总宽与列宽（tblW + tblGrid + tblLayout），保证各渲染器一致。

    python-docx 的 cell.width 只写 tcW，不写 tblGrid；而 fixed 布局下
    渲染器以 tblGrid 为准，两者不一致会导致列宽失控。
    """
    tbl = t._tbl
    tblPr = tbl.tblPr
    for tag in ("w:tblW", "w:tblLayout"):          # 清掉重复/冲突设置
        for el in tblPr.findall(qn(tag)):
            tblPr.remove(el)
    total = int(round(sum(col_cm) * TWIPS_PER_CM))
    tblW = OxmlElement("w:tblW")
    tblW.set(qn("w:type"), "dxa")
    tblW.set(qn("w:w"), str(total))
    insert_in_order(tblPr, tblW, TBLPR_ORDER)
    layout = OxmlElement("w:tblLayout")
    layout.set(qn("w:type"), "fixed")
    insert_in_order(tblPr, layout, TBLPR_ORDER)

    grid = tbl.find(qn("w:tblGrid"))
    if grid is not None:
        cols = grid.findall(qn("w:gridCol"))
        for gc, cm in zip(cols, col_cm):
            gc.set(qn("w:w"), str(int(round(cm * TWIPS_PER_CM))))


def insert_in_order(pr, elem, order):
    tag = "w:" + elem.tag.split("}")[-1]
    idx = order.index(tag) if tag in order else len(order)
    for child in pr:
        ctag = "w:" + child.tag.split("}")[-1]
        cidx = order.index(ctag) if ctag in order else len(order)
        if cidx > idx:
            child.addprevious(elem)
            return
    pr.append(elem)


def shade(el, color="F2F2F2"):
    """给段落或单元格加底纹（按 schema 顺序插入）。"""
    if hasattr(el, "add_run"):                 # Paragraph
        pr = el._element.get_or_add_pPr()
        order = PPR_ORDER
    else:                                      # _Cell
        pr = el._element.get_or_add_tcPr()
        order = TCPR_ORDER
    sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear")
    sh.set(qn("w:color"), "auto")
    sh.set(qn("w:fill"), color)
    insert_in_order(pr, sh, order)


def add_runs(p, text, ea=EA_BODY, latin=LATIN, size=12, mono=False, base_bold=False):
    """按 **粗体** 切分写入 runs。"""
    for i, seg in enumerate(re.split(r"\*\*(.+?)\*\*", text)):
        if not seg:
            continue
        run = p.add_run(seg)
        bold = base_bold or (i % 2 == 1)
        set_font(run, ea=ea, latin=latin, size=size, bold=bold, mono=mono)


def setup_styles(doc: Document) -> None:
    st = doc.styles["Normal"]
    st.font.name = LATIN
    st.font.size = Pt(12)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), EA_BODY)
    pf = st.paragraph_format
    pf.line_spacing_rule = WD_LINE_SPACING.MULTIPLE
    pf.line_spacing = 1.5
    pf.space_after = Pt(6)
    for name, size in (("Heading 1", 15), ("Heading 2", 13)):
        s = doc.styles[name]
        s.font.name = LATIN
        s.font.size = Pt(size)
        s.font.bold = True
        s.font.color.rgb = RGBColor(0, 0, 0)
        s.element.rPr.rFonts.set(qn("w:eastAsia"), EA_HEAD)
        s.paragraph_format.space_before = Pt(12)
        s.paragraph_format.space_after = Pt(6)


def add_table(doc: Document, rows: list[list[str]], text_width_cm: float = 15.4) -> None:
    if not rows:
        return
    ncol = max(len(r) for r in rows)
    t = doc.add_table(rows=0, cols=ncol)
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    # 固定列宽，避免渲染器自适应后超出页面
    if ncol == 2:
        widths = [4.8, text_width_cm - 4.8]
    else:
        widths = [text_width_cm / ncol] * ncol
    set_table_width(t, widths)

    for ri, row in enumerate(rows):
        cells = t.add_row().cells
        for ci in range(ncol):
            txt = row[ci] if ci < len(row) else ""
            cell = cells[ci]
            cell.width = Cm(widths[ci])
            cell.text = ""
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.line_spacing = 1.15
            add_runs(p, txt, size=10.5, base_bold=(ri == 0))
            if ri == 0:
                shade(cell, "E7E6E6")
    doc.add_paragraph()


def main() -> None:
    lines = SRC.read_text(encoding="utf-8").splitlines()
    doc = Document()
    setup_styles(doc)
    sec = doc.sections[0]
    # 中文文档用 A4（python-docx 默认 Letter）
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.left_margin = sec.right_margin = Cm(2.8)
    sec.top_margin = sec.bottom_margin = Cm(2.5)

    i = 0
    while i < len(lines):
        ln = lines[i]
        s = ln.strip()

        if not s:
            i += 1
            continue

        # 分隔线
        if re.fullmatch(r"-{3,}", s):
            p = doc.add_paragraph()
            pr = p._element.get_or_add_pPr()
            bd = OxmlElement("w:pBdr")
            bottom = OxmlElement("w:bottom")
            bottom.set(qn("w:val"), "single")
            bottom.set(qn("w:sz"), "6")
            bottom.set(qn("w:color"), "AAAAAA")
            bd.append(bottom)
            insert_in_order(pr, bd, PPR_ORDER)
            i += 1
            continue

        # 代码块
        if s.startswith("```"):
            i += 1
            buf = []
            while i < len(lines) and not lines[i].strip().startswith("```"):
                buf.append(lines[i])
                i += 1
            i += 1
            p = doc.add_paragraph()
            p.paragraph_format.line_spacing = 1.0
            p.paragraph_format.left_indent = Cm(0.5)
            p.paragraph_format.space_after = Pt(10)
            shade(p, "F5F5F5")
            add_runs(p, "\n".join(buf), size=10, mono=True)
            continue

        # 标题
        if s.startswith("#"):
            lvl = len(s) - len(s.lstrip("#"))
            text = s.lstrip("#").strip()
            if lvl == 1:
                h = doc.add_heading(level=0)
                h.alignment = WD_ALIGN_PARAGRAPH.CENTER
                add_runs(h, text, ea=EA_HEAD, size=20, base_bold=True)
            else:
                h = doc.add_heading(level=min(lvl - 1, 2))
                add_runs(h, text, ea=EA_HEAD, size=15 if lvl == 2 else 13,
                         base_bold=True)
            i += 1
            continue

        # 表格
        if s.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not re.fullmatch(r"[-: ]+", "".join(cells)):
                    rows.append(cells)
                i += 1
            add_table(doc, rows)
            continue

        # 引用块
        if s.startswith(">"):
            buf = []
            while i < len(lines) and lines[i].strip().startswith(">"):
                buf.append(lines[i].strip().lstrip(">").strip())
                i += 1
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(0.8)
            p.paragraph_format.space_after = Pt(10)
            add_runs(p, " ".join(buf), size=10.5)
            for r in p.runs:
                r.font.italic = True
            continue

        # 列表
        m = re.match(r"^(-|\d+\.)\s+(.*)$", s)
        if m:
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(0.75)
            p.paragraph_format.first_line_indent = Cm(-0.4)
            add_runs(p, f"{m.group(1)} {m.group(2)}", size=12)
            i += 1
            continue

        # 普通段落
        p = doc.add_paragraph()
        p.paragraph_format.first_line_indent = Cm(0.85)
        add_runs(p, s, size=12)
        i += 1

    target = _resolve_out()          # 目标被占用时自动退回 *_v2.docx
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        doc.save(target)
    except PermissionError:
        # 二次兜底：_resolve_out 的探测与真正写入之间可能被抢占
        target = target.with_name(target.stem + "_v2" + target.suffix)
        doc.save(target)
        print(f"  ⚠️ 原目标被占用，已改存 {target.name}")
    print(f"已保存 {target}")
    print(f"段落数 {len(doc.paragraphs)}  表格数 {len(doc.tables)}")


if __name__ == "__main__":
    main()
