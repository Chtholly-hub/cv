"""导出 docx 的节属性（页面尺寸与页边距），确认版面设置真的写进了 XML。"""
from __future__ import annotations

import re
import sys
import zipfile
from pathlib import Path

DOCX = Path(sys.argv[1] if len(sys.argv) > 1
            else r"D:\bishe\uav_restore_project\课题描述.docx")
TW = 1440 / 2.54          # twips -> cm

with zipfile.ZipFile(DOCX) as z:
    xml = z.read("word/document.xml").decode("utf-8")

m = re.search(r"<w:sectPr.*?</w:sectPr>", xml, re.S)
print("--- sectPr 原文 ---")
print(m.group(0) if m else "未找到 sectPr")
print()

print("--- 换算为厘米 ---")
sz = re.search(r"<w:pgSz([^/]*)/>", xml)
if sz:
    w = re.search(r'w:w="(\d+)"', sz.group(1))
    h = re.search(r'w:h="(\d+)"', sz.group(1))
    if w:
        print(f"  页宽 {int(w.group(1)) / TW:.2f} cm")
    if h:
        print(f"  页高 {int(h.group(1)) / TW:.2f} cm")
mar = re.search(r"<w:pgMar([^/]*)/>", xml)
if mar:
    for k in ("left", "right", "top", "bottom"):
        v = re.search(r'w:' + k + r'="(-?\d+)"', mar.group(1))
        if v:
            print(f"  {k:6s} 边距 {int(v.group(1)) / TW:.2f} cm")

print()
print("--- 表格宽度设置 ---")
tbl = re.search(r"<w:tblPr>.*?</w:tblPr>", xml, re.S)
print(" ", tbl.group(0)[:400] if tbl else "无")
grid = re.search(r"<w:tblGrid>.*?</w:tblGrid>", xml, re.S)
if grid:
    cols = re.findall(r'w:w="(\d+)"', grid.group(0))
    print("  列宽:", [f"{int(c) / TW:.2f}cm" for c in cols],
          f"合计 {sum(int(c) for c in cols) / TW:.2f} cm")
