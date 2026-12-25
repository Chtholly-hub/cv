"""测量指定渲染图的正文边界是否超出页边距。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image

PAGE_CM, MARGIN_CM = 21.0, 2.8

for arg in sys.argv[1:]:
    tag, _, path = arg.partition("=")
    p = Path(path)
    if not p.exists():
        print(f"{tag}: 文件不存在 {p}")
        continue
    a = np.asarray(Image.open(p).convert("L"))
    w = a.shape[1]
    ink = a < 200
    cols = np.where(ink.any(axis=0))[0]
    if cols.size == 0:
        print(f"{tag}: 无内容")
        continue
    le = MARGIN_CM / PAGE_CM * w
    re_ = (PAGE_CM - MARGIN_CM) / PAGE_CM * w
    over = cols.max() - re_
    print(f"{tag}")
    print(f"  图宽 {w}  期望正文区 [{le:.0f}, {re_:.0f}]  实测内容 [{cols.min()}, {cols.max()}]")
    print(f"  右越界 {over:+.0f}px  ->  {'溢出右页边距' if over > 5 else '在页边距内 OK'}")
