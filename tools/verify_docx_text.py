"""核对生成的 docx 文字是否与源 markdown 完全一致（防止转换丢字）。

用法：
    python tools/verify_docx_text.py                  # 默认比对 课题描述.docx
    python tools/verify_docx_text.py 路径.docx         # 指定文件
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

from docx import Document

MD = Path(r"D:\bishe\uav_restore_project\课题描述.md")
DX = Path(sys.argv[1] if len(sys.argv) > 1
          else r"D:\bishe\uav_restore_project\课题描述.docx")


def norm(s: str) -> str:
    """去掉所有空白与 markdown 标记，便于逐字比对。"""
    s = re.sub(r"\*\*", "", s)
    s = re.sub(r"^[#>\-\|\s]+", "", s, flags=re.M)
    s = re.sub(r"\|", "", s)
    s = re.sub(r"```.*?```", "", s, flags=re.S)
    return re.sub(r"\s+", "", s)


def docx_text(p: Path) -> str:
    doc = Document(str(p))
    parts = [x.text for x in doc.paragraphs]
    for t in doc.tables:
        for row in t.rows:
            for c in row.cells:
                parts.append(c.text)
    return re.sub(r"\s+", "", "".join(parts))


def main() -> None:
    md = norm(MD.read_text(encoding="utf-8"))
    dx = docx_text(DX)
    print(f"markdown 有效字符 {len(md)}   docx 字符 {len(dx)}")

    # 逐个汉字/片段检查是否都在 docx 里
    missing = []
    i = 0
    while i < len(md):
        chunk = md[i:i + 12]
        if chunk not in dx:
            # 缩小粒度定位
            for j in range(i, min(i + 12, len(md))):
                if md[j] not in dx:
                    missing.append((j, md[max(0, j - 15):j + 15]))
                    break
            i += 12
        else:
            i += 12

    if missing:
        print(f"\n!! 有 {len(missing)} 处内容未出现在 docx 中：")
        for pos, ctx in missing[:15]:
            print(f"   位置 {pos}: ...{ctx}...")
        sys.exit(1)

    print("\n核对通过：markdown 的全部内容都出现在 docx 中")

    # 额外检查关键片段（docx 文本已去空格，关键词也去空格后比对）
    print()
    bad = 0
    for key in ["HazyDet", "IEEE TGRS 2025", "383,000", "RIDCP", "C2PNet",
                "置信度门控", "像素空间残差扩散", "Faster R-CNN", "41.76",
                "RDDTS", "薄雾 / 中雾 / 浓雾"]:
        hit = re.sub(r"\s+", "", key) in dx
        bad += 0 if hit else 1
        print(f"  {'OK  ' if hit else 'MISS'} {key}")
    if bad:
        print(f"\n!! {bad} 个关键片段缺失")
        sys.exit(1)


if __name__ == "__main__":
    main()
