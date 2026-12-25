"""把暂停点章节追加到 PROGRESS.md。"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(r"D:\bishe")
prog = ROOT / "PROGRESS.md"
sec = ROOT / "bishe_resume_section.md"

text = prog.read_text(encoding="utf-8").rstrip()
add = sec.read_text(encoding="utf-8").strip()
if "十四、暂停点与恢复指南" in text:
    print("已存在第十四节，跳过")
else:
    prog.write_text(text + "\n\n" + add + "\n", encoding="utf-8")
    print("已追加第十四节")

n = len(prog.read_text(encoding="utf-8").splitlines())
print(f"PROGRESS.md 共 {n} 行，{prog.stat().st_size / 1024:.1f} KB")
