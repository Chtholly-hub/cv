"""列出所有数据划分与已有评测结果。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_HERE))

from data.hazydet import build_specs  # noqa: E402

print("=" * 70)
print("数据划分")
print("=" * 70)
for k, v in build_specs().items():
    print(f"  {k:<12} ann={v.ann.name:<22} 有深度={v.has_depth}")
    print(f"  {'':<12} hazy={v.hazy_dir.parent.name}/{v.hazy_dir.name:<16} "
          f"clean={'有' if v.clean_dir else '无'}")

print()
print("=" * 70)
print("已有评测结果")
print("=" * 70)
for p in sorted((_HERE / "runs").glob("*.json")):
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        continue
    ov = d.get("overall") or {}
    if not ov:
        continue
    print(f"  {p.name:<26} mode={d.get('mode'):<9} split={d.get('split'):<10} "
          f"mAP={ov.get('mAP', 0) * 100:>6.2f}  APs={ov.get('APs', 0) * 100:>6.2f}  "
          f"n={d.get('n_images')}")
