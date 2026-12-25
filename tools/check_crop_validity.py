"""检查训练裁剪是否会切到填充区（极端长宽比的图会）。

背景：PairedCrop 里 vh/vw 是有效区尺寸，但写了 max(vh, c)。
      若有效区比裁剪块还小，窗口就会伸进填充区——
      那里 clean/hazy 都是灰值 114，且 depth=0 会导致 t_gt=exp(0)=1.0，
      等于让透射率分支去学"填充区 t=1"，是错误监督。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.hazydet import ROOT, resize_keep_ratio  # noqa: E402

CROP = 256
ann = json.loads((ROOT / "train" / "train_coco.json").read_text(encoding="utf-8"))

bad, rows = 0, []
for im in ann["images"]:
    w, h = im["width"], im["height"]
    nh = max(1, int(round(h * (640 / max(h, w)))))
    nw = max(1, int(round(w * (640 / max(h, w)))))
    if nh < CROP or nw < CROP:
        bad += 1
        rows.append((im["file_name"], w, h, nw, nh))

print("=" * 74)
print(f"训练集 {len(ann['images'])} 张，crop={CROP}")
print(f"有效区任一边 < {CROP} 的图: {bad} 张（{bad / len(ann['images']) * 100:.1f}%）")
print("=" * 74)
if rows:
    print(f"\n{'文件':>14} {'原宽':>6} {'原高':>6} {'缩放后w':>8} {'缩放后h':>8}  问题")
    for fn, w, h, nw, nh in sorted(rows, key=lambda r: min(r[3], r[4]))[:20]:
        which = []
        if nw < CROP:
            which.append(f"宽不足({nw})")
        if nh < CROP:
            which.append(f"高不足({nh})")
        print(f"{fn:>14} {w:>6} {h:>6} {nw:>8} {nh:>8}  {'、'.join(which)}")

print()
print("=" * 74)
print("影响评估")
print("=" * 74)
if bad == 0:
    print("  ✅ 所有图的有效区都 ≥ 裁剪块，裁剪不会切到填充区")
else:
    print(f"  ⚠️ {bad} 张图的裁剪窗口会伸进填充区：")
    print("     - clean/hazy 在填充区都是灰值 114 → 残差目标为 0（无害）")
    print("     - 但 depth=0 → t_gt = exp(0) = 1.0 → 透射率分支被教错")
    print(f"     占比 {bad / len(ann['images']) * 100:.1f}%，"
          f"按每 epoch 2000 步算约影响 {2000 * bad / len(ann['images']):.0f} 步")
