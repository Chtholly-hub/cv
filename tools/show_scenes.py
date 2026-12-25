"""生成 HazyDet 训练集场景拼图，用于判断场景覆盖范围。

用途：回答"我的数据集是什么场景、能不能用于港口/高速"。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.hazydet import ROOT  # noqa: E402

N = 24
COLS = 6
ann = json.loads((ROOT / "train" / "train_coco.json").read_text(encoding="utf-8"))
imgs = ann["images"]
# 等间隔抽样，覆盖整个数据集而不是只看开头
idx = np.linspace(0, len(imgs) - 1, N).astype(int)

fig, axes = plt.subplots(N // COLS, COLS, figsize=(21, 3.0 * (N // COLS)))
for ax, i in zip(axes.ravel(), idx):
    im = imgs[int(i)]
    p = ROOT / "train" / "images" / im["file_name"]
    a = np.asarray(Image.open(p).convert("RGB").resize((320, 200), Image.BILINEAR))
    ax.imshow(a)
    ax.set_title(f"{im['file_name']}  {im['width']}x{im['height']}", fontsize=7)
    ax.axis("off")
plt.suptitle(f"HazyDet 训练集场景抽样（等间隔取 {N} 张 / 共 {len(imgs)} 张）",
             fontsize=13)
plt.tight_layout()
out = Path(__file__).resolve().parents[1] / "w0_logs" / "hazydet_scenes.png"
plt.savefig(out, dpi=90, bbox_inches="tight")
print(f"已保存 {out}")

# 顺带统计分辨率与长宽比分布，间接反映场景类型
ws = np.array([im["width"] for im in imgs], dtype=float)
hs = np.array([im["height"] for im in imgs], dtype=float)
ar = ws / hs
print(f"\n分辨率：宽 {ws.min():.0f}-{ws.max():.0f}（中位 {np.median(ws):.0f}）  "
      f"高 {hs.min():.0f}-{hs.max():.0f}（中位 {np.median(hs):.0f}）")
print(f"长宽比：{ar.min():.2f} - {ar.max():.2f}（中位 {np.median(ar):.2f}）")
print(f"\n长宽比分布（可间接看拍摄视角）：")
for lo, hi, name in ((0, 1.2, "竖幅/方形"), (1.2, 1.6, "接近 4:3"),
                     (1.6, 2.0, "接近 16:9"), (2.0, 99, "超宽幅")):
    n = int(((ar >= lo) & (ar < hi)).sum())
    print(f"  {name:<12}{n:>6} 张  {n / len(ar) * 100:>5.1f}%")
