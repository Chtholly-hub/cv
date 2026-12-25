"""排查"深度图看不清"的真实原因：抽样统计 + 模拟普通看图软件的显示效果。"""
from __future__ import annotations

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

d = ROOT / "Depth" / "normalized_depth_maps"
files = sorted(d.glob("*.png"))
print(f"深度图总数 {len(files)}")

# 抽样统计
rng = np.random.default_rng(0)
idx = rng.choice(len(files), 30, replace=False)
rows = []
for i in idx:
    p = files[i]
    im = Image.open(p)
    a = np.asarray(im)
    if a.ndim == 3:
        a = a[..., 0]
    rows.append((p.stem, im.mode, str(a.dtype), int(a.min()), int(a.max()),
                 float(a.mean()), float(np.percentile(a, 50))))

print(f"\n抽样 30 张：")
print(f"{'文件':>10} {'模式':>6} {'dtype':>8} {'min':>7} {'max':>7} {'均值':>9} {'中位':>8} {'均值占满量程':>12}")
for s, mode, dt, mn, mx, mean, med in rows[:12]:
    print(f"{s:>10} {mode:>6} {dt:>8} {mn:>7} {mx:>7} {mean:>9.0f} {med:>8.0f} {mean / 65535 * 100:>11.2f}%")

means = np.array([r[5] for r in rows])
maxs = np.array([r[4] for r in rows])
print(f"\n30 张汇总：")
print(f"  均值占满量程比例: 中位 {np.median(means) / 65535 * 100:.2f}%  "
      f"范围 {means.min() / 65535 * 100:.2f}% – {means.max() / 65535 * 100:.2f}%")
print(f"  最大值: 全部等于 65535? {bool((maxs == 65535).all())}")
print(f"  模式: {set(r[1] for r in rows)}    dtype: {set(r[2] for r in rows)}")

# 三联图：普通看图软件效果 vs 正确显示
p = files[idx[0]]
im = Image.open(p)
a = np.asarray(im)
if a.ndim == 3:
    a = a[..., 0]
clean = np.asarray(Image.open(ROOT / "train" / "images" / f"{p.stem}.jpg").convert("RGB"))

fig, ax = plt.subplots(1, 3, figsize=(16, 5.2))
ax[0].imshow(clean)
ax[0].set_title(f"清晰图（{p.stem}）", fontsize=12)
ax[0].axis("off")

# 按 16 位满量程显示 —— 模拟不支持自动拉伸的看图软件
ax[1].imshow(a, cmap="gray", vmin=0, vmax=65535)
ax[1].set_title(f"按 16 位满量程显示\n(多数看图软件/资源管理器缩略图的效果)\n"
                f"均值 {a.mean() / 65535 * 100:.2f}% 灰 → 偏暗、细节压扁", fontsize=11)
ax[1].axis("off")

# 正确显示
ax[2].imshow(a, cmap="turbo")
ax[2].set_title(f"正确显示（按本图范围拉伸/伪彩）\n"
                f"min {a.min()}  max {a.max()}  → 结构清晰", fontsize=11)
ax[2].axis("off")
plt.tight_layout()
out = Path(__file__).resolve().parents[1] / "w0_logs" / "depth_viewer_issue.png"
plt.savefig(out, dpi=115, bbox_inches="tight")
print(f"\n已保存 {out}")
