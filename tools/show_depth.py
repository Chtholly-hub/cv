"""可视化深度图：证明"看起来全黑"是显示位数问题，不是数据为空。

输出 5 联图：清晰图 / 雾图 / 深度原样显示 / 深度归一化 / 透射率
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# 中文字体（Windows 自带），否则标题会变成方块
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.hazydet import ROOT, load_max_depth  # noqa: E402

md = load_max_depth()
depth_dir = ROOT / "Depth" / "normalized_depth_maps"
train = ROOT / "train"

# 挑一张深度动态范围大的图
best, best_rng = None, -1
for p in sorted(depth_dir.glob("*.png"))[:400]:
    a = np.asarray(Image.open(p))
    if a.ndim == 3:
        a = a[..., 0]
    rng = int(a.max()) - int(a.min())
    if rng > best_rng:
        best, best_rng = p, rng
stem = best.stem
print(f"选用 {stem}.png   原始灰度范围 {best_rng}")

raw = np.asarray(Image.open(best))
if raw.ndim == 3:
    raw = raw[..., 0]
raw = raw.astype(np.float32)
mdepth = md.get(stem, 0.0)
depth = raw / 65535.0 * mdepth

print(f"\n原始 uint16 像素值：")
print(f"  最小 {raw.min():.0f}   最大 {raw.max():.0f}   均值 {raw.mean():.1f}   中位 {np.median(raw):.0f}")
for q in (1, 25, 50, 75, 99):
    print(f"  {q:2d}% 分位 {np.percentile(raw, q):.0f}")
print(f"\n  如果按 16 位满量程 65535 显示，{raw.mean() / 65535 * 100:.2f}% 灰 → 看上去就是全黑")
print(f"  按本图实际范围拉伸后，细节完全可见")
print(f"\n转成绝对深度（×max_depth={mdepth}）：")
print(f"  范围 {depth.min():.1f} – {depth.max():.1f} m   均值 {depth.mean():.1f} m")

# 透射率（β 取本次反推的中位数）
beta = 0.0248
t = np.exp(-beta * depth)

clean = np.asarray(Image.open(train / "images" / f"{stem}.jpg").convert("RGB"))
hazy = np.asarray(Image.open(train / "hazy_images" / f"{stem}.jpg").convert("RGB"))

fig, axes = plt.subplots(1, 5, figsize=(25, 5.2))
titles = [
    "1) 清晰图 clean",
    "2) 雾图 hazy",
    f"3) 深度原样显示\n(÷65535，均值仅 {raw.mean() / 65535 * 100:.2f}% 灰 → 全黑)",
    "4) 深度归一化显示\n(按本图范围拉伸 → 细节全出)",
    f"5) 透射率 t = exp(−βd)\nβ={beta}  范围 {t.min():.3f}–{t.max():.3f}",
]
imgs = [clean, hazy, raw, depth, t]
cmaps = [None, None, "gray", "turbo", "turbo"]
for ax, im, ti, cm in zip(axes, imgs, titles, cmaps):
    ax.imshow(im, cmap=cm)
    ax.set_title(ti, fontsize=11)
    ax.axis("off")
plt.tight_layout()
out = Path(__file__).resolve().parents[1] / "w0_logs" / "depth_explain.png"
plt.savefig(out, dpi=110, bbox_inches="tight")
print(f"\n已保存 {out}")
