"""量化 paired_metrics 旧版的对齐 bug：错误方法 vs 正确方法。

旧版：把原图硬拉伸成 640×640，与带 114 灰边的缓存图逐像素比。
新版：三方（hazy / clean / restored）统一裁到有效区 [:nh, :nw]。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image

_HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_HERE))

from data.hazydet import ROOT, HazyDetPairs  # noqa: E402

CACHE = _HERE / "w0_logs" / "restored_cache"


def psnr(a, b):
    m = ((a.astype(np.float64) - b.astype(np.float64)) ** 2).mean()
    return 10 * np.log10(255.0 ** 2 / max(m, 1e-12))


ds = HazyDetPairs("test", load_clean=True)
print(f"{'图像':<14}{'原尺寸':>14}{'有效区':>12}{'旧版PSNR':>10}{'新版PSNR':>10}{'偏差':>9}")
print("-" * 72)
old_all, new_all = [], []
for i in (0, 100, 500, 1200, 1999):
    s = ds[i]
    name = s["meta"]["file_name"]
    nh, nw = (int(v) for v in s["meta"]["new_shape"])
    rp = CACHE / (Path(name).stem + ".png")
    if not rp.exists():
        continue

    # ---- 旧版（错误）：全部硬拉伸到缓存图的 640×640 ----
    rest = np.asarray(Image.open(rp).convert("RGB"))
    oh, ow = s["meta"]["ori_shape"]
    hazy_big = Image.open(ROOT / "test" / "hazy_images" / name).convert("RGB")
    clean_big = Image.open(ROOT / "test" / "images" / name).convert("RGB")
    size = (rest.shape[1], rest.shape[0])
    h_old = np.asarray(hazy_big.resize(size, Image.BICUBIC))
    c_old = np.asarray(clean_big.resize(size, Image.BICUBIC))
    p_old = psnr(rest, c_old)

    # ---- 新版（正确）：统一裁到有效区 ----
    h_new = (s["hazy"][:, :nh, :nw].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
    c_new = (s["clean"][:, :nh, :nw].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
    r_new = rest[:nh, :nw]
    p_new = psnr(r_new, c_new)

    old_all.append(p_old)
    new_all.append(p_new)
    print(f"{name:<14}{f'{ow}x{oh}':>14}{f'{nw}x{nh}':>12}"
          f"{p_old:>10.2f}{p_new:>10.2f}{p_new - p_old:>+9.2f}")

print("-" * 72)
print(f"{'平均':<14}{'':>14}{'':>12}{np.mean(old_all):>10.2f}"
      f"{np.mean(new_all):>10.2f}{np.mean(new_all) - np.mean(old_all):>+9.2f}")
print()
print("结论：旧版把 PSNR 系统性算低 —— 因为灰边区域与拉伸后的原图完全对不上。")
print("      图像越不是正方形（如 4096×2160 的 16:9），偏差越大。")
