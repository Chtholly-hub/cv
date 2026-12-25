"""用「理想复原图」单独验证对齐 bug，排除缓存内容干扰。

理想复原图 = 数据层里 640×640 的 clean 填充张量（存成 PNG 模拟缓存）。
若对齐正确，新旧方法都应给出极高 PSNR；
若旧方法对齐错误，它会因为「灰边 vs 拉伸内容」而显著偏低。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image

_HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_HERE))

from data.hazydet import HazyDetPairs  # noqa: E402


def psnr(a, b):
    m = ((a.astype(np.float64) - b.astype(np.float64)) ** 2).mean()
    return 10 * np.log10(255.0 ** 2 / max(m, 1e-12))


ds = HazyDetPairs("test", load_clean=True)
print(f"{'图像':<14}{'原尺寸':>13}{'有效区':>12}"
      f"{'旧方法PSNR':>12}{'新方法PSNR':>12}{'旧方法损失':>12}")
print("-" * 78)

for i in (0, 100, 500, 1200, 1999):
    s = ds[i]
    name = s["meta"]["file_name"]
    nh, nw = (int(v) for v in s["meta"]["new_shape"])
    oh, ow = s["meta"]["ori_shape"]

    # 模拟缓存：640×640 的 clean 填充图（= 理想复原结果）
    padded = (s["clean"].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
    padded_hwc = padded
    fake_restored = padded_hwc                      # (640, 640, 3)

    # ---- 旧方法：把 clean 从原图硬拉伸到 640×640 去比 ----
    clean_big = Image.open(Path(str(ds.root)) / "test" / "images" / name).convert("RGB") \
        if hasattr(ds, "root") else None
    # 数据层没暴露 root，直接从 HazyDet 根推
    from data.hazydet import ROOT
    clean_big = Image.open(ROOT / "test" / "images" / name).convert("RGB")
    c_old = np.asarray(clean_big.resize((640, 640), Image.BICUBIC))
    p_old = psnr(fake_restored, c_old)

    # ---- 新方法：统一裁到有效区 ----
    c_new = (s["clean"][:, :nh, :nw].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
    r_new = fake_restored[:nh, :nw]
    p_new = psnr(r_new, c_new)

    print(f"{name:<14}{f'{ow}x{oh}':>13}{f'{nw}x{nh}':>12}"
          f"{p_old:>12.2f}{p_new:>12.2f}{p_new - p_old:>12.2f}")

print("-" * 78)
print("判读：")
print("  · 新方法应接近 ∞（理想复原 = 清晰图本身）")
print("  · 旧方法若显著偏低，即证明对齐 bug 存在")
print("  · 图像长宽比越极端，旧方法损失越大")
