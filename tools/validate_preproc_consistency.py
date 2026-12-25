"""决定性验证：训练/评测用的数据读取路径 与 系统推理路径，预处理是否一致。

若两者对同一张图产生的张量不一致，检测器在评测和实际部署时看到的输入分布就不同，
会静默拉低精度。这是最容易漏掉的一类 bug。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.hazydet import ROOT, HazyDetPairs  # noqa: E402
from det.data import HazyDetDetection  # noqa: E402
from system.pipeline import DehazeDetectPipeline  # noqa: E402

print("=" * 76)
print("对比两条路径的预处理结果")
print("=" * 76)

ds = HazyDetDetection("test", source="hazy")
pipe = DehazeDetectPipeline(dehaze_ckpt=None, det_ckpt=None, steps=1)

n_checked = 0
worst = 0.0
worst_meta = None
for idx in (0, 3, 11, 29, 57):
    img_t, tgt = ds[idx]
    fname = ds.base.images[idx]["file_name"]

    # 数据集路径的中间产物：scale / new_shape
    sc_ds = float(tgt["scale"])
    nh_ds, nw_ds = (int(v) for v in tgt["new_shape"])

    # 系统路径
    pil = Image.open(ROOT / "test" / "hazy_images" / fname).convert("RGB")
    img_p, sc_sys, (nh_sys, nw_sys), _ = pipe._prepare(pil)

    d_scale = abs(sc_ds - sc_sys)
    d_shape = (abs(nh_ds - nh_sys), abs(nw_ds - nw_sys))
    diff = float((img_t - img_p).abs().max())
    n_checked += 1
    if diff > worst:
        worst, worst_meta = diff, (fname, sc_ds, sc_sys, (nh_ds, nw_ds), (nh_sys, nw_sys))

    print(f"\n  {fname}")
    print(f"    scale   数据集 {sc_ds:.8f}   系统 {sc_sys:.8f}   差 {d_scale:.2e}")
    print(f"    有效区  数据集 {(nh_ds, nw_ds)}   系统 {(nh_sys, nw_sys)}   差 {d_shape}")
    print(f"    张量    形状 {tuple(img_t.shape)} vs {tuple(img_p.shape)}")
    print(f"            最大逐像素差 {diff:.8f}")
    same = d_scale < 1e-6 and d_shape == (0, 0) and diff < 1e-6
    print(f"    {'✅ 完全一致' if same else '❌ 不一致'}")

print()
print("=" * 76)
if worst < 1e-6:
    print(f"  ✅ 两条路径预处理完全一致（{n_checked} 张，最大差 {worst:.2e}）")
else:
    print(f"  ❌ 存在不一致！最大差 {worst:.6f}")
    print(f"     样本: {worst_meta}")
print("=" * 76)

# 顺带核对坐标换算也一致
print()
print("=" * 76)
print("坐标换算一致性")
print("=" * 76)
from det.eval import restore_boxes  # noqa: E402
for idx in (0, 3, 11):
    img_t, tgt = ds[idx]
    fname = ds.base.images[idx]["file_name"]
    pil = Image.open(ROOT / "test" / "hazy_images" / fname).convert("RGB")
    _, sc_sys, (nh_sys, nw_sys), (oh, ow) = pipe._prepare(pil)
    b_ds = restore_boxes(tgt["boxes"].clone(), float(tgt["scale"]),
                         tuple(int(v) for v in tgt["new_shape"]),
                         tuple(int(v) for v in tgt["ori_shape"]))
    b_sys = restore_boxes(tgt["boxes"].clone(), sc_sys, (nh_sys, nw_sys), (oh, ow))
    d = float(np.abs(b_ds - b_sys).max()) if len(b_ds) else 0.0
    print(f"  {fname}: 还原后框坐标最大差 {d:.6f}  原图尺寸 {b_ds.shape}")
