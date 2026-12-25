"""核心链路不变量验证：找出静默错误。

检查项：
  1) clean 与 hazy 的原始尺寸是否一致（若不一致，复用的 scale 就是错的）
  2) GT 框是否落在有效区内、是否被正确缩放
  3) 坐标正反变换是否可逆
  4) 标签映射（COCO 0/1/2 ↔ torchvision 1/2/3）是否自洽
  5) 训练/评测是否读同一份标注、同一套变换
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.hazydet import ROOT, TARGET_LONG, HazyDetPairs  # noqa: E402
from det.data import LABEL_OFFSET, HazyDetDetection  # noqa: E402
from det.eval import restore_boxes  # noqa: E402

fails: list[str] = []
warns: list[str] = []


def check(cond: bool, msg: str) -> None:
    if not cond:
        fails.append(msg)
        print(f"  ✗ {msg}")


print("=" * 74)
print("1) clean 与 hazy 原始尺寸是否一致")
print("=" * 74)
for split in ("train", "val", "test"):
    d = ROOT / split
    names = sorted(p.name for p in (d / "hazy_images").glob("*.jpg"))[:80]
    bad = []
    for nm in names:
        s1 = Image.open(d / "hazy_images" / nm).size
        s2 = Image.open(d / "images" / nm).size
        if s1 != s2:
            bad.append((nm, s1, s2))
    print(f"  {split}: 抽查 {len(names)} 对，尺寸不一致 {len(bad)} 对")
    if bad:
        for nm, a, b in bad[:5]:
            print(f"     {nm}: hazy={a} clean={b}")
    check(not bad, f"{split} 存在 clean/hazy 尺寸不一致 —— scale 复用会错位")

print()
print("=" * 74)
print("2) GT 框是否落在有效区内、缩放是否正确")
print("=" * 74)
ds = HazyDetPairs("test", load_clean=True)
rng = np.random.default_rng(0)
viol_out, viol_scale, n_box = 0, 0, 0
for i in rng.choice(len(ds), 60, replace=False):
    s = ds[int(i)]
    nh, nw = s["meta"]["new_shape"]
    sc = s["meta"]["scale"]
    b = s["boxes"].numpy()
    if len(b) == 0:
        continue
    n_box += len(b)
    # 框必须落在有效区 [0,nw]x[0,nh] 内（留 1 px 容差）
    if (b[:, 0] < -1).any() or (b[:, 1] < -1).any() or \
       (b[:, 2] > nw + 1).any() or (b[:, 3] > nh + 1).any():
        viol_out += 1
    # 反算回原图，应与原始标注一致
    b_ori = b / sc
    oh, ow = s["meta"]["ori_shape"]
    if (b_ori[:, 2] > ow + 2).any() or (b_ori[:, 3] > oh + 2).any():
        viol_scale += 1
print(f"  检查 {n_box} 个框")
print(f"  越出有效区的图: {viol_out}")
print(f"  反算回原图越界的图: {viol_scale}")
check(viol_out == 0, "有 GT 框越出有效区")
check(viol_scale == 0, "有 GT 框反算回原图后越界 —— 缩放系数可能错")

print()
print("=" * 74)
print("3) 坐标正反变换可逆性")
print("=" * 74)
s = ds[0]
nh, nw = s["meta"]["new_shape"]
oh, ow = s["meta"]["ori_shape"]
sc = s["meta"]["scale"]
b = s["boxes"][:20]
back = restore_boxes(b.clone(), sc, (nh, nw), (oh, ow))
# 再正向走一遍
fwd = torch.from_numpy(back.astype(np.float32)) * sc
err = float((fwd - b).abs().max()) if len(b) else 0.0
print(f"  往返最大误差 {err:.6f} px（应按比例放大后的量级）")
check(err < max(2.0, 2.0 / max(sc, 1e-6)), f"坐标往返误差过大: {err}")

print()
print("=" * 74)
print("4) 标签映射自洽")
print("=" * 74)
det_ds = HazyDetDetection("test", source="clean", limit=40)
lbl_raw, lbl_det = set(), set()
for i in range(len(det_ds)):
    _, t = det_ds[i]
    lbl_det.update(t["labels"].tolist())
for i in range(40):
    s = HazyDetPairs("test")[i]
    lbl_raw.update(s["labels"].tolist())
print(f"  原始 COCO 标签取值: {sorted(lbl_raw)}")
print(f"  转换后标签取值:     {sorted(lbl_det)}")
check(min(lbl_det) >= 1, "torchvision 标签出现 0（会和背景冲突）")
check(max(lbl_det) <= LABEL_OFFSET + 2, "标签超出类别数")
check({v - LABEL_OFFSET for v in lbl_det} == lbl_raw, "标签映射前后不是一一对应")

print()
print("=" * 74)
print("5) 同一个 image_id 在训练/评测两套读取下是否一致")
print("=" * 74)
for i in (0, 5, 17):
    a = HazyDetPairs("test")[i]
    b = det_ds[i] if i < len(det_ds) else None
    if b is None:
        continue
    same_id = int(b[1]["image_id"]) == a["meta"]["image_id"]
    same_n = len(b[1]["boxes"]) == len(a["boxes"])
    same_box = bool(torch.allclose(b[1]["boxes"], a["boxes"]))
    print(f"  idx {i}: image_id {'一致' if same_id else '不一致'}  "
          f"框数 {'一致' if same_n else '不一致'}  坐标 {'一致' if same_box else '不一致'}")
    check(same_id and same_n and same_box, f"idx {i} 两套读取结果不一致")

print()
print("=" * 74)
print("6) 检测器内部 resize 是否为恒等变换（不能改变 640 协议）")
print("=" * 74)
from det.train import build_model  # noqa: E402
m = build_model(4, pretrained=False)
tf = m.transform
print(f"  min_size={tf.min_size}  max_size={tf.max_size}")
h = w = TARGET_LONG
scale = tf.min_size[-1] / min(h, w)
if tf.max_size is not None and max(h, w) * scale > float(tf.max_size):
    scale = float(tf.max_size) / max(h, w)
print(f"  对 640x640 输入算出的 scale = {scale}")
check(abs(scale - 1.0) < 1e-9, f"检测器内部 resize 不是恒等（scale={scale}）")

print()
print("=" * 74)
print("7) valid 掩码与填充区是否一致")
print("=" * 74)
bad_valid = 0
for i in rng.choice(len(ds), 30, replace=False):
    s = ds[int(i)]
    nh, nw = s["meta"]["new_shape"]
    v = s["valid"][0].numpy()
    if not (v[:nh, :nw] == 1).all() or v.sum() != nh * nw:
        bad_valid += 1
print(f"  检查 30 张，valid 掩码异常 {bad_valid} 张")
check(bad_valid == 0, "valid 掩码与 new_shape 不符")

print()
print("=" * 74)
print("8) 值域与归一化契约（防止有人在此层加 ImageNet 归一化）")
print("=" * 74)
# 契约：数据层输出必须是 [0,1] 且【未归一化】。
# torchvision 检测模型内部会自己归一化；这里再加一次就是双重归一化，
# 不会报错但会静默毁掉所有指标。用值域把这条约定钉死。
rng_min, rng_max = 1e9, -1e9
for i in rng.choice(len(ds), 20, replace=False):
    s = ds[int(i)]
    for key in ("hazy", "clean"):
        t = s.get(key)
        if t is None:
            continue
        rng_min = min(rng_min, float(t.min()))
        rng_max = max(rng_max, float(t.max()))
print(f"  抽查 20 张的输出值域: [{rng_min:.4f}, {rng_max:.4f}]")
check(rng_min >= -1e-6, f"输出出现负值 {rng_min:.4f} —— 疑似被做了 ImageNet 归一化")
check(rng_max <= 1.0 + 1e-6, f"输出超出 1.0（{rng_max:.4f}）—— 疑似被归一化")
check(rng_max > 0.5, f"输出最大值仅 {rng_max:.4f} —— 值域异常，可能被整体缩放")
if -1e-6 <= rng_min and rng_max <= 1.0 + 1e-6:
    print("  ✅ 契约成立：输出为 [0,1] 原始像素，未做归一化")

# 同时确认归一化函数已经不存在（避免被误用）
import data as _data  # noqa: E402
has_fn = hasattr(_data, "imageNet_normalize")
in_all = "imageNet_normalize" in getattr(_data, "__all__", [])
print(f"  data.imageNet_normalize 是否仍存在: {has_fn}   "
      f"是否在 __all__: {in_all}")
check(not has_fn and not in_all,
      "imageNet_normalize 仍暴露在数据层 —— 有被误用导致双重归一化的风险")


print()
print("=" * 74)
print("结论")
print("=" * 74)
if fails:
    print(f"  ❌ 发现 {len(fails)} 个问题：")
    for f in fails:
        print(f"     - {f}")
else:
    print("  ✅ 全部核心不变量通过")
