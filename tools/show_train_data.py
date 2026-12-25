"""打印两条训练线各自实际读取的数据，以及送入模型的张量内容。"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.hazydet import ROOT, build_specs  # noqa: E402

print("=" * 78)
print("一、检测器训练（det/train.py --source clean，已完成）")
print("=" * 78)
from det.data import HazyDetDetection  # noqa: E402

ds = HazyDetDetection("train", source="clean", limit=2)
img, tgt = ds[0]
print(f"  数据来源: {ROOT/'train'/'images'}  +  train_coco.json")
print(f"  样本数  : {len(HazyDetDetection('train', source='clean'))}")
print(f"  送入模型: image{tuple(img.shape)} {img.dtype} 值域[{img.min():.2f},{img.max():.2f}]")
print(f"            boxes{tuple(tgt['boxes'].shape)} labels(1..3，0 是背景)")
print(f"  用到的  : 干净图 + 标注框")
print(f"  没用到的: 雾图 ✗   深度图 ✗")

print()
print("=" * 78)
print("二、扩散去雾训练（restore/train.py，待训）")
print("=" * 78)
from data.hazydet import HazyDetPairs  # noqa: E402
from restore.train import PairedCrop, load_beta  # noqa: E402

base = HazyDetPairs("train", load_clean=True, load_depth=True, hflip_prob=0.0)
beta = load_beta()
ds2 = PairedCrop(base, crop=256, use_trans=True, beta_map=beta)
hazy, clean, t_gt = ds2[0]
print(f"  数据来源: train/images(清晰) + train/hazy_images(雾) + Depth/(深度)")
print(f"            + runs/beta_estimate.json（已反推的 8000 个 β）")
print(f"  样本数  : {len(ds2)}")
print(f"  送入模型: hazy {tuple(hazy.shape)}   clean {tuple(clean.shape)}   "
      f"t_gt {tuple(t_gt.shape)}")
print(f"            每张图随机裁 256x256，水平翻转概率 0.5")
print(f"  模型实际学的目标: x0 = clean − hazy（残差），另加 t̂ 对 t_gt 的 L1 损失")
print(f"  用到的  : 配对(清晰/雾) + 深度(仅用于算 t_gt 监督目标) + β")
print(f"  没用到的: 标注框 ✗（扩散训练不碰检测标注）")

print()
print("=" * 78)
print("三、数据使用总表")
print("=" * 78)
print(f"""
  train/  (8000)  ├─ images/        → 检测器训练 ✓   扩散训练 ✓（作为 clean 目标）
                  ├─ hazy_images/   → 检测器 ✗      扩散训练 ✓（作为输入）
                  ├─ train_coco.json→ 检测器训练 ✓   扩散训练 ✗
                  └─ Depth/ (8000)  → 检测器 ✗      扩散训练 ✓（算 t_gt，已预先反推 β）

  val/    (1000)  →  都不用于训练；仅用于调参 / 选检查点
  test/   (2000)  →  都不用于训练；仅用于最终评测
  real_world/     →  都不用于训练；仅用于跨域评测

  ⚠️ 纪律：test 有配对图也绝不能进训练集，否则主结果作废
""")

# 确认 val/test 真的没被训练脚本碰到
print("=" * 78)
print("四、验证：训练脚本是否只读 train")
print("=" * 78)
for f in ("det/train.py", "restore/train.py"):
    txt = (Path(__file__).resolve().parents[1] / f).read_text(encoding="utf-8")
    hits = [ln.strip() for ln in txt.splitlines()
            if any(k in ln for k in ('"val"', "'val'", '"test"', "'test'",
                                     "real_test", "real_train"))
            and not ln.strip().startswith("#")]
    print(f"  {f}: " + ("未引用 val/test ✓" if not hits else f"引用 {hits}"))
