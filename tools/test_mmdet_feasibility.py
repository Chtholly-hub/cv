"""测试 mmdet + mmcv-lite 能否真正跑起来（决定能否用官方检测器权重）。

mmcv-lite 不含任何编译算子，因此必须确认 mmdet 需要的算子在纯 Python 环境下
有 PyTorch 回退。测三层：
  1) 逐个算子导入与实算
  2) 用 mmdet 自带 config 构建 Faster R-CNN
  3) 在真实 HazyDet 图像上跑一次完整推理
"""
from __future__ import annotations

import sys
import traceback
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.hazydet import ROOT  # noqa: E402

print("=" * 70)
print("环境")
print("=" * 70)
import mmcv  # noqa: E402
import mmdet  # noqa: E402
import mmengine  # noqa: E402

print(f"  torch    {torch.__version__}")
print(f"  mmengine {mmengine.__version__}")
print(f"  mmcv     {mmcv.__version__}  (lite: "
      f"{not hasattr(mmcv, '_ext') or mmcv._ext is None})")
print(f"  mmdet    {mmdet.__version__}")
print(f"  mmcv 路径 {Path(mmcv.__file__).parent}")
print(f"  mmdet 路径 {Path(mmdet.__file__).parent}")

# ---------------------------------------------------------------- 1. 算子
print()
print("=" * 70)
print("1. 关键算子（mmcv-lite 下的回退情况）")
print("=" * 70)

results: dict[str, str] = {}

# NMS
try:
    from mmcv.ops import nms

    boxes = torch.tensor([[10.0, 10.0, 50.0, 50.0],
                          [12.0, 12.0, 52.0, 52.0],
                          [100.0, 100.0, 150.0, 150.0]])
    scores = torch.tensor([0.9, 0.8, 0.7])
    dets, keep = nms(boxes, scores, iou_threshold=0.5)
    results["nms"] = f"OK  ({len(keep)} kept)"
except Exception as exc:
    results["nms"] = f"FAIL {type(exc).__name__}: {exc}"

# RoIAlign
try:
    from mmcv.ops import roi_align

    feat = torch.randn(1, 8, 32, 32)
    rois = torch.tensor([[0.0, 4.0, 4.0, 20.0, 20.0]])
    out = roi_align(feat, rois, output_size=(7, 7), spatial_scale=1.0)
    results["roi_align"] = f"OK  {tuple(out.shape)}"
except Exception as exc:
    results["roi_align"] = f"FAIL {type(exc).__name__}: {exc}"

# 其他常见算子
for name in ("batched_nms", "sigmoid_focal_loss", "point_sample", "deform_conv2d",
             "nms_rotated", "carafe", "correlation"):
    try:
        mod = __import__("mmcv.ops", fromlist=[name])
        getattr(mod, name)
        results[name] = "import OK"
    except Exception as exc:
        results[name] = f"不可用 ({type(exc).__name__})"

for k, v in results.items():
    print(f"  {k:22s} {v}")

# ---------------------------------------------------------------- 2. 建模
print()
print("=" * 70)
print("2. 构建 Faster R-CNN")
print("=" * 70)
cfg_dir = Path(mmdet.__file__).parent / "configs"
print(f"  mmdet 自带 configs: {'存在' if cfg_dir.exists() else '不存在'}  {cfg_dir}")
model = None
if cfg_dir.exists():
    cands = list(cfg_dir.rglob("faster-rcnn_r50_fpn_1x_coco.py"))
    print(f"  找到候选 config: {[c.name for c in cands]}")
    if cands:
        try:
            from mmdet.apis import init_detector

            model = init_detector(str(cands[0]), checkpoint=None, device="cpu")
            n = sum(p.numel() for p in model.parameters())
            print(f"  建模成功，参数量 {n/1e6:.2f} M")
        except Exception:
            print("  建模失败：")
            traceback.print_exc()

# ---------------------------------------------------------------- 3. 推理
print()
print("=" * 70)
print("3. 真实图像推理")
print("=" * 70)
img_path = ROOT / "test" / "hazy_images"
imgs = sorted(img_path.glob("*.jpg"))[:1]
if model is not None and imgs:
    try:
        from mmdet.apis import inference_detector

        r = inference_detector(model, str(imgs[0]))
        pred = r.pred_instances
        print(f"  图像 {imgs[0].name}: 检出 {len(pred)} 个框（随机权重，数量无意义）")
        print("  >>> 推理链路跑通，mmcv-lite 的算子回退可用")
    except Exception:
        print("  推理失败：")
        traceback.print_exc()
elif not imgs:
    print("  找不到测试图像")
else:
    print("  模型未建成，跳过")
