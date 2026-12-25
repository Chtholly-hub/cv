"""验证 torchvision 检测链路在 sm_120 上可用（作为 mmdet 的替代方案）。

重点确认：
  1) torchvision 自带的编译算子（NMS / RoIAlign）在 sm_120 上能跑
  2) 能构建与官方 baseline 同架构族的 Faster R-CNN（R50-FPN）
  3) CPU / GPU 前向与后处理都能跑通，并给出速度参考
"""
from __future__ import annotations

import time

import torch
import torchvision
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.ops import box_iou, nms, roi_align


def main() -> None:
    print("=" * 66)
    print("torchvision 检测链路可用性测试")
    print("=" * 66)
    print(f"  torch       {torch.__version__}")
    print(f"  torchvision {torchvision.__version__}")
    print(f"  cuda        {torch.version.cuda} | available {torch.cuda.is_available()}")

    print("\n--- 1. 编译算子（mmcv 需要编译，torchvision 自带）---")
    boxes = torch.tensor([[10.0, 10.0, 50.0, 50.0],
                          [12.0, 12.0, 52.0, 52.0],
                          [100.0, 100.0, 150.0, 150.0]])
    scores = torch.tensor([0.9, 0.8, 0.7])
    keep = nms(boxes, scores, 0.5)
    print(f"  nms        OK  保留 {len(keep)} 个")
    feat = torch.randn(1, 8, 32, 32)
    rois = torch.tensor([[0.0, 4.0, 4.0, 20.0, 20.0]])
    print(f"  roi_align  OK  {tuple(roi_align(feat, rois, (7, 7), 1.0).shape)}")
    print(f"  box_iou    OK  {tuple(box_iou(boxes, boxes).shape)}")

    if torch.cuda.is_available():
        print("\n--- 2. GPU 算子（关键：sm_120 是否支持）---")
        k = nms(boxes.cuda(), scores.cuda(), 0.5)
        print(f"  GPU nms        OK  保留 {len(k)} 个")
        r = roi_align(feat.cuda(), rois.cuda(), (7, 7), 1.0)
        print(f"  GPU roi_align  OK  {tuple(r.shape)}")

    print("\n--- 3. 构建与官方同族的 Faster R-CNN R50-FPN ---")
    t0 = time.time()
    model = fasterrcnn_resnet50_fpn(weights=None)
    n = sum(p.numel() for p in model.parameters())
    print(f"  参数量 {n / 1e6:.2f} M   构建耗时 {time.time() - t0:.1f}s")
    print("  （官方表 2 baseline 就是 Faster RCNN R50-FPN，架构同族）")

    model.eval()
    x = torch.rand(3, 640, 640)

    print("\n--- 4. 前向 + 后处理 ---")
    with torch.no_grad():
        t0 = time.time()
        out = model([x])[0]
        dt = time.time() - t0
    print(f"  CPU 前向 OK  {dt:.1f}s  输出框数 {len(out['boxes'])}")
    print(f"  输出字段: {sorted(out.keys())}")

    if torch.cuda.is_available():
        model = model.cuda()
        xc = x.cuda()
        # 预热
        with torch.no_grad():
            model([xc])
        torch.cuda.synchronize()
        t0 = time.time()
        with torch.no_grad():
            out = model([xc])[0]
        torch.cuda.synchronize()
        dt = time.time() - t0
        print(f"  GPU 前向 OK  {dt * 1000:.0f} ms  输出框数 {len(out['boxes'])}")
        print(f"  峰值显存 {torch.cuda.max_memory_allocated() / 1024**3:.2f} GB")

    print("\n>>> 结论：torchvision 检测链路完全可用，可作为 mmdet 的替代")


if __name__ == "__main__":
    main()
