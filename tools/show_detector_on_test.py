"""实测：检测器在 test 图上"猜"的框 vs 标准答案（GT 框）。

左：雾图 + GT 框（标准答案，检测器从没见过）
右：雾图 + 检测器预测框（它自己的猜测）
并统计匹配情况。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.hazydet import ROOT  # noqa: E402
from det.data import HazyDetDetection, LABEL_OFFSET  # noqa: E402
from det.eval import restore_boxes  # noqa: E402
from det.train import build_model  # noqa: E402

CKPT = Path(__file__).resolve().parents[1] / "runs" / "frcnn_r50_clean" / "last.pth"
CLASSES = ("car", "truck", "bus")
GT_COLOR = "#00E676"
PR_COLOR = "#FF1744"

device = torch.device("cuda")
ck = torch.load(CKPT, map_location="cpu", weights_only=False)
model = build_model(4, pretrained=False).to(device).eval()
model.load_state_dict(ck["model"])

ds = HazyDetDetection("test", source="hazy")
# 选一张 GT 框较多的图，便于观察
idx = max(range(60), key=lambda i: len(ds[i][1]["boxes"]))
img_t, tgt = ds[idx]
img_id = int(tgt["image_id"])
scale = float(tgt["scale"])
new_hw = tuple(int(v) for v in tgt["new_shape"])
ori_hw = tuple(int(v) for v in tgt["ori_shape"])
npix = new_hw[0] * new_hw[1]
print(f"test 图 image_id={img_id}   缩放 {scale:.4f}   有效区 {new_hw}")

gt_boxes_640 = tgt["boxes"].numpy()
gt_labels = tgt["labels"].numpy() - LABEL_OFFSET
print(f"GT 框 {len(gt_boxes_640)} 个（标准答案，来自 test_coco.json）")

with torch.no_grad():
    out = model([img_t.to(device)])[0]
keep = out["scores"] >= 0.5
pr_boxes_640 = out["boxes"][keep].cpu().numpy()
pr_labels = out["labels"][keep].cpu().numpy() - LABEL_OFFSET
pr_scores = out["scores"][keep].cpu().numpy()
print(f"检测器预测 {len(pr_boxes_640)} 个框（score>=0.5，它自己的猜测）")

# 匹配统计（IoU>=0.5 且类别一致）
def iou_matrix(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(br - tl, 0, None)
    inter = wh[..., 0] * wh[..., 1]
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + bb[None, :] - inter, 1e-9)

iou = iou_matrix(pr_boxes_640, gt_boxes_640)
hit_gt, hit_pr = set(), set()
for i in range(len(pr_boxes_640)):
    j = int(np.argmax(iou[i])) if len(gt_boxes_640) else -1
    if j >= 0 and iou[i, j] >= 0.5 and pr_labels[i] == gt_labels[j] and j not in hit_gt:
        hit_gt.add(j); hit_pr.add(i)
print(f"\n匹配结果（IoU>=0.5 且类别一致）：")
print(f"  命中         {len(hit_gt)}")
print(f"  漏检(有GT没检出) {len(gt_boxes_640) - len(hit_gt)}")
print(f"  误检(有框没GT)   {len(pr_boxes_640) - len(hit_pr)}")

# 还原到原图坐标来画（按原图尺寸显示更自然）
gt_ori = restore_boxes(torch.from_numpy(gt_boxes_640), scale, new_hw, ori_hw)
pr_ori = restore_boxes(torch.from_numpy(pr_boxes_640), scale, new_hw, ori_hw)
img_disp = Image.open(ROOT / "test" / "hazy_images" /
                      ds.base.images[idx]["file_name"]).convert("RGB")

fig, ax = plt.subplots(1, 2, figsize=(19, 6.5))
for a, boxes, labels, color, title in (
    (ax[0], gt_ori, gt_labels, GT_COLOR,
     f"标准答案（test_coco.json，{len(gt_ori)} 个框）\n检测器从未见过这张图"),
    (ax[1], pr_ori, pr_labels, PR_COLOR,
     f"检测器的猜测（{len(pr_ori)} 个框，score≥0.5）\n命中 {len(hit_gt)} / 漏检 "
     f"{len(gt_boxes_640) - len(hit_gt)} / 误检 {len(pr_boxes_640) - len(hit_pr)}"),
):
    a.imshow(img_disp)
    for (x1, y1, x2, y2), lb in zip(boxes, labels):
        a.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False,
                              edgecolor=color, lw=1.6))
        a.text(x1, max(y1 - 3, 8), CLASSES[lb], color=color, fontsize=7,
               bbox=dict(fc="black", alpha=0.5, pad=0.5, edgecolor="none"))
    a.set_title(title, fontsize=12)
    a.axis("off")
plt.tight_layout()
outp = Path(__file__).resolve().parents[1] / "w0_logs" / "detector_knows_where.png"
plt.savefig(outp, dpi=105, bbox_inches="tight")
print(f"\n已保存 {outp}")
