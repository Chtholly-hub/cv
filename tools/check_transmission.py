"""核对透射率预测：t_pred 与 t_gt 的对比图 + 定量误差。

透射率分支是本课题的差异化设计之一（既作条件通道又作置信度图），
必须验证它预测的 t 是否真的与物理量（深度导出的 t）一致。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

_HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_HERE))

from data.hazydet import ROOT, HazyDetPairs  # noqa: E402
from system.pipeline import DehazeDetectPipeline, default_ckpts  # noqa: E402

OUT = _HERE / "w0_logs"
deh, det = default_ckpts()
pipe = DehazeDetectPipeline(dehaze_ckpt=deh, det_ckpt=det, steps=4)

ds = HazyDetPairs("test", load_clean=False)
idxs = np.linspace(0, len(ds) - 1, 4).astype(int)

rows = []
print(f"{'图像':<14}{'t_pred范围':>20}{'t_pred均值':>12}{'t_gt均值':>12}{'MAE':>8}")
print("-" * 68)
for i in idxs:
    s = ds[int(i)]
    name = s["meta"]["file_name"]
    hazy = Image.open(ROOT / "test" / "hazy_images" / name).convert("RGB")
    r = pipe.run(hazy, mode="restored")
    t_pred = np.asarray(r["transmission"], dtype=np.float32)
    t_gt = r.get("t_gt")

    if t_gt is not None:
        t_gt = np.asarray(t_gt, dtype=np.float32)
        mae = float(np.abs(t_pred - t_gt).mean())
    else:
        mae = float("nan")

    print(f"{name:<14}[{t_pred.min():>7.3f},{t_pred.max():>7.3f}]"
          f"{t_pred.mean():>12.3f}"
          f"{(t_gt.mean() if t_gt is not None else float('nan')):>12.3f}"
          f"{mae:>8.3f}")

    # 可视化：雾图 | t 预测（热力图）| 复原图
    size = r["restored"].size
    hz = np.asarray(hazy.resize(size))
    rs = np.asarray(r["restored"])

    import cv2
    tp = cv2.resize(t_pred, size, interpolation=cv2.INTER_LINEAR)
    tp_u8 = (np.clip(tp, 0, 1) * 255).astype(np.uint8)
    heat = cv2.applyColorMap(tp_u8, cv2.COLORMAP_JET)[..., ::-1]

    if t_gt is not None:
        tg = cv2.resize(t_gt, size, interpolation=cv2.INTER_LINEAR)
        tg_heat = cv2.applyColorMap((np.clip(tg, 0, 1) * 255).astype(np.uint8),
                                    cv2.COLORMAP_JET)[..., ::-1]
        panels = [hz, tg_heat, heat, rs]
        titles = ["HAZY", "T_GT", "T_PRED", "RESTORED"]
    else:
        panels = [hz, heat, rs]
        titles = ["HAZY", "T_PRED", "RESTORED"]

    scaled = []
    for p, ttl in zip(panels, titles):
        p = cv2.resize(p, (420, int(420 * p.shape[0] / p.shape[1])))
        bar = np.zeros((34, p.shape[1], 3), dtype=np.uint8)
        cv2.putText(bar, ttl, (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (255, 255, 255), 2, cv2.LINE_AA)
        scaled.append(np.vstack([bar, p]))
    rows.append(np.hstack(scaled))

if rows:
    gap = np.full((12, rows[0].shape[1], 3), 25, dtype=np.uint8)
    fig = rows[0]
    for r_ in rows[1:]:
        fig = np.vstack([fig, gap, r_])
    p = OUT / "transmission_check.png"
    Image.fromarray(fig).save(p)
    print(f"\n已保存 {p}  {fig.shape[1]}x{fig.shape[0]}")
