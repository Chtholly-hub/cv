"""验证 pipeline 的确定性、默认步数、cudnn.benchmark，以及 app 默认值。"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

_HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_HERE))

from data.hazydet import ROOT  # noqa: E402
from system.pipeline import DehazeDetectPipeline, default_ckpts  # noqa: E402

deh, det = default_ckpts()
print("=" * 66)
print("① 默认参数")
print("=" * 66)
p = DehazeDetectPipeline(dehaze_ckpt=deh, det_ckpt=det)
print(f"  steps           = {p.steps}  {'✅' if p.steps == 4 else '❌ 应为 4'}")
print(f"  seed            = {p.seed}")
print(f"  dehaze_loaded   = {p.dehaze_loaded}")
print(f"  pred_type       = {p.diff.pred_type}")
print(f"  cudnn.benchmark = {torch.backends.cudnn.benchmark}  "
      f"{'✅' if torch.backends.cudnn.benchmark else '❌'}")

img = Image.open(ROOT / "test" / "hazy_images" / "011297.jpg").convert("RGB")

print()
print("=" * 66)
print("② 确定性：同一张图连续跑 3 次")
print("=" * 66)
outs = []
for k in range(3):
    r = p.run(img, mode="restored")
    a = np.asarray(r["restored"], dtype=np.int16)
    outs.append(a)
    print(f"  第 {k+1} 次  boxes={len(r['boxes']):>3}  "
          f"restore={r['restore_ms']:>6.0f}ms")
d01 = np.abs(outs[0] - outs[1]).max()
d02 = np.abs(outs[0] - outs[2]).max()
print(f"  最大像素差  第1 vs 第2 = {d01}   第1 vs 第3 = {d02}")
print(f"  {'✅ 完全确定' if d01 == 0 and d02 == 0 else '❌ 仍不确定'}")

print()
print("=" * 66)
print("③ 关掉 seed 后应恢复随机性")
print("=" * 66)
p2 = DehazeDetectPipeline(dehaze_ckpt=deh, det_ckpt=det, seed=None)
a = np.asarray(p2.run(img, mode="restored")["restored"], dtype=np.int16)
b = np.asarray(p2.run(img, mode="restored")["restored"], dtype=np.int16)
d = np.abs(a - b).max()
print(f"  seed=None 时两次最大像素差 = {d}  "
      f"{'✅ 有随机性（符合预期）' if d > 0 else '🔶 无差异'}")

print()
print("=" * 66)
print("④ cudnn.benchmark 的首调用开销（前 3 次 vs 后 3 次）")
print("=" * 66)
times = []
for k in range(6):
    t0 = time.time()
    p.run(img, mode="restored")
    times.append((time.time() - t0) * 1000)
print(f"  {['%.0f' % t for t in times]}")
print(f"  首次 {times[0]:.0f} ms → 稳定后 {np.mean(times[-3:]):.0f} ms")
