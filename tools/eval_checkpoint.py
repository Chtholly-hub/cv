"""在测试集上实测当前检查点的复原质量（不同采样步数）。

与训练 crop 不同，这里走完整 pipeline：640 缩放 + 方形填充 + DDIM + 裁剪还原。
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
from system.pipeline import DehazeDetectPipeline  # noqa: E402

RUN = _HERE / "runs" / "diff_256px_b64_x0"
cks = sorted(RUN.glob("epoch*.pth"))
if not cks:
    raise SystemExit("无检查点")
ckp = cks[-1]
det = _HERE / "runs" / "frcnn_r50_clean" / "last.pth"

# 取 12 张测试图（等间隔），覆盖不同场景
ds = HazyDetPairs("test", load_clean=False)
idxs = np.linspace(0, len(ds) - 1, 12).astype(int)
items = []
for i in idxs:
    s = ds[int(i)]
    name = s["meta"]["file_name"]
    hazy = Image.open(ROOT / "test" / "hazy_images" / name).convert("RGB")
    clean = Image.open(ROOT / "test" / "images" / name).convert("RGB")
    items.append((name, hazy, clean))

print(f"检查点 {ckp.name}")
print(f"测试图 {len(items)} 张（等间隔取自 HazyDet test）\n")


def psnr(a, b):
    m = ((np.asarray(a, dtype=np.float32) - np.asarray(b, dtype=np.float32)) ** 2).mean()
    return 10 * np.log10(255.0 ** 2 / max(m, 1e-12))


print(f"{'步数':>5} {'平均PSNR':>10} {'雾图PSNR':>10} {'提升':>8} "
      f"{'单张耗时':>10} {'检出框':>8}")
print("-" * 60)
base_psnr = None
for steps in (2, 4, 8, 15, 30):
    pipe = DehazeDetectPipeline(dehaze_ckpt=ckp, det_ckpt=det, steps=steps)
    ps, pin, nb, ms = [], [], 0, []
    for name, hazy, clean in items:
        r = pipe.run(hazy, mode="restored")
        size = r["restored"].size
        ps.append(psnr(r["restored"], clean.resize(size)))
        pin.append(psnr(hazy.resize(size), clean.resize(size)))
        nb += len(r["boxes"])
        ms.append(r["total_ms"])
    m_p, m_i = float(np.mean(ps)), float(np.mean(pin))
    if base_psnr is None:
        base_psnr = m_i
    print(f"{steps:>5} {m_p:>10.2f} {m_i:>10.2f} {m_p - m_i:>+8.2f} "
          f"{np.mean(ms):>9.0f}ms {nb:>8}")
print()
print(f"参照：官方基准 RIDCP 的 PSNR = 16.15 dB（其 mAP 最高）")
print(f"      官方基准 C2PNet 的 PSNR = 21.31 dB（PSNR 最高）")
