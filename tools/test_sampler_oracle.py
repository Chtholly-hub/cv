"""用「完美模型」验证 DDIM 采样器实现是否正确。

完美模型：给定 (x_t, t) 直接返回能精确还原 x0 的噪声：
    eps = (x_t - sqrt(ac_t) * x0_true) / sqrt(1 - ac_t)

若采样器正确，输出必须 ≈ clean（PSNR 很高）。
若输出仍差，则采样器有 bug。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

_HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_HERE))

from data.hazydet import HazyDetPairs  # noqa: E402
from restore.model import Diffusion  # noqa: E402
from restore.train import PairedCrop  # noqa: E402

dev = "cuda" if torch.cuda.is_available() else "cpu"
diff = Diffusion(T=1000, device=dev)

ds = PairedCrop(HazyDetPairs("train", load_clean=True, hflip_prob=0.0),
                crop=256, use_trans=False, hflip=False)
batch = [ds[i] for i in range(2)]
hazy = torch.stack([b[0] for b in batch]).to(dev)
clean = torch.stack([b[1] for b in batch]).to(dev)
x0_true = clean - hazy


def psnr(x, y):
    m = ((x - y) ** 2).mean().item()
    return 10 * np.log10(1.0 / max(m, 1e-12))


class Oracle:
    """返回"能精确还原 x0_true"的噪声。"""
    def __init__(self, x0):
        self.x0 = x0

    def __call__(self, x, t, hazy_, t_hat=None):
        ac = diff.ac[t].view(-1, 1, 1, 1)
        eps = (x - torch.sqrt(ac) * self.x0) / torch.sqrt(1 - ac)
        return eps, None

    def transmission(self, *_):
        return None


print("=" * 66)
print("用完美模型测试 DDIM 采样器")
print("=" * 66)
print(f"输入 PSNR = {psnr(hazy, clean):.2f} dB")
print(f"完美 x0 直接加回 → PSNR = {psnr((hazy + x0_true).clamp(0, 1), clean):.2f} dB\n")

print(f"{'步数':>6} {'输出 PSNR':>12} {'残差 std':>10} "
      f"{'真实 std':>10} {'判定':>8}")
print("-" * 54)
for steps in (2, 4, 8, 15, 50, 200):
    out = diff.ddim_sample(Oracle(x0_true), hazy, steps=steps, return_trans=False)
    p = psnr(out.clamp(0, 1), clean)
    res = (out - hazy)
    ok = "✅" if p > 60 else ("🔶" if p > 35 else "❌")
    print(f"{steps:>6} {p:>12.2f} {float(res.std()):>10.4f} "
          f"{float(x0_true.std()):>10.4f} {ok:>8}")

print()
print("判定标准：完美模型下输出应无限接近 clean（PSNR > 60 dB）")
print("  · 全部 ✅ → 采样器正确，之前的问题出在模型精度")
print("  · 有 ❌ → 采样器实现有 bug")
