"""定量实验：ε 预测误差多大时，DDIM 采样才不出问题？

用一个"带已知误差的假模型"代替真模型：
    eps_pred = eps_true + σ · randn
然后跑 DDIM，看输出 PSNR 随 σ 的变化。

结论用于判断：当前 ε 参数化路线是否可行，还是必须改成直接预测 x0。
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
b = [ds[i] for i in range(4)]
hazy = torch.stack([x[0] for x in b]).to(dev)
clean = torch.stack([x[1] for x in b]).to(dev)
x0_true = clean - hazy


def psnr(x, y):
    return 10 * np.log10(1.0 / max(((x - y) ** 2).mean().item(), 1e-12))


class NoisyOracle:
    """eps 预测 = 真值 + 指定强度的噪声。"""

    def __init__(self, x0, sigma: float, seed: int = 0):
        self.x0, self.sigma, self.seed = x0, sigma, seed

    def __call__(self, x, t, hazy_, t_hat=None):
        ac = diff.ac[t].view(-1, 1, 1, 1)
        eps = (x - torch.sqrt(ac) * self.x0) / torch.sqrt(1 - ac)
        if self.sigma > 0:
            g = torch.Generator(device=x.device).manual_seed(self.seed)
            eps = eps + self.sigma * torch.randn(eps.shape, device=x.device,
                                                 generator=g)
        return eps, None

    def transmission(self, *_):
        return None


p_in = psnr(hazy, clean)
print(f"输入 PSNR = {p_in:.2f} dB   x0 真实 std = {float(x0_true.std()):.4f}")
print()
print(f"{'eps误差σ':>10} " + "".join(f"{f'{s}步':>12}" for s in (8, 20, 50, 200)))
print("-" * 64)
for sigma in (0.0, 0.01, 0.02, 0.04, 0.06, 0.08, 0.12):
    row = f"{sigma:>10.3f} "
    for steps in (8, 20, 50, 200):
        out = diff.ddim_sample(NoisyOracle(x0_true, sigma), hazy,
                               steps=steps, return_trans=False)
        row += f"{psnr(out.clamp(0, 1), clean):>12.1f}"
    print(row)

print()
print("判读：")
print("  · 输出 PSNR > 输入 PSNR → 该误差下采样仍能改善图像")
print("  · 当前模型实测 eps mse = 0.0065 → σ ≈ 0.081")
