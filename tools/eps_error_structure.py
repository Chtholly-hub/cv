"""直接测量真实模型 ε 预测的误差结构：偏差 / 方差 / 相关性。

关键问题：训练 mse=0.0065（σ≈0.081），而 ε 误差预算实验表明 σ=0.08 时
DDIM 应给出 62 dB。实际却只有 6 dB。差别只可能在误差的【结构】上。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

_HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_HERE))

from data.hazydet import HazyDetPairs  # noqa: E402
from restore.model import DehazeModel, Diffusion  # noqa: E402
from restore.train import PairedCrop  # noqa: E402

ck_path = sorted((_HERE / "runs" / "diff_256px_b64").glob("epoch*.pth"))[-1]
ck = torch.load(ck_path, map_location="cpu", weights_only=False)
a = ck.get("args", {}) or {}
dev = "cuda"
model = DehazeModel(base=int(a.get("base", 64)),
                    trans_base=int(a.get("trans_base", 32)),
                    use_trans=bool(ck.get("use_trans", True))).to(dev).eval()
model.load_state_dict(ck["model"])
diff = Diffusion(T=1000, device=dev)

ds = PairedCrop(HazyDetPairs("train", load_clean=True, hflip_prob=0.0),
                crop=256, use_trans=False, hflip=False)
b = [ds[i] for i in range(8)]
hazy = torch.stack([x[0] for x in b]).to(dev)
clean = torch.stack([x[1] for x in b]).to(dev)
x0 = clean - hazy

print(f"检查点 {ck_path.name}")
print(f"x0 std = {float(x0.std()):.4f}   范围 [{float(x0.min()):.3f}, {float(x0.max()):.3f}]")
print()
print(f"{'t':>5} {'真eps std':>10} {'预eps std':>10} {'偏差mean':>10} "
      f"{'误差std':>9} {'相关系数':>9} {'x0误差/std':>11}")
print("-" * 72)
with torch.no_grad():
    for tv in (0, 50, 200, 400, 570, 713, 856, 999):
        t = torch.full((len(b),), tv, device=dev, dtype=torch.long)
        x_t, eps_true = diff.q_sample(x0, t, noise=torch.randn_like(x0))
        eps_pred, _ = model(x_t, t, hazy)

        err = eps_pred - eps_true
        bias = err.mean().item()
        err_std = err.std().item()
        # 相关系数
        ep = eps_pred.flatten() - eps_pred.mean()
        et = eps_true.flatten() - eps_true.mean()
        corr = (ep @ et / (ep.norm() * et.norm() + 1e-12)).item()

        ac = diff.ac[tv]
        x0_pred = (x_t - torch.sqrt(1 - ac) * eps_pred) / torch.sqrt(ac)
        x0_err = (x0_pred - x0).abs().mean().item() / float(x0.abs().mean())

        print(f"{tv:>5} {float(eps_true.std()):>10.3f} {float(eps_pred.std()):>10.3f} "
              f"{bias:>10.4f} {err_std:>9.4f} {corr:>9.4f} {x0_err:>11.2f}")

print()
print("说明：")
print("  · 相关系数接近 1 → 预测抓住了真实噪声")
print("  · 误差 std 与 sqrt(训练mse) 对比：训练报 0.0065 → sqrt = 0.081")
print("  · x0误差/std > 1 表示残差反推比残差本身还大")
