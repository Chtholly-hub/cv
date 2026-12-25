"""诊断：模型的 ε 预测到底准不准？

训练 loss 说 mse≈0.007（很好），但推理结果比输入还差。
本脚本直接取真实训练样本，构造已知 x_t 与真噪声，检查：
  1) 单步 ε 预测误差
  2) 由 ε 反推的 x0（残差）误差
  3) 由 x0 还原的清晰图 PSNR

若这里都很好而采样结果很差 → 问题在采样器；
若这里就不好 → 问题在训练/权重。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

_HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_HERE))

from data.hazydet import ROOT, HazyDetPairs  # noqa: E402
from restore.model import DehazeModel, Diffusion  # noqa: E402
from restore.train import PairedCrop, load_beta  # noqa: E402

CKS = sorted((_HERE / "runs" / "diff_256px_b64").glob("epoch*.pth"))
if not CKS:
    raise SystemExit("没有检查点")
ck_path = CKS[-1]
ck = torch.load(ck_path, map_location="cpu", weights_only=False)
a = ck.get("args", {}) or {}
print(f"检查点 {ck_path.name}  epoch={ck.get('epoch')}")
print(f"  训练参数: crop={a.get('crop')} batch={a.get('batch_size')} "
      f"base={a.get('base')} use_trans={ck.get('use_trans', a.get('use_trans'))} "
      f"amp={a.get('amp')} lr={a.get('lr')} trans_lr_mult={a.get('trans_lr_mult')}")

dev = "cuda" if torch.cuda.is_available() else "cpu"
model = DehazeModel(base=int(a.get("base", 64)),
                    trans_base=int(a.get("trans_base", 32)),
                    use_trans=bool(ck.get("use_trans", True))).to(dev).eval()
model.load_state_dict(ck["model"])
diff = Diffusion(T=1000, device=dev)

base = HazyDetPairs("train", load_clean=True, load_depth=False, hflip_prob=0.0)
ds = PairedCrop(base, crop=int(a.get("crop", 256)), use_trans=False, hflip=False)
batch = [ds[i] for i in range(4)]
hazy = torch.stack([b[0] for b in batch]).to(dev)
clean = torch.stack([b[1] for b in batch]).to(dev)
x0 = clean - hazy
print(f"\n批次 {tuple(hazy.shape)}  残差 x0 范围 [{x0.min():.3f}, {x0.max():.3f}] "
      f"均值 {x0.mean():.4f}  标准差 {x0.std():.4f}")

print(f"\n{'t':>5} {'eps_err(MAE)':>14} {'eps mse':>10} "
      f"{'x0_err(MAE)':>13} {'PSNR(还原)':>12} {'PSNR(输入)':>12}")
print("-" * 72)
with torch.no_grad():
    for t_val in (50, 200, 400, 600, 800, 950):
        t = torch.full((len(batch),), t_val, device=dev, dtype=torch.long)
        x_t, noise = diff.q_sample(x0, t, noise=torch.randn_like(x0))
        eps_pred, _ = model(x_t, t, hazy)

        eps_err = (eps_pred - noise).abs().mean().item()
        eps_mse = ((eps_pred - noise) ** 2).mean().item()

        ac = diff.ac[t_val]
        x0_pred = (x_t - torch.sqrt(1 - ac) * eps_pred) / torch.sqrt(ac)
        x0_err = (x0_pred - x0).abs().mean().item()

        clean_pred = (hazy + x0_pred).clamp(0, 1)
        mse_p = ((clean_pred - clean) ** 2).mean().item()
        mse_i = ((hazy - clean) ** 2).mean().item()
        psnr_p = 10 * np.log10(1.0 / max(mse_p, 1e-12))
        psnr_i = 10 * np.log10(1.0 / max(mse_i, 1e-12))

        print(f"{t_val:>5} {eps_err:>14.4f} {eps_mse:>10.5f} "
              f"{x0_err:>13.4f} {psnr_p:>12.2f} {psnr_i:>12.2f}")

print()
print("解读：")
print("  · PSNR(还原) 明显高于 PSNR(输入) → 单步反推是有效的，问题在采样链")
print("  · 两者相近或更低 → 模型本身没学到（问题在训练）")
