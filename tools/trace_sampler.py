"""给 DDIM 采样器加探针：逐步打印隐含 x0 的 PSNR，定位偏差从哪一步开始。"""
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
dev = "cuda" if torch.cuda.is_available() else "cpu"
model = DehazeModel(base=int(a.get("base", 64)),
                    trans_base=int(a.get("trans_base", 32)),
                    use_trans=bool(ck.get("use_trans", True))).to(dev).eval()
model.load_state_dict(ck["model"])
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


print(f"检查点 {ck_path.name}")
print(f"输入 PSNR = {psnr(hazy, clean):.2f} dB\n")

steps = 8
ts = torch.linspace(diff.T - 1, 0, steps, device=dev).long()
b, _, h, w = hazy.shape
t_hat = model.transmission(hazy)
x = torch.randn(b, 3, h, w, device=dev)

print(f"{'i':>3} {'t':>5} {'ac':>10} {'eps_std':>9} {'x0_std':>9} "
      f"{'x0_MAE':>9} {'PSNR(hazy+x0)':>14} {'x_std':>8}")
print("-" * 74)
with torch.no_grad():
    for i in range(len(ts)):
        t = ts[i].expand(b)
        eps, _ = model(x, t, hazy, t_hat=t_hat)
        ac_t = diff.ac[ts[i]]
        ac_prev = (diff.ac[ts[i + 1]] if i + 1 < len(ts)
                   else torch.ones((), device=dev))
        x0 = (x - torch.sqrt(1 - ac_t) * eps) / torch.sqrt(ac_t)

        cand = (hazy + x0).clamp(0, 1)
        print(f"{i:>3} {int(ts[i]):>5} {float(ac_t):>10.2e} "
              f"{float(eps.std()):>9.3f} {float(x0.std()):>9.3f} "
              f"{float((x0 - x0_true).abs().mean()):>9.3f} "
              f"{psnr(cand, clean):>14.2f} {float(x.std()):>8.3f}")

        if i + 1 == len(ts):
            x = x0
            break
        dir_xt = torch.sqrt(torch.clamp(1 - ac_prev, min=0)) * eps
        x = torch.sqrt(ac_prev) * x0 + dir_xt

print()
final_psnr = psnr((hazy + x).clamp(0, 1), clean)
print(f"最终输出 PSNR = {final_psnr:.2f} dB")
print(f"最终输出范围 [{float(x.min()):.3f}, {float(x.max()):.3f}]  "
      f"std {float(x.std()):.3f}")
print(f"真实残差范围 [{float(x0_true.min()):.3f}, {float(x0_true.max()):.3f}]  "
      f"std {float(x0_true.std()):.3f}")
