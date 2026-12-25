"""用训练集（有深度图）核对透射率预测的准确度。

t_gt = exp(−β·d)，其中 d 由官方深度图给出、β 由本课题反解得到。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

_HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_HERE))

from data.hazydet import HazyDetPairs  # noqa: E402
from restore.model import DehazeModel  # noqa: E402
from restore.train import PairedCrop  # noqa: E402

ck_path = _HERE / "runs" / "diff_256px_b64_x0" / "last.pth"
ck = torch.load(ck_path, map_location="cpu", weights_only=False)
a = ck.get("args", {}) or {}
dev = "cuda"
m = DehazeModel(base=int(a.get("base", 64)),
                trans_base=int(a.get("trans_base", 32)),
                use_trans=True).to(dev).eval()
m.load_state_dict(ck["model"])

ds = PairedCrop(HazyDetPairs("train", load_clean=True, load_depth=True,
                             hflip_prob=0.0),
                crop=256, use_trans=True, hflip=False)
items = [ds[i] for i in range(16)]
hazy = torch.stack([x[0] for x in items]).to(dev)
t_gt = torch.stack([x[2] for x in items]).to(dev)

with torch.no_grad():
    t_pred = m.transmission(hazy)

tp = t_pred.cpu().numpy()
tg = t_gt.cpu().numpy()

mae = np.abs(tp - tg)
print(f"检查点 {ck_path.parent.name}/last.pth   样本 16")
print()
print("真值 t（由深度 + β 导出）：")
print(f"  均值 {tg.mean():.4f}  std {tg.std():.4f}  范围 [{tg.min():.4f}, {tg.max():.4f}]")
print("预测 t̂：")
print(f"  均值 {tp.mean():.4f}  std {tp.std():.4f}  范围 [{tp.min():.4f}, {tp.max():.4f}]")
print()
print(f"MAE          {mae.mean():.4f}")
print(f"RMSE         {np.sqrt(((tp - tg) ** 2).mean()):.4f}")
corr = np.corrcoef(tp.ravel(), tg.ravel())[0, 1]
print(f"相关系数      {corr:.4f}")
print(f"Bias（预测−真值）{ (tp - tg).mean():+.4f}")

print()
print("分位数对比（看是否系统性偏移）：")
print(f"{'分位':>6}{'t_gt':>10}{'t_pred':>10}{'差':>10}")
for q in (1, 5, 25, 50, 75, 95, 99):
    a_, b_ = np.percentile(tg, q), np.percentile(tp, q)
    print(f"{q:>6}{a_:>10.4f}{b_:>10.4f}{b_ - a_:>+10.4f}")

print()
print("按真值区间分组（预测是否跟随）：")
print(f"{'t_gt 区间':<16}{'样本占比':>10}{'t_pred 均值':>13}{'绝对误差':>10}")
for lo, hi in ((0, .2), (.2, .4), (.4, .6), (.6, .8), (.8, 1.01)):
    mask = (tg >= lo) & (tg < hi)
    if mask.sum() == 0:
        continue
    print(f"[{lo:.1f}, {hi:.1f}){'':<7}{mask.mean() * 100:>9.1f}%"
          f"{tp[mask].mean():>13.4f}{np.abs(tp[mask] - tg[mask]).mean():>10.4f}")

print()
print("判读：")
print("  · 相关系数 > 0.7 → 预测抓住了透射率的空间结构（可作置信度图）")
print("  · 分组均值单调下降 → 预测随雾浓度单调变化")
print("  · Bias 绝对值小 → 无系统性偏移")
