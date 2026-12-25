"""验证 cfg_drop 修复：透射率网络必须始终看到真实雾图。

用 forward hook 记录 trans_net 实际收到的输入，在 cfg_drop=1.0（全丢）下检查
它是否仍等于真实雾图，而不是被置零。
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from restore.model import DehazeModel, Diffusion  # noqa: E402

torch.manual_seed(0)
B, H, W = 4, 64, 64
hazy = torch.rand(B, 3, H, W)
clean = torch.rand(B, 3, H, W) * 0.5 + 0.25
t_gt = torch.rand(B, 1, H, W) * 0.8 + 0.1

model = DehazeModel(base=16, trans_base=8, use_trans=True)
diff = Diffusion(T=1000, device="cpu")

captured = []


def hook(module, inp, out):
    captured.append(inp[0].detach().clone())


h = model.trans_net.register_forward_hook(hook)

print("=" * 70)
print("验证：cfg_drop=1.0（丢弃全部条件）时，透射率网络的输入")
print("=" * 70)

captured.clear()
loss, parts = diff.training_loss(model, hazy, clean, t_gt=t_gt, cfg_drop=1.0)
inp = captured[-1]
print(f"  记录到 {len(captured)} 次 trans_net 调用")
print(f"  输入是否等于真实雾图: {torch.allclose(inp, hazy)}")
print(f"  输入的最大值: {float(inp.max()):.4f}   均值: {float(inp.mean()):.4f}")
print(f"  真实雾图最大值: {float(hazy.max()):.4f}   均值: {float(hazy.mean()):.4f}")

ok1 = torch.allclose(inp, hazy)
print(f"  {'✅ 通过' if ok1 else '❌ 失败：透射率网络收到了被污染/置零的输入'}")

print()
print("=" * 70)
print("验证：UNet 的条件确实被丢弃了（cfg_drop 仍然生效）")
print("=" * 70)
cond_seen = []


def hook_unet(module, inp, out):
    cond_seen.append(inp[2].detach().clone())   # (x_t, t, cond)


hu = model.unet.register_forward_hook(hook_unet)
cond_seen.clear()
diff.training_loss(model, hazy, clean, t_gt=t_gt, cfg_drop=1.0)
c = cond_seen[-1]
n_zero = int((c.abs().sum(dim=(1, 2, 3)) == 0).sum())
print(f"  UNet 收到的条件: {tuple(c.shape)}")
print(f"  其中被完全置零的样本数: {n_zero} / {B}")
ok2 = n_zero == B
print(f"  {'✅ 通过：条件丢弃仍生效' if ok2 else '❌ 失败：条件没有被丢弃'}")

print()
print("=" * 70)
print("对照：cfg_drop=0.0 时不应有任何丢弃")
print("=" * 70)
cond_seen.clear()
captured.clear()
diff.training_loss(model, hazy, clean, t_gt=t_gt, cfg_drop=0.0)
c = cond_seen[-1]
n_zero = int((c.abs().sum(dim=(1, 2, 3)) == 0).sum())
print(f"  被置零的样本数: {n_zero} / {B}")
print(f"  trans_net 输入等于真实雾图: {torch.allclose(captured[-1], hazy)}")
ok3 = n_zero == 0 and torch.allclose(captured[-1], hazy)
print(f"  {'✅ 通过' if ok3 else '❌ 失败'}")

h.remove()
hu.remove()

print()
print("=" * 70)
print("反向传播是否正常")
print("=" * 70)
loss, parts = diff.training_loss(model, hazy, clean, t_gt=t_gt, cfg_drop=0.5)
loss.backward()
g_trans = max((float(p.grad.norm()) for p in model.trans_net.parameters()
               if p.grad is not None), default=0.0)
g_unet = max((float(p.grad.norm()) for p in model.unet.parameters()
              if p.grad is not None), default=0.0)
print(f"  损失 {parts}")
print(f"  透射率分支最大梯度范数 {g_trans:.4f}")
print(f"  UNet 最大梯度范数      {g_unet:.4f}")
ok4 = g_trans > 0 and g_unet > 0
print(f"  {'✅ 两个分支都有梯度' if ok4 else '❌ 有分支无梯度'}")

print()
print("=" * 70)
print(f"结论: {'✅ 全部通过' if all([ok1, ok2, ok3, ok4]) else '❌ 存在问题'}")
print("=" * 70)
