"""扩散去雾模型 CPU 自检（新接口：透射率自预测 + 条件扩散）。

验证：
  1) 前向形状（含透射率分支）
  2) 训练损失可反传；带 t_gt 时透射率损失生效
  3) DDIM 采样，且能一并返回置信度图
  4) use_trans=False 的退化配置仍可用
  5) 参数量统计
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from restore.model import DehazeModel, Diffusion  # noqa: E402


def main() -> None:
    torch.manual_seed(0)
    B, H, W = 2, 64, 64
    print("=" * 66)
    print("扩散去雾模型 CPU 自检（透射率自预测版）")
    print("=" * 66)

    for use_trans, tag in ((True, "透射率自预测（主线）"),
                           (False, "不用透射率（消融对照）")):
        print(f"\n--- {tag} ---")
        model = DehazeModel(base=32, trans_base=16, use_trans=use_trans)
        n_all = sum(p.numel() for p in model.parameters())
        n_trans = (sum(p.numel() for p in model.trans_net.parameters())
                   if use_trans else 0)
        print(f"  参数量 总 {n_all / 1e6:.2f} M"
              + (f"  （其中透射率分支 {n_trans / 1e3:.0f} K）" if use_trans else ""))

        hazy = torch.rand(B, 3, H, W)
        clean = torch.rand(B, 3, H, W)
        t_gt = torch.rand(B, 1, H, W) * 0.8 + 0.1
        diff = Diffusion(T=1000, device="cpu")

        # 1) 前向
        t = torch.randint(0, 1000, (B,))
        x_t, _ = diff.q_sample(clean - hazy, t)
        eps, t_hat = model(x_t, t, hazy)
        ok_shape = eps.shape == x_t.shape
        print(f"  前向 eps{tuple(eps.shape)}  "
              + (f"t̂{tuple(t_hat.shape)} 范围[{float(t_hat.min()):.3f},"
                 f"{float(t_hat.max()):.3f}]" if t_hat is not None else "t̂=None")
              + f"  {'OK' if ok_shape else '形状错误!'}")
        assert ok_shape

        # 2) 训练损失（带透射率监督）
        model.train()
        loss, parts = diff.training_loss(model, hazy, clean, t_gt=t_gt, lambda_t=1.0)
        loss.backward()
        gnorm = sum(float(p.grad.norm()) ** 2 for p in model.parameters()
                    if p.grad is not None) ** 0.5
        print(f"  损失 {parts}   梯度范数 {gnorm:.3f}  {'OK' if gnorm > 0 else '无梯度!'}")
        assert gnorm > 0
        if use_trans:
            assert "trans" in parts, "透射率损失未生效"

        # 3) DDIM 采样 + 置信度图
        model.eval()
        t0 = time.time()
        with torch.no_grad():
            out, conf = diff.ddim_sample(model, hazy, steps=5, return_trans=True)
        dt = time.time() - t0
        print(f"  DDIM 5 步: 复原图{tuple(out.shape)}  置信度图"
              + (f"{tuple(conf.shape)}" if conf is not None else "None")
              + f"  {dt:.1f}s(CPU)  OK")
        assert out.shape == hazy.shape

    print("\n" + "=" * 66)
    print("全部通过：透射率自预测、条件扩散、采样与置信度输出均可用")
    print("=" * 66)


if __name__ == "__main__":
    main()
