"""过拟合验证：整条扩散训练链路是否真的能学。

只取少量真实样本反复训，若 loss 迅速降到接近 0，说明：
  残差目标定义正确、条件注入正确、梯度通畅、AMP 无副作用。
若 loss 卡住不降，说明链路里有 bug。

用法：
    python tools/test_overfit.py                # 默认 8 个样本、200 步
    python tools/test_overfit.py --steps 400
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.hazydet import HazyDetPairs  # noqa: E402
from restore.model import DehazeModel, Diffusion  # noqa: E402
from restore.train import PairedCrop, load_beta  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--n", type=int, default=8, help="样本数")
    ap.add_argument("--crop", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--base", type=int, default=32)
    ap.add_argument("--trans-base", type=int, default=32)
    ap.add_argument("--trans-lr-mult", type=float, default=5.0)
    ap.add_argument("--no-amp", action="store_true")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={dev}  样本 {args.n}  crop {args.crop}  步数 {args.steps}")
    torch.manual_seed(0)

    base = HazyDetPairs("train", load_clean=True, load_depth=True, hflip_prob=0.0)
    ds = PairedCrop(base, crop=args.crop, use_trans=True,
                    beta_map=load_beta(), hflip=False)
    batch = [ds[i] for i in range(args.n)]
    hazy = torch.stack([b[0] for b in batch]).to(dev)
    clean = torch.stack([b[1] for b in batch]).to(dev)
    t_gt = torch.stack([b[2] for b in batch]).to(dev)
    print(f"批次 {tuple(hazy.shape)}  t_gt 范围 [{t_gt.min():.3f}, {t_gt.max():.3f}]")

    model = DehazeModel(base=args.base, trans_base=args.trans_base).to(dev)
    diff = Diffusion(T=1000, device=dev)
    # 与 restore/train.py 一致：透射率分支单独用更高的学习率
    trans_params = list(model.trans_net.parameters())
    unet_params = [p for n, p in model.named_parameters()
                   if not n.startswith("trans_net.")]
    opt = torch.optim.AdamW([{"params": unet_params, "lr": args.lr},
                             {"params": trans_params,
                              "lr": args.lr * args.trans_lr_mult}])
    amp = not args.no_amp and dev == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    print(f"AMP={amp}   unet lr={args.lr:.1e}   "
          f"trans lr={args.lr * args.trans_lr_mult:.1e}")

    hist = []
    t0 = time.time()
    for step in range(1, args.steps + 1):
        model.train()
        with torch.amp.autocast("cuda", enabled=amp):
            loss, parts = diff.training_loss(model, hazy, clean, t_gt=t_gt,
                                             cfg_drop=0.0)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        hist.append(parts)
        if step % max(1, args.steps // 10) == 0 or step == 1:
            print(f"  step {step:>4}  mse={parts['mse']:.5f}  "
                  f"trans={parts.get('trans', float('nan')):.5f}  "
                  f"total={parts['total']:.5f}", flush=True)

    mse0 = hist[0]["mse"]
    mse1 = min(h["mse"] for h in hist[-10:])
    tr0 = hist[0].get("trans")
    tr1 = min(h.get("trans", 9) for h in hist[-10:])
    print(f"\n耗时 {time.time() - t0:.1f}s")
    print(f"  mse   {mse0:.5f} → {mse1:.5f}   降幅 {(1 - mse1 / mse0) * 100:.1f}%")
    print(f"  trans {tr0:.5f} → {tr1:.5f}   降幅 {(1 - tr1 / tr0) * 100:.1f}%")

    # 阈值说明：扩散分支能轻易记住少量样本（mse 应降到 1% 以下）；
    # 透射率分支解的是病态逆问题，收敛慢得多，只要显著下降即视为链路正常。
    ok_mse = mse1 < 0.02 * mse0
    ok_tr = tr1 < 0.65 * tr0
    print()
    print("=" * 66)
    print(f"  扩散分支  mse 剩余 {mse1 / mse0 * 100:.2f}%   "
          f"（要求 < 2%）  {'✅' if ok_mse else '❌'}")
    print(f"  透射率分支 trans 剩余 {tr1 / tr0 * 100:.1f}%  "
          f"（要求 < 65%） {'✅' if ok_tr else '❌'}")
    if ok_mse and ok_tr:
        print("\n  ✅ 过拟合通过：残差目标、条件注入、梯度、AMP 均正常")
    else:
        print("\n  ❌ 过拟合失败，训练链路可能存在问题")
    print("=" * 66)


if __name__ == "__main__":
    main()
