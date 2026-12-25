"""扩散去雾模型训练（像素空间残差扩散 + 透射率自预测）。

相对上一版的改动
  - 模型换成 DehazeModel：内部预测透射率 t̂，推理不再需要外部深度
  - 透射率分支用 t_gt = exp(−β·d) 监督，β 由 tools/estimate_beta.py 逐图反推
  - 深度仅用于构造监督目标，不作为输入

用法
    # 冒烟测试
    python restore/train.py --limit 64 --epochs 1 --crop 192 --batch-size 2

    # 正式训练
    python restore/train.py --epochs 60 --crop 320 --batch-size 8 --amp

    # 消融：不用透射率分支
    python restore/train.py --epochs 60 --no-trans
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.hazydet import HazyDetPairs  # noqa: E402
from restore.model import DehazeModel, Diffusion  # noqa: E402

OUT_ROOT = Path(__file__).resolve().parents[1] / "runs"
BETA_JSON = OUT_ROOT / "beta_estimate.json"


def load_beta(path: Path = BETA_JSON) -> dict[str, float]:
    if not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {k: float(v["beta"]) for k, v in raw.items()}


class PairedCrop(Dataset):
    """在已 resize 到 640 的配对图上随机裁剪；可选返回透射率监督目标 t_gt。

    t_gt = exp(−β·d)，其中 d 为绝对深度、β 由 clean/hazy/depth 反推得到。
    注意 β 与 d 存在尺度约定上的倒数耦合，但乘积 β·d（即 t）是确定的。
    """

    def __init__(self, base: HazyDetPairs, crop: int, use_trans: bool = False,
                 beta_map: dict[str, float] | None = None,
                 default_beta: float = 0.025, hflip: bool = True):
        self.base = base
        self.crop = crop
        self.use_trans = use_trans
        self.beta_map = beta_map or {}
        self.default_beta = default_beta
        self.hflip = hflip

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int):
        s = self.base[idx]
        hazy, clean = s["hazy"], s["clean"]
        if clean is None:
            raise RuntimeError("该划分没有干净图，不能用于训练")

        t_gt = None
        if self.use_trans:
            d = s["depth"]
            if d is not None:
                stem = Path(self.base.images[idx]["file_name"]).stem
                beta = self.beta_map.get(stem, self.default_beta)
                t_gt = torch.exp(-beta * d).clamp(0.0, 1.0)

        valid = s["valid"]
        c = self.crop
        H, W = hazy.shape[-2:]
        vh = int(valid[0].sum(dim=1).gt(0).sum().item())
        vw = int(valid[0].sum(dim=0).gt(0).sum().item())
        vh, vw = max(vh, c), max(vw, c)
        top = min(int(torch.randint(0, max(1, vh - c + 1), (1,)).item()), max(0, H - c))
        left = min(int(torch.randint(0, max(1, vw - c + 1), (1,)).item()), max(0, W - c))

        def cut(x):
            return None if x is None else x[:, top:top + c, left:left + c].contiguous()

        hazy, clean, t_gt = cut(hazy), cut(clean), cut(t_gt)
        if self.hflip and torch.rand(1).item() < 0.5:
            hazy, clean = hazy.flip(-1), clean.flip(-1)
            t_gt = None if t_gt is None else t_gt.flip(-1)
        return hazy, clean, t_gt


def collate(batch):
    h = torch.stack([b[0] for b in batch])
    c = torch.stack([b[1] for b in batch])
    if not all(b[2] is not None for b in batch):
        return h, c, None
    return h, c, torch.stack([b[2] for b in batch])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--crop", type=int, default=320)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--trans-lr-mult", type=float, default=5.0,
                    help="透射率分支的学习率倍数（它解病态逆问题，收敛更慢）")
    ap.add_argument("--base", type=int, default=64, help="UNet 基础通道数")
    ap.add_argument("--trans-base", type=int, default=32, help="透射率分支基础通道")
    ap.add_argument("--lambda-t", type=float, default=1.0, help="透射率损失权重")
    ap.add_argument("--no-trans", action="store_true", help="关闭透射率分支（消融）")
    ap.add_argument("--cfg-drop", type=float, default=0.1)
    ap.add_argument("--pred-type", choices=["eps", "x0"], default="x0",
                    help="网络预测目标：eps=噪声（常规，但在小残差任务上数值条件差）；"
                         "x0=直接预测残差（推荐，避免 √ᾱ 除法放大误差）")
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--log-interval", type=int, default=50)
    args = ap.parse_args()

    use_trans = not args.no_trans
    tag = f"diff_{args.crop}px_b{args.base}" + ("" if use_trans else "_notrans")
    out_dir = Path(args.out) if args.out else OUT_ROOT / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}  透射率分支={'开' if use_trans else '关'}  out={out_dir}",
          flush=True)
    if device.type == "cuda":
        free = torch.cuda.mem_get_info()[0] / 1024**3
        print(f"gpu={torch.cuda.get_device_name(0)}  当前空闲 {free:.1f} GB", flush=True)

    beta_map = load_beta() if use_trans else {}
    default_beta = 0.025
    if use_trans:
        if beta_map:
            import statistics
            default_beta = statistics.median(beta_map.values())
            print(f"已载入 {len(beta_map)} 张图的 β，中位 {default_beta:.4f}", flush=True)
        else:
            print("!! 未找到 beta_estimate.json，将全部使用默认 β —— "
                  "请先运行 tools/estimate_beta.py", flush=True)

    base_ds = HazyDetPairs("train", load_clean=True,
                           load_depth=use_trans, hflip_prob=0.0)
    if args.limit:
        base_ds.images = base_ds.images[:args.limit]
    ds = PairedCrop(base_ds, args.crop, use_trans=use_trans,
                    beta_map=beta_map, default_beta=default_beta)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                        num_workers=args.num_workers, collate_fn=collate,
                        pin_memory=True, drop_last=True,
                        persistent_workers=args.num_workers > 0)
    n_iter = len(loader)
    total = n_iter * args.epochs
    print(f"训练样本 {len(ds)}  batch {args.batch_size}  crop {args.crop}  "
          f"{n_iter} iter/epoch  {args.epochs} epochs", flush=True)

    model = DehazeModel(base=args.base, trans_base=args.trans_base,
                        use_trans=use_trans).to(device)
    n_par = sum(p.numel() for p in model.parameters())
    n_trans = (sum(p.numel() for p in model.trans_net.parameters())
               if use_trans else 0)
    print(f"模型参数量 {n_par / 1e6:.2f} M"
          + (f"（透射率分支 {n_trans / 1e3:.0f} K）" if use_trans else ""), flush=True)

    diff = Diffusion(T=1000, device=str(device), pred_type=args.pred_type)
    print(f"预测目标 pred_type={diff.pred_type}", flush=True)

    # 透射率分支需要更高的学习率：它解的是病态逆问题（从雾图反推透射率，
    # 要把雾与场景反射率解耦），收敛远慢于只需拟合残差的扩散分支。
    # 实测共享学习率时它的 L1 会早早平台化，单独放大后能继续下降。
    trans_params = ([p for p in model.trans_net.parameters()]
                    if use_trans else [])
    unet_params = [p for n, p in model.named_parameters()
                   if not n.startswith("trans_net.")]
    groups: list[dict] = [{"params": unet_params, "lr": args.lr}]
    if trans_params:
        groups.append({"params": trans_params,
                       "lr": args.lr * args.trans_lr_mult})
    opt = torch.optim.AdamW(groups, lr=args.lr, weight_decay=1e-4)
    print(f"优化器: unet lr={args.lr:.2e}"
          + (f"   trans lr={args.lr * args.trans_lr_mult:.2e}"
             f"（×{args.trans_lr_mult}）" if trans_params else ""), flush=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=total, eta_min=args.lr * 0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp)

    history = []
    t_start = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        run: dict[str, float] = {}
        t0 = time.time()
        for i, (hazy, clean, t_gt) in enumerate(loader):
            hazy = hazy.to(device, non_blocking=True)
            clean = clean.to(device, non_blocking=True)
            t_gt = t_gt.to(device, non_blocking=True) if t_gt is not None else None
            with torch.amp.autocast("cuda", enabled=args.amp):
                loss, parts = diff.training_loss(
                    model, hazy, clean, t_gt=t_gt, lambda_t=args.lambda_t,
                    cfg_drop=args.cfg_drop)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scale_before = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= scale_before:
                sched.step()
            for k, v in parts.items():
                run[k] = run.get(k, 0.0) + v
            if (i + 1) % args.log_interval == 0 or (i + 1) == n_iter:
                avg = {k: v / (i + 1) for k, v in run.items()}
                msg = " ".join(f"{k}={v:.4f}" for k, v in sorted(avg.items()))
                print(f"  ep{epoch} {i + 1}/{n_iter}  {msg}  "
                      f"lr={sched.get_last_lr()[0]:.2e}  {time.time() - t0:.0f}s",
                      flush=True)

        avg = {k: v / max(n_iter, 1) for k, v in run.items()}
        peak = (torch.cuda.max_memory_allocated() / 1024**3
                if device.type == "cuda" else 0.0)
        rec = {"epoch": epoch, "losses": avg,
               "lr": sched.get_last_lr()[0],
               "peak_vram_gb": round(peak, 2),
               "elapsed_s": round(time.time() - t0, 1)}
        history.append(rec)
        print(f"epoch {epoch} 完成  "
              + " ".join(f"{k}={v:.4f}" for k, v in sorted(avg.items()))
              + f"  {rec['elapsed_s']}s  峰值显存 {peak:.2f} GB", flush=True)
        torch.save({"model": model.state_dict(), "epoch": epoch,
                    "args": vars(args), "history": history,
                    "use_trans": use_trans}, out_dir / f"epoch{epoch:03d}.pth")
        if epoch % 10 == 0 or epoch == args.epochs:
            print(f"  保存 {out_dir / f'epoch{epoch:03d}.pth'}", flush=True)

    torch.save({"model": model.state_dict(), "epoch": args.epochs,
                "args": vars(args), "history": history, "use_trans": use_trans},
               out_dir / "last.pth")
    (out_dir / "history.json").write_text(
        json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n全部完成，总耗时 {(time.time() - t_start) / 60:.1f} 分钟", flush=True)
    print(f"结果目录 {out_dir}", flush=True)


if __name__ == "__main__":
    main()
