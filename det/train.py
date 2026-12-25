"""HazyDet 检测器训练（torchvision Faster R-CNN R50-FPN 微调）。

设计要点
  - 架构：Faster R-CNN + ResNet50-FPN，COCO 预训练微调
    （官方表 2 baseline 就是 Faster RCNN R50-FPN，41.35 M；torchvision 版 41.76 M）
  - 分辨率：长边 640 + 方形填充，完全对齐官方协议
    （模型 min_size=max_size=640，输入已是 640x640，内部 resize 为恒等变换）
  - 类别：car/truck/bus 三类 + 背景
  - source='clean' 训"干净域检测器"（主实验用）；
    source='hazy'  训"雾域检测器"（对照，可核对官方 48.7/23.6 量级）

用法
    python det/train.py --source clean --epochs 12 --batch-size 4
    python det/train.py --source hazy --epochs 12
    python det/train.py --source clean --limit 200 --epochs 1   # 冒烟测试
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from torch.optim import SGD
from torch.optim.lr_scheduler import LambdaLR
from torchvision.models.detection import (
    FasterRCNN_ResNet50_FPN_Weights,
    fasterrcnn_resnet50_fpn,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from det.data import build_loader  # noqa: E402
from data.hazydet import NUM_CLASSES  # noqa: E402

OUT_ROOT = Path(__file__).resolve().parents[1] / "runs"


def build_model(num_classes: int, pretrained: bool = True):
    """num_classes 含背景，所以传 NUM_CLASSES + 1。

    torchvision 不允许在加载 COCO 权重时改 num_classes（会校验 91），
    因此做法是：先加载 COCO 权重（保留 backbone/FPN/RPN/box head），
    再替换最后一层分类器。这样除分类头外全部是 COCO 预训练参数。
    """
    kw = dict(min_size=640, max_size=640, box_detections_per_img=200)
    if pretrained:
        model = fasterrcnn_resnet50_fpn(
            weights=FasterRCNN_ResNet50_FPN_Weights.COCO_V1, **kw)
        in_features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    else:
        model = fasterrcnn_resnet50_fpn(
            weights=None, weights_backbone=None, num_classes=num_classes, **kw)
    return model


def warmup_cosine(opt_steps: int, warmup: int = 500, min_factor: float = 0.05):
    def fn(step: int) -> float:
        if step < warmup:
            return (step + 1) / max(warmup, 1)
        prog = (step - warmup) / max(opt_steps - warmup, 1)
        import math
        cos = 0.5 * (1 + math.cos(math.pi * min(prog, 1.0)))
        return min_factor + (1 - min_factor) * cos
    return fn


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["clean", "hazy"], default="clean")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=0.005)
    ap.add_argument("--momentum", type=float, default=0.9)
    ap.add_argument("--weight-decay", type=float, default=5e-4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--amp", action="store_true", help="混合精度（更快，需验证稳定性）")
    ap.add_argument("--limit", type=int, default=None, help="只用前 N 张（冒烟测试）")
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--log-interval", type=int, default=50)
    args = ap.parse_args()

    tag = f"frcnn_r50_{args.source}" + (f"_limit{args.limit}" if args.limit else "")
    out_dir = Path(args.out) if args.out else OUT_ROOT / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}  source={args.source}  out={out_dir}", flush=True)
    if device.type == "cuda":
        print(f"gpu={torch.cuda.get_device_name(0)}  "
              f"mem={torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB",
              flush=True)

    train_loader = build_loader("train", args.source, args.batch_size, shuffle=True,
                                num_workers=args.num_workers, hflip_prob=0.5,
                                limit=args.limit)
    n_iter = len(train_loader)
    total_steps = n_iter * args.epochs
    print(f"训练样本 {len(train_loader.dataset)}  batch {args.batch_size}  "
          f"{n_iter} iter/epoch  {args.epochs} epochs  {total_steps} steps", flush=True)

    model = build_model(NUM_CLASSES + 1).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = SGD(params, lr=args.lr, momentum=args.momentum,
              weight_decay=args.weight_decay, nesterov=True)
    sched = LambdaLR(opt, warmup_cosine(total_steps, args.warmup))
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp)

    history = []
    step = 0
    t_start = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        run: dict[str, float] = {}
        t0 = time.time()
        for i, (imgs, tgts) in enumerate(train_loader):
            imgs = [x.to(device, non_blocking=True) for x in imgs]
            tgts = [{k: v.to(device) for k, v in t.items()} for t in tgts]
            with torch.amp.autocast("cuda", enabled=args.amp):
                loss_dict = model(imgs, tgts)
                loss = sum(loss_dict.values())
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 10.0)
            scale_before = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= scale_before:
                sched.step()
            step += 1

            for k, v in loss_dict.items():
                run[k] = run.get(k, 0.0) + float(v.detach())
            if (i + 1) % args.log_interval == 0 or (i + 1) == n_iter:
                avg = {k: v / (i + 1) for k, v in run.items()}
                tot = sum(avg.values())
                lr_now = sched.get_last_lr()[0]
                print(f"  ep{epoch} {i + 1}/{n_iter}  loss={tot:.4f}  "
                      + " ".join(f"{k.replace('loss_', '')}={v:.3f}"
                                 for k, v in sorted(avg.items()))
                      + f"  lr={lr_now:.5f}  {time.time() - t0:.0f}s", flush=True)

        avg = {k: v / n_iter for k, v in run.items()}
        rec = {"epoch": epoch, "loss_total": sum(avg.values()),
               "losses": avg, "lr": sched.get_last_lr()[0],
               "elapsed_s": round(time.time() - t0, 1)}
        history.append(rec)
        print(f"epoch {epoch} 完成  loss={rec['loss_total']:.4f}  "
              f"{rec['elapsed_s']}s", flush=True)

        ckpt = out_dir / f"epoch{epoch:02d}.pth"
        torch.save({"model": model.state_dict(), "epoch": epoch,
                    "args": vars(args), "history": history}, ckpt)
        print(f"  保存 {ckpt}", flush=True)

    torch.save({"model": model.state_dict(), "epoch": args.epochs,
                "args": vars(args), "history": history}, out_dir / "last.pth")
    (out_dir / "history.json").write_text(
        json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n全部完成，总耗时 {(time.time() - t_start) / 60:.1f} 分钟", flush=True)
    print(f"结果目录 {out_dir}", flush=True)


if __name__ == "__main__":
    main()
