"""批量评测：复原 → 检测 → AP。

补上的缺口：det/eval.py 只会喂 hazy/clean，system/pipeline.py 只能单图；
本脚本把两者连起来，一次跑完整个划分并算 mAP。

三种模式对应主实验的三组对照：
    --mode hazy      雾图直接检测        → 下限
    --mode restored  扩散复原后再检测     → 你的方法（需要扩散检查点）
    --mode clean     清晰图直接检测       → 上界

关键设计
  · 所有图经数据层预处理后都是 640x640，因此可**整批**送进扩散模型与检测器
  · 坐标还原复用 det/eval.py 的 restore_boxes，保证与单图路径完全一致
  · 自洽性：--mode hazy / clean 的结果必须能复现 det/eval.py 的数字

用法
    # 快速冒烟（20 张）
    python system/eval_restore_detect.py --mode hazy --limit 20

    # 完整评测（三组对照）
    python system/eval_restore_detect.py --mode hazy      --out runs/eval_hazy.json
    python system/eval_restore_detect.py --mode restored  --out runs/eval_restored.json \
        --ckpt-dehaze runs/diff_256px_b64/last.pth --steps 8
    python system/eval_restore_detect.py --mode clean     --out runs/eval_clean.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

_HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_HERE))

from data.hazydet import CLASSES, HazyDetPairs, build_specs  # noqa: E402
from det.data import LABEL_OFFSET, collate_det  # noqa: E402
from det.eval import restore_boxes  # noqa: E402
from system.pipeline import DehazeDetectPipeline, default_ckpts  # noqa: E402


def build_target(s: dict) -> dict:
    """数据层样本 -> torchvision 检测目标（标签 +1，0 留给背景）。

    file_name 不是检测需要的字段（多传会被 torchvision 忽略），
    但缓存复原图时要用它做文件名，方便与清晰图配对算 PSNR/SSIM/LPIPS。
    """
    boxes = s["boxes"].float()
    return {
        "boxes": boxes,
        "labels": (s["labels"] + LABEL_OFFSET).long(),
        "image_id": torch.tensor([int(s["meta"]["image_id"])]),
        "file_name": s["meta"]["file_name"],
        "scale": torch.tensor([float(s["meta"]["scale"])]),
        "new_shape": torch.tensor(list(s["meta"]["new_shape"])),
        "ori_shape": torch.tensor(list(s["meta"]["ori_shape"])),
    }


class RestoreEvalSet(torch.utils.data.Dataset):
    def __init__(self, split: str, limit: int | None = None):
        self.base = HazyDetPairs(split, load_clean=True, load_depth=False,
                                 hflip_prob=0.0)
        if limit:
            self.base.images = self.base.images[:limit]

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, i: int):
        s = self.base[i]
        return s["hazy"], s["clean"], build_target(s)


def collate_eval(batch):
    hazy = torch.stack([b[0] for b in batch])
    clean = (torch.stack([b[1] for b in batch])
             if batch[0][1] is not None else None)
    tgts = [b[2] for b in batch]
    return hazy, clean, tgts


def evaluate(mode: str, split: str, ckpt_dehaze: Path | None, ckpt_det: Path | None,
             steps: int, batch_size: int, limit: int | None, score_thr: float,
             workers: int, out_path: Path | None,
             save_restored: Path | None = None,
             load_restored: Path | None = None) -> dict:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"模式={mode}  划分={split}  batch={batch_size}  steps={steps}  device={dev}",
          flush=True)

    load_dir = Path(load_restored) if (mode == "restored" and load_restored) else None
    pipe = DehazeDetectPipeline(
        dehaze_ckpt=None if load_dir else ckpt_dehaze,
        det_ckpt=ckpt_det, steps=steps, score_thr=score_thr, device=dev)
    if mode == "restored" and load_dir is None and not pipe.dehaze_loaded:
        print("  ⚠️ 未加载扩散权重，复原结果将是随机的（仅可用于流程验证）",
              flush=True)
    if not pipe.det_loaded:
        raise SystemExit("检测器权重未加载，无法评测")

    ds = RestoreEvalSet(split, limit=limit)
    loader = torch.utils.data.DataLoader(
        ds, batch_size=batch_size, shuffle=False, num_workers=workers,
        collate_fn=collate_eval, pin_memory=True)
    n_img = len(ds)
    print(f"  图像 {n_img}  批数 {len(loader)}", flush=True)

    results: list[dict] = []
    eval_img_ids: list[int] = []          # 实际评测到的图；用于限定 GT 范围
    t_restore = t_detect = 0.0
    t0 = time.time()
    n_done = 0
    save_dir = Path(save_restored) if save_restored else None
    if save_dir:
        save_dir.mkdir(parents=True, exist_ok=True)
    if load_dir:
        print(f"  直接读取缓存复原图：{load_dir}", flush=True)
    for bi, (hazy, clean, tgts) in enumerate(loader):
        hazy = hazy.to(dev, non_blocking=True)
        eval_img_ids.extend(int(t["image_id"]) for t in tgts)
        det_in = hazy
        if mode == "clean":
            if clean is None:
                raise SystemExit(f"{split} 没有干净图，无法用 --mode clean")
            det_in = clean.to(dev, non_blocking=True)
        elif mode == "restored":
            if load_dir is not None:
                imgs = []
                for tgt in tgts:
                    name = Path(str(tgt.get("file_name", int(tgt["image_id"])))).stem
                    p = load_dir / f"{name}.png"
                    if not p.exists():
                        raise SystemExit(f"缓存图缺失：{p}")
                    arr = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0
                    imgs.append(torch.from_numpy(arr).permute(2, 0, 1))
                det_in = torch.stack(imgs).to(dev, non_blocking=True)
            else:
                ts = time.time()
                with torch.no_grad():
                    det_in = pipe.restore_batch(hazy)
                if dev == "cuda":
                    torch.cuda.synchronize()
                t_restore += time.time() - ts
                if save_dir is not None:
                    # 缓存复原结果：之后重评 AP / 算 PSNR 都不必再跑扩散模型
                    arr = (det_in.clamp(0, 1) * 255).byte().permute(0, 2, 3, 1).cpu().numpy()
                    for k, tgt in enumerate(tgts):
                        name = Path(str(tgt.get("file_name", int(tgt["image_id"])))).stem
                        Image.fromarray(arr[k]).save(
                            save_dir / f"{name}.png", format="PNG", compress_level=1)

        ts = time.time()
        with torch.no_grad():
            preds = pipe.detector(list(det_in))
        if dev == "cuda":
            torch.cuda.synchronize()
        t_detect += time.time() - ts

        for pred, tgt in zip(preds, tgts):
            keep = pred["scores"] >= score_thr
            if keep.sum() == 0:
                continue
            boxes = restore_boxes(
                pred["boxes"][keep].cpu(), float(tgt["scale"]),
                tuple(int(v) for v in tgt["new_shape"]),
                tuple(int(v) for v in tgt["ori_shape"]))
            labels = pred["labels"][keep].cpu().numpy() - LABEL_OFFSET
            scores = pred["scores"][keep].cpu().numpy()
            img_id = int(tgt["image_id"])
            for b, l, sc in zip(boxes, labels, scores):
                if b[2] <= b[0] or b[3] <= b[1]:
                    continue
                results.append({
                    "image_id": img_id,
                    "category_id": int(l),
                    "bbox": [float(b[0]), float(b[1]),
                             float(b[2] - b[0]), float(b[3] - b[1])],
                    "score": float(sc),
                })

        n_done += len(tgts)
        if (bi + 1) % max(1, len(loader) // 10) == 0 or bi + 1 == len(loader):
            el = time.time() - t0
            eta = el / n_done * (n_img - n_done)
            msg = (f"  {n_done}/{n_img}  {el:.0f}s  剩余约 {eta / 60:.1f} min")
            if mode == "restored":
                msg += f"  （复原 {t_restore:.0f}s / 检测 {t_detect:.0f}s）"
            print(msg, flush=True)

    infer_s = time.time() - t0
    print(f"\n推理完成 {n_img} 张，{infer_s:.1f}s "
          f"({infer_s / max(n_img, 1) * 1000:.0f} ms/张)，检出 {len(results)} 个框",
          flush=True)
    if not results:
        print("没有任何检出，无法评测")
        return {}

    ann = build_specs()[split].ann
    coco_gt = COCO(str(ann))
    coco_dt = coco_gt.loadRes(results)
    ev = COCOeval(coco_gt, coco_dt, "bbox")
    # ⚠️ 必须限定评测的图片集合。否则用 --limit 只预测少量图时，
    # COCOeval 仍按整个划分的标注来算，未预测的图全算漏检，AP 会假性崩塌。
    ev.params.imgIds = sorted(set(eval_img_ids))
    print(f"  评测范围限定为 {len(ev.params.imgIds)} 张（标注文件共 "
          f"{len(coco_gt.getImgIds())} 张）", flush=True)
    ev.evaluate()
    ev.accumulate()
    ev.summarize()

    names = ["mAP", "AP50", "AP75", "APs", "APm", "APl"]
    out = {
        "mode": mode, "split": split, "steps": steps,
        "ckpt_dehaze": str(ckpt_dehaze) if ckpt_dehaze else None,
        "ckpt_det": str(ckpt_det) if ckpt_det else None,
        "n_images": n_img, "n_dets": len(results),
        "ms_per_image": round(infer_s / max(n_img, 1) * 1000, 1),
        "restore_ms_per_image": round(t_restore / max(n_img, 1) * 1000, 1),
        "detect_ms_per_image": round(t_detect / max(n_img, 1) * 1000, 1),
        "overall": {n: float(v) for n, v in zip(names, ev.stats)},
    }
    prec = ev.eval["precision"]
    out["per_class_AP"] = {}
    out["per_class_AP50"] = {}
    for k, cname in enumerate(CLASSES):
        p = prec[:, :, k, 0, 2]
        p = p[p > -1]
        out["per_class_AP"][cname] = float(np.mean(p)) if p.size else float("nan")
        p5 = prec[0, :, k, 0, 2]
        p5 = p5[p5 > -1]
        out["per_class_AP50"][cname] = float(np.mean(p5)) if p5.size else float("nan")

    print(f"\n=== {mode} / {split}（单位：%）===")
    for n in names:
        print(f"  {n:6s} {out['overall'][n] * 100:6.2f}")
    print("  每类 AP   " + "  ".join(
        f"{k}={v * 100:.2f}" for k, v in out["per_class_AP"].items()))

    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2),
                            encoding="utf-8")
        print(f"\n明细已保存 {out_path}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="restored",
                    choices=["hazy", "restored", "clean"])
    ap.add_argument("--split", default="test",
                    choices=["train", "val", "test", "real_test", "real_train"])
    ap.add_argument("--ckpt-dehaze", default=None)
    ap.add_argument("--ckpt-det", default=None)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--score-thr", type=float, default=0.05)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--save-restored", default=None,
                    help="把复原结果缓存到该目录（之后重评不必再跑扩散模型）")
    ap.add_argument("--load-restored", default=None,
                    help="直接读取缓存目录的复原图跑检测（跳过扩散模型）")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    deh, det = default_ckpts()
    deh = Path(args.ckpt_dehaze) if args.ckpt_dehaze else deh
    det = Path(args.ckpt_det) if args.ckpt_det else det
    # real_world 划分没有干净图
    if args.split.startswith("real") and args.mode == "clean":
        raise SystemExit(f"{args.split} 没有干净图，不能用 --mode clean")

    evaluate(args.mode, args.split, deh, det, args.steps, args.batch_size,
             args.limit, args.score_thr, args.workers,
             Path(args.out) if args.out else None,
             Path(args.save_restored) if args.save_restored else None,
             Path(args.load_restored) if args.load_restored else None)


if __name__ == "__main__":
    main()
