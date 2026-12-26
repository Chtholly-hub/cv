"""优化 3 实测脚本：DDIM vs DPM-Solver++ (2M) 采样器系统对比。

在 HazyDet test 前 200 张图上，分别在 steps = 2, 3, 4 对比：
  - DDIM (uniform-t，当前默认)
  - DPM-Solver++ 2M (uniform-t)
  - DPM-Solver++ 2M (logSNR 均匀排布)
统一评测：有效区 PSNR、有效区 SSIM、冻结检测器 mAP / AP50 / APs、单图复原耗时 (ms)。
结果保存至 w0_logs/bench_dpmsolver.json。
"""
from __future__ import annotations

import contextlib
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from skimage.metrics import structural_similarity as ssim

_HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_HERE))

from data.hazydet import build_specs  # noqa: E402
from det.data import LABEL_OFFSET  # noqa: E402
from det.eval import restore_boxes  # noqa: E402
from system.eval_restore_detect import RestoreEvalSet, collate_eval  # noqa: E402
from system.pipeline import DehazeDetectPipeline, default_ckpts  # noqa: E402
from tools.paired_metrics import psnr  # noqa: E402


def eval_sampler(
    pipe: DehazeDetectPipeline,
    loader: torch.utils.data.DataLoader,
    coco_gt: COCO,
    sampler: str,
    steps: int,
    schedule: str = "uniform",
) -> dict:
    results = []
    eval_ids = []
    psnrs, ssims = [], []
    t_restore = 0.0
    n_imgs = 0

    for hazy, clean, tgts in loader:
        hazy = hazy.cuda(non_blocking=True)
        eval_ids.extend(int(t["image_id"]) for t in tgts)

        t0 = time.perf_counter()
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=True):
            if sampler == "ddim":
                rest = pipe.diff.ddim_sample(
                    pipe.dehaze, hazy, steps=steps, return_trans=False, seed=42)
            else:
                rest = pipe.diff.dpmsolver_sample(
                    pipe.dehaze, hazy, steps=steps, schedule=schedule,
                    return_trans=False, seed=42)
        torch.cuda.synchronize()
        t_restore += time.perf_counter() - t0
        rest = rest.clamp(0, 1)

        with torch.no_grad():
            preds = pipe.detector(list(rest))

        rest_cpu = rest.float().cpu()
        for k, (pred, tgt) in enumerate(zip(preds, tgts)):
            nh, nw = (int(v) for v in tgt["new_shape"])
            r_u8 = (rest_cpu[k, :, :nh, :nw].permute(1, 2, 0).numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
            c_u8 = (clean[k, :, :nh, :nw].permute(1, 2, 0).numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
            psnrs.append(psnr(r_u8.astype(np.float32), c_u8.astype(np.float32)))
            ssims.append(float(ssim(c_u8, r_u8, channel_axis=2, data_range=255)))

            keep = pred["scores"] >= 0.05
            if keep.sum() == 0:
                continue
            boxes = restore_boxes(
                pred["boxes"][keep].cpu(), float(tgt["scale"]),
                (nh, nw), tuple(int(v) for v in tgt["ori_shape"]))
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
        n_imgs += len(tgts)

    with contextlib.redirect_stdout(io.StringIO()):
        coco_dt = coco_gt.loadRes(results)
        ev = COCOeval(coco_gt, coco_dt, "bbox")
        ev.params.imgIds = sorted(set(eval_ids))
        ev.evaluate()
        ev.accumulate()
        ev.summarize()

    return {
        "sampler": sampler,
        "schedule": schedule,
        "steps": steps,
        "n_images": n_imgs,
        "restore_ms": round(t_restore / max(n_imgs, 1) * 1000.0, 1),
        "psnr": round(float(np.mean(psnrs)), 2),
        "ssim": round(float(np.mean(ssims)), 4),
        "mAP": round(float(ev.stats[0]) * 100.0, 2),
        "AP50": round(float(ev.stats[1]) * 100.0, 2),
        "APs": round(float(ev.stats[3]) * 100.0, 2),
    }


def main() -> None:
    n_limit = 200
    deh, det = default_ckpts()
    pipe = DehazeDetectPipeline(dehaze_ckpt=deh, det_ckpt=det, steps=4, device="cuda")

    ds = RestoreEvalSet("test", limit=n_limit)
    loader = torch.utils.data.DataLoader(
        ds, batch_size=4, shuffle=False, num_workers=4,
        collate_fn=collate_eval, pin_memory=True)

    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO(str(build_specs()["test"].ann))

    # 预热一次
    h0, _, _ = next(iter(loader))
    with torch.no_grad(), torch.amp.autocast("cuda", enabled=True):
        _ = pipe.diff.ddim_sample(pipe.dehaze, h0[:1].cuda(), steps=2, seed=42)
    torch.cuda.synchronize()

    configs = [
        ("ddim", "uniform", 2),
        ("ddim", "uniform", 3),
        ("ddim", "uniform", 4),
        ("dpmsolver", "uniform", 2),
        ("dpmsolver", "uniform", 3),
        ("dpmsolver", "uniform", 4),
        ("dpmsolver", "logsnr", 2),
        ("dpmsolver", "logsnr", 3),
        ("dpmsolver", "logsnr", 4),
    ]

    rows = []
    print(f"=== DDIM vs DPM-Solver++ (2M) 系统对比（HazyDet test 前 {n_limit} 张）===", flush=True)
    print(f"{'采样器':<12}{'排布':<10}{'步数':>4}{'耗时(ms)':>10}{'PSNR↑':>9}{'SSIM↑':>9}{'mAP↑':>8}{'AP50↑':>8}{'APs↑':>8}", flush=True)
    print("-" * 82, flush=True)
    for smp, sch, st in configs:
        r = eval_sampler(pipe, loader, coco_gt, sampler=smp, steps=st, schedule=sch)
        rows.append(r)
        print(
            f"{r['sampler']:<12}{r['schedule']:<10}{r['steps']:>4}"
            f"{r['restore_ms']:>10.1f}{r['psnr']:>9.2f}{r['ssim']:>9.4f}"
            f"{r['mAP']:>8.2f}{r['AP50']:>8.2f}{r['APs']:>8.2f}",
            flush=True,
        )

    out_path = _HERE / "w0_logs" / "bench_dpmsolver.json"
    out_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n结果已保存：{out_path}", flush=True)


if __name__ == "__main__":
    main()
