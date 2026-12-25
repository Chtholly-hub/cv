"""按雾浓度分档（浓/中/薄雾）评测图像质量与目标检测精度。

思路：
  1. 读取 w0_logs/paired_metrics.json 中 2000 张 HazyDet test 图的
     hazy_std（雾图对比度标准差，越低表示雾越浓）按 33% / 67% 分位划为
     浓雾 / 中雾 / 薄雾三档，并与 PSNR / SSIM 严格对齐。
  2. 使用冻结的 Faster R-CNN 检测器分别在 hazy / restored(读缓存) / clean
     三种模式下推理一次（约 2 分钟完成），然后用 COCOeval 按每档 imgIds
     分别计算 mAP / AP50 / AP75 / APs / APm / APl 与分车型 AP。
  3. 输出完整 JSON 至 w0_logs/haze_level_eval.json。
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
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

_HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_HERE))

from data.hazydet import CLASSES, build_specs  # noqa: E402
from det.data import LABEL_OFFSET  # noqa: E402
from det.eval import restore_boxes  # noqa: E402
from system.eval_restore_detect import RestoreEvalSet, collate_eval  # noqa: E402
from system.pipeline import DehazeDetectPipeline, default_ckpts  # noqa: E402

METRICS_NAMES = ["mAP", "AP50", "AP75", "APs", "APm", "APl"]


def run_coco_subset(coco_gt: COCO, results: list[dict], img_ids: list[int]) -> dict:
    id_set = set(img_ids)
    sub_res = [r for r in results if r["image_id"] in id_set]
    if not sub_res:
        return {"n_images": len(img_ids), "n_dets": 0,
                "overall": {n: 0.0 for n in METRICS_NAMES},
                "per_class_AP": {c: 0.0 for c in CLASSES}}
    with contextlib.redirect_stdout(io.StringIO()):
        coco_dt = coco_gt.loadRes(sub_res)
        ev = COCOeval(coco_gt, coco_dt, "bbox")
        ev.params.imgIds = sorted(id_set)
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    overall = {n: float(v) for n, v in zip(METRICS_NAMES, ev.stats)}
    prec = ev.eval["precision"]
    per_cls = {}
    for k, cname in enumerate(CLASSES):
        p = prec[:, :, k, 0, 2]
        p = p[p > -1]
        per_cls[cname] = float(np.mean(p)) if p.size else float("nan")
    return {
        "n_images": len(id_set),
        "n_dets": len(sub_res),
        "overall": overall,
        "per_class_AP": per_cls,
    }


def collect_detections(
    pipe: DehazeDetectPipeline,
    loader: torch.utils.data.DataLoader,
    mode: str,
    cache_dir: Path,
    score_thr: float = 0.05,
    dev: str = "cuda",
) -> tuple[list[dict], dict[str, int]]:
    results: list[dict] = []
    name_to_id: dict[str, int] = {}
    t0 = time.time()
    n_done = 0
    total = len(loader.dataset)

    for bi, (hazy, clean, tgts) in enumerate(loader):
        if mode == "hazy":
            det_in = hazy.to(dev, non_blocking=True)
        elif mode == "clean":
            det_in = clean.to(dev, non_blocking=True)
        elif mode == "restored":
            imgs = []
            for tgt in tgts:
                stem = Path(str(tgt["file_name"])).stem
                p = cache_dir / f"{stem}.png"
                if not p.exists():
                    raise SystemExit(f"缓存图缺失：{p}")
                arr = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0
                imgs.append(torch.from_numpy(arr).permute(2, 0, 1))
            det_in = torch.stack(imgs).to(dev, non_blocking=True)
        else:
            raise ValueError(mode)

        with torch.no_grad():
            preds = pipe.detector(list(det_in))

        for pred, tgt in zip(preds, tgts):
            img_id = int(tgt["image_id"])
            name_to_id[str(tgt["file_name"])] = img_id
            keep = pred["scores"] >= score_thr
            if keep.sum() == 0:
                continue
            boxes = restore_boxes(
                pred["boxes"][keep].cpu(), float(tgt["scale"]),
                tuple(int(v) for v in tgt["new_shape"]),
                tuple(int(v) for v in tgt["ori_shape"]))
            labels = pred["labels"][keep].cpu().numpy() - LABEL_OFFSET
            scores = pred["scores"][keep].cpu().numpy()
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
        if (bi + 1) % max(1, len(loader) // 5) == 0 or bi + 1 == len(loader):
            print(f"  [{mode}] {n_done}/{total}  {time.time() - t0:.1f}s", flush=True)

    return results, name_to_id


def main() -> None:
    paired_path = _HERE / "w0_logs" / "paired_metrics.json"
    cache_dir = _HERE / "w0_logs" / "restored_cache"
    out_path = _HERE / "w0_logs" / "haze_level_eval.json"

    rows = json.loads(paired_path.read_text(encoding="utf-8"))
    stds = np.array([r["hazy_std"] for r in rows], dtype=np.float64)
    c1, c2 = (float(v) for v in np.percentile(stds, [33, 67]))
    print(f"加载 {len(rows)} 条配对指标；hazy_std 分位阈值: P33={c1:.2f}, P67={c2:.2f}",
          flush=True)

    tiers = {
        "heavy": {"label": "浓雾", "range": [-1e9, c1], "rows": []},
        "medium": {"label": "中雾", "range": [c1, c2], "rows": []},
        "light": {"label": "薄雾", "range": [c2, 1e9], "rows": []},
    }
    for r in rows:
        v = r["hazy_std"]
        if v < c1:
            tiers["heavy"]["rows"].append(r)
        elif v < c2:
            tiers["medium"]["rows"].append(r)
        else:
            tiers["light"]["rows"].append(r)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    _, ckpt_det = default_ckpts()
    pipe = DehazeDetectPipeline(
        dehaze_ckpt=None, det_ckpt=ckpt_det, steps=4, score_thr=0.05, device=dev)
    if not pipe.det_loaded:
        raise SystemExit("检测器权重未加载")

    ds = RestoreEvalSet("test")
    loader = torch.utils.data.DataLoader(
        ds, batch_size=8, shuffle=False, num_workers=4,
        collate_fn=collate_eval, pin_memory=True)

    ann = build_specs()["test"].ann
    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO(str(ann))

    mode_results: dict[str, list[dict]] = {}
    name_to_id: dict[str, int] = {}
    for mode in ("hazy", "restored", "clean"):
        print(f"\n>>> 运行冻结检测器：mode={mode}", flush=True)
        res, mapping = collect_detections(
            pipe, loader, mode=mode, cache_dir=cache_dir, score_thr=0.05, dev=dev)
        mode_results[mode] = res
        name_to_id.update(mapping)

    summary = {
        "split": "test",
        "criterion": "hazy_std percentiles (33% / 67%)",
        "cuts": {"p33": c1, "p67": c2},
        "tiers": {},
    }

    print("\n" + "=" * 96)
    print("按雾浓度分档综合评测（HazyDet test，2000 张）")
    print("=" * 96)
    print(f"{'分档':<8}{'样本':>6}{'雾PSNR':>9}{'复PSNR':>9}{'雾SSIM':>9}{'复SSIM':>9}"
          f"{'雾mAP':>8}{'复mAP':>8}{'清mAP':>8}{'雾APs':>8}{'复APs':>8}{'清APs':>8}")
    print("-" * 96)

    for key in ("heavy", "medium", "light"):
        tinfo = tiers[key]
        trows = tinfo["rows"]
        ids = [name_to_id[r["name"]] for r in trows if r["name"] in name_to_id]
        img_quality = {
            "n_images": len(trows),
            "hazy_std_mean": float(np.mean([r["hazy_std"] for r in trows])),
            "psnr_hazy": float(np.mean([r["psnr_hazy"] for r in trows])),
            "psnr_rest": float(np.mean([r["psnr_rest"] for r in trows])),
            "ssim_hazy": float(np.mean([r["ssim_hazy"] for r in trows])),
            "ssim_rest": float(np.mean([r["ssim_rest"] for r in trows])),
        }
        det_eval = {}
        for mode in ("hazy", "restored", "clean"):
            det_eval[mode] = run_coco_subset(coco_gt, mode_results[mode], ids)

        summary["tiers"][key] = {
            "label": tinfo["label"],
            "n_images": len(ids),
            "image_quality": img_quality,
            "detection": det_eval,
        }

        print(
            f"{tinfo['label']:<8}{len(ids):>6}"
            f"{img_quality['psnr_hazy']:>9.2f}{img_quality['psnr_rest']:>9.2f}"
            f"{img_quality['ssim_hazy']:>9.4f}{img_quality['ssim_rest']:>9.4f}"
            f"{det_eval['hazy']['overall']['mAP'] * 100:>8.2f}"
            f"{det_eval['restored']['overall']['mAP'] * 100:>8.2f}"
            f"{det_eval['clean']['overall']['mAP'] * 100:>8.2f}"
            f"{det_eval['hazy']['overall']['APs'] * 100:>8.2f}"
            f"{det_eval['restored']['overall']['APs'] * 100:>8.2f}"
            f"{det_eval['clean']['overall']['APs'] * 100:>8.2f}"
        )

    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                        encoding="utf-8")
    print("=" * 96)
    print(f"结果已保存：{out_path}")


if __name__ == "__main__":
    main()
