"""HazyDet 检测器评测（pycocotools mAP，按官方协议）。

流程
  1. 载入 checkpoint，在指定划分上逐张推理
  2. 把 640x640（含填充）坐标还原回原图坐标：
       裁剪到有效区 -> 除以缩放系数 -> 限制在原图范围内
  3. 组装 COCO 结果，用 pycocotools 计算 mAP

输出
  - 每类 AP / AP50 / AP75
  - 总体 mAP / AP50 / AP75 / APs / APm / APl
  - 明细 JSON（供后续与复原方法对比）

用法
    python det/eval.py --ckpt runs/frcnn_r50_clean/last.pth --split val
    python det/eval.py --ckpt runs/frcnn_r50_hazy/last.pth --split real_test
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.hazydet import CLASSES, NUM_CLASSES, build_specs  # noqa: E402
from det.data import LABEL_OFFSET, HazyDetDetection, collate_det  # noqa: E402
from det.train import build_model  # noqa: E402

ANN_FOR_SPLIT = {"train": "train", "val": "val", "test": "test",
                 "real_train": "real_train", "real_test": "real_test"}


def restore_boxes(boxes: torch.Tensor, scale: float,
                  new_hw: tuple[int, int], ori_hw: tuple[int, int]) -> np.ndarray:
    """640x640（含填充）坐标 -> 原图坐标。"""
    b = boxes.numpy().astype(np.float64)
    nh, nw = new_hw
    b[:, 0::2] = np.clip(b[:, 0::2], 0, nw)
    b[:, 1::2] = np.clip(b[:, 1::2], 0, nh)
    b /= max(scale, 1e-9)
    oh, ow = ori_hw
    b[:, 0::2] = np.clip(b[:, 0::2], 0, ow)
    b[:, 1::2] = np.clip(b[:, 1::2], 0, oh)
    return b


def evaluate(ckpt_path: str, split: str, score_thr: float = 0.05,
             batch_size: int = 1, limit: int | None = None,
             source: str | None = None, device_str: str = "cuda") -> dict:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    args = ck.get("args", {})
    src = source or args.get("source", "clean")

    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    model = build_model(NUM_CLASSES + 1, pretrained=False).to(device)
    model.load_state_dict(ck["model"])
    model.eval()

    # --source 的真实含义是"喂哪张图给检测器"，不是"检测器训练域"。
    # real_world 系列只有雾图，若沿用训练域(clean)会取不到图像，
    # 因此这里在指定的图源不可用时自动回退到 hazy，并明确提示。
    spec = build_specs()[split]
    if src == "clean" and spec.clean_dir is None:
        print(f"  注意：{split} 没有干净图，自动改用 hazy 作为检测器输入", flush=True)
        src = "hazy"
    print(f"checkpoint {ckpt_path}  epoch={ck.get('epoch')}  "
          f"（检测器训练域={args.get('source', 'clean')}，本次输入={src}）", flush=True)

    ds = HazyDetDetection(split, source=src, limit=limit)
    loader = torch.utils.data.DataLoader(
        ds, batch_size=batch_size, shuffle=False, num_workers=2,
        collate_fn=collate_det)

    results = []
    eval_img_ids: list[int] = []          # 实际评测到的图；用于限定 GT 范围
    t0 = time.time()
    with torch.no_grad():
        for n, (imgs, tgts) in enumerate(loader):
            outs = model([x.to(device) for x in imgs])
            for out, tgt in zip(outs, tgts):
                img_id = int(tgt["image_id"])
                eval_img_ids.append(img_id)
                keep = out["scores"] >= score_thr
                if keep.sum() == 0:
                    continue
                boxes = restore_boxes(out["boxes"][keep].cpu(),
                                      float(tgt["scale"]),
                                      tuple(int(v) for v in tgt["new_shape"]),
                                      tuple(int(v) for v in tgt["ori_shape"]))
                labels = (out["labels"][keep].cpu().numpy() - LABEL_OFFSET)
                scores = out["scores"][keep].cpu().numpy()
                for b, l, s in zip(boxes, labels, scores):
                    if b[2] <= b[0] or b[3] <= b[1]:
                        continue
                    results.append({
                        "image_id": img_id,
                        "category_id": int(l),
                        "bbox": [float(b[0]), float(b[1]),
                                 float(b[2] - b[0]), float(b[3] - b[1])],
                        "score": float(s),
                    })
            if (n + 1) % 100 == 0:
                print(f"  {n + 1}/{len(loader)}  {time.time() - t0:.0f}s", flush=True)

    infer_s = time.time() - t0
    n_imgs = len(ds)
    print(f"推理完成 {n_imgs} 张，{infer_s:.1f}s "
          f"({infer_s / max(n_imgs, 1) * 1000:.0f} ms/张)，"
          f"检出 {len(results)} 个框", flush=True)

    ann = build_specs()[split].ann
    coco_gt = COCO(str(ann))
    if not results:
        print("没有任何检出，无法评测")
        return {}

    coco_dt = coco_gt.loadRes(results)
    ev = COCOeval(coco_gt, coco_dt, "bbox")
    # ⚠️ 必须限定评测的图片集合。否则用 --limit 只预测少量图时，
    # COCOeval 仍按整个划分的标注来算，未预测的图全算漏检，AP 会假性崩塌。
    ev.params.imgIds = sorted(set(eval_img_ids))
    if len(ev.params.imgIds) < len(coco_gt.getImgIds()):
        print(f"  评测范围限定为 {len(ev.params.imgIds)} 张"
              f"（标注文件共 {len(coco_gt.getImgIds())} 张）", flush=True)
    ev.evaluate()
    ev.accumulate()
    ev.summarize()

    stats = ev.stats
    names = ["mAP", "AP50", "AP75", "APs", "APm", "APl"]
    out = {"split": split, "source": src, "ckpt": str(ckpt_path),
           "n_images": n_imgs, "n_dets": len(results),
           "ms_per_image": round(infer_s / max(n_imgs, 1) * 1000, 1),
           "overall": {n: float(v) for n, v in zip(names, stats)}}

    # 每类 AP
    per_class = {}
    prec = ev.eval["precision"]           # [T,R,K,A,M]
    for k, cname in enumerate(CLASSES):
        p = prec[:, :, k, 0, 2]
        p = p[p > -1]
        per_class[cname] = float(np.mean(p)) if p.size else float("nan")
    out["per_class_AP"] = per_class
    out["per_class_AP50"] = {}
    for k, cname in enumerate(CLASSES):
        p = prec[0, :, k, 0, 2]
        p = p[p > -1]
        out["per_class_AP50"][cname] = float(np.mean(p)) if p.size else float("nan")

    print("\n=== 汇总（单位：%）===")
    for n in names:
        print(f"  {n:6s} {out['overall'][n] * 100:6.2f}")
    print("  每类 AP(%): " + "  ".join(f"{k}={v * 100:.2f}"
                                      for k, v in per_class.items()))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", default="val",
                    choices=["train", "val", "test", "real_train", "real_test"])
    ap.add_argument("--score-thr", type=float, default=0.05)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--source", default=None, choices=["clean", "hazy"])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    res = evaluate(args.ckpt, args.split, args.score_thr, args.batch_size,
                   args.limit, args.source)
    if args.out and res:
        Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=2),
                                  encoding="utf-8")
        print(f"明细已保存 {args.out}")


if __name__ == "__main__":
    main()
