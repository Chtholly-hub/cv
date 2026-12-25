"""预计算透射率 t_gt，替代 25.58 GB 的深度图。

动机：
  1) 深度图占数据集 3/4（25.58 GB / 34.2 GB），但只用来算 t_gt = exp(−β·d)
  2) t 是低频平滑量，原图分辨率是浪费
  3) 当前训练每个样本都要解码一张 3.2 MB 的 16 位 PNG，是 I/O 瓶颈

本脚本按指定降采样倍数生成 8 位 PNG，并测量精度损失与体积。
用法：
    python tools/precompute_transmission.py --limit 40          # 试算，比较各倍数
    python tools/precompute_transmission.py                     # 全量生成
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.hazydet import ROOT, load_max_depth  # noqa: E402

PROJ = Path(__file__).resolve().parents[1]
BETA_JSON = PROJ / "runs" / "beta_estimate.json"
TARGET_LONG = 640          # 与训练时的 resize 目标一致


def load_depth_abs(stem: str, depth_dir: Path, max_depth: float) -> np.ndarray:
    im = Image.open(depth_dir / f"{stem}.png")
    a = np.asarray(im)
    if a.ndim == 3:
        a = a[..., 0]
    full = 65535.0 if a.dtype == np.uint16 else 255.0
    return np.clip(a.astype(np.float32) / full, 0.0, 1.0) * float(max_depth)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--probe", action="store_true",
                    help="只试算不同降采样倍数的精度与体积，不写文件")
    args = ap.parse_args()

    beta_map = {k: float(v["beta"])
                for k, v in json.loads(BETA_JSON.read_text(encoding="utf-8")).items()}
    md = load_max_depth()
    depth_dir = ROOT / "Depth" / "normalized_depth_maps"
    ann = json.loads((ROOT / "train" / "train_coco.json").read_text(encoding="utf-8"))
    stems = [Path(im["file_name"]).stem for im in ann["images"]]
    if args.limit:
        stems = stems[:args.limit]
    default_beta = float(np.median(list(beta_map.values())))
    print(f"待处理 {len(stems)} 张    β 中位 {default_beta:.4f}")

    if args.probe:
        print(f"\n{'倍数':>6}{'存储分辨率':>12}{'平均误差':>12}{'最大误差':>12}"
              f"{'单张':>10}{'8000张估算':>14}")
        print("-" * 70)
        for scale in (1, 2, 4, 8, 16):
            errs, maxs, sizes = [], [], []
            for stem in stems[:12]:
                d = load_depth_abs(stem, depth_dir, md.get(stem, 0.0))
                beta = beta_map.get(stem, default_beta)
                t_full = np.exp(-beta * d).astype(np.float32)

                h, w = t_full.shape
                nh, nw = max(1, h // scale), max(1, w // scale)
                small = np.asarray(
                    Image.fromarray((t_full * 255).astype(np.uint8)).resize(
                        (nw, nh), Image.BILINEAR), dtype=np.float32) / 255.0
                up = np.asarray(
                    Image.fromarray((small * 255).astype(np.uint8)).resize(
                        (w, h), Image.BILINEAR), dtype=np.float32) / 255.0
                errs.append(float(np.abs(up - t_full).mean()))
                maxs.append(float(np.abs(up - t_full).max()))
                # 体积
                buf = Path("/tmp/_t.png") if False else None
                import io
                bio = io.BytesIO()
                Image.fromarray((small * 255).astype(np.uint8)).save(
                    bio, format="PNG", optimize=True)
                sizes.append(bio.tell())
            print(f"{scale:>6}{f'{w // scale}x{h // scale}':>12}"
                  f"{np.mean(errs):>12.5f}{np.mean(maxs):>12.4f}"
                  f"{np.mean(sizes) / 1024:>9.1f}K"
                  f"{np.mean(sizes) * 8000 / 1024**3:>13.2f}G")
        print(f"\n  原深度图: 25.58 GB  （每张 3.2 MB）")
        return

    # 全量生成
    out_dir = Path(args.out_dir) if args.out_dir else (
        ROOT / "Transmission")
    out_dir.mkdir(parents=True, exist_ok=True)
    SCALE = 4
    print(f"输出目录 {out_dir}   降采样 1/{SCALE}")
    t0 = time.time()
    total = 0
    for i, stem in enumerate(stems):
        d = load_depth_abs(stem, depth_dir, md.get(stem, 0.0))
        beta = beta_map.get(stem, default_beta)
        t = np.exp(-beta * d)
        h, w = t.shape
        nh, nw = max(1, h // SCALE), max(1, w // SCALE)
        im = Image.fromarray((t * 255).astype(np.uint8)).resize((nw, nh),
                                                               Image.BILINEAR)
        p = out_dir / f"{stem}.png"
        im.save(p, format="PNG", optimize=True)
        total += p.stat().st_size
        if (i + 1) % 500 == 0 or (i + 1) == len(stems):
            el = time.time() - t0
            print(f"  {i + 1}/{len(stems)}  {el:.0f}s  "
                  f"已写 {total / 1024**2:.0f} MB  "
                  f"预计总计 {total / (i + 1) * len(stems) / 1024**3:.2f} GB", flush=True)
    print(f"\n完成：{len(stems)} 张，共 {total / 1024**3:.2f} GB"
          f"（原深度图 25.58 GB，压缩 {25.58 / (total / 1024**3):.0f} 倍）")
    print(f"输出 {out_dir}")


if __name__ == "__main__":
    main()
