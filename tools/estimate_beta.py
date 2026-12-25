"""反推每张训练图的散射系数 β 与大气光 A。

依据大气散射模型：
    I = J·t + A·(1 − t),   t = exp(−β·d)

HazyDet 只公布了“合成时 A 与 β 从某个分布随机采样”，没有逐图记录。
但官方同时给了 clean(J)、hazy(I)、depth(d)，因此可以逐图反解：

    由 I = J·t + A(1−t)  =>  t = (A − I) / (A − J)
    再由 t = exp(−β d)   =>  β = −ln(t) / d

做法：对 A 做一维搜索（论文给的范围 [0.7, 0.9]），
每个 A 下用逐像素 β 的中位数作为该图的 β，取重建残差最小的组合。

产出 beta_estimate.json： {图像stem: {"A":…, "beta":…, "n":…, "res":…}}
后续据此生成 t_gt = exp(−β·d) 作为透射率分支的监督信号。

用法：
    python tools/estimate_beta.py --limit 20      # 先小样本估时
    python tools/estimate_beta.py                 # 全量（8000 张）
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

A_GRID = np.arange(0.70, 0.9001, 0.005)
SCALE = 4          # 降采样倍数：透射率是低频量，1/4 分辨率足够
N_PIX = 20000      # 每图采样像素数


def estimate_one(stem: str, depth_dir: Path, clean_p: Path, hazy_p: Path,
                 max_depth: float) -> dict | None:
    dp = depth_dir / f"{stem}.png"
    if not (dp.exists() and clean_p.exists() and hazy_p.exists()):
        return None

    # 深度：16 位 PNG -> 相对深度 -> 绝对深度；顺带降采样
    dim = Image.open(dp)
    dim = dim.resize((max(1, dim.width // SCALE), max(1, dim.height // SCALE)),
                     Image.BILINEAR)
    d = np.asarray(dim, dtype=np.float32)
    if d.ndim == 3:
        d = d[..., 0]
    full = 65535.0 if dim.mode.startswith("I;16") or dim.mode == "I" else 255.0
    d = np.clip(d / full, 0.0, 1.0) * float(max_depth)

    # 图像同尺寸（用 draft 加速 JPEG 解码）
    J = Image.open(clean_p)
    I = Image.open(hazy_p)
    J.draft("RGB", (d.shape[1] * 2, d.shape[0] * 2))
    I.draft("RGB", (d.shape[1] * 2, d.shape[0] * 2))
    J = J.convert("RGB").resize((d.shape[1], d.shape[0]), Image.BILINEAR)
    I = I.convert("RGB").resize((d.shape[1], d.shape[0]), Image.BILINEAR)
    J = np.asarray(J, dtype=np.float32).mean(2) / 255.0
    I = np.asarray(I, dtype=np.float32).mean(2) / 255.0

    valid = d > 1.0                    # 去掉无效深度
    if valid.sum() < 100:
        return None
    dv, Jv, Iv = d[valid], J[valid], I[valid]

    idx = np.random.choice(dv.size, size=min(N_PIX, dv.size), replace=False)
    dv, Jv, Iv = dv[idx], Jv[idx], Iv[idx]
    denom = np.maximum(np.abs(dv), 1e-3)

    best = None
    for A in A_GRID:
        t = (A - Iv) / np.maximum(A - Jv, 1e-6)
        t = np.clip(t, 1e-4, 1.0)
        beta = float(np.median(-np.log(t) / denom))
        if not (0.0 < beta < 2.0):
            continue
        t2 = np.exp(-beta * dv)
        rec = Jv * t2 + A * (1 - t2)
        res = float(np.mean((rec - Iv) ** 2))
        if best is None or res < best["res"]:
            best = {"A": round(float(A), 4), "beta": round(beta, 6),
                    "res": round(res, 6), "n": int(dv.size)}
    return best


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    spec = ROOT / "train"
    depth_dir = ROOT / "Depth" / "normalized_depth_maps"
    md = load_max_depth()
    ann = json.loads((spec / "train_coco.json").read_text(encoding="utf-8"))
    names = [im["file_name"] for im in ann["images"]]
    if args.limit:
        names = names[:args.limit]

    out_p = Path(args.out) if args.out else (
        Path(__file__).resolve().parents[1] / "runs" / "beta_estimate.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)

    print(f"待处理 {len(names)} 张", flush=True)
    result: dict[str, dict] = {}
    fails = 0
    t0 = time.time()
    for i, fn in enumerate(names):
        stem = Path(fn).stem
        try:
            r = estimate_one(stem, depth_dir, spec / "images" / fn,
                             spec / "hazy_images" / fn, md.get(stem, 0.0))
        except Exception as exc:
            r = None
            if fails < 5:
                print(f"  !! {stem}: {type(exc).__name__}: {exc}", flush=True)
        if r:
            result[stem] = r
        else:
            fails += 1
        if (i + 1) % 200 == 0 or (i + 1) == len(names):
            el = time.time() - t0
            eta = el / (i + 1) * (len(names) - i - 1)
            print(f"  {i + 1}/{len(names)}  成功 {len(result)}  失败 {fails}  "
                  f"{el:.0f}s  预计剩余 {eta / 60:.1f} min", flush=True)
            out_p.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")

    out_p.write_text(json.dumps(result, ensure_ascii=False, indent=1),
                     encoding="utf-8")
    print(f"\n完成：{len(result)} 成功 / {fails} 失败  已保存 {out_p}", flush=True)

    if result:
        bs = np.array([v["beta"] for v in result.values()])
        As = np.array([v["A"] for v in result.values()])
        rs = np.array([v["res"] for v in result.values()])
        print(f"  β  均值 {bs.mean():.4f}  中位 {np.median(bs):.4f}  "
              f"范围 [{bs.min():.4f}, {bs.max():.4f}]")
        print(f"  A  均值 {As.mean():.3f}  范围 [{As.min():.3f}, {As.max():.3f}]")
        print(f"  拟合残差 MSE 中位 {np.median(rs):.5f}")
        print(f"  论文报告: A~N(0.8,0.05²)∈[0.7,0.9], β~N(0.045,0.02²)∈[0.02,0.16]")


if __name__ == "__main__":
    main()
