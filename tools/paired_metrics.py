"""在 HazyDet test 上计算配对指标：PSNR / SSIM / LPIPS。

三种条件：
  ① 雾图（下限）
  ② 复原图（本方法，读 w0_logs/restored_cache 缓存）
  ③ 清晰图（上界，恒等 → PSNR=∞）

⚠️ 坐标对齐（曾经的 bug）
--------------------------
`eval_restore_detect.py --save-restored` 保存的是**检测器实际看到的**
640×640 张量：长边等比缩放到 640，其余区域用 114 灰填充。
因此缓存图的有效内容只在左上 `[:nh, :nw]` 区域。

早期版本把原图**硬拉伸**成 640×640 再与缓存图逐像素比较，
非正方形图像（如 16:9）的位置完全对不上，指标严重失真。

本版统一在**有效区**内比较：
    hazy / clean 取自数据层同一个 640×640 填充张量，同样裁到 [:nh, :nw]
    restored 取缓存图，裁到 [:nh, :nw]
三者坐标系完全一致。

同时输出按雾浓度分档的结果。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from skimage.metrics import structural_similarity as ssim

_HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_HERE))

from data.hazydet import HazyDetPairs  # noqa: E402

CACHE = _HERE / "w0_logs" / "restored_cache"


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    m = ((a - b) ** 2).mean()
    return float(10 * np.log10(255.0 ** 2 / max(m, 1e-12)))


def load_valid(s: dict, key: str) -> np.ndarray:
    """取 640×640 填充张量的有效区，返回 uint8 HWC。"""
    nh, nw = (int(v) for v in s["meta"]["new_shape"])
    t = s[key][:, :nh, :nw]
    return (t.permute(1, 2, 0).numpy() * 255.0).round().clip(0, 255).astype(np.uint8)


def main(limit: int | None, use_lpips: bool, cache: Path):
    ds = HazyDetPairs("test", load_clean=True)
    n = len(ds) if limit is None else min(limit, len(ds))

    lp_fn = None
    if use_lpips:
        import lpips
        lp_fn = lpips.LPIPS(net="alex", verbose=False).cuda().eval()

    rows, skipped = [], 0
    print(f"计算 {n} 张（有效区内比较，缓存 {cache}）…", flush=True)
    for i in range(n):
        s = ds[i]
        name = s["meta"]["file_name"]
        rp = cache / (Path(name).stem + ".png")
        if not rp.exists():
            skipped += 1
            continue

        h = load_valid(s, "hazy")
        c = load_valid(s, "clean")
        nh, nw = h.shape[:2]

        rest = np.asarray(Image.open(rp).convert("RGB"))
        if rest.shape[0] < nh or rest.shape[1] < nw:
            skipped += 1
            continue
        r = rest[:nh, :nw]
        if r.shape[:2] != h.shape[:2]:          # 兜底校验
            skipped += 1
            continue

        rec = {
            "name": name,
            "valid_hw": [nh, nw],
            "psnr_hazy": psnr(h.astype(np.float32), c.astype(np.float32)),
            "psnr_rest": psnr(r.astype(np.float32), c.astype(np.float32)),
            "ssim_hazy": float(ssim(c, h, channel_axis=2, data_range=255)),
            "ssim_rest": float(ssim(c, r, channel_axis=2, data_range=255)),
            # 雾浓度代理：雾图对比度 std 越低 → 雾越浓
            "hazy_mean": float(h.mean()),
            "hazy_std": float(h.std()),
        }
        if lp_fn is not None:
            def to_t(x):
                y = x.astype(np.float32) / 127.5 - 1.0
                return torch.from_numpy(y).permute(2, 0, 1)[None].cuda()
            with torch.no_grad():
                rec["lpips_hazy"] = float(lp_fn(to_t(h), to_t(c)).item())
                rec["lpips_rest"] = float(lp_fn(to_t(r), to_t(c)).item())
        rows.append(rec)
        if (i + 1) % 200 == 0:
            print(f"  {i + 1}/{n}", flush=True)

    if not rows:
        raise SystemExit("没有可用样本，检查缓存目录")

    print()
    print("=" * 76)
    print(f"配对指标（HazyDet test，{len(rows)} 张，跳过 {skipped}）")
    print("=" * 76)
    head = (f"{'条件':<18}{'PSNR↑':>10}{'SSIM↑':>10}"
            + (f"{'LPIPS↓':>10}" if use_lpips else ""))
    print(head)
    print("-" * 76)

    def avg(k):
        return float(np.mean([x[k] for x in rows]))

    for lbl, suf in (("① 雾图（下限）", "_hazy"), ("② 复原图（本文）", "_rest")):
        line = f"{lbl:<18}{avg('psnr' + suf):>10.2f}{avg('ssim' + suf):>10.4f}"
        if use_lpips:
            line += f"{avg('lpips' + suf):>10.4f}"
        print(line)
    print("-" * 76)
    d = (f"{'复原 − 雾图':<16}{avg('psnr_rest') - avg('psnr_hazy'):>+10.2f}"
         f"{avg('ssim_rest') - avg('ssim_hazy'):>+10.4f}")
    if use_lpips:
        d += f"{avg('lpips_rest') - avg('lpips_hazy'):>+10.4f}"
    print(d)

    # 雾浓度分档
    stds = np.array([x["hazy_std"] for x in rows])
    cuts = np.percentile(stds, [33, 67])
    print()
    print("=" * 76)
    print("按雾浓度分档（雾图对比度 std 越低 = 雾越浓）")
    print("=" * 76)
    print(f"{'分档':<16}{'样本数':>8}{'雾图PSNR':>11}{'复原PSNR':>11}"
          f"{'提升':>9}{'雾图SSIM':>11}{'复原SSIM':>11}")
    print("-" * 76)
    for lo, hi, lbl in ((-1e9, cuts[0], "浓雾(std 低)"),
                        (cuts[0], cuts[1], "中雾"),
                        (cuts[1], 1e9, "薄雾(std 高)")):
        sel = [x for x in rows if lo <= x["hazy_std"] < hi]
        if not sel:
            continue
        ph = np.mean([x["psnr_hazy"] for x in sel])
        pr = np.mean([x["psnr_rest"] for x in sel])
        sh = np.mean([x["ssim_hazy"] for x in sel])
        sr = np.mean([x["ssim_rest"] for x in sel])
        print(f"{lbl:<16}{len(sel):>8}{ph:>11.2f}{pr:>11.2f}"
              f"{pr - ph:>+9.2f}{sh:>11.4f}{sr:>11.4f}")

    hws = {tuple(x["valid_hw"]) for x in rows}
    print()
    print(f"有效区尺寸种类 {len(hws)} 种（首 5 例：{sorted(hws)[:5]}）")
    print("说明：指标在有效区内计算，不含 114 灰填充区。")

    out = _HERE / "w0_logs" / "paired_metrics.json"
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n明细已保存 {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--no-lpips", action="store_true")
    ap.add_argument("--cache", default=str(CACHE))
    a = ap.parse_args()
    main(a.limit, not a.no_lpips, Path(a.cache))
