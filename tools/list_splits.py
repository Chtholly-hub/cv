"""列出 HazyDet 各划分的实际内容与配对完整性。"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.hazydet import ROOT  # noqa: E402

print("=" * 74)
print("HazyDet 划分结构")
print("=" * 74)

print(f"\n{'划分':<14}{'清晰图':>8}{'雾图':>8}{'配对':>10}{'标注':>22}")
print("-" * 74)
for sp in ("train", "val", "test"):
    d = ROOT / sp
    c = {p.stem for p in (d / "images").glob("*.jpg")}
    h = {p.stem for p in (d / "hazy_images").glob("*.jpg")}
    ann = next(d.glob("*_coco.json"), None)
    status = "完整" if c == h else "有缺失"
    print(f"{sp:<14}{len(c):>8}{len(h):>8}{status:>10}{ann.name if ann else '-':>22}")

rw = ROOT / "real_world"
print(f"\n{'real_world':<14}{'—':>8}", end="")
for sub in ("train", "test"):
    n = len(list((rw / sub).glob("*.jpg")))
    print(f"\n  real_world/{sub}: {n} 张，全部是雾图（没有 images/ 清晰图目录）", end="")
print()

print("\n" + "=" * 74)
print("哪些划分能做哪些评测")
print("=" * 74)
rows = [
    ("train", "8000", "训练扩散模型", "—"),
    ("val", "1000", "调参 / 选检查点", "PSNR/SSIM/LPIPS + mAP"),
    ("test", "2000", "最终评测（主结果）", "PSNR/SSIM/LPIPS + mAP"),
    ("real_world/test", "200", "跨域评测", "只能算 mAP（无配对，算不了 PSNR）"),
]
print(f"\n{'划分':<18}{'数量':>6}  {'用途':<22}{'能算的指标'}")
print("-" * 74)
for a, b, c, d in rows:
    print(f"{a:<18}{b:>6}  {c:<22}{d}")

print("""
关键点：
  1) train / val / test 三个划分**都有配对**（images + hazy_images）
     → 所以这三个上既能算 mAP，也能算 PSNR/SSIM/LPIPS
  2) real_world **没有配对**（只有雾图）
     → 只能算 mAP —— 这就是官方表里 RDDTS 不报 PSNR 的原因
  3) 纪律：test 有配对也**绝不能拿来训练**，只用于最终评测
""")
