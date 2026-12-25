"""测数据加载吞吐：判断训练是"数据饿死 GPU"还是"GPU 算不动"。

对比两种数据源的取样速度：
  A) 现方案：雾图 JPG + 清晰图 JPG + 16 位深度 PNG（3.2 MB）
  B) 预计算：雾图 JPG + 清晰图 JPG + 透射率 PNG（14 KB）
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.hazydet import HazyDetPairs  # noqa: E402
from restore.train import PairedCrop, load_beta  # noqa: E402

N = 40
print("=" * 70)
print(f"数据加载基准（单进程，各取 {N} 个样本）")
print("=" * 70)

beta = load_beta()

# A) 现方案：解码 16 位深度图
base = HazyDetPairs("train", load_clean=True, load_depth=True, hflip_prob=0.0)
ds_a = PairedCrop(base, crop=256, use_trans=True, beta_map=beta)
t0 = time.time()
for i in range(N):
    ds_a[i]
a_el = time.time() - t0
print(f"\nA) 现方案（深度 PNG 3.2 MB）")
print(f"   {N} 个样本 {a_el:.2f}s  →  {a_el / N * 1000:.1f} ms/样本  "
      f"→  单进程 {N / a_el:.1f} 样本/秒")
print(f"   4 worker 理论吞吐 {4 * N / a_el:.1f} 样本/秒")

# B) 预计算版本：只读小 PNG
trans_dir = Path(r"D:\bishe\datasets\HazyDet\Transmission")
if trans_dir.exists() and any(trans_dir.glob("*.png")):
    import numpy as np
    from PIL import Image
    base2 = HazyDetPairs("train", load_clean=True, load_depth=False, hflip_prob=0.0)
    stems = [Path(im["file_name"]).stem for im in base2.images[:N]]
    t0 = time.time()
    for stem in stems:
        Image.open(trans_dir / f"{stem}.png").convert("L")
    # 加上两张 JPG 的读取（与 A 相同部分）
    for i in range(N):
        s = base2[i]
    b_el = time.time() - t0
    print(f"\nB) 预计算方案（透射率 PNG 14 KB + 两张 JPG）")
    print(f"   {N} 个样本 {b_el:.2f}s  →  {b_el / N * 1000:.1f} ms/样本  "
          f"→  单进程 {N / b_el:.1f} 样本/秒")
    print(f"   4 worker 理论吞吐 {4 * N / b_el:.1f} 样本/秒")
    print(f"\n   提速 {a_el / b_el:.1f} 倍")

print()
print("=" * 70)
print("判断")
print("=" * 70)
print(f"  训练实测 0.18 s/iter，batch 4 → 需要 {4 / 0.18:.0f} 样本/秒")
print(f"  若 4 worker 供给 ≥ 该值，则 GPU 是瓶颈；否则数据是瓶颈。")
