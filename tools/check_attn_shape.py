"""核实 AttnBlock 实际做的是「通道注意力」还是「空间注意力」。

同时估算若改成正确的空间自注意力，在 640×640 推理时的代价。
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

_HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_HERE))

from restore.model import AttnBlock  # noqa: E402

dev = "cuda"
CH = 256          # level 2 的通道数（base 64 × mult 4）
HW = 160          # level 2 在 640 输入下的空间尺寸
B, HEADS = 1, 4

print("=" * 70)
print(f"当前 AttnBlock：ch={CH}  空间 {HW}×{HW}  heads={HEADS}")
print("=" * 70)

blk = AttnBlock(CH, heads=HEADS).to(dev).eval()
x = torch.randn(B, CH, HW, HW, device=dev)

# 复现 forward 内部的形状
with torch.no_grad():
    qkv = blk.qkv(blk.norm(x))
    q, k, v = qkv.chunk(3, dim=1)
    q_c = q.reshape(B, HEADS, CH // HEADS, HW * HW)
print(f"  q/k/v 形状           : {tuple(q_c.shape)}")
print(f"  sdpa 解释为 (L, E)   : L={q_c.shape[-2]}  E={q_c.shape[-1]}")
print(f"  注意力矩阵形状        : ({q_c.shape[-2]}, {q_c.shape[-2]})  ← 沿通道")
print(f"  注意力矩阵元素数      : {q_c.shape[-2] ** 2:,}")

# 实测耗时与显存
torch.cuda.reset_peak_memory_stats()
torch.cuda.synchronize()
t0 = time.time()
with torch.no_grad():
    for _ in range(10):
        blk(x)
torch.cuda.synchronize()
dt = (time.time() - t0) / 10
peak = torch.cuda.max_memory_allocated() / 1e9
print(f"\n  单次耗时              : {dt * 1000:.1f} ms")
print(f"  峰值显存              : {peak:.2f} GB")

# 对比：正确空间自注意力（(B, heads, HW, C_h)）的理论代价
L = HW * HW
E = CH // HEADS
print()
print("=" * 70)
print("若改成正确的空间自注意力 (B, heads, HW, C_h)")
print("=" * 70)
print(f"  注意力矩阵形状        : ({L:,}, {L:,})")
print(f"  每头元素数            : {L ** 2:,}  ({L ** 2 * 4 / 1e9:.1f} G 个 float32)")
print(f"  × {HEADS} 头            : {L ** 2 * HEADS * 4 / 1e9:.1f} GB（若不使用 flash 融合）")
flops = 2 * L * L * E * HEADS
print(f"  注意力计算量          : {flops / 1e12:.1f} TFLOP / 单图 / 单层")

print()
print("=" * 70)
print("定性结论")
print("=" * 70)
print("  · 当前实现沿 **通道维** 做注意力（与 Restormer MDTA 同型），")
print("    相似度由完整空间图样计算，计算复杂度 O(C² · HW)，**对空间分辨率线性**。")
print("  · 若改为空间自注意力，复杂度 O(HW² · C)，160×160 时注意力矩阵达")
print(f"    {L:,}² ≈ {L ** 2 / 1e6:.0f} M 元素/头，比当前高约 {L ** 2 / ((CH // HEADS) ** 2) / 1e6:.0f} 百万倍，")
print("    640×640 推理不可行。")
