"""测量推理开销：640x640 全图、不同采样步数下的显存与延时。

这直接关系到 E3（扩散实时化）能拿到什么数字，也是"质量-延时曲线"的基础。
"""
from __future__ import annotations

import gc
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from restore.model import DehazeModel, Diffusion  # noqa: E402

TOTAL = torch.cuda.get_device_properties(0).total_memory / 1024**3
print(f"GPU {torch.cuda.get_device_name(0)}  总显存 {TOTAL:.1f} GB\n")

H = W = 640
print(f"{'步数':>5} {'峰值显存':>9} {'单张延时':>9} {'4090级提速后':>12}")
print("-" * 42)

for base, attn in ((64, (2, 3)),):
    for steps in (4, 8, 15, 20, 50):
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        model = DehazeModel(base=base, attn_levels=attn).cuda().eval()
        diff = Diffusion(T=1000, device="cuda")
        hazy = torch.rand(1, 3, H, W, device="cuda")

        with torch.no_grad():
            with torch.amp.autocast("cuda", enabled=True):
                out, conf = diff.ddim_sample(model, hazy, steps=steps,
                                             return_trans=True)
            torch.cuda.synchronize()
            t0 = time.time()
            for _ in range(2):
                diff.ddim_sample(model, hazy, steps=steps)
            torch.cuda.synchronize()
            dt = (time.time() - t0) / 2

        peak = torch.cuda.max_memory_allocated() / 1024**3
        print(f"{steps:>5} {peak:>8.2f}G {dt * 1000:>8.1f}ms {dt / 3.5 * 1000:>11.1f}ms")
        del model, diff, hazy, out, conf

print("\n注：最后一列是按 5090 约为 5070 的 3.5 倍算力粗估。")
print("    未做蒸馏/量化/TensorRT，后续优化空间还很大。")
