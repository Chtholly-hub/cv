"""扫描扩散模型的显存/速度配置，找出 12 GB 卡上可行的训练设置。

用随机张量替代真实数据，只测显存与速度，不做数据加载。
每个配置跑 3 步（第 1 步含编译/预热，不计时）。
"""
from __future__ import annotations

import gc
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from restore.model import DehazeModel, Diffusion  # noqa: E402

TOTAL_GB = torch.cuda.get_device_properties(0).total_memory / 1024**3
print(f"GPU {torch.cuda.get_device_name(0)}  总显存 {TOTAL_GB:.1f} GB\n")

# (crop, batch, base, amp, attn_levels)
CONFIGS = [
    (320, 8, 64, False, (2, 3)),   # 冒烟测试用的配置（已知爆炸）
    (320, 4, 64, True,  (2, 3)),
    (320, 2, 64, True,  (2, 3)),
    (256, 4, 64, True,  (2, 3)),
    (256, 2, 64, True,  (2, 3)),
    (320, 2, 64, True,  (2,)),     # 去掉最高层注意力
    (320, 4, 48, True,  (2, 3)),
    (320, 4, 64, True,  (2,)),
    (384, 2, 64, True,  (2,)),
    (256, 4, 64, True,  (2,)),
]

print(f"{'crop':>5} {'batch':>6} {'base':>5} {'amp':>5} {'attn':>7} "
      f"{'参数量':>9} {'峰值显存':>9} {'s/iter':>8}  {'可行':>6}")
print("-" * 78)

results = []
for crop, batch, base, amp, attn in CONFIGS:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    try:
        model = DehazeModel(base=base, mults=(1, 2, 4, 8), trans_base=32,
                            attn_levels=attn).cuda()
        n_par = sum(p.numel() for p in model.parameters())
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
        scaler = torch.amp.GradScaler("cuda", enabled=amp)
        diff = Diffusion(T=1000, device="cuda")
        hazy = torch.rand(batch, 3, crop, crop, device="cuda")
        clean = torch.rand(batch, 3, crop, crop, device="cuda")
        t_gt = torch.rand(batch, 1, crop, crop, device="cuda")

        model.train()
        times = []
        for step in range(3):
            torch.cuda.synchronize()
            t0 = time.time()
            with torch.amp.autocast("cuda", enabled=amp):
                loss, _ = diff.training_loss(model, hazy, clean, t_gt=t_gt)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            scaler.step(opt)
            scaler.update()
            torch.cuda.synchronize()
            if step > 0:
                times.append(time.time() - t0)

        peak = torch.cuda.max_memory_allocated() / 1024**3
        dt = sum(times) / len(times)
        ok = "OK" if peak < TOTAL_GB * 0.92 else "爆显存"
        print(f"{crop:>5} {batch:>6} {base:>5} {str(amp):>5} {str(attn):>7} "
              f"{n_par / 1e6:>8.2f}M {peak:>8.2f}G {dt:>7.2f}s  {ok:>6}")
        results.append((crop, batch, base, amp, attn, peak, dt))

        del model, opt, scaler, hazy, clean, t_gt
    except torch.cuda.OutOfMemoryError as e:
        print(f"{crop:>5} {batch:>6} {base:>5} {str(amp):>5} {str(attn):>7} "
              f"{'':>9} {'OOM':>9} {'':>8}  {'失败':>6}")
    except Exception as e:
        print(f"{crop:>5} {batch:>6} {base:>5} {str(amp):>5} {str(attn):>7} "
              f"  错误: {type(e).__name__}: {str(e)[:40]}")

print("\n" + "=" * 78)
print("推算训练耗时（HazyDet 8000 张，1 epoch = 8000/batch 步）")
print("=" * 78)
for crop, batch, base, amp, attn, peak, dt in results:
    if peak >= TOTAL_GB * 0.92:
        continue
    n_iter = 8000 // batch
    ep = n_iter * dt / 60
    print(f"  crop{crop} batch{batch} base{base} amp={amp} attn{attn}: "
          f"{n_iter} 步/epoch, {ep:.1f} min/epoch, 60 epoch = {ep * 60 / 60:.1f} h")
