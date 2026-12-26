"""优化 1 实测脚本：无雾自动跳过门控（TransmissionNet 估雾）+ PyTorch 推理加速对比。

1. 在 HazyDet val（前 200 张清晰图 vs 200 张雾图）上统计 TransmissionNet 输出的
   透射率分布，搜索最佳无雾门控阈值并评测准确率 / 误跳过率。
2. 在 RTX 5070 上严格对比（预热 + 30 次 CUDA 同步计时）：
   - FP32（无混合精度）
   - AMP-FP16（当前默认）
   - AMP-BF16
   - AMP-FP16 + channels_last (NHWC)
   - 无雾门控触发跳过扩散（晴天场景）
结果保存至 w0_logs/bench_accel.json。
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

_HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_HERE))

from data.hazydet import HazyDetPairs  # noqa: E402
from system.pipeline import DehazeDetectPipeline, default_ckpts  # noqa: E402


def bench_restore(pipe: DehazeDetectPipeline, x: torch.Tensor, *,
                  use_amp: bool, amp_dtype: torch.dtype,
                  channels_last: bool, n_warmup: int = 5, n_runs: int = 25) -> dict:
    model = pipe.dehaze
    if channels_last:
        model = model.to(memory_format=torch.channels_last)
        inp = x.to(memory_format=torch.channels_last)
    else:
        model = model.to(memory_format=torch.contiguous_format)
        inp = x.contiguous()

    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        for _ in range(n_warmup):
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                _ = pipe.diff.ddim_sample(model, inp, steps=4, return_trans=True, seed=42)
        torch.cuda.synchronize()

        times = []
        out_ref = None
        for _ in range(n_runs):
            t0 = time.perf_counter()
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                out, _ = pipe.diff.ddim_sample(model, inp, steps=4, return_trans=True, seed=42)
            torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000.0)
            out_ref = out.clamp(0, 1).float().cpu()

    peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    # 恢复连续格式避免影响后续测试
    pipe.dehaze.to(memory_format=torch.contiguous_format)
    return {
        "mean_ms": float(np.mean(times)),
        "median_ms": float(np.median(times)),
        "std_ms": float(np.std(times)),
        "fps": float(1000.0 / np.mean(times)),
        "peak_vram_mb": float(peak_mb),
        "out": out_ref,
    }


def main() -> None:
    deh, det = default_ckpts()
    pipe = DehazeDetectPipeline(dehaze_ckpt=deh, det_ckpt=det, steps=4, device="cuda")

    # ── Part A: 无雾门控阈值实测（val 前 200 对清晰图 / 雾图）──
    ds = HazyDetPairs("val", load_clean=True, load_depth=False)
    n_eval = min(200, len(ds))
    clean_means, hazy_means = [], []
    clean_p25s, hazy_p25s = [], []
    gate_times = []

    with torch.no_grad():
        # 预热 TransmissionNet
        s0 = ds[0]
        _ = pipe.dehaze.transmission(s0["hazy"][None].cuda())
        torch.cuda.synchronize()

        for i in range(n_eval):
            s = ds[i]
            nh, nw = (int(v) for v in s["meta"]["new_shape"])
            c = s["clean"][None].cuda()
            h = s["hazy"][None].cuda()

            t0 = time.perf_counter()
            with torch.amp.autocast("cuda", enabled=True):
                tc = pipe.dehaze.transmission(c)[0, 0, :nh, :nw]
            torch.cuda.synchronize()
            gate_times.append((time.perf_counter() - t0) * 1000.0)

            with torch.amp.autocast("cuda", enabled=True):
                th = pipe.dehaze.transmission(h)[0, 0, :nh, :nw]

            tc_np = tc.float().cpu().numpy()
            th_np = th.float().cpu().numpy()
            clean_means.append(float(tc_np.mean()))
            hazy_means.append(float(th_np.mean()))
            clean_p25s.append(float(np.percentile(tc_np, 25)))
            hazy_p25s.append(float(np.percentile(th_np, 25)))

    cm, hm = np.array(clean_means), np.array(hazy_means)
    cp, hp = np.array(clean_p25s), np.array(hazy_p25s)

    print("=== 透射率无雾门控分布（HazyDet val 200 对）===")
    print(f"TransmissionNet 单图估雾耗时: {np.mean(gate_times):.2f} ms")
    print(f"清晰图 mean(t): 均值={cm.mean():.3f}  P10={np.percentile(cm, 10):.3f}  min={cm.min():.3f}")
    print(f"雾  图 mean(t): 均值={hm.mean():.3f}  P90={np.percentile(hm, 90):.3f}  max={hm.max():.3f}")
    print(f"清晰图 P25(t) : 均值={cp.mean():.3f}  P10={np.percentile(cp, 10):.3f}")
    print(f"雾  图 P25(t) : 均值={hp.mean():.3f}  P90={np.percentile(hp, 90):.3f}")

    # 搜索最佳保守阈值（要求雾图误跳过率 <= 5%，在此前提下最大化清晰图跳过率）
    best = None
    for thr in np.linspace(0.60, 0.92, 33):
        clean_skip = float((cm >= thr).mean())
        hazy_false_skip = float((hm >= thr).mean())
        acc = 0.5 * (clean_skip + (1.0 - hazy_false_skip))
        if hazy_false_skip <= 0.05:
            if best is None or clean_skip > best["clean_skip_rate"]:
                best = {
                    "metric": "mean_t",
                    "threshold": round(float(thr), 3),
                    "clean_skip_rate": round(clean_skip, 4),
                    "hazy_false_skip_rate": round(hazy_false_skip, 4),
                    "accuracy": round(acc, 4),
                }
    if best is None:
        thr = float(np.percentile(hm, 95))
        best = {
            "metric": "mean_t",
            "threshold": round(thr, 3),
            "clean_skip_rate": round(float((cm >= thr).mean()), 4),
            "hazy_false_skip_rate": round(float((hm >= thr).mean()), 4),
            "accuracy": round(0.5 * (float((cm >= thr).mean()) + float((hm < thr).mean())), 4),
        }
    print(f"\n推荐保守门控阈值: mean(t) >= {best['threshold']:.3f}  "
          f"清晰图跳过率={best['clean_skip_rate']*100:.1f}%  "
          f"雾图误跳过率={best['hazy_false_skip_rate']*100:.1f}%  "
          f"总体准确率={best['accuracy']*100:.1f}%")

    # ── Part B: 推理精度与内存排布基准对比 ──
    x = ds[0]["hazy"][None].cuda()
    print("\n=== PyTorch 推理加速对比（RTX 5070，640×640，4 步 DDIM，25 次平均）===")
    cfgs = [
        ("FP32 (基线对照)", False, torch.float32, False),
        ("AMP-FP16 (当前默认)", True, torch.float16, False),
        ("AMP-BF16", True, torch.bfloat16, False),
        ("AMP-FP16 + NHWC", True, torch.float16, True),
    ]
    bench_rows = []
    ref_out = None
    for name, use_amp, dt, cl in cfgs:
        r = bench_restore(pipe, x, use_amp=use_amp, amp_dtype=dt, channels_last=cl)
        if ref_out is None:
            ref_out = r["out"]
        mae = float((r["out"] - ref_out).abs().mean())
        row = {
            "name": name,
            "restore_ms": round(r["mean_ms"], 2),
            "std_ms": round(r["std_ms"], 2),
            "fps": round(r["fps"], 2),
            "peak_vram_mb": round(r["peak_vram_mb"], 1),
            "mae_vs_fp32": round(mae, 6),
        }
        bench_rows.append(row)
        print(f"  {name:<22}  {row['restore_ms']:7.2f} ms (±{row['std_ms']:4.1f})  "
              f"{row['fps']:6.2f} FPS  VRAM {row['peak_vram_mb']:6.1f} MB  "
              f"vs FP32 MAE={row['mae_vs_fp32']:.5f}")

    # 测量纯检测器耗时（用于计算晴天跳过扩散后的端到端速度）
    det_times = []
    with torch.no_grad():
        for _ in range(5):
            _ = pipe.detect(x[0])
        torch.cuda.synchronize()
        for _ in range(25):
            t0 = time.perf_counter()
            _ = pipe.detect(x[0])
            torch.cuda.synchronize()
            det_times.append((time.perf_counter() - t0) * 1000.0)
    det_ms = float(np.mean(det_times))
    gate_ms = float(np.mean(gate_times))
    clear_total_ms = gate_ms + det_ms
    print(f"\n  无雾门控跳过扩散（晴天端到端）: 估雾 {gate_ms:.2f} ms + 检测 {det_ms:.2f} ms "
          f"= {clear_total_ms:.2f} ms ({1000.0 / clear_total_ms:.1f} FPS)")

    out = {
        "gpu": torch.cuda.get_device_name(0),
        "fog_gate": {
            "n_pairs": n_eval,
            "gate_ms": round(gate_ms, 2),
            "clean_mean_t": round(float(cm.mean()), 4),
            "hazy_mean_t": round(float(hm.mean()), 4),
            "recommended": best,
        },
        "detect_ms": round(det_ms, 2),
        "clear_e2e_ms": round(clear_total_ms, 2),
        "clear_e2e_fps": round(1000.0 / clear_total_ms, 2),
        "restore_benchmarks": bench_rows,
    }
    out_path = _HERE / "w0_logs" / "bench_accel.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n已保存 {out_path}")


if __name__ == "__main__":
    main()
