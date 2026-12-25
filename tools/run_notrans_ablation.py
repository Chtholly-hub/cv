"""一键运行透射率分支消融实验（--no-trans）全流程：
  1. 训练 60 轮无透射率分支的像素空间 x0 残差扩散模型
     -> runs/diff_256px_b64_notrans/last.pth
  2. 在 HazyDet test（2000 张，4 步 DDIM）评测并缓存复原图
     -> runs/diff_eval_notrans.json & w0_logs/restored_cache_notrans/
  3. 在真实雾集 RDDTS（200 张，4 步 DDIM）评测泛化能力
     -> runs/diff_eval_real_notrans.json
  4. 计算无透射率模型的有效区 PSNR / SSIM
     -> w0_logs/paired_metrics_notrans.json
  5. 重新生成论文图表（自动补齐 fig6_ablation_notrans.png）
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity as ssim

_HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_HERE))

from data.hazydet import HazyDetPairs  # noqa: E402
from tools.paired_metrics import load_valid, psnr  # noqa: E402


def run_step(cmd: list[str], title: str) -> None:
    print(f"\n{'=' * 72}\n>>> {title}\n    {' '.join(cmd)}\n{'=' * 72}", flush=True)
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=str(_HERE))
    if proc.returncode != 0:
        raise SystemExit(f"步骤失败（exit={proc.returncode}）：{title}")
    print(f"<<< 完成：{title}（耗时 {(time.time() - t0) / 60:.1f} 分钟）", flush=True)


def compute_notrans_psnr_ssim(cache_dir: Path, out_path: Path) -> None:
    ds = HazyDetPairs("test", load_clean=True)
    rows = []
    for i in range(len(ds)):
        s = ds[i]
        name = s["meta"]["file_name"]
        rp = cache_dir / (Path(name).stem + ".png")
        if not rp.exists():
            continue
        h = load_valid(s, "hazy")
        c = load_valid(s, "clean")
        nh, nw = h.shape[:2]
        r = np.asarray(Image.open(rp).convert("RGB"))[:nh, :nw]
        rows.append({
            "name": name,
            "psnr_hazy": psnr(h.astype(np.float32), c.astype(np.float32)),
            "psnr_rest": psnr(r.astype(np.float32), c.astype(np.float32)),
            "ssim_hazy": float(ssim(c, h, channel_axis=2, data_range=255)),
            "ssim_rest": float(ssim(c, r, channel_axis=2, data_range=255)),
        })
    summary = {
        "n_images": len(rows),
        "psnr_hazy": float(np.mean([x["psnr_hazy"] for x in rows])),
        "psnr_rest": float(np.mean([x["psnr_rest"] for x in rows])),
        "ssim_hazy": float(np.mean([x["ssim_hazy"] for x in rows])),
        "ssim_rest": float(np.mean([x["ssim_rest"] for x in rows])),
    }
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"无透射率配对指标（{len(rows)} 张）："
        f"PSNR={summary['psnr_rest']:.2f} dB (雾图 {summary['psnr_hazy']:.2f})  "
        f"SSIM={summary['ssim_rest']:.4f} (雾图 {summary['ssim_hazy']:.4f})",
        flush=True,
    )


def main() -> None:
    py = sys.executable
    out_dir = _HERE / "runs" / "diff_256px_b64_notrans"
    ckpt = out_dir / "last.pth"
    cache_dir = _HERE / "w0_logs" / "restored_cache_notrans"

    if not ckpt.exists():
        run_step(
            [
                py, "-X", "utf8", str(_HERE / "restore" / "train.py"),
                "--epochs", "60", "--crop", "256", "--batch-size", "4",
                "--amp", "--num-workers", "4",
                "--pred-type", "x0", "--no-trans",
                "--log-interval", "250",
                "--out", str(out_dir),
            ],
            "1/5 训练 --no-trans 消融模型（60 epochs）",
        )
    else:
        print(f"已检测到 {ckpt}，跳过训练步骤。", flush=True)

    run_step(
        [
            py, "-X", "utf8", str(_HERE / "system" / "eval_restore_detect.py"),
            "--mode", "restored", "--split", "test", "--steps", "4",
            "--batch-size", "4", "--workers", "4",
            "--ckpt-dehaze", str(ckpt),
            "--save-restored", str(cache_dir),
            "--out", str(_HERE / "runs" / "diff_eval_notrans.json"),
        ],
        "2/5 HazyDet test（2000 张）消融评测",
    )

    run_step(
        [
            py, "-X", "utf8", str(_HERE / "system" / "eval_restore_detect.py"),
            "--mode", "restored", "--split", "real_test", "--steps", "4",
            "--batch-size", "4", "--workers", "4",
            "--ckpt-dehaze", str(ckpt),
            "--out", str(_HERE / "runs" / "diff_eval_real_notrans.json"),
        ],
        "3/5 真实雾集 RDDTS（200 张）消融评测",
    )

    print(f"\n{'=' * 72}\n>>> 4/5 计算 --no-trans 有效区 PSNR / SSIM\n{'=' * 72}", flush=True)
    compute_notrans_psnr_ssim(cache_dir, _HERE / "w0_logs" / "paired_metrics_notrans.json")

    run_step(
        [py, "-X", "utf8", str(_HERE / "tools" / "make_thesis_figures.py")],
        "5/5 更新论文第四章全套高清图表",
    )
    print("\n🎉 全部消融实验与图表更新完成！", flush=True)


if __name__ == "__main__":
    main()
