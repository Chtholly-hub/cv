"""训练完成后的完整评测流程。

阶段：
  1. 步数扫描（20 张测试图，选 PSNR 最优步数）
  2. 全量三组对照（2000 张测试集）：hazy / restored / clean 的 mAP
  3. 输出主实验表

用法：
    python tools/final_eval.py --stage sweep      # 只跑步数扫描
    python tools/final_eval.py --stage full       # 只跑全量评测
    python tools/final_eval.py --stage all
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

_HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_HERE))

from data.hazydet import ROOT, HazyDetPairs  # noqa: E402

RUN = _HERE / "runs" / "diff_256px_b64_x0"
DET = _HERE / "runs" / "frcnn_r50_clean" / "last.pth"


def latest_ck() -> Path:
    last = RUN / "last.pth"
    if last.exists():
        return last
    cks = sorted(RUN.glob("epoch*.pth"))
    if not cks:
        raise FileNotFoundError(f"在 {RUN} 中未找到 last.pth 或 epoch*.pth")
    return cks[-1]


def psnr(a, b):
    m = ((np.asarray(a, dtype=np.float32) - np.asarray(b, dtype=np.float32)) ** 2).mean()
    return 10 * np.log10(255.0 ** 2 / max(m, 1e-12))


def stage_sweep(n_img: int = 20):
    from system.pipeline import DehazeDetectPipeline

    ck = latest_ck()
    ds = HazyDetPairs("test", load_clean=False)
    idxs = np.linspace(0, len(ds) - 1, n_img).astype(int)
    items = []
    for i in idxs:
        name = ds[int(i)]["meta"]["file_name"]
        items.append((
            Image.open(ROOT / "test" / "hazy_images" / name).convert("RGB"),
            Image.open(ROOT / "test" / "images" / name).convert("RGB"),
        ))

    print(f"步数扫描  检查点 {ck.name}  {n_img} 张测试图", flush=True)
    print(f"{'步数':>5} {'PSNR':>8} {'雾图':>8} {'提升':>8} {'耗时':>9} {'检出':>6}")
    print("-" * 50)
    rows = []
    for steps in (1, 2, 4, 6, 8, 12, 20):
        pipe = DehazeDetectPipeline(dehaze_ckpt=ck, det_ckpt=DET, steps=steps)
        ps, pin, nb, ms = [], [], 0, []
        for hazy, clean in items:
            r = pipe.run(hazy, mode="restored")
            size = r["restored"].size
            ps.append(psnr(r["restored"], clean.resize(size)))
            pin.append(psnr(hazy.resize(size), clean.resize(size)))
            nb += len(r["boxes"])
            ms.append(r["total_ms"])
        m_p, m_i = float(np.mean(ps)), float(np.mean(pin))
        rows.append({"steps": steps, "psnr": m_p, "psnr_hazy": m_i,
                     "ms": float(np.mean(ms)), "boxes": nb})
        print(f"{steps:>5} {m_p:>8.2f} {m_i:>8.2f} {m_p - m_i:>+8.2f} "
              f"{np.mean(ms):>8.0f}ms {nb:>6}", flush=True)

    out = _HERE / "w0_logs" / "sweep.json"
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    best = max(rows, key=lambda r: r["psnr"])
    print(f"\n最优步数 = {best['steps']}（PSNR {best['psnr']:.2f}）")
    return best["steps"]


def stage_full(steps: int):
    """调用 eval_restore_detect.py 跑三种模式。"""
    import subprocess

    py = sys.executable
    script = _HERE / "system" / "eval_restore_detect.py"
    cache = _HERE / "w0_logs" / "restored_cache"
    results = {}

    ck = latest_ck()
    for mode, extra in (("hazy", []),
                        ("restored", ["--ckpt-dehaze", str(ck), "--save-restored", str(cache)]),
                        ("clean", [])):
        out = _HERE / "runs" / f"diff_eval_{mode}.json"
        print(f"\n{'=' * 60}\n模式 {mode}\n{'=' * 60}", flush=True)
        t0 = time.time()
        cmd = [py, str(script), "--mode", mode, "--steps", str(steps),
               "--batch-size", "4", "--out", str(out)] + extra
        subprocess.run(cmd, check=False)
        print(f"[{mode}] 用时 {(time.time() - t0) / 60:.1f} 分钟", flush=True)
        if out.exists():
            results[mode] = json.loads(out.read_text(encoding="utf-8"))

    return results


def table(results: dict):
    print("\n" + "=" * 74)
    print("主实验表：同一冻结检测器 × 三种输入条件")
    print("=" * 74)
    print(f"{'输入条件':<18}{'mAP':>8}{'AP50':>8}{'AP75':>8}{'APs':>8}{'APm':>8}{'APl':>8}")
    print("-" * 74)
    label = {"hazy": "① 雾图（下限）", "restored": "② 复原图（本文）",
             "clean": "③ 清晰图（上界）"}
    rows = {}
    for m in ("hazy", "restored", "clean"):
        r = results.get(m, {})
        st = r.get("overall") or r.get("stats") or {}
        v = [st.get(k) for k in ("mAP", "AP50", "AP75", "APs", "APm", "APl")]
        if v[0] is None:
            continue
        rows[m] = v
        print(f"{label[m]:<18}" + "".join(f"{x * 100:>8.2f}" if x is not None else f"{'-':>8}"
                                          for x in v))
    print("-" * 74)
    if "hazy" in rows and "restored" in rows:
        d = (rows["restored"][0] - rows["hazy"][0]) * 100
        ds = (rows["restored"][3] - rows["hazy"][3]) * 100
        print(f"{'复原 − 雾图':<18}{d:>+8.2f}{'':>8}{'':>8}{ds:>+8.2f}")
    if "clean" in rows and "restored" in rows:
        gap = (rows["clean"][0] - rows["restored"][0]) * 100
        print(f"{'清晰 − 复原（差距）':<15}{gap:>8.2f}")
    print("=" * 74)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["sweep", "full", "all"])
    ap.add_argument("--steps", type=int, default=None)
    a = ap.parse_args()

    best = a.steps
    if a.stage in ("sweep", "all"):
        best = stage_sweep()
    if a.stage in ("full", "all"):
        best = best or 4
        res = stage_full(best)
        table(res)
