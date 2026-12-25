"""演示：一次调用完成「复原 + 检测」。

回答"是不是要跑两遍"——不需要，pipe.run() 内部就是串联。
"""
from __future__ import annotations

import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_HERE))

from PIL import Image  # noqa: E402
from data.hazydet import ROOT  # noqa: E402
from system.pipeline import DehazeDetectPipeline, default_ckpts  # noqa: E402

deh, det = default_ckpts()
print(f"复原模型: {deh.name}  已训练={deh.exists()}")
print(f"检测器:   {det.name}  已训练={det.exists()}")
print()

pipe = DehazeDetectPipeline(dehaze_ckpt=deh, det_ckpt=det, steps=4)
img = Image.open(ROOT / "test" / "hazy_images" / "000007.jpg").convert("RGB")

# ─────────────── 关键：这一行把复原和检测都做完了 ───────────────
result = pipe.run(img, mode="restored")
# ────────────────────────────────────────────────────────────

print("=" * 62)
print("一次 pipe.run() 的返回内容")
print("=" * 62)
print(f"  输入         雾图 {img.size}")
print(f"  restored     复原图 {result['restored'].size}")
print(f"  boxes        检测框 {len(result['boxes'])} 个（已还原到原图坐标）")
print(f"  labels       类别 {sorted(set(result['labels'].tolist()))}")
print(f"  scores       置信度 范围 [{result['scores'].min():.2f}, "
      f"{result['scores'].max():.2f}]" if len(result["scores"]) else "  scores       无")
print(f"  transmission 置信度图 {result['transmission'].shape}")
print(f"  restore_ms   复原 {result['restore_ms']:.0f} ms")
print(f"  detect_ms    检测 {result['detect_ms']:.0f} ms")
print(f"  total_ms     合计 {result['total_ms']:.0f} ms")

print()
print("=" * 62)
print("对比：三种模式都只改一个参数")
print("=" * 62)
for mode, im in (("hazy", img), ("restored", img), ("clean", img)):
    r = pipe.run(im, mode=mode)
    print(f"  mode={mode:<9} 检出 {len(r['boxes']):>3} 个框   "
          f"耗时 {r['total_ms']:>7.0f} ms")

print()
print("说明：'clean' 模式需要清晰图，这里用雾图代替只为演示参数切换；")
print("      实际评测时 clean 模式喂的是 test/images/ 下的清晰图。")
