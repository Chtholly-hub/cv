"""端到端流水线演示与验证。

跑三种模式并可视化：
    hazy      → 雾图直接检测         （下限）
    restored  → 扩散复原后检测        （你的方法）
    clean     → 清晰图检测            （上界）

注意：扩散模型尚未训练，`restored` 的输出目前是随机的。
本脚本验证的是【流程正确性】（坐标还原、计时、三模式对照），不是复原质量。
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

_HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_HERE))
from data.hazydet import ROOT  # noqa: E402
from system.pipeline import DehazeDetectPipeline, default_ckpts  # noqa: E402

COLORS = {"hazy": "#FF9100", "restored": "#00E5FF", "clean": "#00E676"}
TITLES = {"hazy": "① 雾图直接检测（下限）",
          "restored": "② 扩散复原后检测（你的方法）",
          "clean": "③ 清晰图检测（上界）"}


def main() -> None:
    # 挑一张测试图（有清晰图配对，便于同时展示上界）
    ann_dir = ROOT / "test"
    name = "000210.jpg" if (ann_dir / "hazy_images" / "000210.jpg").exists() else \
        next(p.name for p in (ann_dir / "hazy_images").glob("*.jpg"))
    hazy_pil = Image.open(ann_dir / "hazy_images" / name).convert("RGB")
    clean_pil = Image.open(ann_dir / "images" / name).convert("RGB")
    print(f"测试图 {name}   原始尺寸 {hazy_pil.size}")

    deh_ckpt, det_ckpt = default_ckpts()
    print(f"复原模型 {deh_ckpt}  存在={deh_ckpt.exists()}")
    print(f"检测器   {det_ckpt}  存在={det_ckpt.exists()}")

    pipe = DehazeDetectPipeline(dehaze_ckpt=deh_ckpt, det_ckpt=det_ckpt,
                                steps=4, score_thr=0.5)
    print(f"复原模型已加载权重: {pipe.dehaze_loaded}")
    print(f"检测器已加载权重:   {pipe.det_loaded}")
    if not pipe.dehaze_loaded:
        print("  ⚠️ 扩散模型未训练，② 的复原结果是随机的——本脚本只验证流程")

    # 预热（第一次含 cuDNN autotune）
    pipe.run(hazy_pil, mode="hazy", return_images=False)

    outs = {}
    for mode, img in (("hazy", hazy_pil), ("restored", hazy_pil), ("clean", clean_pil)):
        r = pipe.run(img, mode=mode)
        outs[mode] = r
        n_cls = {c: int((r["labels"] == i).sum()) for i, c in enumerate(("car", "truck", "bus"))}
        print(f"\n[{mode}]  复原 {r['restore_ms']:.0f}ms  检测 {r['detect_ms']:.0f}ms  "
              f"合计 {r['total_ms']:.0f}ms")
        print(f"    检出 {len(r['boxes'])} 个框  {n_cls}")
        if len(r["boxes"]):
            print(f"    坐标范围 x[0,{r['ori_shape'][1]}] y[0,{r['ori_shape'][0]}]  "
                  f"实际 x[{r['boxes'][:,0].min():.0f},{r['boxes'][:,2].max():.0f}] "
                  f"y[{r['boxes'][:,1].min():.0f},{r['boxes'][:,3].max():.0f}]")

    # 可视化
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    for ax, mode in zip(axes, ("hazy", "restored", "clean")):
        r = outs[mode]
        shown = r.get("restored") if mode == "restored" and "restored" in r else r["hazy"]
        ax.imshow(shown)
        for (x1, y1, x2, y2) in r["boxes"]:
            ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False,
                                   edgecolor=COLORS[mode], lw=1.5))
        ax.set_title(f"{TITLES[mode]}\n检出 {len(r['boxes'])} 个  "
                     f"（{r['total_ms']:.0f} ms）", fontsize=12)
        ax.axis("off")
    plt.tight_layout()
    out = _HERE / "w0_logs" / "pipeline_demo.png"
    plt.savefig(out, dpi=100, bbox_inches="tight")
    print(f"\n已保存 {out}")

    # 置信度图
    if "transmission" in outs["restored"]:
        t = outs["restored"]["transmission"]
        print(f"\n置信度图（透射率）形状 {t.shape}  范围 [{t.min():.3f}, {t.max():.3f}]")
        print(f"  低置信（t<0.3）占比 {(t < 0.3).mean() * 100:.1f}%  ← 这些区域属于'推测'")


if __name__ == "__main__":
    main()
