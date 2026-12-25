"""校验 HazyDet 数据层：框对齐、深度格式、组批。

产出：
    w0_logs/check_dataset.png    四行（hazy+框 / clean+框 / 深度 / 差值）× 若干列
终端打印：各划分统计、深度 PNG 的真实格式与取值范围

用法：python tools/check_dataset.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.hazydet import (  # noqa: E402
    CLASSES, ROOT, HazyDetPairs, build_specs, collate, load_max_depth,
)

OUT = Path(__file__).resolve().parents[1] / "w0_logs"
OUT.mkdir(parents=True, exist_ok=True)


def check_depth_format() -> None:
    """直接读原始 PNG，确认位深与取值范围（决定归一化分母）。"""
    ddir = ROOT / "Depth" / "normalized_depth_maps"
    pngs = sorted(ddir.glob("*.png"))[:5]
    print("=== 深度 PNG 原始格式 ===")
    if not pngs:
        print("  (无深度文件)")
        return
    md = load_max_depth()
    print(f"  max_depth.txt 条目数: {len(md)}")
    for p in pngs:
        im = Image.open(p)
        arr = np.asarray(im)
        mx = md.get(p.stem)
        print(f"  {p.name}: mode={im.mode} dtype={arr.dtype} shape={arr.shape} "
              f"min={arr.min()} max={arr.max()} | max_depth={mx}")


def stats(split: str, n: int = 3) -> None:
    ds = HazyDetPairs(split)
    print(f"\n=== {split} ===")
    print(f"  样本数 {len(ds)}  类别 {ds.categories}  "
          f"load_clean={ds.load_clean} load_depth={ds.load_depth}")
    nb, nlab = [], []
    for i in range(min(n, len(ds))):
        s = ds[i]
        nb.append(len(s["boxes"]))
        nlab.extend(s["labels"].tolist())
        if i == 0:
            print(f"  样本0: file={s['meta']['file_name']} "
                  f"ori={s['meta']['ori_shape']} scale={s['meta']['scale']:.4f} "
                  f"new={s['meta']['new_shape']}")
            print(f"    hazy {tuple(s['hazy'].shape)} [{s['hazy'].min():.2f},"
                  f"{s['hazy'].max():.2f}]  valid 和={s['valid'].sum():.0f}")
            print(f"    clean {None if s['clean'] is None else tuple(s['clean'].shape)}"
                  f"   depth {None if s['depth'] is None else tuple(s['depth'].shape)}")
            if s["depth"] is not None:
                d = s["depth"]
                print(f"    depth 范围 [{d.min():.2f}, {d.max():.2f}]  "
                      f"均值 {d.mean():.2f}")
            if len(s["boxes"]):
                print(f"    框范围 x[{s['boxes'][:,0].min():.1f},"
                      f"{s['boxes'][:,2].max():.1f}] "
                      f"y[{s['boxes'][:,1].min():.1f},{s['boxes'][:,3].max():.1f}]")
    print(f"  前 {n} 个样本框数: {nb}   类别取值: {sorted(set(nlab))}")


def batch_test(split: str = "train") -> None:
    ds = HazyDetPairs(split)
    loader = torch.utils.data.DataLoader(ds, batch_size=4, collate_fn=collate,
                                         shuffle=False, num_workers=0)
    b = next(iter(loader))
    print(f"\n=== 组批测试 ({split}) ===")
    print(f"  hazy  {tuple(b['hazy'].shape)} {b['hazy'].dtype}")
    print(f"  clean {None if b['clean'] is None else tuple(b['clean'].shape)}")
    print(f"  depth {None if b['depth'] is None else tuple(b['depth'].shape)}")
    print(f"  valid {tuple(b['valid'].shape)}  框数 {[len(x) for x in b['boxes']]}")
    assert b["hazy"].shape == (4, 3, 640, 640)
    assert b["hazy"].min() >= 0 and b["hazy"].max() <= 1
    print("  组批 OK")


def visualize(split: str = "train", n: int = 3) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    ds = HazyDetPairs(split)
    idx = np.linspace(0, len(ds) - 1, n).astype(int)
    rows = 4
    fig, axes = plt.subplots(rows, n, figsize=(5 * n, 5 * rows))
    if n == 1:
        axes = axes[:, None]

    for j, i in enumerate(idx):
        s = ds[int(i)]
        hazy = s["hazy"].permute(1, 2, 0).numpy()
        clean = None if s["clean"] is None else s["clean"].permute(1, 2, 0).numpy()
        depth = None if s["depth"] is None else s["depth"][0].numpy()
        boxes = s["boxes"].numpy()
        names = [CLASSES[int(l)] for l in s["labels"].tolist()]

        panels = [(hazy, f"hazy+boxes ({len(boxes)})"),
                  (clean, "clean+boxes"),
                  (depth, "depth (absolute)"),
                  (None if clean is None else np.abs(hazy - clean).mean(2),
                   "|hazy-clean| mean")]
        for r, (img, title) in enumerate(panels):
            ax = axes[r, j]
            ax.axis("off")
            if img is None:
                ax.set_title(f"{title}: N/A", fontsize=9)
                continue
            if img.ndim == 2:
                ax.imshow(img, cmap="turbo")
                ax.set_title(title, fontsize=9)
            else:
                ax.imshow(np.clip(img, 0, 1))
                ax.set_title(title, fontsize=9)
            if r < 2:
                for (x0, y0, x1, y1), nm in zip(boxes, names):
                    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0,
                                           fill=False, ec="lime", lw=1.0))
    fig.suptitle(f"HazyDet data-layer check — split={split}", fontsize=13)
    fig.tight_layout()
    out = OUT / f"check_dataset_{split}.png"
    fig.savefig(out, dpi=110, bbox_inches="tight")
    plt.close(fig)
    print(f"\n  可视化已保存: {out}")


def main() -> None:
    check_depth_format()
    for sp in ("train", "val", "test", "real_test"):
        stats(sp, n=3)
    batch_test("train")
    batch_test("real_test")
    visualize("train", n=3)


if __name__ == "__main__":
    main()
