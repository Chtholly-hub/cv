"""校验 HazyDet 解压结果：配对关系、类别分布、分辨率分布、目标尺寸分布。

用法：python verify_hazydet.py
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.hazydet import ROOT  # noqa: E402

SPLITS = [
    ("train", ROOT / "train", "train_coco.json"),
    ("val", ROOT / "val", "val_coco.json"),
    ("test", ROOT / "test", "test_coco.json"),
]
REAL = [
    ("real_train", ROOT / "real_world" / "train", ROOT / "real_world" / "train_real.json"),
    ("real_test", ROOT / "real_world" / "test", ROOT / "real_world" / "test_real.json"),
]

# COCO 标准面积分档
COCO_SMALL, COCO_MED = 32**2, 96**2


def stat_split(name: str, img_dir: Path, ann: Path, has_clean: bool) -> None:
    print("=" * 76)
    print(f"### {name}")
    print("=" * 76)
    if not ann.exists():
        print(f"  !! 标注不存在: {ann}")
        return
    d = json.loads(ann.read_text(encoding="utf-8"))
    images = d.get("images", [])
    anns = d.get("annotations", [])
    cats = {c["id"]: c["name"] for c in d.get("categories", [])}
    print(f"  类别: {cats}")
    print(f"  图像: {len(images)}   标注框: {len(anns)}")

    # --- 配对检查 ---
    if has_clean:
        clean = {p.name for p in (img_dir / "images").glob("*.jpg")}
        hazy = {p.name for p in (img_dir / "hazy_images").glob("*.jpg")}
        listed = {im["file_name"] for im in images}
        print(f"  images/ 实际: {len(clean)}   hazy_images/ 实际: {len(hazy)}")
        print(f"  标注引用: {len(listed)}")
        print(f"  clean∩hazy 同名配对: {len(clean & hazy)}")
        print(f"  标注缺失的 clean: {len(listed - clean)}   "
              f"标注缺失的 hazy: {len(listed - hazy)}")
        print(f"  有图但无标注: {len(clean - listed)}")

    # --- 尺寸分档（复现论文统计）---
    area_by_img = defaultdict(list)
    img_wh = {im["id"]: (im["width"], im["height"]) for im in images}
    for a in anns:
        area_by_img[a["category_id"]].append(a.get("area", 0.0))

    print(f"  --- 目标尺寸分布（COCO 标准: small<{COCO_SMALL}, medium<{COCO_MED}）---")
    print(f"    {'类别':<8}{'total':>9}{'small':>9}{'medium':>9}{'large':>9}")
    for cid in sorted(cats):
        arr = area_by_img.get(cid, [])
        s = sum(1 for a in arr if a < COCO_SMALL)
        m = sum(1 for a in arr if COCO_SMALL <= a < COCO_MED)
        l = sum(1 for a in arr if a >= COCO_MED)
        print(f"    {cats[cid]:<8}{len(arr):>9}{s:>9}{m:>9}{l:>9}")

    # --- 分辨率分布 ---
    wh = Counter((im["width"], im["height"]) for im in images)
    print("  --- 分辨率（Top 8）---")
    for (w, h), c in wh.most_common(8):
        print(f"    {c:6d}  {w}x{h}")
    ws = sorted(im["width"] for im in images)
    hs = sorted(im["height"] for im in images)
    print(f"    宽度范围 {ws[0]}–{ws[-1]}（中位 {ws[len(ws)//2]}）"
          f"  高度范围 {hs[0]}–{hs[-1]}（中位 {hs[len(hs)//2]}）")
    print()

    # --- 标注样例 ---
    if anns:
        print("  --- 标注样例 ---")
        print("   ", json.dumps(anns[0], ensure_ascii=False)[:300])
    print()


def main() -> None:
    for name, d, ann in SPLITS:
        stat_split(name, d, d / ann, has_clean=True)
    for name, d, ann in REAL:
        stat_split(name, d.parent, ann, has_clean=False)


if __name__ == "__main__":
    main()
