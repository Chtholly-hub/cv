"""对比 Test（合成）与 RDDTS（真实雾）的标注统计，诊断跨域性能下降原因。"""
from __future__ import annotations

import json
import statistics as st
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.hazydet import ROOT as R  # noqa: E402

for name, rel in (("Test(合成)", "test/test_coco.json"),
                  ("RDDTS(真实雾)", "real_world/test_real.json")):
    d = json.loads((R / rel).read_text(encoding="utf-8"))
    cats = {c["id"]: c["name"] for c in d["categories"]}
    cnt = Counter(a["category_id"] for a in d["annotations"])
    areas = sorted(a["bbox"][2] * a["bbox"][3] for a in d["annotations"])
    W = [im["width"] for im in d["images"]]
    H = [im["height"] for im in d["images"]]

    print(f"--- {name} ---")
    print(f"  图像 {len(d['images'])}   实例 {len(d['annotations'])}")
    print("  每类实例: " + "  ".join(f"{cats[k]}={v}" for k, v in sorted(cnt.items())))
    print(f"  图像宽 中位 {st.median(W):.0f}  范围 [{min(W)}, {max(W)}]")
    print(f"  图像高 中位 {st.median(H):.0f}  范围 [{min(H)}, {max(H)}]")
    print(f"  框面积 中位 {st.median(areas):.0f}  "
          f"small(<32²) 占 {sum(1 for a in areas if a < 1024) / len(areas) * 100:.1f}%  "
          f"large(>96²) 占 {sum(1 for a in areas if a > 9216) / len(areas) * 100:.1f}%")
    # 缩放到长边 640 后的框尺寸
    scaled = []
    for im, a in zip(d["images"], d["annotations"]):
        pass
    by_img = {}
    for a in d["annotations"]:
        by_img.setdefault(a["image_id"], []).append(a["bbox"])
    for im in d["images"]:
        sc = 640.0 / max(im["width"], im["height"])
        for b in by_img.get(im["id"], []):
            scaled.append(b[2] * sc * b[3] * sc)
    if scaled:
        scaled.sort()
        print(f"  缩放到长边640后 框面积中位 {st.median(scaled):.0f}  "
              f"→ 等效边长中位 {st.median(scaled) ** 0.5:.1f} px")
        print(f"    边长<8px 占 {sum(1 for a in scaled if a < 64) / len(scaled) * 100:.1f}%")
    print()
