"""统计 HazyDet 各类别在全部划分中的实例数、尺寸分布。"""
from __future__ import annotations

import json
import statistics as st
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.hazydet import ROOT, build_specs  # noqa: E402

specs = build_specs()
print("=" * 84)
print("各类别实例数")
print("=" * 84)
print(f"{'划分':<12}{'图像':>7}{'实例总数':>10}   " + "".join(f"{n:>12}" for n in ("car", "truck", "bus")))
print("-" * 84)

summary = {}
for name in ("train", "val", "test", "real_train", "real_test"):
    sp = specs[name]
    d = json.loads(sp.ann.read_text(encoding="utf-8"))
    cats = {c["id"]: c["name"] for c in d["categories"]}
    cnt = Counter(a["category_id"] for a in d["annotations"])
    total = sum(cnt.values())
    summary[name] = (len(d["images"]), total, cnt)
    row = "".join(f"{cnt.get(i, 0):>12,}" for i in range(3))
    print(f"{name:<12}{len(d['images']):>7,}{total:>10,}   {row}")

print()
print("类别定义（COCO category_id -> 名称）:")
for cid, cname in cats.items():
    print(f"  {cid} -> {cname}")

print()
print("=" * 84)
print("类别不平衡（以 test 为例）")
print("=" * 84)
_, tot, cnt = summary["test"]
for i, n in enumerate(("car", "truck", "bus")):
    c = cnt.get(i, 0)
    print(f"  {n:<7}{c:>8,}   占 {c / tot * 100:>5.1f}%   "
          f"相对 car 为 1 : {c / max(cnt.get(0, 1), 1):.3f}")

print()
print("=" * 84)
print("各类别的目标尺寸分布（缩放到长边 640 后的等效边长，单位 px）")
print("=" * 84)
d = json.loads(specs["test"].ann.read_text(encoding="utf-8"))
by_img = {}
for a in d["annotations"]:
    by_img.setdefault(a["image_id"], []).append(a)
imgs = {im["id"]: im for im in d["images"]}
sides = {0: [], 1: [], 2: []}
for iid, anns in by_img.items():
    im = imgs[iid]
    sc = 640.0 / max(im["width"], im["height"])
    for a in anns:
        w, h = a["bbox"][2] * sc, a["bbox"][3] * sc
        sides[a["category_id"]].append((w * h) ** 0.5)

print(f"{'类别':<8}{'中位边长':>10}{'p10':>8}{'p90':>8}{'<8px占比':>10}{'<16px占比':>10}")
print("-" * 84)
for i, n in enumerate(("car", "truck", "bus")):
    v = sorted(sides[i])
    if not v:
        continue
    small8 = sum(1 for x in v if x < 8) / len(v) * 100
    small16 = sum(1 for x in v if x < 16) / len(v) * 100
    print(f"{n:<8}{st.median(v):>10.1f}{v[int(len(v) * .1)]:>8.1f}"
          f"{v[int(len(v) * .9)]:>8.1f}{small8:>9.1f}%{small16:>9.1f}%")

print()
print("=" * 84)
print("结论")
print("=" * 84)
print(f"  · 类别数：3（car / truck / bus），全部为车辆")
print(f"  · 极端不平衡：car 占 test 的 {cnt.get(0, 0) / tot * 100:.1f}%，"
      f"truck 仅 {cnt.get(1, 0) / tot * 100:.1f}%")
print(f"  · 但尺寸跨度大：小目标到中大目标都有覆盖")
print(f"  · real_world 的真实雾更少：truck 仅 {summary['real_test'][2].get(1, 0)} 个、"
      f"bus 仅 {summary['real_test'][2].get(2, 0)} 个 → 这两类的 AP 噪声大")
