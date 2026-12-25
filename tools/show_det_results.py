"""汇总检测器评测结果。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

RUN = Path(r"D:\bishe\uav_restore_project\runs\frcnn_r50_clean")

OFFICIAL = {
    ("test", "clean"): ("官方表2 baseline（干净图训练）", 39.5),
    ("test", "hazy"): ("官方表1 Faster RCNN（雾图训练）", 48.7),
    ("real_test", "clean"): ("官方表2 baseline RDDTS", 21.5),
    ("real_test", "hazy"): ("官方表1 Faster RCNN RDDTS", 23.6),
}

for name in ("eval_val.json", "eval_test.json", "eval_real_test.json"):
    p = RUN / name
    print("=" * 62)
    if not p.exists():
        print(f"{name}  尚未生成")
        continue
    d = json.loads(p.read_text(encoding="utf-8"))
    o = d["overall"]
    print(f"{name}   split={d['split']}  source={d['source']}")
    print(f"  图像 {d['n_images']}   检出 {d['n_dets']}   "
          f"{d['ms_per_image']} ms/张")
    print(f"  mAP {o['mAP'] * 100:.2f}   AP50 {o['AP50'] * 100:.2f}   "
          f"AP75 {o['AP75'] * 100:.2f}")
    print(f"  APs {o['APs'] * 100:.2f}   APm {o['APm'] * 100:.2f}   "
          f"APl {o['APl'] * 100:.2f}")
    print("  每类 AP   " + "  ".join(
        f"{k}={v * 100:.2f}" for k, v in d["per_class_AP"].items()))
    print("  每类 AP50 " + "  ".join(
        f"{k}={v * 100:.2f}" for k, v in d["per_class_AP50"].items()))

    key = (d["split"], d["source"])
    if key in OFFICIAL:
        tag, ref = OFFICIAL[key]
        print(f"  对照 {tag}: mAP {ref}   →  本文 {o['mAP'] * 100:.2f}  "
              f"（差 {o['mAP'] * 100 - ref:+.2f}）")
    print()
