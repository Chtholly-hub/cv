"""反推 HazyDet 官方尺寸分档阈值，并分析分辨率对目标尺度的影响。

论文 train 集统计（目标值）：
  Car   159491 / 77527 / 5177
  Truck   4197 /  6262 / 1167
  Bus     1990 /  7879 /  861
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.hazydet import ROOT  # noqa: E402

ANN = ROOT / "train" / "train_coco.json"

TARGET = {0: (159491, 77527, 5177), 1: (4197, 6262, 1167), 2: (1990, 7879, 861)}
NAMES = {0: "car", 1: "truck", 2: "bus"}

# 候选阈值对 (small_max, medium_max)，单位 px^2
CANDIDATES = [
    (1024, 9216),        # COCO 标准 32^2 / 96^2
    (4096, 65536),       # 64^2 / 256^2
    (2048, 32768),
    (2048, 9216),
    (4096, 32768),
    (2500, 22500),       # 50^2 / 150^2
    (1600, 14400),       # 40^2 / 120^2
    (6400, 102400),      # 80^2 / 320^2
    (4096, 9216),
    (1024, 65536),
]


def main() -> None:
    d = json.loads(ANN.read_text(encoding="utf-8"))
    areas: dict[int, list[float]] = {0: [], 1: [], 2: []}
    for a in d["annotations"]:
        areas[a["category_id"]].append(a.get("area", 0.0))
    print(f"train 标注总数: {sum(len(v) for v in areas.values())}")
    for cid, arr in areas.items():
        print(f"  {NAMES[cid]:<6} {len(arr)}")
    print()

    print("=== 阈值搜索（目标：复现论文统计）===")
    print(f"{'small<':>9}{'med<':>9} | {'car S/M/L':>26} | {'truck S/M/L':>24} | {'bus S/M/L':>22} | 误差")
    best = None
    for sm, md in CANDIDATES:
        line = []
        err = 0
        for cid in (0, 1, 2):
            arr = areas[cid]
            s = sum(1 for a in arr if a < sm)
            m = sum(1 for a in arr if sm <= a < md)
            l = sum(1 for a in arr if a >= md)
            t = TARGET[cid]
            err += abs(s - t[0]) + abs(m - t[1]) + abs(l - t[2])
            line.append(f"{s}/{m}/{l}")
        print(f"{sm:>9}{md:>9} | {line[0]:>26} | {line[1]:>24} | {line[2]:>22} | {err}")
        if best is None or err < best[0]:
            best = (err, sm, md)

    print(f"\n最佳匹配: small<{best[1]}, medium<{best[2]}  (总误差 {best[0]})")
    print("论文目标: car 159491/77527/5177 | truck 4197/6262/1167 | bus 1990/7879/861")
    print()

    # 面积分位数，帮助判断
    print("=== 各百分位面积（px^2）===")
    for cid in (0, 1, 2):
        arr = sorted(areas[cid])
        n = len(arr)
        qs = [10, 25, 50, 75, 90, 95, 99]
        vals = [arr[min(n - 1, int(n * q / 100))] for q in qs]
        print(f"  {NAMES[cid]:<6} " + "  ".join(f"p{q}={v:,.0f}" for q, v in zip(qs, vals)))


if __name__ == "__main__":
    main()
