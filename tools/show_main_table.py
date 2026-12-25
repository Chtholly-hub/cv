"""从三个评测 JSON 汇总成主实验表（不重跑评测）。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parents[1]
RUNS = _HERE / "runs"

LABEL = {"hazy": "① 雾图（下限）", "restored": "② 复原图（本文）",
         "clean": "③ 清晰图（上界）"}
KEYS = ("mAP", "AP50", "AP75", "APs", "APm", "APl")


def load(mode: str) -> dict | None:
    p = RUNS / f"diff_eval_{mode}.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def main():
    print("=" * 78)
    print("主实验表：同一冻结检测器 × 三种输入条件（HazyDet test，2000 张）")
    print("=" * 78)
    print(f"{'输入条件':<18}" + "".join(f"{k:>9}" for k in KEYS))
    print("-" * 78)

    rows, meta = {}, {}
    for m in ("hazy", "restored", "clean"):
        d = load(m)
        if d is None:
            print(f"{LABEL[m]:<18}{'（未评测）':>9}")
            continue
        ov = d.get("overall") or {}
        vals = [ov.get(k) for k in KEYS]
        if vals[0] is None:
            continue
        rows[m] = vals
        meta[m] = d
        print(f"{LABEL[m]:<18}" + "".join(
            f"{v * 100:>9.2f}" if v is not None else f"{'-':>9}" for v in vals))

    print("-" * 78)
    if "hazy" in rows and "restored" in rows:
        dh = [(rows["restored"][i] - rows["hazy"][i]) * 100 for i in range(6)]
        print(f"{'复原 − 雾图':<18}" + "".join(
            f"{v:>+9.2f}" if v is not None else f"{'-':>9}" for v in dh))
    if "restored" in rows and "clean" in rows:
        gap = [(rows["clean"][i] - rows["restored"][i]) * 100 for i in range(6)]
        print(f"{'清晰 − 复原（差距）':<15}" + "".join(
            f"{v:>9.2f}" if v is not None else f"{'-':>9}" for v in gap))
    print("=" * 78)

    print("\n分车型 AP")
    print("-" * 78)
    print(f"{'输入条件':<18}{'car':>9}{'truck':>9}{'bus':>9}")
    for m in ("hazy", "restored", "clean"):
        if m not in meta:
            continue
        pc = meta[m].get("per_class_AP") or {}
        print(f"{LABEL[m]:<18}" + "".join(
            f"{pc.get(k, 0) * 100:>9.2f}" for k in ("car", "truck", "bus")))

    print("\n速度与规模")
    print("-" * 78)
    print(f"{'输入条件':<18}{'检出框数':>10}{'ms/图':>10}{'复原ms':>10}{'检测ms':>10}")
    for m in ("hazy", "restored", "clean"):
        if m not in meta:
            continue
        d = meta[m]
        print(f"{LABEL[m]:<18}{d.get('n_dets', 0):>10,}"
              f"{d.get('ms_per_image', 0):>10.0f}"
              f"{d.get('restore_ms_per_image', 0):>10.1f}"
              f"{d.get('detect_ms_per_image', 0):>10.1f}")

    # 结论段
    if "hazy" in rows and "restored" in rows:
        print("\n" + "=" * 78)
        print("关键结论")
        print("=" * 78)
        dm = (rows["restored"][0] - rows["hazy"][0]) * 100
        ds = (rows["restored"][3] - rows["hazy"][3]) * 100
        ratio = (rows["restored"][3] / max(rows["hazy"][3], 1e-9))
        print(f"  · mAP {rows['hazy'][0] * 100:.2f} → {rows['restored'][0] * 100:.2f}"
              f"（{dm:+.2f}）")
        print(f"  · 小目标 APs {rows['hazy'][3] * 100:.2f} → "
              f"{rows['restored'][3] * 100:.2f}（{ds:+.2f}，{ratio:.2f}×）")
        if "clean" in rows:
            recovered = ((rows["restored"][0] - rows["hazy"][0])
                         / max(rows["clean"][0] - rows["hazy"][0], 1e-9) * 100)
            print(f"  · 雾→清晰的总差距 {((rows['clean'][0] - rows['hazy'][0]) * 100):.2f} mAP，"
                  f"复原补回了 {recovered:.1f}%")


if __name__ == "__main__":
    main()
