"""汇总真实雾（RDDTS）评测结果，并给出合成→真实泛化对比。"""
from __future__ import annotations

import json
from pathlib import Path

_HERE = Path(__file__).resolve().parents[1]
R = _HERE / "runs"
KEYS = ("mAP", "AP50", "AP75", "APs", "APm", "APl")


def load(name: str):
    p = R / name
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def row(label: str, d) -> list[float] | None:
    if d is None:
        print(f"{label:<24}{'（缺）':>8}")
        return None
    ov = d.get("overall") or {}
    v = [ov.get(k) for k in KEYS]
    if v[0] is None:
        print(f"{label:<24}{'（无 overall）':>8}")
        return None
    print(f"{label:<24}" + "".join(f"{x * 100:>8.2f}" for x in v))
    return v


print("=" * 72)
print("真实雾 RDDTS 测试集（200 张，无清晰图，故无「清晰图」一行）")
print("=" * 72)
print(f"{'输入条件':<24}" + "".join(f"{k:>8}" for k in KEYS))
print("-" * 72)
h = row("① 真实雾图（下限）", load("diff_eval_real_hazy.json"))
r = row("② 真实雾复原（本文）", load("diff_eval_real_restored.json"))
print("-" * 72)
if h and r:
    print(f"{'复原 − 雾图':<20}" + "".join(f"{(r[i] - h[i]) * 100:>+8.2f}"
                                          for i in range(6)))

d = load("diff_eval_real_restored.json")
if d:
    pc = d.get("per_class_AP") or {}
    print("\n分车型 AP：" + "　".join(f"{k}={v * 100:.2f}"
                                      for k, v in pc.items()))
    print(f"每图耗时 {d.get('ms_per_image', 0):.0f} ms"
          f"（复原 {d.get('restore_ms_per_image', 0):.1f} + "
          f"检测 {d.get('detect_ms_per_image', 0):.1f}）")

print()
print("=" * 72)
print("合成雾 vs 真实雾（同一模型、同一检测器）")
print("=" * 72)
syn_h = load("diff_eval_hazy.json")
syn_r = load("diff_eval_restored.json")
real_h = load("diff_eval_real_hazy.json")
real_r = load("diff_eval_real_restored.json")
print(f"{'':<24}{'合成雾 mAP':>12}{'真实雾 mAP':>12}{'落差':>10}")
print("-" * 72)
for lbl, s, t in (("雾图", syn_h, real_h), ("复原图", syn_r, real_r)):
    if s is None or t is None:
        continue
    a = (s.get("overall") or {}).get("mAP", 0) * 100
    b = (t.get("overall") or {}).get("mAP", 0) * 100
    print(f"{lbl:<24}{a:>12.2f}{b:>12.2f}{b - a:>+10.2f}")

print()
print("判读：真实雾的 mAP 远低于合成雾是**预期现象**——")
print("  RDDTS 是野外真实拍摄，雾的分布、成像设备、场景均与训练分布不同，")
print("  域差异导致性能下降。关键是看【复原带来的相对提升】是否仍为正。")
