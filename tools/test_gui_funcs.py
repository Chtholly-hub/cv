"""离线验证 app.py 里的绘图与统计函数（不启动服务、不需要扩散模型）。

用测试集的真实 GT 框来验证：
  1) draw_boxes 画的框位置是否正确
  2) draw_confidence 的红色叠加是否只落在低置信区域
  3) congestion 的占用率/分级计算是否符合手算
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image

_HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_HERE))

import importlib.util  # noqa: E402

spec = importlib.util.spec_from_file_location("appmod", _HERE / "system" / "app.py")
app = importlib.util.module_from_spec(spec)
spec.loader.exec_module(app)

from data.hazydet import ROOT, HazyDetPairs  # noqa: E402

ds = HazyDetPairs("test", load_clean=True)
idx = 3
s = ds[idx]
name = s["meta"]["file_name"]
nh, nw = s["meta"]["new_shape"]
oh, ow = s["meta"]["ori_shape"]
sc = s["meta"]["scale"]

hazy = Image.open(ROOT / "test" / "hazy_images" / name).convert("RGB")
clean = Image.open(ROOT / "test" / "images" / name).convert("RGB")
print(f"测试图 {name}  原图 {hazy.size}  有效区 ({nh}, {nw})  scale={sc:.4f}")
print(f"GT 框 {len(s['boxes'])} 个")

# 把 GT 框从 640 坐标系还原到原图坐标（与 pipeline 一致的算法）
from det.eval import restore_boxes  # noqa: E402

boxes = restore_boxes(s["boxes"].clone(), sc, (nh, nw), (oh, ow))
labels = s["labels"].numpy()
scores = np.ones(len(boxes))

print(f"还原后坐标范围 x[{boxes[:,0].min():.0f},{boxes[:,2].max():.0f}] "
      f"y[{boxes[:,1].min():.0f},{boxes[:,3].max():.0f}]  (原图 {ow}x{oh})")

# ① draw_boxes + ROI
roi = (0.3, 0.9)
vis = app.draw_boxes(hazy, boxes, labels, scores, roi=roi)
vis.save(_HERE / "w0_logs" / "gui_test_boxes.png")
print(f"  → 已保存 gui_test_boxes.png")

# ② congestion 校验（裁剪至 ROI 后的并集面积，严格 ∈ [0, 1]）
st = app.congestion(boxes, labels, (oh, ow), roi)
H, W = oh, ow
y0, y1 = roi[0] * H, roi[1] * H
roi_area = (y1 - y0) * W
inside = [(b, l) for b, l in zip(boxes, labels) if y0 <= (b[1] + b[3]) / 2 <= y1]
raw_sum = sum(max(b[2] - b[0], 0) * max(b[3] - b[1], 0) for b, _ in inside)
print(f"\n统计结果:")
print(f"  ROI 高度区间 y∈[{y0:.0f}, {y1:.0f}]  面积 {roi_area:,.0f} px²")
print(f"  ROI 内车辆 {st['count']} 辆（手算 {len(inside)}）  "
      f"{'✅' if st['count'] == len(inside) else '❌'}")
print(f"  并集占用率 {st['occupancy']*100:.2f}%（原累加 {raw_sum/roi_area*100:.2f}%）  "
      f"{'✅' if 0.0 <= st['occupancy'] <= 1.0 else '❌'}")
assert st["count"] == len(inside)
assert 0.0 <= st["occupancy"] <= 1.0
print(f"  密度 {st['density']:.1f} 辆/百万像素")
print(f"  分级 {st['emoji']} {st['level']}")
print(f"  分车型 {st['cls']}")

# 重叠框压力测试：5 个完全重叠的整幅框，并集占用率必须严格为 100%（不超 100%）
full_boxes = np.tile(np.array([[0.0, 0.0, float(ow), float(oh)]]), (5, 1))
ov = app.congestion(full_boxes, np.zeros(5, dtype=int), (oh, ow), roi)
print(f"  重叠框上限测试: 占用率={ov['occupancy']*100:.1f}%  "
      f"{'✅' if abs(ov['occupancy'] - 1.0) < 1e-6 else '❌'}")
assert abs(ov["occupancy"] - 1.0) < 1e-6

# ③ draw_confidence —— 构造一张"部分区域低置信"的假透射率图
trans = np.ones((nh, nw), dtype=np.float32) * 0.9
trans[:, nw // 2:] = 0.05          # 右半边模拟浓雾
conf_vis = app.draw_confidence(vis, trans, thr=0.3)
conf_vis.save(_HERE / "w0_logs" / "gui_test_conf.png")
print(f"\n  → 已保存 gui_test_conf.png（右半边应被染红）")

# ④ 边界情况
empty = app.congestion(np.zeros((0, 4)), np.zeros(0, dtype=int), (oh, ow), roi)
print(f"\n空框测试: count={empty['count']}  占用率={empty['occupancy']:.3f}  "
      f"{empty['emoji']} {empty['level']}  {'✅' if empty['count'] == 0 else '❌'}")

tiny = app.congestion(boxes[:2], labels[:2], (oh, ow), (0.99, 1.0))
print(f"窄 ROI 测试: count={tiny['count']}  占用率={tiny['occupancy']:.3f}  "
      f"不崩即可 ✅")
