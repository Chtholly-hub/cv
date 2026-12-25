"""直接调用界面的回调函数，验证端到端流程（等价于浏览器里点按钮）。

保存 4 张输出图，便于肉眼检查界面显示效果。
"""
from __future__ import annotations

import importlib.util
import sys
import time
from pathlib import Path

from PIL import Image

_HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_HERE))

spec = importlib.util.spec_from_file_location("appmod", _HERE / "system" / "app.py")
app = importlib.util.module_from_spec(spec)
spec.loader.exec_module(app)

from data.hazydet import ROOT  # noqa: E402

OUT = _HERE / "w0_logs" / "gui_live"
OUT.mkdir(parents=True, exist_ok=True)

print("=" * 66)
print("① 状态胶囊")
print("=" * 66)
html = app.header_html()
for tag in ("扩散复原", "车辆检测", "拥堵判定", "检测器", "复原模型"):
    print(f"  {'✅' if tag in html else '❌'} 含 {tag}")
print(f"  含加载错误: {'❌ 有' if '加载错误' in html else '✅ 无'}")

print()
print("=" * 66)
print("② 默认检查点")
print("=" * 66)
deh, det = app.default_ckpts()
print(f"  复原 {deh.parent.name}/{deh.name}  存在={deh.exists()}")
print(f"  检测 {det.parent.name}/{det.name}  存在={det.exists()}")

# 取一张白天路口的图（复原效果直观）
IMG = "011297.jpg"
img = Image.open(ROOT / "test" / "hazy_images" / IMG).convert("RGB")
clean = Image.open(ROOT / "test" / "images" / IMG).convert("RGB")
print(f"\n测试图 {IMG}  {img.size}")

print()
print("=" * 66)
print("③ process_single（复原后检测，4 步）")
print("=" * 66)
t0 = time.time()
restored, det_img, conf_img, diff_img, stats = app.process_single(
    img, 4, "复原后检测", True, 0.30, 0.90)
print(f"  耗时 {time.time() - t0:.1f}s（含首次加载）")
print(f"  restored: {'✅ ' + str(restored.size) if restored else '❌ None'}")
print(f"  det_img:  {'✅ ' + str(det_img.size) if det_img else '❌ None'}")
print(f"  conf_img: {'✅ ' + str(conf_img.size) if conf_img else '❌ None'}")
print(f"  diff_img: {'✅ ' + str(diff_img.size) if diff_img else '❌ None'}")
print()
for line in stats.splitlines()[:12]:
    if line.strip():
        print("  " + line.replace("<div", "").strip()[:88])

if restored:
    restored.save(OUT / "1_restored.png")
    det_img.save(OUT / "2_detected.png")
    if conf_img:
        conf_img.save(OUT / "3_confidence.png")
    if diff_img:
        diff_img.save(OUT / "4_change.png")

print()
print("=" * 66)
print("④ process_single（直接检测，不复原）")
print("=" * 66)
r2, d2, c2, f2, s2 = app.process_single(img, 4, "直接检测（不复原）", True, 0.30, 0.90)
print(f"  det_img: {'✅' if d2 else '❌ None'}   diff_img（应为空）: {'有' if f2 else '✅ 空'}")
n2 = s2.split("ROI 内车辆")[1].split("|")[1].strip() if "ROI 内车辆" in s2 else "?"
print(f"  不复原时 ROI 内车辆: {n2}")

print()
print("=" * 66)
print("⑤ 动态联动")
print("=" * 66)
print(f"  取消勾选置信度 → {app.toggle_conf(False)}")
print(f"  勾选置信度     → {app.toggle_conf(True)}")
print(f"  切到不复原     → steps {app.lock_steps('直接检测（不复原）')['interactive']}")
print(f"  切到复原后     → steps {app.lock_steps('复原后检测')['interactive']}")

print()
print("=" * 66)
print("⑥ process_compare（三组对照）")
print("=" * 66)
a, b, txt = app.process_compare(img, 4)
print(f"  hazy 图: {'✅' if a else '❌'}   restored 图: {'✅' if b else '❌'}")
for line in txt.splitlines():
    if line.strip():
        print("  " + line[:88])
if a:
    a.save(OUT / "5_compare_hazy.png")
if b:
    b.save(OUT / "6_compare_restored.png")

print()
print(f"输出目录 {OUT}")
