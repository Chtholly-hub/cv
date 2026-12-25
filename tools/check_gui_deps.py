"""检查可视化界面与视频处理所需依赖。"""
from __future__ import annotations

import importlib

MODS = [
    ("gradio", "网页界面框架（首选）"),
    ("streamlit", "网页界面框架（备选）"),
    ("flask", "轻量 Web 框架"),
    ("fastapi", "API 框架"),
    ("uvicorn", "ASGI 服务器"),
    ("PIL", "图像读写（已有）"),
    ("numpy", "（已有）"),
    ("matplotlib", "绘图（已有）"),
    ("cv2", "视频读写 / 视频流"),
    ("imageio", "视频读写"),
    ("imageio_ffmpeg", "ffmpeg 后端"),
    ("torch", "（已有）"),
]

print("=" * 66)
print("依赖检查")
print("=" * 66)
missing = []
for name, desc in MODS:
    try:
        mod = importlib.import_module(name)
        ver = getattr(mod, "__version__", "?")
        print(f"  OK   {name:<16} {str(ver):<12} {desc}")
    except Exception:
        print(f"  --   {name:<16} {'未安装':<12} {desc}")
        missing.append(name)

print()
print("=" * 66)
print("结论")
print("=" * 66)
gui = [m for m in ("gradio", "streamlit", "flask") if m in missing]
if len(gui) == 3:
    print("  界面框架全部未安装 —— 需要装一个（推荐 gradio）")
else:
    print(f"  可用的界面框架: {[m for m in ('gradio','streamlit','flask') if m not in missing]}")
vid = [m for m in ("cv2", "imageio", "imageio_ffmpeg") if m not in missing]
print(f"  视频处理可用: {vid if vid else '无 —— 需要装 opencv 或 imageio'}")
