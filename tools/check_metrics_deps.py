"""检查配对指标所需依赖。"""
from __future__ import annotations

import importlib

for name in ("skimage", "lpips", "piq", "scipy", "torchvision"):
    try:
        mod = importlib.import_module(name)
        ver = getattr(mod, "__version__", "?")
        print(f"  OK   {name:<12} {ver}")
    except Exception as exc:                      # noqa: BLE001
        print(f"  --   {name:<12} 未安装 ({type(exc).__name__})")
