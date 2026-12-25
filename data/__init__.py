"""HazyDet 数据层。

归一化约定：本层输出一律是 float32、值域 [0,1]、**未做 ImageNet 归一化**。
torchvision 检测模型内部会自己归一化；扩散模型在像素空间工作也不需要。
若在此层再加一次就是双重归一化，会静默破坏所有指标。
"""
from .hazydet import (  # noqa: F401
    CLASSES,
    NUM_CLASSES,
    ROOT,
    TARGET_LONG,
    HazyDetPairs,
    build_specs,
    collate,
    load_max_depth,
)

__all__ = [
    "CLASSES", "NUM_CLASSES", "ROOT", "TARGET_LONG",
    "HazyDetPairs", "build_specs", "collate", "load_max_depth",
]
