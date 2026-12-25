"""HazyDet 配对数据加载层。

设计依据（来自官方 configs/yolox/yolox_s_8xb8-300e_hazydet.py）：
    img_scale = (640, 640)
    Resize(scale=640, keep_ratio=True) → Pad(pad_to_square=True, pad_val=114)
因此本模块统一采用：**长边缩放到 640（保持长宽比）→ 用 114 填充成 640x640**。
训练与推理使用同一尺度，避免目标尺度不匹配。

目录约定（默认位于工作区下的 datasets/HazyDet）：
    train/images/         8000 张干净图
    train/hazy_images/    8000 张雾图（与干净图同名）
    train/train_coco.json COCO 标注
    Depth/normalized_depth_maps/{stem}.png   相对深度（仅 train 有）
    Depth/max_depth.txt                      "ImageName MaxDepth" 表头
    real_world/{train,test}/                 真实雾图（无干净图）

数据集位置通过 _resolve_root() 自动定位，不再硬编码单一路径：
优先环境变量 HAZYDET_ROOT，其次工作区下的 datasets/HazyDet，最后回退旧位置。
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def _resolve_root() -> Path:
    """按优先级定位数据集根目录（以 train/train_coco.json 是否存在为准）。"""
    here = Path(__file__).resolve().parents[1]        # uav_restore_project
    cands: list[Path] = []
    env = os.environ.get("HAZYDET_ROOT")
    if env:
        cands.append(Path(env))
    cands += [
        here.parent / "datasets" / "HazyDet",         # 工作区下（当前位置）
        Path(r"D:\bishe\datasets\HazyDet"),
        here / "datasets" / "HazyDet",
        Path(r"D:\HazyDet"),                          # 旧位置，向后兼容
    ]
    for c in cands:
        if (c / "train" / "train_coco.json").exists():
            return c
    return cands[0]                                   # 都找不到时返回首选，便于报错定位


ROOT = _resolve_root()
CLASSES = ("car", "truck", "bus")
NUM_CLASSES = len(CLASSES)

# 官方协议
TARGET_LONG = 640
PAD_VALUE = 114.0

# ─────────────────────────────────────────────────────────────────────────
# 归一化约定（重要，别在这里加归一化）
#
# 本层输出的所有图像张量一律是 **float32、值域 [0,1]、未做 ImageNet 归一化**。
#
# 为什么不在这里归一化：
#   1. torchvision 检测模型在 GeneralizedRCNNTransform 内部**自己**做
#      ImageNet 归一化（mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]）。
#      这里再加一次就是**双重归一化**，输入分布彻底错掉，
#      而且不会报错——只会让所有指标静默变差。
#   2. 扩散复原模型在**像素空间**工作，本来就需要 [0,1] 的干净输入。
#
# 因此：谁需要归一化，谁自己负责。本层不做。
# 回归防线见 tools/validate_core.py 的"值域与归一化契约"检查。
# ─────────────────────────────────────────────────────────────────────────


# ---------------------------------------------------------------- 基础工具

def load_max_depth(path: Path | None = None) -> dict[str, float]:
    """读取 Depth/max_depth.txt -> {图像stem: 最大深度}。"""
    path = path or (ROOT / "Depth" / "max_depth.txt")
    out: dict[str, float] = {}
    if not path.exists():
        return out
    with path.open(encoding="utf-8") as f:
        header = f.readline()  # "ImageName MaxDepth"
        for line in f:
            parts = line.split()
            if len(parts) >= 2:
                try:
                    out[parts[0]] = float(parts[1])
                except ValueError:
                    continue
    return out


def resize_keep_ratio(img: np.ndarray, target_long: int = TARGET_LONG
                      ) -> tuple[np.ndarray, float]:
    """长边缩放到 target_long，返回 (新图, 缩放系数)。"""
    h, w = img.shape[:2]
    scale = target_long / max(h, w)
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    pil = Image.fromarray(img).resize((nw, nh), Image.BICUBIC)
    return np.asarray(pil), scale


def pad_to_square(img: np.ndarray, size: int = TARGET_LONG,
                  value: float = PAD_VALUE) -> np.ndarray:
    """右下填充到 size x size。"""
    h, w = img.shape[:2]
    if h == size and w == size:
        return img
    out = np.full((size, size, img.shape[2]), value, dtype=img.dtype)
    out[:h, :w] = img
    return out


def coco_xywh_to_xyxy(boxes: np.ndarray) -> np.ndarray:
    out = boxes.copy().astype(np.float32)
    out[:, 2] = boxes[:, 0] + boxes[:, 2]
    out[:, 3] = boxes[:, 1] + boxes[:, 3]
    return out


def clip_boxes(boxes: np.ndarray, w: int, h: int) -> np.ndarray:
    boxes[:, 0::2] = boxes[:, 0::2].clip(0, w)
    boxes[:, 1::2] = boxes[:, 1::2].clip(0, h)
    return boxes


def hflip(img: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(img[:, ::-1])


# ---------------------------------------------------------------- 数据集

@dataclass
class SplitSpec:
    name: str
    ann: Path
    hazy_dir: Path
    clean_dir: Path | None
    has_depth: bool


def build_specs(root: Path = ROOT) -> dict[str, SplitSpec]:
    return {
        "train": SplitSpec("train", root / "train" / "train_coco.json",
                           root / "train" / "hazy_images",
                           root / "train" / "images", True),
        "val": SplitSpec("val", root / "val" / "val_coco.json",
                         root / "val" / "hazy_images",
                         root / "val" / "images", False),
        "test": SplitSpec("test", root / "test" / "test_coco.json",
                          root / "test" / "hazy_images",
                          root / "test" / "images", False),
        "real_train": SplitSpec("real_train", root / "real_world" / "train_real.json",
                                root / "real_world" / "train", None, False),
        "real_test": SplitSpec("real_test", root / "real_world" / "test_real.json",
                               root / "real_world" / "test", None, False),
    }


class HazyDetPairs(torch.utils.data.Dataset):
    """返回 (雾图, 干净图, [深度], 框, 类别) 的配对数据集。

    __getitem__ 返回 dict：
        hazy   float32 [3,640,640]  ∈ [0,1]
        clean  float32 [3,640,640]  ∈ [0,1]，真实雾数据下为 None
        depth  float32 [1,640,640]  绝对深度，无深度时为 None
        valid  float32 [1,640,640]  1=真实内容 0=填充区（算 loss 时用它屏蔽）
        boxes  float32 [N,4]  xyxy，位于 640x640 坐标系
        labels int64   [N]
        meta   dict(image_id, file_name, scale, ori_shape, new_shape)
    """

    def __init__(self, split: str, root: Path = ROOT, target_long: int = TARGET_LONG,
                 load_depth: bool | None = None, load_clean: bool = True,
                 hflip_prob: float = 0.0):
        specs = build_specs(root)
        if split not in specs:
            raise KeyError(f"未知划分 {split}，可选 {list(specs)}")
        self.spec = specs[split]
        self.root = root
        self.target_long = target_long
        self.load_clean = load_clean and self.spec.clean_dir is not None
        self.hflip_prob = hflip_prob
        if load_depth is None:
            load_depth = self.spec.has_depth
        self.load_depth = bool(load_depth and self.spec.has_depth)
        self.max_depth = load_max_depth(root / "Depth" / "max_depth.txt") if self.load_depth else {}

        data = json.loads(self.spec.ann.read_text(encoding="utf-8"))
        self.categories = {c["id"]: c["name"] for c in data.get("categories", [])}
        self.images = data["images"]
        by_img: dict[int, list] = {}
        for a in data["annotations"]:
            by_img.setdefault(a["image_id"], []).append(a)
        self.anns = by_img
        self.depth_dir = root / "Depth" / "normalized_depth_maps"

    def __len__(self) -> int:
        return len(self.images)

    def _load_depth(self, stem: str) -> np.ndarray | None:
        """读相对深度 PNG -> 归一化 [0,1] -> 乘 max_depth 得绝对深度。

        位深决定归一化分母（16 位 PNG 用 65535，8 位用 255）。
        该假设需用真实数据校验，见 tools/check_depth.py。
        """
        p = self.depth_dir / f"{stem}.png"
        if not p.exists():
            return None
        im = Image.open(p)
        mode = im.mode
        d = np.asarray(im, dtype=np.float32)
        if d.ndim == 3:
            d = d[..., 0]
        full = 65535.0 if mode.startswith("I;16") or mode == "I" else 255.0
        rel = np.clip(d / full, 0.0, 1.0)
        mx = self.max_depth.get(stem)
        return (rel * float(mx)).astype(np.float32) if mx else rel

    def __getitem__(self, idx: int) -> dict:
        info = self.images[idx]
        stem = Path(info["file_name"]).stem

        hazy = np.asarray(Image.open(self.spec.hazy_dir / info["file_name"]).convert("RGB"))
        orig_h, orig_w = hazy.shape[:2]
        hazy, scale = resize_keep_ratio(hazy, self.target_long)
        nh, nw = hazy.shape[:2]

        clean = None
        if self.load_clean and self.spec.clean_dir is not None:
            cp = self.spec.clean_dir / info["file_name"]
            if cp.exists():
                clean = np.asarray(Image.open(cp).convert("RGB"))
                clean, _ = resize_keep_ratio(clean, self.target_long)

        depth = None
        if self.load_depth:
            d = self._load_depth(stem)
            if d is not None:
                depth = np.asarray(Image.fromarray(d).resize((nw, nh), Image.BILINEAR),
                                   dtype=np.float32)

        # 框：COCO xywh -> 缩放 -> xyxy -> 裁剪（在填充前的坐标系里）
        recs = self.anns.get(info["id"], [])
        if recs:
            boxes = coco_xywh_to_xyxy(
                np.asarray([a["bbox"] for a in recs], dtype=np.float32)) * scale
            labels = np.asarray([a["category_id"] for a in recs], dtype=np.int64)
        else:
            boxes = np.zeros((0, 4), dtype=np.float32)
            labels = np.zeros((0,), dtype=np.int64)

        # 水平翻转（框同步）
        if self.hflip_prob > 0 and np.random.rand() < self.hflip_prob:
            hazy = hflip(hazy)
            if clean is not None:
                clean = hflip(clean)
            if depth is not None:
                depth = hflip(depth)
            if len(boxes):
                x0 = boxes[:, 0].copy()
                boxes[:, 0] = nw - boxes[:, 2]
                boxes[:, 2] = nw - x0

        boxes = clip_boxes(boxes, nw, nh)
        if len(boxes):                                   # 丢弃退化框
            keep = (boxes[:, 2] - boxes[:, 0] > 1) & (boxes[:, 3] - boxes[:, 1] > 1)
            boxes, labels = boxes[keep], labels[keep]

        # 填充
        size = self.target_long
        hazy_p = pad_to_square(hazy, size)
        valid = np.zeros((size, size, 1), dtype=np.float32)
        valid[:nh, :nw] = 1.0
        out = {
            "hazy": torch.from_numpy(hazy_p.astype(np.float32) / 255.0).permute(2, 0, 1),
            "valid": torch.from_numpy(valid).permute(2, 0, 1),
            "boxes": torch.from_numpy(boxes),
            "labels": torch.from_numpy(labels),
            "meta": {
                "image_id": info["id"],
                "file_name": info["file_name"],
                "scale": scale,
                "ori_shape": (orig_h, orig_w),
                "new_shape": (nh, nw),
            },
        }
        if clean is not None:
            clean_p = pad_to_square(clean, size)
            out["clean"] = torch.from_numpy(clean_p.astype(np.float32) / 255.0).permute(2, 0, 1)
        else:
            out["clean"] = None
        if depth is not None:
            depth_p = pad_to_square(depth[..., None], size, 0.0)
            out["depth"] = torch.from_numpy(depth_p.astype(np.float32)).permute(2, 0, 1)
        else:
            out["depth"] = None
        return out


def collate(batch: list[dict]) -> dict:
    """堆叠 batch；clean/depth 缺失时返回 None。"""
    out: dict = {
        "hazy": torch.stack([b["hazy"] for b in batch]),
        "valid": torch.stack([b["valid"] for b in batch]),
        "boxes": [b["boxes"] for b in batch],
        "labels": [b["labels"] for b in batch],
        "meta": [b["meta"] for b in batch],
    }
    if all(b["clean"] is not None for b in batch):
        out["clean"] = torch.stack([b["clean"] for b in batch])
    else:
        out["clean"] = None
    if all(b["depth"] is not None for b in batch):
        out["depth"] = torch.stack([b["depth"] for b in batch])
    else:
        out["depth"] = None
    return out
