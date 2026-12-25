"""torchvision 检测接口适配。

复用 data/hazydet.py 的读取与变换逻辑（已校验：长边 640 + 方形填充，对齐官方协议），
只把输出转成 torchvision 检测模型要求的 (image, target) 格式。

关键约定：
  - source='clean' ：输入干净图，训练"干净域检测器"（主实验用，官方表 2 的协议）
  - source='hazy'  ：输入雾图，训练"雾域检测器"（对照用，可对齐官方表 1 的 48.7）
  - 标签从 COCO 的 0/1/2 映射为 torchvision 的 1/2/3（0 留给背景）
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch.utils.data import Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.hazydet import CLASSES, NUM_CLASSES, HazyDetPairs  # noqa: E402

# torchvision：0=背景，所以类别整体 +1
LABEL_OFFSET = 1


class HazyDetDetection(Dataset):
    """返回 (image[C,H,W] float[0,1], target{boxes,labels,image_id,...})。"""

    def __init__(self, split: str = "train", source: str = "clean",
                 hflip_prob: float = 0.0, limit: int | None = None):
        if source not in ("clean", "hazy"):
            raise ValueError("source 只能是 'clean' 或 'hazy'")
        self.source = source
        self.base = HazyDetPairs(split, load_clean=(source == "clean"),
                                 load_depth=False, hflip_prob=hflip_prob)
        if limit:
            self.base.images = self.base.images[:limit]

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int):
        s = self.base[idx]
        img = s["clean"] if self.source == "clean" else s["hazy"]
        if img is None:
            raise RuntimeError(f"source={self.source} 但该样本没有对应图像")
        boxes = s["boxes"].float()
        labels = (s["labels"] + LABEL_OFFSET).long()
        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": torch.tensor([int(s["meta"]["image_id"])]),
            "area": (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]),
            "iscrowd": torch.zeros(len(boxes), dtype=torch.int64),
            # 供评测还原到原图坐标
            "scale": torch.tensor([float(s["meta"]["scale"])]),
            "new_shape": torch.tensor(list(s["meta"]["new_shape"])),   # (h, w)
            "ori_shape": torch.tensor(list(s["meta"]["ori_shape"])),   # (h, w)
        }
        return img, target


def collate_det(batch):
    return tuple(zip(*batch))


def build_loader(split: str, source: str, batch_size: int, shuffle: bool,
                 num_workers: int = 4, hflip_prob: float = 0.0,
                 limit: int | None = None):
    ds = HazyDetDetection(split, source=source, hflip_prob=hflip_prob, limit=limit)
    return torch.utils.data.DataLoader(
        ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
        collate_fn=collate_det, pin_memory=True, drop_last=False,
        persistent_workers=(num_workers > 0),
    )


if __name__ == "__main__":
    # 自检：确认输出格式符合 torchvision 要求
    print(f"类别 {CLASSES}  NUM_CLASSES={NUM_CLASSES}")
    for src in ("clean", "hazy"):
        ds = HazyDetDetection("train", source=src, limit=4)
        img, tgt = ds[0]
        print(f"\n--- source={src} ---")
        print(f"  image  {tuple(img.shape)} {img.dtype} "
              f"[{img.min():.2f},{img.max():.2f}]")
        print(f"  boxes  {tuple(tgt['boxes'].shape)} {tgt['boxes'].dtype}")
        print(f"  labels {tgt['labels'][:10].tolist()}  (取值应为 1..{NUM_CLASSES})")
        print(f"  标签范围 [{int(tgt['labels'].min())}, {int(tgt['labels'].max())}]")
        print(f"  image_id {int(tgt['image_id'])}  scale {float(tgt['scale']):.4f} "
              f"new {tgt['new_shape'].tolist()} ori {tgt['ori_shape'].tolist()}")
        assert tgt["labels"].min() >= 1 and tgt["labels"].max() <= NUM_CLASSES
        assert img.shape == (3, 640, 640)

    loader = build_loader("train", "clean", batch_size=2, shuffle=False,
                          num_workers=0, limit=4)
    imgs, tgts = next(iter(loader))
    print(f"\n组批: {len(imgs)} 张  第一张 {tuple(imgs[0].shape)}  "
          f"框数 {[len(t['boxes']) for t in tgts]}")
    print("自检通过")
