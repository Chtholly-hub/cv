"""端到端流水线：雾图 → 扩散复原 → 目标检测。

这是最终交付的系统核心。两个模型串联，各自冻结：

    雾图 ──→ [扩散复原] ──→ 复原图 ──→ [检测器] ──→ 检测框
              restore/                     det/
              （你要训的）              （已训好，冻结）

同时支持三种输入模式，用于主实验的三组对照：
    mode='hazy'     直接送雾图        → 下限
    mode='restored' 先复原再检测      → 你的方法
    mode='clean'    直接送清晰图      → 上界（仅评测时可用）

坐标处理
    原始图 → (长边缩到 640, 保持比例) → (114 填充成 640x640)
    检测在 640x640 坐标系；输出时反向还原到原图坐标。
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

_HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_HERE))

from torchvision.models.detection import (
    FasterRCNN_ResNet50_FPN_Weights,
    fasterrcnn_resnet50_fpn,
)

from data.hazydet import PAD_VALUE, TARGET_LONG  # noqa: E402
from det.data import CLASSES, LABEL_OFFSET, HazyDetDetection  # noqa: E402
from det.eval import restore_boxes  # noqa: E402
from det.train import build_model as build_detector  # noqa: E402
from restore.model import DehazeModel, Diffusion  # noqa: E402

# COCO 预训练类别中的机动车索引（仅用于低视角平拍演示扩展模式）：
# 3=car, 4=motorcycle, 6=bus, 8=truck
COCO_VEHICLE_MAP = {3: 0, 4: 0, 6: 2, 8: 1}  # 映射到 car/truck/bus (0/1/2)


class DehazeDetectPipeline:
    """雾天复原 + 检测的一体化推理管线。"""

    def __init__(self, dehaze_ckpt: str | Path | None = None,
                 det_ckpt: str | Path | None = None,
                 steps: int = 4, base: int = 64, score_thr: float = 0.5,
                 device: str = "cuda", use_trans: bool = True,
                 seed: int | None = 42):
        """steps 默认 4：步数扫描显示 4 步的 PSNR（22.39）略高于 8 步（22.35），
        而耗时减半（363 ms vs 705 ms）。

        seed：固定初始噪声。扩散采样每次都从 `torch.randn` 起步，
        逐帧调用时同一张图会得到略有差异的结果（视频上表现为轻微闪烁）。
        固定种子后同一张图输出稳定，视频帧间也不再有随机抖动。
        设为 None 可恢复非确定性行为。
        """
        # 固定输入尺寸（640×640）下 benchmark 能让 cuDNN 挑选更快的卷积算法
        torch.backends.cudnn.benchmark = True

        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.steps = steps
        self.score_thr = score_thr
        self.use_trans = use_trans
        self.seed = seed

        # --- 扩散复原模型 ---
        # 架构参数优先从检查点里读，避免与训练配置不一致导致加载失败
        self.dehaze_loaded = False
        ck_args: dict = {}
        ck = None
        if dehaze_ckpt and Path(dehaze_ckpt).exists():
            ck = torch.load(dehaze_ckpt, map_location="cpu", weights_only=False)
            ck_args = ck.get("args", {}) or {}
            base = int(ck_args.get("base", base))
            use_trans = bool(ck.get("use_trans", ck_args.get("use_trans", use_trans)))
        self.use_trans = use_trans
        self.dehaze = DehazeModel(
            base=base, trans_base=int(ck_args.get("trans_base", 32)),
            use_trans=use_trans).to(self.device).eval()
        if ck is not None:
            self.dehaze.load_state_dict(ck["model"])
            self.dehaze_loaded = True
        self.diff = Diffusion(T=1000, device=str(self.device),
                              pred_type=str(ck_args.get("pred_type", "eps")))

        # --- 检测器（冻结）---
        self.detector = build_detector(len(CLASSES) + 1, pretrained=False).to(self.device).eval()
        self.det_loaded = False
        if det_ckpt and Path(det_ckpt).exists():
            ck = torch.load(det_ckpt, map_location="cpu", weights_only=False)
            self.detector.load_state_dict(ck["model"])
            self.det_loaded = True
        for p in self.detector.parameters():
            p.requires_grad_(False)

        # --- 低视角平拍扩展检测器（懒加载，默认不占显存）---
        self._coco_detector = None

    def _get_coco_detector(self):
        if self._coco_detector is None:
            m = fasterrcnn_resnet50_fpn(
                weights=FasterRCNN_ResNet50_FPN_Weights.COCO_V1,
                min_size=640, max_size=640, box_detections_per_img=200,
            ).to(self.device).eval()
            for p in m.parameters():
                p.requires_grad_(False)
            self._coco_detector = m
        return self._coco_detector

    # ---------------------------------------------------------- 预处理
    @staticmethod
    def _prepare(img: Image.Image) -> tuple[torch.Tensor, float, tuple, tuple]:
        """原图 → 640x640 张量。返回 (张量, 缩放, (新h,新w), (原h,原w))。

        ⚠️ 插值方式必须与训练时一致：data/hazydet.py 的 resize_keep_ratio
        用的是 BICUBIC。这里若改成 BILINEAR，检测器看到的图像统计分布
        就与训练时不同，会静默拉低精度。
        """
        img = img.convert("RGB")
        w, h = img.size
        scale = TARGET_LONG / max(w, h)
        nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
        resized = img.resize((nw, nh), Image.BICUBIC)

        canvas = Image.new("RGB", (TARGET_LONG, TARGET_LONG),
                           (int(PAD_VALUE),) * 3)
        canvas.paste(resized, (0, 0))
        arr = np.asarray(canvas, dtype=np.float32) / 255.0
        return torch.from_numpy(arr).permute(2, 0, 1), scale, (nh, nw), (h, w)

    # ---------------------------------------------------------- 无雾门控
    @torch.no_grad()
    def estimate_transmission(self, hazy: torch.Tensor) -> torch.Tensor | None:
        """仅跑轻量 TransmissionNet（约 3.7 ms），返回 [1, 640, 640] 透射率图。"""
        if not self.use_trans:
            return None
        with torch.amp.autocast("cuda", enabled=self.device.type == "cuda"):
            t_hat = self.dehaze.transmission(hazy.to(self.device).unsqueeze(0))
        return None if t_hat is None else t_hat[0]

    # ---------------------------------------------------------- 复原
    @torch.no_grad()
    def restore(self, hazy: torch.Tensor, return_conf: bool = True):
        """hazy: [3,640,640] → (复原图 [3,640,640], 置信度图 [1,640,640])。

        注意维度约定：扩散模型要 [B,3,H,W]，检测器要 [3,H,W]。
        本方法对外统一用 [3,H,W]（与检测器一致），内部临时加 batch 维。
        """
        with torch.amp.autocast("cuda", enabled=self.device.type == "cuda"):
            out, conf = self.diff.ddim_sample(self.dehaze,
                                              hazy.to(self.device).unsqueeze(0),
                                              steps=self.steps, return_trans=True,
                                              seed=self.seed)
        out = out.clamp(0, 1)[0]
        conf = None if conf is None else conf[0]
        return (out, conf) if return_conf else out

    # ---------------------------------------------------------- 检测
    @torch.no_grad()
    def detect(self, img640: torch.Tensor, view_mode: str = "aerial") -> dict:
        """img640: [3,640,640] 值域 [0,1] → 640 坐标系下的预测。

        view_mode:
          - 'aerial'（默认，论文主模型）：HazyDet 清晰图微调并冻结的 Faster R-CNN
          - 'street'（演示扩展）：COCO 预训练 Faster R-CNN，仅保留机动车类别
        """
        if img640.dim() == 4:                 # 容错：误传了 [1,3,H,W]
            img640 = img640[0]
        if view_mode == "street":
            raw = self._get_coco_detector()([img640.to(self.device)])[0]
            lbs = raw["labels"]
            keep = torch.zeros_like(lbs, dtype=torch.bool)
            mapped = torch.zeros_like(lbs)
            for coco_id, cls_id in COCO_VEHICLE_MAP.items():
                m = lbs == coco_id
                keep |= m
                mapped[m] = cls_id + LABEL_OFFSET
            return {
                "boxes": raw["boxes"][keep],
                "labels": mapped[keep],
                "scores": raw["scores"][keep],
            }
        return self.detector([img640.to(self.device)])[0]

    # ---------------------------------------------------------- 批量复原
    @torch.no_grad()
    def restore_batch(self, hazy: torch.Tensor) -> torch.Tensor:
        """[B,3,640,640] → 复原图 [B,3,640,640]。

        批量评测用。所有图经数据层预处理后都是 640x640，可以直接整批过扩散模型，
        比逐张快得多。不返回置信度图（批量场景不需要，也省显存）。
        """
        with torch.amp.autocast("cuda", enabled=self.device.type == "cuda"):
            out = self.diff.ddim_sample(self.dehaze, hazy.to(self.device),
                                        steps=self.steps, return_trans=False,
                                        seed=self.seed)
        return out.clamp(0, 1)

    # ---------------------------------------------------------- 后处理
    @staticmethod
    def _to_original(pred: dict, scale: float, new_hw: tuple,
                     ori_hw: tuple, score_thr: float) -> dict:
        keep = pred["scores"] >= score_thr
        if keep.sum() == 0:
            return {"boxes": np.zeros((0, 4)), "labels": np.zeros(0, dtype=int),
                    "scores": np.zeros(0)}
        boxes = restore_boxes(pred["boxes"][keep].cpu(), scale, new_hw, ori_hw)
        return {
            "boxes": boxes,
            "labels": (pred["labels"][keep].cpu().numpy() - LABEL_OFFSET),
            "scores": pred["scores"][keep].cpu().numpy(),
        }

    # ---------------------------------------------------------- 主流程
    @torch.no_grad()
    def run(self, hazy_pil: Image.Image, mode: str = "restored",
            score_thr: float | None = None, return_images: bool = True,
            view_mode: str = "aerial", fog_gate: bool = False,
            gate_thr: float = 0.78) -> dict:
        """完整流程。

        mode: 'restored' 先复原再检测 | 'hazy' 直接检测 | 'clean' 用清晰图检测
        view_mode: 'aerial' 高视角俯拍主模型 | 'street' 低视角平拍扩展模型
        fog_gate: 启用无雾门控（若有效区平均透射率 >= gate_thr 则跳过扩散复原直通检测）
        """
        thr = self.score_thr if score_thr is None else score_thr
        img640, scale, new_hw, ori_hw = self._prepare(hazy_pil)
        res: dict = {"mode": mode, "view_mode": view_mode, "scale": scale,
                     "new_shape": new_hw, "ori_shape": ori_hw,
                     "skipped_restore": False, "mean_t": None}

        # 1) 复原（可选无雾门控：晴朗无雾直接跳过扩散，端到端 ~20 ms / 50 FPS）
        if mode == "restored":
            t0 = time.time()
            skipped = False
            restored640, conf640 = None, None
            if fog_gate and self.use_trans:
                conf_probe = self.estimate_transmission(img640)
                if conf_probe is not None:
                    mean_t = float(conf_probe[0, :new_hw[0], :new_hw[1]].mean().item())
                    res["mean_t"] = mean_t
                    if mean_t >= gate_thr:
                        skipped = True
                        conf640 = conf_probe
                        restored640 = img640.to(self.device)
            if not skipped:
                restored640, conf640 = self.restore(img640)
                if conf640 is not None:
                    res["mean_t"] = float(conf640[0, :new_hw[0], :new_hw[1]].mean().item())
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            res["restore_ms"] = (time.time() - t0) * 1000
            res["skipped_restore"] = skipped
            det_input = restored640
        else:
            res["restore_ms"] = 0.0
            restored640, conf640 = None, None
            det_input = img640

        # 2) 检测
        t0 = time.time()
        pred = self.detect(det_input, view_mode=view_mode)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        res["detect_ms"] = (time.time() - t0) * 1000
        res["total_ms"] = res["restore_ms"] + res["detect_ms"]

        # 3) 坐标还原
        res.update(self._to_original(pred, scale, new_hw, ori_hw, thr))

        # 4) 图像输出（裁剪掉填充、还原到原图尺寸便于展示）
        if return_images:
            oh, ow = ori_hw
            if restored640 is not None:
                r = restored640[:, :new_hw[0], :new_hw[1]]
                res["restored"] = Image.fromarray(
                    (r.permute(1, 2, 0).cpu().numpy() * 255.0)
                    .round().clip(0, 255).astype(np.uint8)
                ).resize((ow, oh), Image.BICUBIC)
                if conf640 is not None:
                    res["transmission"] = conf640[0, :new_hw[0], :new_hw[1]].cpu().numpy()
            res["hazy"] = hazy_pil.convert("RGB")
        return res


def default_ckpts() -> tuple[Path, Path]:
    """返回 (复原模型, 检测器) 的默认检查点路径。

    复原模型按优先级查找；注意 **x0 参数化才是可用的版本**，
    `diff_256px_b64_eps` 是早期 eps 参数化的失败尝试，仅留作对比，
    其采样结果会比输入更差，不要误用。
    """
    det = _HERE / "runs" / "frcnn_r50_clean" / "last.pth"
    for name in ("diff_256px_b64_x0", "diff_256px_b64"):
        p = _HERE / "runs" / name / "last.pth"
        if p.exists():
            return p, det
    return _HERE / "runs" / "diff_256px_b64_x0" / "last.pth", det
