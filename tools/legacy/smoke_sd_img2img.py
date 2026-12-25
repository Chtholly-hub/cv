"""W0 冒烟测试 1：Stable Diffusion img2img 管线跑通。

验证目标：diffusers + torch(cu130/sm_120) 在 RTX 5070 上能端到端跑通 img2img，
并测出单图延时与峰值显存——这两个数字直接决定方案 A 的可行性。

用法：
    # 快速验证（tiny 模型，几 MB）
    python smoke_sd_img2img.py

    # 真实模型（需要先下载权重，几个 GB）
    python smoke_sd_img2img.py --model stabilityai/sd-turbo --steps 4 --size 512
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
from PIL import Image

DEFAULT_RESULTS = Path(__file__).resolve().parent / "w0_logs"


def find_default_image() -> str:
    """优先用本地 HazyDet 干净图（零下载），退化到项目内任意 png。

    原实现指向 MVTec 数据集，该数据集已随 PatchCore 项目一并删除。
    """
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        from data.hazydet import ROOT  # noqa: PLC0415
        root = ROOT / "train" / "images"
        if root.exists():
            hits = sorted(root.glob("*.jpg"))
            if hits:
                return str(hits[0])
    except Exception:
        pass
    hits = sorted((Path(__file__).resolve().parent).rglob("*.png"))
    if hits:
        return str(hits[0])
    raise SystemExit("找不到任何可用输入图像，请用 --image 指定")


def build_img2img_pipe(model_id: str, dtype: torch.dtype):
    """优先直接加载 img2img 管线；tiny 模型没有 img2img 配置时从 text2img 转换。"""
    from diffusers import AutoPipelineForImage2Image, AutoPipelineForText2Image

    try:
        pipe = AutoPipelineForImage2Image.from_pretrained(model_id, torch_dtype=dtype)
        return pipe, "direct"
    except Exception as exc:  # tiny 仓库通常只有 text2img 配置
        print(f"  [info] 直接加载 img2img 失败（{type(exc).__name__}），"
              "改用 text2img -> img2img 转换")
        t2i = AutoPipelineForText2Image.from_pretrained(model_id, torch_dtype=dtype)
        pipe = AutoPipelineForImage2Image.from_pipe(t2i)
        return pipe, "from_pipe"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="hf-internal-testing/tiny-stable-diffusion-pipe")
    ap.add_argument("--image", default=None, help="默认自动选一张本地 MVTec 图")
    ap.add_argument("--prompt", default="a clean detailed photo, sharp edges")
    ap.add_argument("--strength", type=float, default=0.6)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--size", type=int, default=0, help="0 = 按管道配置自动推导")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(DEFAULT_RESULTS / "smoke_sd_out.png"))
    args = ap.parse_args()

    print("=== 环境 ===")
    print("torch      :", torch.__version__)
    print("cuda       :", torch.version.cuda, "| available:", torch.cuda.is_available())
    if not torch.cuda.is_available():
        raise SystemExit("CUDA 不可用，冒烟测试失败")
    print("gpu        :", torch.cuda.get_device_name(0))
    print("arch list  :", torch.cuda.get_arch_list())

    image_path = args.image or find_default_image()
    print("input image:", image_path)

    print("\n=== 加载管道 ===")
    t0 = time.time()
    pipe, how = build_img2img_pipe(args.model, torch.float16)
    pipe = pipe.to("cuda")
    print(f"  {type(pipe).__name__} ({how}) 加载耗时 {time.time() - t0:.1f}s")

    # 从管道配置推导合法图像尺寸（必须是 vae_scale_factor 的整数倍）
    sf = int(pipe.vae_scale_factor)
    ss = getattr(pipe.unet.config, "sample_size", 64)
    if isinstance(ss, (tuple, list)):
        ss = ss[0]
    size = args.size or int(ss) * sf
    size = max(sf, (size // sf) * sf)
    print(f"  vae_scale_factor={sf} unet.sample_size={ss} -> 输入尺寸 {size}x{size}")

    img = Image.open(image_path).convert("RGB").resize((size, size), Image.BICUBIC)

    print("\n=== 推理 ===")
    gen = torch.Generator(device="cuda").manual_seed(args.seed)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.time()
    out = pipe(
        prompt=args.prompt,
        image=img,
        strength=args.strength,
        num_inference_steps=args.steps,
        generator=gen,
    ).images[0]
    torch.cuda.synchronize()
    dt = time.time() - t0
    peak = torch.cuda.max_memory_allocated() / 1024**3

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.save(out_path)

    assert out.size == (size, size), f"输出尺寸异常: {out.size}"
    print(f"  输出 {out.size[0]}x{out.size[1]}  steps={args.steps}  strength={args.strength}")
    print(f"  单图延时 {dt:.2f}s（{args.steps / dt:.2f} it/s）")
    print(f"  峰值显存 {peak:.2f} GB / 11.9 GB")
    print(f"  保存到 {out_path}")
    print("\nSMOKE_SD_OK")


if __name__ == "__main__":
    main()
