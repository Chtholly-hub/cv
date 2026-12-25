"""W0 冒烟测试 2：YOLO 推理跑通。

验证目标：ultralytics 在当前 torch(cu130) 下能加载权重、在 GPU 上前向 + NMS + 保存结果。

用两类输入：
  1) ultralytics 官方示例图（约 130 KB）—— 有真实目标，能验证 NMS 与类别输出；
  2) 本地 MVTec 图像 —— 无人机/工业域的代表，零下载。
     MVTec 是工业缺陷图，YOLO(COCO 80 类) 检出 0 个框是**正常**的，
     这里只验证前向不报错。

用法：
    python smoke_yolo.py                       # 默认 yolov8n
    python smoke_yolo.py --model yolo11n.pt --imgsz 640
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

DEFAULT_RESULTS = Path(__file__).resolve().parent / "w0_logs"
SAMPLE_URL = "https://ultralytics.com/images/bus.jpg"


def local_mvtec_image() -> str | None:
    """本地样例图：优先取 HazyDet 干净图（真实航拍图，含真实目标）。

    原实现指向 MVTec 数据集，该数据集已随 PatchCore 项目一并删除，
    改为从数据层取 ROOT（会自动定位数据集位置）。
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
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolov8n.pt", help="权重名（自动下载）或本地路径")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0", help="0 = 第一块 GPU")
    ap.add_argument("--out", default=str(DEFAULT_RESULTS / "smoke_yolo"))
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    import ultralytics
    import torch

    print("=== 环境 ===")
    print("ultralytics:", ultralytics.__version__)
    print("torch      :", torch.__version__, "| cuda:", torch.version.cuda,
          "| available:", torch.cuda.is_available())

    from ultralytics import YOLO

    print("\n=== 加载权重 ===")
    t0 = time.time()
    model = YOLO(args.model)
    print(f"  {args.model} 加载耗时 {time.time() - t0:.1f}s")

    targets: list[tuple[str, str]] = [(SAMPLE_URL, "sample_bus")]
    mv = local_mvtec_image()
    if mv:
        targets.append((mv, "local_mvtec"))
    else:
        print("  [info] 未找到本地 MVTec 图像，跳过该用例")

    print("\n=== 推理 ===")
    ok = 0
    for src, tag in targets:
        try:
            torch.cuda.synchronize() if torch.cuda.is_available() else None
            t0 = time.time()
            res = model.predict(src, imgsz=args.imgsz, device=args.device,
                                verbose=False)[0]
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            dt = time.time() - t0
            n = 0 if res.boxes is None else len(res.boxes)
            print(f"  [{tag}] {n} 个框，{dt * 1000:.1f} ms")
            if n:
                pairs = sorted(
                    zip(res.boxes.cls.tolist(), res.boxes.conf.tolist()),
                    key=lambda x: -x[1],
                )[:5]
                for c, cf in pairs:
                    print(f"      {res.names[int(c)]}: {cf:.3f}")
            saved = res.save(filename=str(out_dir / f"{tag}.jpg"))
            print(f"      保存到 {saved}")
            ok += 1
        except Exception as exc:
            print(f"  [{tag}] 失败: {type(exc).__name__}: {exc}")

    print(f"\n成功 {ok}/{len(targets)} 个用例")
    if ok == 0:
        raise SystemExit("所有用例都失败，冒烟测试不通过")
    print("\nSMOKE_YOLO_OK")


if __name__ == "__main__":
    main()
