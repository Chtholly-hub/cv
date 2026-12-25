"""解压 HazyDet 并校验（已归档：依赖的 zip 早已删除，保留仅作记录）。

用法：
    python extract_hazydet.py              # 解压 4 个主 zip
    python extract_hazydet.py --depth      # 只解压 Depth 分卷
    python extract_hazydet.py --all        # 全部
"""
from __future__ import annotations

import argparse
import sys
import time
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data.hazydet import ROOT  # noqa: E402

MAIN = ["train.zip", "val.zip", "test.zip", "real_world.zip"]
DEPTH_DIR = ROOT / "Depth" / "normalized_depth_maps"
DEPTH = [f"images_part_{i}.zip" for i in (1, 2, 3, 4)]


def extract(zpath: Path, dest: Path) -> tuple[int, float, list[str]]:
    t0 = time.time()
    errors: list[str] = []
    n = 0
    with zipfile.ZipFile(zpath) as zf:
        bad = zf.testzip()
        if bad is not None:
            errors.append(f"CRC 校验失败: {bad}")
        for info in zf.infolist():
            if info.is_dir():
                continue
            try:
                zf.extract(info, dest)
                n += 1
            except Exception as exc:
                errors.append(f"{info.filename}: {exc}")
                if len(errors) > 20:
                    errors.append("... 更多错误已省略")
                    break
    return n, time.time() - t0, errors


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--depth", action="store_true", help="只解压 Depth 分卷")
    ap.add_argument("--all", action="store_true", help="主数据 + Depth")
    args = ap.parse_args()

    jobs: list[tuple[Path, Path]] = []
    if args.depth:
        jobs += [(DEPTH_DIR / n, DEPTH_DIR) for n in DEPTH]
    elif args.all:
        jobs += [(ROOT / n, ROOT) for n in MAIN]
        jobs += [(DEPTH_DIR / n, DEPTH_DIR) for n in DEPTH]
    else:
        jobs += [(ROOT / n, ROOT) for n in MAIN]

    grand = 0
    for zpath, dest in jobs:
        if not zpath.exists():
            print(f"!! 不存在: {zpath}")
            continue
        size_gb = zpath.stat().st_size / 1024**3
        print(f"--- {zpath.name} ({size_gb:.2f} GB) -> {dest}", flush=True)
        n, dt, errors = extract(zpath, dest)
        grand += n
        print(f"    完成: {n} 个文件, {dt:.1f}s "
              f"({n / max(dt, 1e-9):.0f} files/s)", flush=True)
        if errors:
            print(f"    !! {len(errors)} 个错误:")
            for e in errors[:10]:
                print(f"       {e}")
        else:
            print("    无错误", flush=True)
    print(f"\n合计解压 {grand} 个文件")


if __name__ == "__main__":
    main()
