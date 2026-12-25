"""解压前窥探 HazyDet 各 zip 的内部结构（已归档：依赖的 zip 早已删除）。

只读 zip 的中央目录，不解压，因此对 6 GB 的包也很快。
用法：python inspect_hazydet.py [zip路径 ...]
"""
from __future__ import annotations

import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data.hazydet import ROOT  # noqa: E402

DEFAULT_ZIPS = ["train.zip", "val.zip", "test.zip", "real_world.zip"]


def peek(zpath: Path) -> None:
    print("=" * 78)
    print(f"### {zpath.name}   ({zpath.stat().st_size / 1024**3:.2f} GB)")
    print("=" * 78)
    try:
        zf = zipfile.ZipFile(zpath)
    except Exception as exc:
        print(f"  !! 打不开: {exc}")
        return

    names = zf.namelist()
    files = [n for n in names if not n.endswith("/")]
    infos = zf.infolist()
    total_unc = sum(i.file_size for i in infos)

    print(f"  条目数: {len(names)}（其中文件 {len(files)}）")
    print(f"  解压后总大小: {total_unc / 1024**3:.2f} GB"
          f"   （压缩率 {total_unc / zpath.stat().st_size:.2f}x）")

    # 前两层目录 -> 文件数
    depth2 = Counter()
    for n in files:
        parts = n.split("/")
        key = "/".join(parts[:2]) if len(parts) > 1 else "(根)"
        depth2[key] += 1
    print("  --- 前两层目录（文件数）---")
    for k, v in sorted(depth2.items())[:25]:
        print(f"    {v:7d}  {k}")

    # 扩展名统计
    ext = Counter(Path(n).suffix.lower() for n in files)
    print("  --- 扩展名 ---")
    for e, c in ext.most_common(12):
        print(f"    {c:7d}  {e or '(无)'}")

    # 样本文件名
    print("  --- 样本路径 ---")
    for n in files[:6]:
        print(f"    {n}")

    # 若存在标签类文件，打印一个的内容
    for pat in (".txt", ".xml", ".json"):
        cand = [n for n in files if n.lower().endswith(pat)]
        if cand:
            print(f"  --- 标签样本 {cand[0]} ---")
            try:
                data = zf.read(cand[0])[:600]
                print("   ", data.decode("utf-8", errors="replace").replace("\n", "\n    "))
            except Exception as exc:
                print(f"    读取失败: {exc}")
            break
    print()


def main() -> None:
    args = sys.argv[1:]
    zips = [Path(a) for a in args] if args else [ROOT / n for n in DEFAULT_ZIPS]
    for z in zips:
        if z.exists():
            peek(z)
        else:
            print(f"!! 不存在: {z}")


if __name__ == "__main__":
    main()
