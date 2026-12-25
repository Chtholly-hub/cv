"""查 HazyDet 的可下载来源（用于在远程机器上直接下载）。"""
from __future__ import annotations

import json
import urllib.request

print("=" * 74)
print("HuggingFace 镜像仓库")
print("=" * 74)
try:
    with urllib.request.urlopen(
            "https://huggingface.co/api/datasets/xdedeerha/HazyDet",
            timeout=60) as r:
        d = json.load(r)
    print(f"  仓库    : {d.get('id')}")
    print(f"  下载量  : {d.get('downloads')}    点赞: {d.get('likes')}")
    print(f"  最后修改: {d.get('lastModified')}")
    sib = d.get("siblings", [])
    print(f"  文件数  : {len(sib)}")
    for s in sib[:30]:
        print(f"    {s.get('rfilename')}")
except Exception as e:
    print(f"  查询失败: {type(e).__name__}: {e}")

print()
print("=" * 74)
print("官方 GitHub README 里的下载说明")
print("=" * 74)
try:
    req = urllib.request.Request(
        "https://raw.githubusercontent.com/GrokCV/HazyDet/master/README.md",
        headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        txt = r.read().decode("utf-8", errors="replace")
    keys = ("download", "drive", "pan.baidu", "huggingface", "dataset",
            "extract", "百度", "网盘")
    for i, ln in enumerate(txt.splitlines()):
        if any(k in ln.lower() for k in keys):
            print(f"  {ln.strip()[:150]}")
except Exception as e:
    print(f"  获取失败: {type(e).__name__}: {e}")
