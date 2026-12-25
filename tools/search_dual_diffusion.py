"""检索"双扩散/两阶段扩散去雾"相关论文，取摘要与关键信息。"""
from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request

API = "https://api.semanticscholar.org/graph/v1/paper/search"
FIELDS = "title,year,venue,abstract,externalIds,citationCount"

QUERIES = [
    "Dual-Stage Residual Diffusion Model Perceptual Decoding Remote Sensing Image Dehazing",
    "Image Dehazing Unmanned Aerial Vehicles Physics-Guided Diffusion Model",
    "Two-Stage Patch-Conditioned Diffusion Model Real-World Image Dehazing",
    "Dual-headed mamba diffusion model remote sensing image dehazing",
    "Diff-HazeNet real-world image dehazing diffusion",
]


def search(q: str, limit: int = 2) -> list[dict]:
    url = f"{API}?{urllib.parse.urlencode({'query': q, 'fields': FIELDS, 'limit': limit})}"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r).get("data", [])
        except Exception as e:
            if attempt == 3:
                print(f"    查询失败: {type(e).__name__}: {e}")
                return []
            time.sleep(4 * (attempt + 1))
    return []


for q in QUERIES:
    print("=" * 78)
    print(f"查询: {q[:70]}")
    print("=" * 78)
    for p in search(q):
        print(f"\n  标题: {p.get('title')}")
        print(f"  年份: {p.get('year')}   发表于: {p.get('venue')}   "
              f"引用: {p.get('citationCount')}")
        ids = p.get("externalIds") or {}
        if ids.get("ArXiv"):
            print(f"    arXiv: {ids['ArXiv']}")
        if ids.get("DOI"):
            print(f"    DOI:   {ids['DOI']}")
        ab = (p.get("abstract") or "").strip()
        print(f"  摘要: {ab[:900] if ab else '（无）'}")
    print()
    time.sleep(3)
