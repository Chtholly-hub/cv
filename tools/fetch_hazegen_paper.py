"""取 arXiv 2503.19262（HazeGen + DiffDehaze）的摘要与关键信息。"""
from __future__ import annotations

import re
import urllib.request

UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}


def fetch(url: str, timeout: int = 60) -> str:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8", errors="replace")


print("=" * 78)
print("arXiv 2503.19262")
print("=" * 78)
try:
    html = fetch("https://arxiv.org/abs/2503.19262")
    m = re.search(r'<h1 class="title[^"]*">(.*?)</h1>', html, re.S)
    title = re.sub(r"<[^>]+>", "", m.group(1)).strip() if m else "?"
    print(f"  标题: {title}")
    m = re.search(r'<blockquote class="abstract[^"]*">(.*?)</blockquote>', html, re.S)
    if m:
        ab = re.sub(r"<[^>]+>", "", m.group(1))
        ab = re.sub(r"\s+", " ", ab).strip()
        print(f"\n  摘要:\n  {ab}")
    # 作者与提交时间
    m = re.search(r'<div class="dateline">(.*?)</div>', html, re.S)
    if m:
        print(f"\n  {re.sub(r'<[^>]+>', '', m.group(1)).strip()}")
    m = re.search(r'<div class="authors">(.*?)</div>', html, re.S)
    if m:
        print(f"  作者: {re.sub(r'<[^>]+>', '', m.group(1)).strip()[:200]}")
    # 评论（可能写着 CVPR）
    m = re.search(r'<td class="tablecell comments[^"]*">(.*?)</td>', html, re.S)
    if m:
        print(f"  备注: {re.sub(r'<[^>]+>', '', m.group(1)).strip()}")
except Exception as e:
    print(f"  获取失败: {type(e).__name__}: {e}")
