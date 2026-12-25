"""生成答辩用的三组对照图：雾图 / 复原图 / 清晰图 + 各自检测结果。

挑选检测改善最明显的几张测试图，做成横排对比。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

_HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_HERE))

from data.hazydet import ROOT, HazyDetPairs, CLASSES  # noqa: E402
from system.pipeline import DehazeDetectPipeline  # noqa: E402

RUN = _HERE / "runs" / "diff_256px_b64_x0"
DET = _HERE / "runs" / "frcnn_r50_clean" / "last.pth"
BOX = (60, 220, 60)


def draw(pil, boxes, labels, scores, title):
    arr = np.array(pil.convert("RGB"))
    for (x1, y1, x2, y2), lb in zip(boxes, labels):
        cv2.rectangle(arr, (int(x1), int(y1)), (int(x2), int(y2)), BOX, 3)
    h, w = arr.shape[:2]
    bar = np.zeros((46, w, 3), dtype=np.uint8)
    cv2.putText(bar, f"{title}   n={len(boxes)}", (10, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    return np.vstack([bar, arr])


def main(n_show: int, out: Path):
    last = RUN / "last.pth"
    ck = last if last.exists() else sorted(RUN.glob("epoch*.pth"))[-1]
    pipe = DehazeDetectPipeline(dehaze_ckpt=ck, det_ckpt=DET, steps=4)
    ds = HazyDetPairs("test", load_clean=False)

    # 扫描一批图，挑"复原后检出增加最多"的
    cands = []
    idxs = np.linspace(0, len(ds) - 1, 60).astype(int)
    print(f"扫描 {len(idxs)} 张，找检测改善最大的…", flush=True)
    for i in idxs:
        s = ds[int(i)]
        name = s["meta"]["file_name"]
        hazy = Image.open(ROOT / "test" / "hazy_images" / name).convert("RGB")
        clean = Image.open(ROOT / "test" / "images" / name).convert("RGB")
        rh = pipe.run(hazy, mode="hazy")
        rr = pipe.run(hazy, mode="restored")
        rc = pipe.run(clean, mode="hazy")          # 清晰图直接检测
        gain = len(rr["boxes"]) - len(rh["boxes"])
        cands.append((gain, name, hazy, clean, rh, rr, rc))
        print(f"  {name}  雾 {len(rh['boxes']):>3} → 复原 {len(rr['boxes']):>3}"
              f" → 清晰 {len(rc['boxes']):>3}", flush=True)

    cands.sort(key=lambda x: -x[0])
    picks = cands[:n_show]

    rows = []
    for gain, name, hazy, clean, rh, rr, rc in picks:
        size = rr["restored"].size
        a = draw(hazy.resize(size), rh["boxes"], rh["labels"], rh["scores"],
                 "1 HAZY")
        b = draw(rr["restored"], rr["boxes"], rr["labels"], rr["scores"],
                 "2 RESTORED")
        c = draw(clean.resize(size), rc["boxes"], rc["labels"], rc["scores"],
                 "3 CLEAN")
        rows.append(np.hstack([a, b, c]))
        print(f"  ✅ {name} +{gain}", flush=True)

    target_w = rows[0].shape[1]
    norm_rows = []
    for r in rows:
        if r.shape[1] != target_w:
            nh = max(1, int(round(r.shape[0] * target_w / r.shape[1])))
            r = cv2.resize(r, (target_w, nh), interpolation=cv2.INTER_AREA)
        norm_rows.append(r)

    gap = np.full((14, target_w, 3), 30, dtype=np.uint8)
    fig = norm_rows[0]
    for r in norm_rows[1:]:
        fig = np.vstack([fig, gap, r])
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(fig).save(out)
    print(f"\n已保存 {out}  尺寸 {fig.shape[1]}x{fig.shape[0]}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2)
    ap.add_argument("--out", default=str(_HERE / "w0_logs" / "compare_three.png"))
    a = ap.parse_args()
    main(a.n, Path(a.out))
