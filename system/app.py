"""可视化界面（Gradio）。

布局：**左侧控制 / 右侧显示**
  左栏：输入雾图 · 示例图 · 参数 · 开始处理 · 拥堵结论
  右栏：2×2 对称网格（复原图 / 检测结果 / 置信度分区 / 模型改动强度），全部 260px

交互：
  · 取消「显示置信度分区」→ 对应图框隐藏
  · 选择「直接检测」→ 采样步数滑块置灰（它不影响检测）
  · 高级参数（ROI）收进 Accordion，默认折叠

启动：
    python system/app.py     → http://127.0.0.1:7860
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
from PIL import Image

_HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_HERE))

from data.hazydet import CLASSES  # noqa: E402
from system.pipeline import DehazeDetectPipeline, default_ckpts  # noqa: E402

# ────────────────────────────── 常量 ──────────────────────────────
THR_MID = 0.15
THR_HIGH = 0.35
IMG_H = 260                       # 所有图像框统一高度（贴 16:9 横屏）
BOX_COLOR = (60, 220, 60)
ROI_COLOR = (255, 200, 0)
DEMO_DIR = _HERE / "w0_logs" / "demo_examples"
VIEW_MODES = {
    "高视角俯拍（论文主模型）": "aerial",
    "低视角平拍（COCO 车辆扩展）": "street",
}
DEFAULT_VIEW = "高视角俯拍（论文主模型）"

_pipe: DehazeDetectPipeline | None = None
_load_error = ""


def get_pipe(steps: int = 4) -> DehazeDetectPipeline:
    global _pipe, _load_error
    if _pipe is None:
        deh, det = default_ckpts()
        try:
            _pipe = DehazeDetectPipeline(dehaze_ckpt=deh, det_ckpt=det, steps=steps)
        except Exception as exc:                       # noqa: BLE001
            _load_error = f"{type(exc).__name__}: {exc}"
            raise
    _pipe.steps = steps
    return _pipe


def _pill(text: str, bg: str, fg: str) -> str:
    return (f'<span style="background:{bg};color:{fg};padding:5px 14px;'
            f'border-radius:999px;font-size:13px;white-space:nowrap;'
            f'display:inline-block">{text}</span>')


def header_html() -> str:
    deh, det = default_ckpts()
    pills = [
        _pill("① 雾图　→　② 扩散复原　→　③ 车辆检测　→　④ 拥堵判定",
              "#E3F2FD", "#0D47A1"),
        _pill("检测器 " + ("✅ 已加载" if det.exists() else "❌ 未找到"),
              "#E8F5E9" if det.exists() else "#FFEBEE",
              "#1B5E20" if det.exists() else "#B71C1C"),
        _pill("复原模型 " + ("✅ 已加载" if deh.exists() else "⚠️ 未训练"),
              "#E8F5E9" if deh.exists() else "#FFF8E1",
              "#1B5E20" if deh.exists() else "#E65100"),
    ]
    if _load_error:
        pills.append(_pill("加载错误: " + _load_error[:60], "#FFEBEE", "#B71C1C"))
    return ('<div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center;'
            'padding:6px 0 2px">' + "".join(pills) + "</div>")


# ────────────────────────────── 绘图 ──────────────────────────────

def _norm_roi(roi) -> tuple[float, float, float, float]:
    """兼容 (top, bot) 与 (top, bot, left, right) 两种 ROI 传入格式。"""
    if len(roi) == 2:
        return (float(roi[0]), float(roi[1]), 0.0, 1.0)
    return (float(roi[0]), float(roi[1]), float(roi[2]), float(roi[3]))


def draw_boxes(pil: Image.Image, boxes, labels, scores,
               roi: tuple | None = None,
               merge_classes: bool = True) -> Image.Image:
    arr = np.array(pil.convert("RGB"))
    h, w = arr.shape[:2]
    if roi is not None:
        rt, rb, rl, rr = _norm_roi(roi)
        x0, x1 = int(rl * w), max(int(rr * w) - 1, 1)
        y0, y1 = int(rt * h), max(int(rb * h) - 1, 1)
        cv2.rectangle(arr, (x0, y0), (x1, y1), ROI_COLOR, 2)
        cv2.putText(arr, "ROI", (x0 + 6, max(y0 + 16, 18)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, ROI_COLOR, 2, cv2.LINE_AA)
    for (x1, y1, x2, y2), lb, sc in zip(boxes, labels, scores):
        cv2.rectangle(arr, (int(x1), int(y1)), (int(x2), int(y2)), BOX_COLOR, 2)
        if merge_classes:
            name = "vehicle"
        else:
            name = CLASSES[int(lb)] if 0 <= int(lb) < len(CLASSES) else str(lb)
        cv2.putText(arr, f"{name} {sc:.2f}", (int(x1), max(int(y1) - 5, 11)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, BOX_COLOR, 1, cv2.LINE_AA)
    return Image.fromarray(arr)


def draw_confidence(pil: Image.Image, trans: np.ndarray,
                    thr: float = 0.3) -> Image.Image:
    """低透射率（信息缺失）区域染红。"""
    arr = np.array(pil.convert("RGB")).astype(np.float32)
    h, w = arr.shape[:2]
    t = cv2.resize(np.asarray(trans, dtype=np.float32), (w, h),
                   interpolation=cv2.INTER_LINEAR).clip(0.0, 1.0)
    wgt = np.clip((thr - t) / max(thr, 1e-6), 0.0, 1.0) * 0.55
    red = np.zeros_like(arr)
    red[..., 0] = 255.0
    out = arr * (1 - wgt[..., None]) + red * wgt[..., None]
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def draw_change(restored: Image.Image, hazy: Image.Image) -> Image.Image:
    """模型改动强度：|复原 − 雾图| 的伪彩色图。"""
    a = np.array(restored.convert("RGB")).astype(np.float32)
    b = np.array(hazy.convert("RGB").resize(restored.size)).astype(np.float32)
    d = np.abs(a - b).mean(axis=2)
    d = d / max(float(d.max()), 1e-6)
    heat = cv2.applyColorMap((d * 255).astype(np.uint8), cv2.COLORMAP_JET)
    return Image.fromarray(cv2.cvtColor(heat, cv2.COLOR_BGR2RGB))


# ────────────────────────────── 统计 ──────────────────────────────

MASK_MAX_SIDE = 1024               # 占用率掩膜的最大边长（大图先等比缩小再算，省内存）


def congestion(boxes, labels, ori_hw, roi):
    """ROI 内的车辆计数、空间占用率与拥堵分级。

    计数口径：框中心落在 ROI 内的车辆（统一按车辆统计，不区分细分子类）。
    占用率口径：这些车辆框**裁剪到 ROI 内**后的**并集面积** ÷ ROI 面积。
      · 裁剪：框超出 ROI 的部分不计入；
      · 并集：相邻/重叠的框不重复计面积。
    因此占用率严格落在 [0, 1]。
    """
    H, W = ori_hw
    rt, rb, rl, rr = _norm_roi(roi)
    y0, y1 = rt * H, rb * H
    x0, x1 = rl * W, rr * W
    roi_area = max((y1 - y0) * (x1 - x0), 1.0)
    cnt = 0
    cls_cnt = {c: 0 for c in CLASSES}
    kept = []
    for (bx1, by1, bx2, by2), lb in zip(boxes, labels):
        cx = (bx1 + bx2) / 2
        cy = (by1 + by2) / 2
        if not (x0 <= cx <= x1 and y0 <= cy <= y1):
            continue
        cnt += 1
        kept.append((bx1, by1, bx2, by2))
        cn = CLASSES[int(lb)] if 0 <= int(lb) < len(CLASSES) else "?"
        cls_cnt[cn] = cls_cnt.get(cn, 0) + 1

    occ = 0.0
    if kept and y1 > y0 and x1 > x0:
        s = min(1.0, MASK_MAX_SIDE / max(H, W, 1))
        mh = max(1, int(round((y1 - y0) * s)))
        mw = max(1, int(round((x1 - x0) * s)))
        mask = np.zeros((mh, mw), dtype=bool)
        for bx1, by1, bx2, by2 in kept:
            cx1 = int(round((max(bx1, x0) - x0) * s))
            cx2 = int(round((min(bx2, x1) - x0) * s))
            cy1 = int(round((max(by1, y0) - y0) * s))
            cy2 = int(round((min(by2, y1) - y0) * s))
            if cx2 > cx1 and cy2 > cy1:
                mask[cy1:cy2, cx1:cx2] = True
        occ = float(mask.mean())
    density = cnt / max(roi_area / 1e6, 1e-9)
    if occ > THR_HIGH:
        level, emoji, color = "拥堵", "🔴", "#B71C1C"
    elif occ > THR_MID:
        level, emoji, color = "缓行", "🟡", "#E65100"
    else:
        level, emoji, color = "畅通", "🟢", "#1B5E20"
    return {"count": cnt, "occupancy": occ, "density": density,
            "level": level, "emoji": emoji, "color": color, "cls": cls_cnt}


def fmt_stats(st, timing=None) -> str:
    head = (f'<div style="background:{st["color"]};color:#fff;padding:10px 16px;'
            f'border-radius:8px;font-size:18px;font-weight:600;margin:12px 0 8px">'
            f'{st["emoji"]} {st["level"]}　·　占用率 {st["occupancy"] * 100:.1f}%</div>')
    rows = [
        f"| ROI 内车辆 | **{st['count']}** 辆 |",
        f"| 空间占用率 | **{st['occupancy'] * 100:.1f}%** |",
        f"| 车辆密度 | {st['density']:.1f} 辆/百万像素 |",
    ]
    if timing:
        rows.append(f"| 耗时 | 复原 {timing['restore']:.0f} ms ＋ "
                    f"检测 {timing['detect']:.0f} ms ＝ **{timing['total']:.0f} ms** |")
    return head + "| 指标 | 数值 |\n|---|---|\n" + "\n".join(rows)


# ────────────────────────────── 回调 ──────────────────────────────

def process_single(img, steps, mode, show_conf,
                   roi_top, roi_bot, roi_left=0.0, roi_right=1.0,
                   score_thr=0.50, view_label=DEFAULT_VIEW,
                   fog_gate=True):
    if img is None:
        return (None, None, None, None, "请先上传或选择一张雾图。")
    if roi_bot <= roi_top or roi_right <= roi_left:
        return (None, None, None, None, "ROI 下边界须大于上边界，且右边界须大于左边界。")

    use_r = (mode == "复原后检测")
    pipe = get_pipe(steps)
    vm = VIEW_MODES.get(view_label, "aerial")
    r = pipe.run(img, mode="restored" if use_r else "hazy",
                 score_thr=float(score_thr), view_mode=vm,
                 fog_gate=bool(fog_gate))
    roi = (roi_top, roi_bot, roi_left, roi_right)

    base = r["restored"] if use_r and r.get("restored") is not None else r["hazy"]
    det_img = draw_boxes(base, r["boxes"], r["labels"], r["scores"], roi=roi)

    conf_img = None
    if show_conf and r.get("transmission") is not None:
        conf_img = draw_confidence(det_img, r["transmission"], thr=0.3)
    change_img = (draw_change(r["restored"], r["hazy"])
                  if use_r and r.get("restored") is not None and not r.get("skipped_restore")
                  else None)

    st = congestion(r["boxes"], r["labels"], r["ori_shape"], roi)
    txt = fmt_stats(st, {"restore": r["restore_ms"], "detect": r["detect_ms"],
                         "total": r["total_ms"]})
    if r.get("skipped_restore"):
        mt = r.get("mean_t")
        mt_s = f"（均值透射率 {mt:.3f} ≥ 0.78）" if mt is not None else ""
        txt += f"\n\n> ☀️ **无雾门控已触发**{mt_s}：画面清晰，已自动跳过扩散复原直通检测。"
    deh, _ = default_ckpts()
    if not deh.exists():
        txt += "\n\n> ⚠️ **扩散模型尚未训练**：复原图为随机输出，数字仅供验证流程。"
    return r.get("restored"), det_img, conf_img, change_img, txt


def toggle_conf(v):
    return gr.update(visible=bool(v))


def lock_steps(mode):
    return gr.update(interactive=(mode == "复原后检测"))


def process_compare(img, steps, roi_top=0.30, roi_bot=0.90,
                    roi_left=0.0, roi_right=1.0, score_thr=0.50,
                    view_label=DEFAULT_VIEW):
    if img is None:
        return None, None, "请先上传或选择一张雾图。"
    if roi_bot <= roi_top or roi_right <= roi_left:
        return None, None, "ROI 下边界须大于上边界，且右边界须大于左边界。"
    pipe = get_pipe(steps)
    roi = (roi_top, roi_bot, roi_left, roi_right)
    vm = VIEW_MODES.get(view_label, "aerial")
    out = {}
    for m in ("hazy", "restored"):
        r = pipe.run(img, mode=m, score_thr=float(score_thr), view_mode=vm)
        vis = draw_boxes(r["restored"] if m == "restored" else r["hazy"],
                         r["boxes"], r["labels"], r["scores"], roi=roi)
        out[m] = (vis, congestion(r["boxes"], r["labels"], r["ori_shape"], roi))
    lines = ["| 条件 | 检出车辆 | 占用率 | 判定 |", "|---|---|---|---|"]
    for m, lb in (("hazy", "① 雾图直接检测（下限）"),
                  ("restored", "② 复原后检测（本方法）")):
        _, st = out[m]
        lines.append(f"| {lb} | {st['count']} 辆 | "
                     f"{st['occupancy'] * 100:.1f}% | {st['emoji']} {st['level']} |")
    return out["hazy"][0], out["restored"][0], "\n".join(lines)


def _open_video_writer(out_path: Path, fps: float, size: tuple[int, int]):
    """优先用 Windows Media Foundation 原生 H.264 (avc1，浏览器可直接播且无 OpenH264 报错)，
    不可用时依次回退默认 avc1 / mp4v。
    """
    candidates = [
        (getattr(cv2, "CAP_MSMF", cv2.CAP_ANY), "avc1"),
        (cv2.CAP_ANY, "avc1"),
        (cv2.CAP_ANY, "mp4v"),
    ]
    for api, fourcc in candidates:
        w = cv2.VideoWriter(str(out_path), api, cv2.VideoWriter_fourcc(*fourcc), fps, size)
        if w.isOpened():
            return w
        w.release()
    raise RuntimeError(f"无法创建视频写入器：{out_path}")


def process_video(path, steps, max_frames,
                  roi_top, roi_bot, roi_left=0.0, roi_right=1.0,
                  score_thr=0.50, view_label=DEFAULT_VIEW,
                  progress=gr.Progress()):
    if not path:
        return None, "请先上传一段视频。"
    if roi_bot <= roi_top or roi_right <= roi_left:
        return None, "ROI 下边界须大于上边界，且右边界须大于左边界。"
    pipe = get_pipe(steps)
    vm = VIEW_MODES.get(view_label, "aerial")
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return None, "无法打开视频文件。"
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    n = min(total, max_frames) if max_frames > 0 else total

    import time
    out_path = _HERE / "w0_logs" / f"gui_output_{int(time.time())}.mp4"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer, roi, occs = None, (roi_top, roi_bot, roi_left, roi_right), []
    for i in range(n):
        ok, frame = cap.read()
        if not ok:
            break
        pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        r = pipe.run(pil, mode="restored", score_thr=float(score_thr),
                     view_mode=vm)
        vis = draw_boxes(r["restored"], r["boxes"], r["labels"],
                         r["scores"], roi=roi)
        occs.append(congestion(r["boxes"], r["labels"],
                               r["ori_shape"], roi)["occupancy"])
        arr = cv2.cvtColor(np.array(vis), cv2.COLOR_RGB2BGR)
        if writer is None:
            h, w = arr.shape[:2]
            writer = _open_video_writer(out_path, fps, (w, h))
        writer.write(arr)
        progress((i + 1) / max(n, 1), desc=f"第 {i + 1}/{n} 帧")
    cap.release()
    if writer:
        writer.release()
    occ = np.array(occs) if occs else np.zeros(1)
    return str(out_path), (
        f"| 项 | 值 |\n|---|---|\n"
        f"| 处理帧数 | {len(occs)} / {total} |\n"
        f"| 平均占用率 | {occ.mean() * 100:.1f}% |\n"
        f"| 峰值占用率 | {occ.max() * 100:.1f}% |\n")


# ────────────────────────────── 界面 ──────────────────────────────

def build() -> gr.Blocks:
    ex = sorted(DEMO_DIR.glob("*.jpg")) if DEMO_DIR.exists() else []
    examples = [[str(p)] for p in ex]

    with gr.Blocks(title="雾天图像复原与拥堵检测系统") as demo:
        gr.Markdown("# 高速公路雾天图像扩散复原与拥堵检测系统")
        gr.HTML(header_html())

        with gr.Tabs():
            # ═══════════════ ① 单图处理（左控右显）═══════════════
            with gr.Tab("单图处理"):
                with gr.Row():
                    # ---------- 左：控制 ----------
                    with gr.Column(scale=1, min_width=330):
                        inp = gr.Image(type="pil", label="输入雾图",
                                       height=IMG_H, sources=["upload", "clipboard"])
                        if examples:
                            gr.Examples(examples=examples, inputs=[inp],
                                        label="示例图（点击填入）")
                        steps = gr.Slider(2, 30, value=4, step=1,
                                          label="采样步数",
                                          info="越少越快，越多越精细")
                        mode = gr.Radio(["复原后检测", "直接检测（不复原）"],
                                        value="复原后检测", label="处理模式",
                                        info="不复原时跳过扩散模型，用于对照")
                        show_conf = gr.Checkbox(value=True, label="显示置信度分区")
                        fog_gate = gr.Checkbox(value=True, label="无雾自动跳过复原（晴天提速至 ~50 FPS）")
                        btn = gr.Button("开始处理", variant="primary", size="lg")
                        with gr.Accordion("高级参数设置", open=False):
                            gr.Markdown("**ROI（统计区域）**：只统计黄框范围内的车辆，"
                                        "可收窄上下左右边界以贴合路面。")
                            roi_top = gr.Slider(0.0, 0.95, value=0.30, step=0.05,
                                                label="ROI 上边界")
                            roi_bot = gr.Slider(0.05, 1.0, value=0.90, step=0.05,
                                                label="ROI 下边界")
                            roi_left = gr.Slider(0.0, 0.95, value=0.0, step=0.05,
                                                 label="ROI 左边界")
                            roi_right = gr.Slider(0.05, 1.0, value=1.0, step=0.05,
                                                  label="ROI 右边界")
                            score_thr = gr.Slider(0.15, 0.85, value=0.50, step=0.05,
                                                  label="检测置信度阈值",
                                                  info="越低检出越多，默认 0.50")
                            view_mode = gr.Radio(
                                list(VIEW_MODES.keys()), value=DEFAULT_VIEW,
                                label="拍摄视角适配",
                                info="高空/高点监控选俯拍；路侧平拍网图切低视角")
                        stats = gr.Markdown("等待输入…")

                    # ---------- 右：2×2 显示 ----------
                    with gr.Column(scale=2):
                        with gr.Row():
                            out_restored = gr.Image(label="复原图",
                                                    height=IMG_H, interactive=False)
                            out_det = gr.Image(label="检测结果（含 ROI）",
                                               height=IMG_H, interactive=False)
                        with gr.Row():
                            out_conf = gr.Image(label="置信度分区（红 = 信息缺失）",
                                                height=IMG_H, interactive=False)
                            out_diff = gr.Image(label="模型改动强度",
                                                height=IMG_H, interactive=False)

                btn.click(process_single,
                          [inp, steps, mode, show_conf,
                           roi_top, roi_bot, roi_left, roi_right,
                           score_thr, view_mode, fog_gate],
                          [out_restored, out_det, out_conf, out_diff, stats])
                # 动态联动
                show_conf.change(toggle_conf, show_conf, out_conf)
                mode.change(lock_steps, mode, steps)

            # ═══════════════ ② 三组对照 ═══════════════
            with gr.Tab("三组对照"):
                gr.Markdown("一键对比「雾图直接检测」与「复原后检测」，"
                            "直观展示复原对检测的价值。")
                with gr.Row():
                    with gr.Column(scale=1, min_width=330):
                        inp2 = gr.Image(type="pil", label="输入雾图", height=IMG_H)
                        steps2 = gr.Slider(2, 30, value=4, step=1, label="采样步数")
                        with gr.Accordion("高级参数设置", open=False):
                            roi_t2 = gr.Slider(0.0, 0.95, value=0.30, step=0.05,
                                               label="ROI 上边界")
                            roi_b2 = gr.Slider(0.05, 1.0, value=0.90, step=0.05,
                                               label="ROI 下边界")
                            roi_l2 = gr.Slider(0.0, 0.95, value=0.0, step=0.05,
                                               label="ROI 左边界")
                            roi_r2 = gr.Slider(0.05, 1.0, value=1.0, step=0.05,
                                               label="ROI 右边界")
                            thr2 = gr.Slider(0.15, 0.85, value=0.50, step=0.05,
                                             label="检测置信度阈值")
                            vm2 = gr.Radio(
                                list(VIEW_MODES.keys()), value=DEFAULT_VIEW,
                                label="拍摄视角适配")
                        btn2 = gr.Button("跑对照", variant="primary", size="lg")
                        stats2 = gr.Markdown("等待输入…")
                    with gr.Column(scale=2):
                        with gr.Row():
                            a2 = gr.Image(label="① 雾图直接检测（下限）",
                                          height=IMG_H, interactive=False)
                            b2 = gr.Image(label="② 复原后检测（本方法）",
                                          height=IMG_H, interactive=False)
                btn2.click(process_compare,
                           [inp2, steps2, roi_t2, roi_b2, roi_l2, roi_r2, thr2, vm2],
                           [a2, b2, stats2])

            # ═══════════════ ③ 视频处理 ═══════════════
            with gr.Tab("视频处理"):
                gr.Markdown("逐帧处理。**演示时建议只处理前 50–100 帧**"
                            "（每帧约 0.5–1 秒）。")
                with gr.Row():
                    with gr.Column(scale=1, min_width=330):
                        vid = gr.Video(label="输入视频")
                        steps3 = gr.Slider(2, 30, value=4, step=1,
                                           label="采样步数", info="视频建议 4")
                        maxf = gr.Slider(10, 300, value=60, step=10,
                                         label="最多处理帧数",
                                         info="控制演示时长")
                        with gr.Accordion("高级参数设置", open=False):
                            roi_t3 = gr.Slider(0.0, 0.95, value=0.30, step=0.05,
                                               label="ROI 上边界")
                            roi_b3 = gr.Slider(0.05, 1.0, value=0.90, step=0.05,
                                               label="ROI 下边界")
                            roi_l3 = gr.Slider(0.0, 0.95, value=0.0, step=0.05,
                                               label="ROI 左边界")
                            roi_r3 = gr.Slider(0.05, 1.0, value=1.0, step=0.05,
                                               label="ROI 右边界")
                            thr3 = gr.Slider(0.15, 0.85, value=0.50, step=0.05,
                                             label="检测置信度阈值")
                            vm3 = gr.Radio(
                                list(VIEW_MODES.keys()), value=DEFAULT_VIEW,
                                label="拍摄视角适配")
                        btn3 = gr.Button("开始处理视频", variant="primary", size="lg")
                        stats3 = gr.Markdown("等待输入…")
                    with gr.Column(scale=2):
                        vid_out = gr.Video(label="处理结果")
                btn3.click(process_video,
                           [vid, steps3, maxf, roi_t3, roi_b3, roi_l3, roi_r3,
                            thr3, vm3],
                           [vid_out, stats3])

            # ═══════════════ ④ 说明 ═══════════════
            with gr.Tab("说明"):
                gr.Markdown(
                    "### 流程图\n"
                    "`雾图 → 扩散复原 → 车辆检测 → 密度/占用率统计 → 拥堵判定`\n\n"
                    "### 拥堵判定口径\n"
                    f"以 ROI 内**空间占用率**（车辆框裁剪至 ROI 后的并集面积 ÷ ROI 面积，"
                    f"严格位于 0%–100%）为主指标：\n\n"
                    f"- 占用率 < {THR_MID:.0%} → 🟢 畅通\n"
                    f"- {THR_MID:.0%} – {THR_HIGH:.0%} → 🟡 缓行\n"
                    f"- > {THR_HIGH:.0%} → 🔴 拥堵\n\n"
                    "采用**逐帧快照式统计**，不作跨帧跟踪，因此不做车流量（通过量）统计。\n\n"
                    "### 置信度分区\n"
                    "红色区域表示透射率低、信息缺失，该处复原内容属于**模型推测**，"
                    "需人工确认。\n\n"
                    "### 已知限制\n"
                    "- 扩散模型未训练时复原为随机输出（顶部状态会提示）。\n"
                    "- 图像统一缩放至长边 640，与小目标检测协议一致。\n"
                )
    return demo


if __name__ == "__main__":
    build().launch(server_name="127.0.0.1", server_port=7860,
                   show_error=True, theme=gr.themes.Soft())
