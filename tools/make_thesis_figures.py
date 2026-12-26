"""生成毕业论文第四章全套高清中文图表（300 DPI）。

输出目录：w0_logs/thesis_figures/
  1. fig1_main_comparison.png     主实验三组对照（总体指标 + 分车型 AP）
  2. fig2_step_sweep.png          DDIM 采样步数权衡曲线（PSNR 与单图耗时双轴）
  3. fig3_haze_levels.png         浓/中/薄雾分档对比（画质 PSNR/SSIM + 检测 mAP/APs）
  4. fig4_rddts_generalization.png 真实雾集 RDDTS（200 张）泛化对比
  5. fig5_train_curve.png         扩散复原模型 60 轮训练损失曲线
  6. fig6_ablation_notrans.png    透射率分支消融对比（若 diff_eval_notrans.json 存在则自动生成）
  7. fig7_inference_accel.png     推理加速与无雾门控效率对比（若 bench_accel.json 存在则自动生成）
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_HERE = Path(__file__).resolve().parents[1]
RUNS = _HERE / "runs"
LOGS = _HERE / "w0_logs"
OUT = LOGS / "thesis_figures"

# 配置中文字体与科研论文风格
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.dpi"] = 300

C_HAZY = "#D9534F"      # 红：雾图下限
C_REST = "#2E86AB"      # 蓝：本文方法
C_CLEAN = "#1B365D"     # 深蓝：清晰图上界
C_NOTRANS = "#F39C12"   # 橙：无透射率消融
C_GREEN = "#27AE60"


def load_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def annotate_bars(ax, bars, fmt="{:.2f}", fontsize=8.5, dy=0.6):
    for b in bars:
        h = b.get_height()
        if np.isnan(h):
            continue
        ax.text(
            b.get_x() + b.get_width() / 2.0,
            h + dy,
            fmt.format(h),
            ha="center",
            va="bottom",
            fontsize=fontsize,
            color="#222222",
        )


def fig1_main_comparison() -> None:
    h = load_json(RUNS / "diff_eval_hazy.json")
    r = load_json(RUNS / "diff_eval_restored.json")
    c = load_json(RUNS / "diff_eval_clean.json")
    if not (h and r and c):
        print("跳过 fig1：缺少主实验 JSON")
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.8), gridspec_kw={"width_ratios": [1.55, 1.0]})

    # 左图：6 个总体指标
    keys = ["mAP", "AP50", "AP75", "APs", "APm", "APl"]
    labels = ["mAP", "AP50", "AP75", "APs\n(小目标)", "APm\n(中目标)", "APl\n(大目标)"]
    x = np.arange(len(keys))
    w = 0.26
    vh = [h["overall"][k] * 100 for k in keys]
    vr = [r["overall"][k] * 100 for k in keys]
    vc = [c["overall"][k] * 100 for k in keys]

    b1 = ax1.bar(x - w, vh, w, label="雾图直接检测（下限）", color=C_HAZY, alpha=0.9)
    b2 = ax1.bar(x, vr, w, label="扩散复原后检测（本文方法）", color=C_REST, alpha=0.95)
    b3 = ax1.bar(x + w, vc, w, label="清晰图直接检测（上界）", color=C_CLEAN, alpha=0.92)
    annotate_bars(ax1, b1, fontsize=7.8, dy=0.8)
    annotate_bars(ax1, b2, fontsize=7.8, dy=0.8)
    annotate_bars(ax1, b3, fontsize=7.8, dy=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9.5)
    ax1.set_ylabel("检测精度 (%)", fontsize=10.5)
    ax1.set_ylim(0, 82)
    ax1.set_title("(a) HazyDet 测试集（2000 张）总体与分尺度检测精度", fontsize=11, pad=10)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper center", ncol=3, fontsize=8.4, frameon=True, columnspacing=1.0)

    # 右图：分车型 AP
    ckeys = ["car", "truck", "bus"]
    clabels = ["小轿车\n(car)", "货车\n(truck)", "客车\n(bus)"]
    xc = np.arange(len(ckeys))
    b1c = ax2.bar(xc - w, [h["per_class_AP"][k] * 100 for k in ckeys], w, color=C_HAZY, alpha=0.9, label="雾图直接检测")
    b2c = ax2.bar(xc, [r["per_class_AP"][k] * 100 for k in ckeys], w, color=C_REST, alpha=0.95, label="本文复原方法")
    b3c = ax2.bar(xc + w, [c["per_class_AP"][k] * 100 for k in ckeys], w, color=C_CLEAN, alpha=0.92, label="清晰图上界")
    annotate_bars(ax2, b1c, fontsize=8.2, dy=0.8)
    annotate_bars(ax2, b2c, fontsize=8.2, dy=0.8)
    annotate_bars(ax2, b3c, fontsize=8.2, dy=0.8)
    ax2.set_xticks(xc)
    ax2.set_xticklabels(clabels, fontsize=9.5)
    ax2.set_ylabel("类别 AP (%)", fontsize=10.5)
    ax2.set_ylim(0, 64)
    ax2.set_title("(b) 分车型检测精度对比", fontsize=11, pad=10)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout()
    p = OUT / "fig1_main_comparison.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    print(f"已生成 {p}")


def fig2_step_sweep() -> None:
    sw = load_json(LOGS / "sweep.json")
    if not sw:
        print("跳过 fig2：缺少 sweep.json")
        return

    steps = [d["steps"] for d in sw]
    psnrs = [d["psnr"] for d in sw]
    ms = [d["ms"] for d in sw]
    hazy_psnr = sw[0]["psnr_hazy"]

    fig, ax1 = plt.subplots(figsize=(8.2, 4.6))
    l1 = ax1.plot(steps, psnrs, marker="o", linewidth=2.2, markersize=7,
                  color=C_REST, label="复原图 PSNR (dB)")
    l0 = ax1.axhline(hazy_psnr, linestyle="--", linewidth=1.4,
                     color=C_HAZY, label=f"雾图基线 PSNR ({hazy_psnr:.2f} dB)")
    for s, pval in zip(steps, psnrs):
        weight = "bold" if s == 4 else "normal"
        if s == 20:
            ax1.text(s, pval - 0.22, f"{pval:.2f}", ha="center", va="top",
                     fontsize=8.5, fontweight=weight, color=C_REST)
        elif s == 1:
            ax1.text(s - 0.15, pval + 0.26, f"{pval:.2f}", ha="center", va="bottom",
                     fontsize=8.5, fontweight=weight, color=C_REST)
        elif s == 2:
            ax1.text(s + 0.22, pval + 0.26, f"{pval:.2f}", ha="center", va="bottom",
                     fontsize=8.5, fontweight=weight, color=C_REST)
        else:
            off = 0.26 if s != 4 else 0.36
            ax1.text(s, pval + off, f"{pval:.2f}", ha="center", va="bottom",
                     fontsize=8.5, fontweight=weight, color=C_REST)

    # 标出 4 步最优点
    idx4 = steps.index(4)
    ax1.scatter([4], [psnrs[idx4]], s=130, facecolor="none", edgecolor=C_NOTRANS,
                linewidth=2.2, zorder=5)
    ax1.annotate(
        f"推荐最优点：4 步\nPSNR={psnrs[idx4]:.2f} dB，耗时 {ms[idx4]:.0f} ms",
        xy=(4, psnrs[idx4]), xytext=(4.3, 20.75),
        arrowprops=dict(arrowstyle="->", color=C_NOTRANS, lw=1.6),
        fontsize=9, fontweight="bold", color="#B9770E",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FEF9E7", edgecolor=C_NOTRANS),
    )

    ax1.set_xlabel("DDIM 采样步数", fontsize=10.5)
    ax1.set_ylabel("复原画质 PSNR (dB)", fontsize=10.5, color=C_REST)
    ax1.tick_params(axis="y", labelcolor=C_REST)
    ax1.set_xticks(steps)
    ax1.set_ylim(17.0, 23.8)
    ax1.grid(True, linestyle="--", alpha=0.32)

    ax2 = ax1.twinx()
    l2 = ax2.plot(steps, ms, marker="s", linestyle="-.", linewidth=1.9, markersize=6,
                  color=C_NOTRANS, label="单图复原耗时 (ms)")
    for s, mv in zip(steps, ms):
        if s == 2:
            ax2.text(s + 0.55, mv - 25, f"{mv:.0f}ms", ha="left", va="top",
                     fontsize=8.2, color="#B9770E")
        elif s in (4, 8, 12, 20):
            ax2.text(s, mv + 60, f"{mv:.0f}ms", ha="center", va="bottom",
                     fontsize=8.2, color="#B9770E")
    ax2.set_ylabel("单图复原耗时 (ms)", fontsize=10.5, color="#B9770E")
    ax2.tick_params(axis="y", labelcolor="#B9770E")
    ax2.set_ylim(0, 2050)

    lines = l1 + [l0] + l2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc="lower right", fontsize=8.8, frameon=True)
    ax1.set_title("DDIM 采样步数与复原质量 / 推理延时权衡分析（20 张原分辨率验证）",
                  fontsize=11, pad=10)
    ax1.spines["top"].set_visible(False)
    ax2.spines["top"].set_visible(False)

    plt.tight_layout()
    p = OUT / "fig2_step_sweep.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    print(f"已生成 {p}")


def fig3_haze_levels() -> None:
    hl = load_json(LOGS / "haze_level_eval.json")
    if not hl:
        print("跳过 fig3：缺少 haze_level_eval.json")
        return

    keys = ["heavy", "medium", "light"]
    labels = [
        f"{hl['tiers'][k]['label']}\n(n={hl['tiers'][k]['n_images']})"
        for k in keys
    ]
    x = np.arange(len(keys))
    w = 0.25

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.7))

    # 左图：PSNR 对比
    ph = [hl["tiers"][k]["image_quality"]["psnr_hazy"] for k in keys]
    pr = [hl["tiers"][k]["image_quality"]["psnr_rest"] for k in keys]
    w2 = 0.32
    b1 = ax1.bar(x - w2 / 2, ph, w2, label="雾图 PSNR", color=C_HAZY, alpha=0.9)
    b2 = ax1.bar(x + w2 / 2, pr, w2, label="复原图 PSNR（本文）", color=C_REST, alpha=0.95)
    annotate_bars(ax1, b1, fontsize=8.8, dy=0.45)
    annotate_bars(ax1, b2, fontsize=8.8, dy=0.45)
    for i in range(len(keys)):
        diff = pr[i] - ph[i]
        ax1.text(x[i], max(ph[i], pr[i]) + 2.0, f"+{diff:.2f} dB",
                 ha="center", va="bottom", fontsize=9, fontweight="bold", color=C_GREEN)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9.8)
    ax1.set_ylabel("PSNR (dB)", fontsize=10.5)
    ax1.set_ylim(0, 33)
    ax1.set_title("(a) 不同雾浓度下的图像复原画质提升", fontsize=11, pad=10)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper left", fontsize=9)

    # 右图：检测 mAP 与 APs 对比
    mh = [hl["tiers"][k]["detection"]["hazy"]["overall"]["mAP"] * 100 for k in keys]
    mr = [hl["tiers"][k]["detection"]["restored"]["overall"]["mAP"] * 100 for k in keys]
    mc = [hl["tiers"][k]["detection"]["clean"]["overall"]["mAP"] * 100 for k in keys]
    b1m = ax2.bar(x - w, mh, w, label="雾图直接检测", color=C_HAZY, alpha=0.9)
    b2m = ax2.bar(x, mr, w, label="本文复原后检测", color=C_REST, alpha=0.95)
    b3m = ax2.bar(x + w, mc, w, label="清晰图上界", color=C_CLEAN, alpha=0.92)
    annotate_bars(ax2, b1m, fontsize=8.5, dy=0.6)
    annotate_bars(ax2, b2m, fontsize=8.5, dy=0.6)
    annotate_bars(ax2, b3m, fontsize=8.5, dy=0.6)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=9.8)
    ax2.set_ylabel("总体检测精度 mAP (%)", fontsize=10.5)
    ax2.set_ylim(0, 54)
    ax2.set_title("(b) 不同雾浓度下的目标检测精度对比", fontsize=11, pad=10)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper left", fontsize=8.8)

    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout()
    p = OUT / "fig3_haze_levels.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    print(f"已生成 {p}")


def fig4_rddts_generalization() -> None:
    rh = load_json(RUNS / "diff_eval_real_hazy.json")
    rr = load_json(RUNS / "diff_eval_real_restored.json")
    if not (rh and rr):
        print("跳过 fig4：缺少 RDDTS 评测 JSON")
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.5), gridspec_kw={"width_ratios": [1.5, 1.0]})

    keys = ["mAP", "AP50", "AP75", "APs", "APm", "APl"]
    labels = ["mAP", "AP50", "AP75", "APs", "APm", "APl"]
    x = np.arange(len(keys))
    w = 0.34
    vh = [rh["overall"][k] * 100 for k in keys]
    vr = [rr["overall"][k] * 100 for k in keys]
    b1 = ax1.bar(x - w / 2, vh, w, label="真实雾图直接检测", color=C_HAZY, alpha=0.9)
    b2 = ax1.bar(x + w / 2, vr, w, label="扩散复原后检测（本文）", color=C_REST, alpha=0.95)
    annotate_bars(ax1, b1, fontsize=8.2, dy=0.6)
    annotate_bars(ax1, b2, fontsize=8.2, dy=0.6)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9.5)
    ax1.set_ylabel("检测精度 (%)", fontsize=10.5)
    ax1.set_ylim(0, 48)
    ax1.set_title("(a) 真实雾测试集 RDDTS（200 张）总体与分尺度精度", fontsize=11, pad=10)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper left", fontsize=9)

    ckeys = ["car", "truck", "bus"]
    clabels = ["小轿车\n(car)", "货车\n(truck)", "客车\n(bus)"]
    xc = np.arange(len(ckeys))
    b1c = ax2.bar(xc - w / 2, [rh["per_class_AP"][k] * 100 for k in ckeys], w, color=C_HAZY, alpha=0.9, label="真实雾图直接检测")
    b2c = ax2.bar(xc + w / 2, [rr["per_class_AP"][k] * 100 for k in ckeys], w, color=C_REST, alpha=0.95, label="扩散复原后检测")
    annotate_bars(ax2, b1c, fontsize=8.5, dy=0.6)
    annotate_bars(ax2, b2c, fontsize=8.5, dy=0.6)
    ax2.set_xticks(xc)
    ax2.set_xticklabels(clabels, fontsize=9.5)
    ax2.set_ylabel("类别 AP (%)", fontsize=10.5)
    ax2.set_ylim(0, 40)
    ax2.set_title("(b) 真实雾集分车型检测精度", fontsize=11, pad=10)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout()
    p = OUT / "fig4_rddts_generalization.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    print(f"已生成 {p}")


def fig5_train_curve() -> None:
    hist = load_json(RUNS / "diff_256px_b64_x0" / "history.json")
    if not hist:
        print("跳过 fig5：缺少 history.json")
        return

    ep = [h["epoch"] for h in hist]
    mse = [h["losses"].get("mse", np.nan) for h in hist]
    trans = [h["losses"].get("trans", np.nan) for h in hist]
    total = [h["losses"].get("total", np.nan) for h in hist]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.3))
    ax1.plot(ep, mse, linewidth=2.0, color=C_REST, label="x0 残差扩散损失 (MSE)")
    ax1.set_xlabel("训练轮次 (Epoch)", fontsize=10)
    ax1.set_ylabel("MSE Loss", fontsize=10)
    ax1.set_title("(a) 残差扩散主分支损失收敛曲线", fontsize=11, pad=8)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(fontsize=9)

    ax2.plot(ep, trans, linewidth=2.0, color=C_NOTRANS, label="透射率预测分支损失 (L1)")
    ax2.plot(ep, total, linewidth=1.8, linestyle="--", color=C_CLEAN, label="联合总损失 (Total)")
    ax2.set_xlabel("训练轮次 (Epoch)", fontsize=10)
    ax2.set_ylabel("Loss", fontsize=10)
    ax2.set_title("(b) 透射率分支与联合总损失收敛曲线", fontsize=11, pad=8)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(fontsize=9)

    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout()
    p = OUT / "fig5_train_curve.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    print(f"已生成 {p}")


def fig6_ablation_notrans() -> None:
    r_full = load_json(RUNS / "diff_eval_restored.json")
    r_nt = load_json(RUNS / "diff_eval_notrans.json")
    if not (r_full and r_nt):
        print("跳过 fig6：尚未完成 --no-trans 消融评测")
        return

    keys = ["mAP", "AP50", "AP75", "APs", "APm", "APl"]
    labels = ["mAP", "AP50", "AP75", "APs\n(小目标)", "APm\n(中目标)", "APl\n(大目标)"]
    x = np.arange(len(keys))
    w = 0.34
    v_nt = [r_nt["overall"][k] * 100 for k in keys]
    v_full = [r_full["overall"][k] * 100 for k in keys]

    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    b1 = ax.bar(x - w / 2, v_nt, w, label="无透射率分支（w/o TransmissionNet）", color=C_NOTRANS, alpha=0.9)
    b2 = ax.bar(x + w / 2, v_full, w, label="完整模型（含透射率分支）", color=C_REST, alpha=0.95)
    annotate_bars(ax, b1, fontsize=8.5, dy=0.8)
    annotate_bars(ax, b2, fontsize=8.5, dy=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.8)
    ax.set_ylabel("检测精度 (%)", fontsize=10.5)
    ax.set_ylim(0, 74)
    ax.set_title("透射率自预测分支消融实验对比（HazyDet test，2000 张，4 步 DDIM）", fontsize=11, pad=10)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", fontsize=9.2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    p = OUT / "fig6_ablation_notrans.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    print(f"已生成 {p}")


def fig7_inference_accel() -> None:
    ba = load_json(LOGS / "bench_accel.json")
    if not ba:
        print("跳过 fig7：缺少 bench_accel.json")
        return

    rows = ba["restore_benchmarks"]
    det_ms = ba["detect_ms"]
    clear_ms = ba["clear_e2e_ms"]

    # 按直观展示顺序排列端到端耗时与 FPS
    labels = [
        "FP32\n(无半精度)",
        "AMP-FP16\n+ NHWC",
        "AMP-BF16\n(4 步雾天)",
        "AMP-FP16\n(当前雾天默认)",
        "无雾门控跳过\n(晴天端到端)",
    ]
    by_name = {r["name"]: r for r in rows}
    e2e_ms = [
        by_name["FP32 (基线对照)"]["restore_ms"] + det_ms,
        by_name["AMP-FP16 + NHWC"]["restore_ms"] + det_ms,
        by_name["AMP-BF16"]["restore_ms"] + det_ms,
        by_name["AMP-FP16 (当前默认)"]["restore_ms"] + det_ms,
        clear_ms,
    ]
    fps_vals = [1000.0 / m for m in e2e_ms]
    colors = ["#8E9AAF", C_NOTRANS, "#5DA9E9", C_REST, C_GREEN]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.5))
    x = np.arange(len(labels))
    w = 0.56

    b1 = ax1.bar(x, e2e_ms, w, color=colors, alpha=0.93)
    annotate_bars(ax1, b1, fmt="{:.1f}", fontsize=8.8, dy=8.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.8)
    ax1.set_ylabel("端到端单图耗时 (ms) ↓", fontsize=10.2)
    ax1.set_ylim(0, max(e2e_ms) * 1.18)
    ax1.set_title("(a) 不同推理配置端到端单图耗时对比（RTX 5070）", fontsize=10.8, pad=10)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    b2 = ax2.bar(x, fps_vals, w, color=colors, alpha=0.93)
    annotate_bars(ax2, b2, fmt="{:.1f}", fontsize=8.8, dy=1.0)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.8)
    ax2.set_ylabel("端到端吞吐率 (FPS) ↑", fontsize=10.2)
    ax2.set_ylim(0, max(fps_vals) * 1.18)
    ax2.set_title("(b) 不同推理配置端到端帧率对比（晴天门控提速 18.4×）", fontsize=10.8, pad=10)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout()
    p = OUT / "fig7_inference_accel.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    print(f"已生成 {p}")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig1_main_comparison()
    fig2_step_sweep()
    fig3_haze_levels()
    fig4_rddts_generalization()
    fig5_train_curve()
    fig6_ablation_notrans()
    fig7_inference_accel()


if __name__ == "__main__":
    main()
