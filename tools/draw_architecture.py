"""生成系统架构图（导师要的"骨架"）。

输出 dataflow 图：从数据采集到结果输出的完整链路，标注每个模块的输入/输出。
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

matplotlib.use("Agg")
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

FIG_W, FIG_H = 15.0, 13.5
fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
ax.axis("off")

# 配色：按层次区分
C_SRC = "#E3F2FD"      # 采集
C_DATA = "#FFF3E0"     # 数据层
C_CORE = "#FFCDD2"     # 算法层
C_APP = "#C8E6C9"      # 应用层
C_EDGE = "#37474F"


def box(x, y, w, h, text, color, fs=11, bold=False, edge=C_EDGE, lw=1.4, radius=1.2):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle=f"round,pad=0.4,rounding_size={radius}",
        facecolor=color, edgecolor=edge, linewidth=lw, zorder=2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, fontweight="bold" if bold else "normal", zorder=3,
            linespacing=1.6)


def arrow(x1, y1, x2, y2, label="", color="#455A64", style="-|>", lw=2.0):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style,
                                 mutation_scale=18, color=color,
                                 linewidth=lw, zorder=1))
    if label:
        ax.text((x1 + x2) / 2 + 1.5, (y1 + y2) / 2, label, fontsize=9,
                color="#37474F", ha="left", va="center", zorder=4,
                bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.2))


# ───────────────────────── 标题
ax.text(50, 97.5, "高速公路雾天图像扩散复原与拥堵检测系统 — 系统架构",
        ha="center", fontsize=16, fontweight="bold")

# ───────────────────────── 采集层
box(6, 88, 88, 6.5,
    "数据采集：无人机载高视角相机  /  高速公路路侧高点监控\n"
    "输出：雾天图像序列、视频流",
    C_SRC, fs=11)
arrow(50, 88, 50, 84.5)

# ───────────────────────── M1
box(6, 76.5, 88, 7.5,
    "M1  数据接入与预处理\n"
    "格式解析（JPG / PNG / MP4 / RTSP）　→　长边缩放至 640 + 方形填充(114)\n"
    "输出：640×640×3 归一化张量 [0,1]",
    C_DATA, fs=10.5)
arrow(50, 76.5, 50, 73)

# ───────────────────────── M2 核心
box(6, 60, 88, 12.5,
    "M2  雾天图像复原（本课题核心）\n"
    "① 透射率估计网络 → 透射率 t     ② 条件扩散去噪（残差 = 清晰 − 雾图）\n"
    "③ 少步采样（4 / 8 / 15 步可选）   ④ 雾浓度评估（无雾则跳过复原）\n"
    "输出：复原图  +  透射率图（兼作置信度）",
    C_CORE, fs=11, bold=True, lw=2.4)

# 分支箭头
arrow(50, 60, 50, 56.5)

# ───────────────────────── M3
box(6, 47, 88, 9,
    "M3  车辆检测\n"
    "Faster R-CNN（ResNet50-FPN，冻结权重，仅在清晰图上训练）\n"
    "输出：车辆边界框 + 类别（car / truck / bus）+ 置信分数",
    C_CORE, fs=10.5)

# 分成两路
arrow(30, 47, 30, 43.5)
arrow(70, 47, 70, 43.5)

# ───────────────────────── M4 / M5 并列
box(6, 33, 40, 10.5,
    "M4  置信度评估\n"
    "由透射率生成置信度图\n"
    "三级标注：观测可信 / 部分复原 / 模型推测",
    C_APP, fs=10.5)
box(54, 33, 40, 10.5,
    "M5  拥挤检测\n"
    "ROI 内车辆计数 · 车辆密度 · 空间占用率\n"
    "分级输出：畅通 / 缓行 / 拥堵",
    C_APP, fs=10.5)

arrow(30, 33, 30, 29.5)
arrow(70, 33, 70, 29.5)

# ───────────────────────── M6 / M7
box(6, 17, 40, 12.5,
    "M6  可视化界面\n"
    "· 单图 / 批量 / 视频 三种视图\n"
    "· 复原前后对比、检测框叠加\n"
    "· 置信度分区着色、指标实时显示\n"
    "· 采样步数等参数调节",
    C_APP, fs=10.5)
box(54, 17, 40, 12.5,
    "M7  结果输出\n"
    "· 导出复原图像 / 视频\n"
    "· 导出检测数据（CSV / JSON）\n"
    "· 生成密度与拥堵统计报告",
    C_APP, fs=10.5)

# ───────────────────────── 用户
arrow(26, 17, 26, 13.5)
arrow(74, 17, 74, 13.5)
box(6, 5.5, 88, 8,
    "使用者：交管/路网值班人员\n"
    "看到：复原画面 + 检测框 + 密度/拥堵分级 + 置信度提示　→　判断路况、决定是否封路或出警",
    "#ECEFF1", fs=11)

# ───────────────────────── 侧边标注：因果链
ax.text(50, 2.0,
        "因果链：雾天看不清  →  需要复原  →  复原后才能检测  →  检测后才能判断拥堵  →  判断后才能决策",
        ha="center", fontsize=10.5, style="italic", color="#37474F")

# ───────────────────────── 图例
from matplotlib.patches import Patch  # noqa: E402
ax.legend(handles=[
    Patch(fc=C_SRC, ec=C_EDGE, label="数据采集"),
    Patch(fc=C_DATA, ec=C_EDGE, label="数据层"),
    Patch(fc=C_CORE, ec=C_EDGE, label="算法层（技术内容）"),
    Patch(fc=C_APP, ec=C_EDGE, label="应用层（系统功能）"),
], loc="upper left", bbox_to_anchor=(0.005, 0.965), fontsize=10, framealpha=0.95)

out = Path(__file__).resolve().parents[1] / "w0_logs" / "system_arch.png"
plt.savefig(out, dpi=105, bbox_inches="tight", facecolor="white")
print(f"已保存 {out}")
