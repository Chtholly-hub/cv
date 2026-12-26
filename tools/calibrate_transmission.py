"""优化 2：透射率置信度后处理校准（不重训模型）。

背景：
  此前检查发现，透射率自预测分支在极浓雾区（t_gt < 0.2）的预测均值约 0.23，
  动态范围略被压缩、偏乐观，导致部分高风险浓雾区未能触发红色置信度预警。

做法（严格防泄漏）：
  1. 首先在 train 前 50 张带深度真值的图像上校验物理反演真值
     t_phys = dot(I - A, J - A) / ||J - A||^2（在 ||J - A|| > 0.20 良态像素上，A=0.785）
     与官方深度真值 t_gt = exp(-beta * d) 的一致性。
  2. 在完全未参与训练的 HazyDet val（1000 张）上：
     - 前 500 张拟合严格单调的保序回归（PAVA）分段线性校准曲线（32 个分位节点）；
     - 后 500 张独立验证校准前后的全局 MAE、极浓雾区（t < 0.2 / t < 0.3）偏差
       以及浓雾预警（t < 0.3）的 Recall / Precision / F1。
  3. 若在独立验证集上确实显著改善，保存校准表至 w0_logs/trans_calib.json
     （仅用于置信度显示图与预警，不改动送入 UNet 条件的原始 t̂）。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

_HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_HERE))

from data.hazydet import HazyDetPairs  # noqa: E402
from system.pipeline import DehazeDetectPipeline, default_ckpts  # noqa: E402

A_CONST = 0.785


def physical_t_from_pair(hazy: np.ndarray, clean: np.ndarray,
                         A: float = A_CONST, min_norm: float = 0.22):
    """由清晰/雾图配对在良态像素 ||J - A|| >= min_norm 上反算物理透射率。"""
    dh = hazy - A
    dc = clean - A
    denom = np.sum(dc * dc, axis=-1)
    valid = denom >= (min_norm ** 2)
    t_est = np.zeros_like(denom, dtype=np.float32)
    t_est[valid] = np.clip(np.sum(dh[valid] * dc[valid], axis=-1) / denom[valid], 0.0, 1.0)
    return t_est, valid


def pava_isotonic(y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Pool Adjacent Violators Algorithm（纯 NumPy 加权单调非减保序回归）。"""
    vals = y.astype(np.float64).tolist()
    wts = w.astype(np.float64).tolist()
    lens = [1] * len(vals)
    i = 0
    while i < len(vals) - 1:
        if vals[i] > vals[i + 1]:
            nw = wts[i] + wts[i + 1]
            vals[i] = (vals[i] * wts[i] + vals[i + 1] * wts[i + 1]) / max(nw, 1e-12)
            wts[i] = nw
            lens[i] += lens[i + 1]
            del vals[i + 1], wts[i + 1], lens[i + 1]
            if i > 0:
                i -= 1
        else:
            i += 1
    out = []
    for v, ln in zip(vals, lens):
        out.extend([v] * ln)
    return np.asarray(out, dtype=np.float64)


def fit_calibrator(pred: np.ndarray, target: np.ndarray, n_bins: int = 32) -> tuple[np.ndarray, np.ndarray]:
    """用分位分箱 + PAVA 拟合严格单调校准曲线 (xp, yp)。"""
    qs = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.quantile(pred, qs)
    edges = np.unique(edges)
    xs, ys, ws = [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (pred >= a) & (pred <= b) if b == edges[-1] else (pred >= a) & (pred < b)
        if m.sum() < 10:
            continue
        xs.append(float(pred[m].mean()))
        ys.append(float(target[m].mean()))
        ws.append(float(m.sum()))
    xs = np.asarray(xs, dtype=np.float64)
    ys_iso = pava_isotonic(np.asarray(ys, dtype=np.float64), np.asarray(ws, dtype=np.float64))
    # 端点锚定到 [0, 1]
    xp = np.concatenate([[0.0], xs, [1.0]])
    yp = np.concatenate([[0.0], np.clip(ys_iso, 0.0, 1.0), [1.0]])
    # 保证 xp 严格递增
    xp, idx = np.unique(xp, return_index=True)
    yp = yp[idx]
    return xp, yp


def apply_calib(pred: np.ndarray, xp: np.ndarray, yp: np.ndarray) -> np.ndarray:
    return np.interp(np.clip(pred, 0.0, 1.0), xp, yp).astype(np.float32)


def eval_metrics(pred: np.ndarray, gt: np.ndarray, alert_thr: float = 0.30) -> dict:
    err = pred - gt
    mae = float(np.abs(err).mean())
    rmse = float(np.sqrt((err ** 2).mean()))

    m20 = gt < 0.20
    m30 = gt < alert_thr
    dense20_mean_pred = float(pred[m20].mean()) if m20.any() else float("nan")
    dense20_mean_gt = float(gt[m20].mean()) if m20.any() else float("nan")
    dense20_mae = float(np.abs(err[m20]).mean()) if m20.any() else float("nan")
    dense30_mae = float(np.abs(err[m30]).mean()) if m30.any() else float("nan")

    # 浓雾预警二分类指标（预测 < 0.30 报警 vs 真实 < 0.30）
    p_pos = pred < alert_thr
    g_pos = gt < alert_thr
    tp = int((p_pos & g_pos).sum())
    fp = int((p_pos & ~g_pos).sum())
    fn = int((~p_pos & g_pos).sum())
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)

    # 10 桶校准误差（ECE）
    bins = np.linspace(0.0, 1.0, 11)
    bin_rows = []
    ece = 0.0
    for a, b in zip(bins[:-1], bins[1:]):
        m = (pred >= a) & (pred <= b if b == 1.0 else pred < b)
        if m.sum() == 0:
            continue
        mp = float(pred[m].mean())
        mg = float(gt[m].mean())
        w = float(m.mean())
        ece += w * abs(mp - mg)
        bin_rows.append({"bin": [round(float(a), 2), round(float(b), 2)],
                         "pred_mean": round(mp, 4), "gt_mean": round(mg, 4),
                         "frac": round(w, 4)})

    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "ece": round(float(ece), 4),
        "dense20_gt_mean": round(dense20_mean_gt, 4),
        "dense20_pred_mean": round(dense20_mean_pred, 4),
        "dense20_bias": round(dense20_mean_pred - dense20_mean_gt, 4),
        "dense20_mae": round(dense20_mae, 4),
        "dense30_mae": round(dense30_mae, 4),
        "alert_precision": round(float(prec), 4),
        "alert_recall": round(float(rec), 4),
        "alert_f1": round(float(f1), 4),
        "reliability_bins": bin_rows,
    }


def main() -> None:
    deh, det = default_ckpts()
    pipe = DehazeDetectPipeline(dehaze_ckpt=deh, det_ckpt=det, steps=4, device="cuda")

    # 1. 在 train 前 50 张核验物理反演 t_phys 与官方深度 t_gt 的一致性
    beta_map = json.loads((_HERE / "runs" / "beta_estimate.json").read_text(encoding="utf-8"))
    ds_tr = HazyDetPairs("train", load_clean=True, load_depth=True)
    diffs = []
    for i in range(50):
        s = ds_tr[i]
        stem = Path(s["meta"]["file_name"]).stem
        if stem not in beta_map or s["depth"] is None:
            continue
        nh, nw = (int(v) for v in s["meta"]["new_shape"])
        h = s["hazy"][:, :nh, :nw].permute(1, 2, 0).numpy()
        c = s["clean"][:, :nh, :nw].permute(1, 2, 0).numpy()
        d = s["depth"][0, :nh, :nw].numpy()
        t_gt = np.exp(-float(beta_map[stem]["beta"]) * d).clip(0.0, 1.0)
        t_ph, valid = physical_t_from_pair(h, c, A=beta_map[stem]["A"])
        if valid.sum() > 100:
            diffs.append(float(np.abs(t_ph[valid] - t_gt[valid]).mean()))
    print(f"[物理核验] 50 张 train 图上 t_phys vs 深度 t_gt 平均绝对误差: {np.mean(diffs):.4f}", flush=True)

    # 2. 在 1000 张完全未见的 val 图上采样像素对（前 500 拟合，后 500 独立测试）
    ds_val = HazyDetPairs("val", load_clean=True, load_depth=False)
    n_val = len(ds_val)
    split_idx = n_val // 2
    rng = np.random.default_rng(42)

    fit_p, fit_g = [], []
    eval_p, eval_g = [], []

    print(f"正在 HazyDet val（{n_val} 张：前 {split_idx} 拟合 / 后 {n_val - split_idx} 独立验证）上评估透射率分支…", flush=True)
    for i in range(n_val):
        s = ds_val[i]
        nh, nw = (int(v) for v in s["meta"]["new_shape"])
        t_hat = pipe.estimate_transmission(s["hazy"])[0, :nh, :nw].float().cpu().numpy()
        h = s["hazy"][:, :nh, :nw].permute(1, 2, 0).numpy()
        c = s["clean"][:, :nh, :nw].permute(1, 2, 0).numpy()
        t_ph, valid = physical_t_from_pair(h, c, A=A_CONST)
        idx = np.flatnonzero(valid)
        if idx.size < 200:
            continue
        # 每张图均匀抽 1500 个良态像素，兼顾内存与全分布覆盖
        take = rng.choice(idx, size=min(1500, idx.size), replace=False)
        pv = t_hat.ravel()[take]
        gv = t_ph.ravel()[take]
        if i < split_idx:
            fit_p.append(pv)
            fit_g.append(gv)
        else:
            eval_p.append(pv)
            eval_g.append(gv)

    fit_p = np.concatenate(fit_p)
    fit_g = np.concatenate(fit_g)
    eval_p = np.concatenate(eval_p)
    eval_g = np.concatenate(eval_g)

    xp, yp = fit_calibrator(fit_p, fit_g, n_bins=32)
    eval_p_cal = apply_calib(eval_p, xp, yp)

    m_before = eval_metrics(eval_p, eval_g)
    m_after = eval_metrics(eval_p_cal, eval_g)

    print("\n=== 透射率置信度校准独立验证对比（val 后 500 张，{:,} 良态像素）===".format(len(eval_p)))
    print(f"{'指标':<24}{'校准前':>12}{'校准后':>12}{'变化':>12}")
    print("-" * 62)
    for k, lbl in [
        ("mae", "全局 MAE↓"),
        ("rmse", "全局 RMSE↓"),
        ("ece", "校准误差 ECE↓"),
        ("dense20_pred_mean", "极浓雾(t<0.2)预测均值"),
        ("dense20_bias", "极浓雾(t<0.2)乐观偏差↓"),
        ("dense20_mae", "极浓雾(t<0.2) MAE↓"),
        ("dense30_mae", "浓雾(t<0.3) MAE↓"),
        ("alert_precision", "浓雾预警 Precision↑"),
        ("alert_recall", "浓雾预警 Recall↑"),
        ("alert_f1", "浓雾预警 F1↑"),
    ]:
        vb, va = m_before[k], m_after[k]
        print(f"{lbl:<24}{vb:>12.4f}{va:>12.4f}{va - vb:>+12.4f}")

    out = {
        "n_fit_images": split_idx,
        "n_eval_images": n_val - split_idx,
        "n_eval_pixels": int(len(eval_p)),
        "train_phys_vs_depth_mae": round(float(np.mean(diffs)), 4),
        "before": m_before,
        "after": m_after,
        "lut_xp": [round(float(v), 5) for v in xp],
        "lut_yp": [round(float(v), 5) for v in yp],
    }
    out_path = _HERE / "w0_logs" / "trans_calib.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n校准参数与对照结果已保存：{out_path}")


if __name__ == "__main__":
    main()
