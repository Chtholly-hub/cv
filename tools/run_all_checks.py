"""一键自检：跑完所有验证，确认代码没有被改坏。

用法：
    python tools/run_all_checks.py           # 全部（含 GPU 项）
    python tools/run_all_checks.py --fast    # 跳过耗时的 GPU 项

每项检查输出 通过/失败，最后给总表。任何一项失败即返回非零退出码，
方便接进 CI 或提交前自检。
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

_HERE = Path(__file__).resolve().parent
PROJ = _HERE.parent
PY = sys.executable

# (名称, 脚本相对路径, 额外参数, 是否耗 GPU)
# ⚠️ 注意顺序：过拟合验证会占用 GPU，批量评测冒烟也占，串行跑避免抢显存
CHECKS: list[tuple[str, str, list[str], bool]] = [
    ("数据层自检",            "det/data.py",                        [], False),
    ("核心不变量验证",        "tools/validate_core.py",             [], False),
    ("训练/推理预处理一致性", "tools/validate_preproc_consistency.py", [], False),
    ("裁剪有效性",            "tools/check_crop_validity.py",       [], False),
    ("划分结构",              "tools/list_splits.py",               [], False),
    ("扩散模型自检",          "tools/test_restore_model.py",        [], False),
    ("cfg_drop 修复验证",     "tools/test_cfg_drop_fix.py",         [], False),
    ("过拟合验证",            "tools/test_overfit.py",              ["--steps", "200"], True),
    ("批量评测脚本冒烟",      "system/eval_restore_detect.py",
     ["--mode", "hazy", "--limit", "12", "--batch-size", "4"], True),
    ("数据来源检查",          "tools/check_dataset_source.py",      [], False),
]

FAIL_PAT = ("Traceback", "SyntaxError", "❌", "FAILED", "Error:")


def run(name: str, script: str, extra: list[str], needs_gpu: bool,
        fast: bool) -> tuple[str, bool, float, str]:
    if needs_gpu and fast:
        return name, True, 0.0, "已跳过"
    p = PROJ / script
    if not p.exists():
        return name, False, 0.0, "脚本不存在"
    t0 = time.time()
    try:
        r = subprocess.run([PY, str(p), *extra], capture_output=True,
                           text=True, encoding="utf-8", errors="replace",
                           timeout=3600, cwd=str(PROJ))
    except subprocess.TimeoutExpired:
        return name, False, time.time() - t0, "超时"
    el = time.time() - t0
    out = (r.stdout or "") + (r.stderr or "")
    bad = [ln for ln in out.splitlines() if any(k in ln for k in FAIL_PAT)]
    ok = r.returncode == 0 and not bad
    tail = bad[0][:90] if bad else (out.strip().splitlines() or [""])[-1][:90]
    return name, ok, el, tail


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="跳过 GPU 项")
    args = ap.parse_args()

    print("=" * 78)
    print(f"项目自检  （{'快速模式，跳过 GPU' if args.fast else '完整模式'}）")
    print("=" * 78)

    rows = []
    for name, script, extra, gpu in CHECKS:
        print(f"\n>>> {name}  ({script})", flush=True)
        n, ok, el, tail = run(name, script, extra, gpu, args.fast)
        rows.append((n, ok, el, tail))
        print(f"    {'✅ 通过' if ok else '❌ 失败'}   {el:.1f}s   {tail}")

    print()
    print("=" * 78)
    print("总表")
    print("=" * 78)
    print(f"{'检查项':<26}{'结果':<8}{'耗时':>9}   备注")
    print("-" * 78)
    for n, ok, el, tail in rows:
        print(f"{n:<26}{'✅' if ok else '❌':<8}{el:>8.1f}s   {tail[:36]}")
    n_fail = sum(1 for _, ok, _, _ in rows if not ok)
    print("-" * 78)
    print(f"通过 {len(rows) - n_fail} / {len(rows)}")
    if n_fail:
        print(f"\n❌ 有 {n_fail} 项失败，请检查上面标 ❌ 的项")
        sys.exit(1)
    print("\n✅ 全部通过")


if __name__ == "__main__":
    main()
