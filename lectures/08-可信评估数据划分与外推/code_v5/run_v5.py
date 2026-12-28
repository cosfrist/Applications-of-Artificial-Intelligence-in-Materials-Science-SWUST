# -*- coding: utf-8 -*-
"""第 8 讲 V5 安全运行入口（学生只用这一个脚本跑完整流程）。

为什么需要包装器
----------------
冻结核心 ``core/lec8_nested_cv.py``（SHA 见下）在**全新输出目录**实跑时，
只写出 ``bootstrap_macro.csv``（2000 份 replicate），却因内部 ``boot_rows``
从未填充而不会写出 ``bootstrap_summary.json`` 与 ``bootstrap_hist.svg``。
这是原核心已知的导出缺陷（第 8 讲制作中补充 01 记录）。本入口不改核心、
不改拟合/划分/重采样数字，只在核心正常结束后，从**本次真实生成**的
``bootstrap_macro.csv`` 与本次 group-Ridge OOF 独立计算摘要并绘制直方图。
详见 README.md 第 6 节。

本入口做的事
------------
1. 校验冻结核心与两份冻结数据的 SHA256；记录本包装器 SHA 供 checker 与 workflow 绑定
   （不做自引用比对，也不需要外部期望值）。
2. 在目标同卷的私有暂存目录里用 ``-X utf8`` 子进程运行冻结核心。
3. 完整模式（full）跑 random + group 两协议各 5 外层折 × 3 内层折；
   单折模式（single）只跑指定协议的一个外层折，元数据明确标注不完整。
4. 核心成功后补齐 bootstrap 摘要/直方图（仅 full）：分位与均值用与核心相同的
   NumPy 路径重算，直方图**调用核心自带的 svg_hist**（40 箱），不另写渲染器。
   写 workflow.json
   （实际命令、解释器、cwd、exit 0、输入/核心/包装器 SHA、逐输出 SHA）。
5. 一次 ``os.rename`` 原子发布到**全新**目标目录；失败或发布竞争时
   保留既有目标、清理暂存、绝不冒成功。

用法（Windows PowerShell，单行；路径整体加引号）
------------------------------------------------
    python "code_v5/run_v5.py" --output-dir "学生运行/完整01"
    python "code_v5/run_v5.py" --mode single --protocol group --outer-fold 0 --output-dir "学生运行/单折01"

退出码：0 成功；2 参数/保护/输入校验失败（不写目标）；3 执行或发布失败。
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
CORE = HERE / "core" / "lec8_nested_cv.py"
DATA = HERE / "core" / "data" / "nomad_snapshot.csv"
ELEM = HERE / "core" / "data" / "element_properties.csv"
DEMO = HERE / "outputs" / "demo_run"

VERSION = "1.0.1"
CORE_SHA = "bf9da938176b8a773ce69105feba7edb89a5eedc47b413d4bf2eb920c997911d"
DATA_SHA = "166edc1597faa6aa2bd4d4f7011a07e7a406cd61d41aad2a7e60e59bf152cfb3"
ELEM_SHA = "35d43a8c7f3263364a893b0ebbb50da6f31a5514a8d658d3fec1a4d7413fe3ce"

SEED_OUTER_RANDOM = 2029
SEED_OUTER_GROUP = 2030
SEED_INNER_BASE = 2031
SEED_BOOTSTRAP = 2032
LAMBDA_GRID = [0.0001, 0.001, 0.01, 0.1, 1.0, 10.0]

# 冻结核心在全新目录能写出的文件（full）
CORE_FULL = [
    "bootstrap_macro.csv",
    "data_card.json",
    "distance_error.svg",
    "fold_manifest.csv",
    "fold_metrics.csv",
    "fold_models.json",
    "formula_mae_group_ridge.svg",
    "formula_metrics.csv",
    "inner_cv_scores.csv",
    "inner_fold_manifest.csv",
    "oof_predictions.csv",
    "oof_scatter_group_mean.svg",
    "oof_scatter_group_ridge.svg",
    "oof_scatter_random_mean.svg",
    "oof_scatter_random_ridge.svg",
    "protocol_comparison.csv",
    "run_log.txt",
    "versions.json",
]
# 本入口补写的文件（full）
WRAP_FULL = ["bootstrap_summary.json", "bootstrap_hist.svg"]
# 单折模式的核心输出（按协议不同：random 没有 group 专用图）
CORE_SINGLE = {
    "random": [
        "data_card.json",
        "fold_manifest.csv",
        "fold_metrics.csv",
        "fold_models.json",
        "formula_metrics.csv",
        "inner_cv_scores.csv",
        "inner_fold_manifest.csv",
        "oof_predictions.csv",
        "oof_scatter_random_mean.svg",
        "oof_scatter_random_ridge.svg",
        "protocol_comparison.csv",
        "run_log.txt",
        "versions.json",
    ],
    "group": [
        "data_card.json",
        "distance_error.svg",
        "fold_manifest.csv",
        "fold_metrics.csv",
        "fold_models.json",
        "formula_mae_group_ridge.svg",
        "formula_metrics.csv",
        "inner_cv_scores.csv",
        "inner_fold_manifest.csv",
        "oof_predictions.csv",
        "oof_scatter_group_mean.svg",
        "oof_scatter_group_ridge.svg",
        "protocol_comparison.csv",
        "run_log.txt",
        "versions.json",
    ],
}
# 单折外层评价条数（random 76 × 2 模型；group 95 × 2）
EVAL_N = {"random": [76, 76, 76, 76, 75], "group": [95, 76, 37, 68, 103]}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def die(code: int, msg: str) -> "None":
    print(f"[run_v5] {msg}", file=sys.stderr)
    raise SystemExit(code)


def _norm(path: Path) -> str:
    try:
        p = path.resolve(strict=False)
    except OSError:
        p = path.absolute()
    return os.path.normcase(str(p))


def within(child: Path, parent: Path) -> bool:
    """大小写无关的包含判断（Windows 别名也拦）。"""
    c, p = _norm(child), _norm(parent)
    return c == p or c.startswith(p + os.sep)


def guard_target(target: Path) -> None:
    """目标必须是全新路径，且不得落在代码/数据/随包示例/原核心目录内。"""
    if os.path.lexists(target):
        die(2, f"目标已存在（空目录/文件都不覆盖）：{target}")
    if target.parent == target:
        die(2, f"拒绝把磁盘根目录当作输出：{target}")
    protected = [HERE, CORE.parent, DATA.parent, DEMO]
    old_code = HERE.parent / "code"
    if old_code.exists():
        protected.append(old_code)
    for root in protected:
        if within(target, root):
            die(2, f"目标位于受保护目录内，拒绝写入：{root}")
    # 也不允许把代码/数据目录的祖先当作输出（例如把整个课件目录当目标）
    for root in protected:
        if within(root, target):
            die(2, f"目标包含受保护的代码/数据目录，拒绝写入：{target}")


def check_inputs() -> dict:
    for p in (CORE, DATA, ELEM):
        if not p.is_file():
            die(2, f"缺少必需文件：{p}")
    got = {"core": sha256(CORE), "data": sha256(DATA), "elements": sha256(ELEM)}
    if got["core"] != CORE_SHA:
        die(2, f"冻结核心 SHA 不符：{got['core']}（应为 {CORE_SHA}）")
    if got["data"] != DATA_SHA:
        die(2, f"冻结快照 SHA 不符：{got['data']}（应为 {DATA_SHA}）")
    if got["elements"] != ELEM_SHA:
        die(2, f"元素表 SHA 不符：{got['elements']}（应为 {ELEM_SHA}）")
    got["wrapper"] = sha256(Path(__file__).resolve())
    got["bytes"] = {k: (CORE if k == "core" else DATA if k == "data" else ELEM).stat().st_size
                    for k in ("core", "data", "elements")}
    return got


def read_csv(path: Path) -> list:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def fnum(text: str, tag: str) -> float:
    try:
        v = float(text)
    except Exception:
        die(3, f"{tag} 不是合法数字：{text!r}")
    if not math.isfinite(v):
        die(3, f"{tag} 不是有限数：{text!r}")
    return v


def _load_core_module():
    """导入冻结核心，只为复用其自带的 svg_hist 渲染器（导入不执行主流程）。"""
    import importlib.util
    spec = importlib.util.spec_from_file_location("lec8_core_render", CORE)
    if spec is None or spec.loader is None:
        die(3, f"无法为渲染直方图加载冻结核心：{CORE}")
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except Exception as exc:  # noqa: BLE001 - 统一按执行失败处理
        die(3, f"导入冻结核心失败（无法复用 svg_hist）：{exc}")
    return mod


def write_bootstrap(out: Path) -> dict:
    """从本次 bootstrap_macro.csv 与本次 OOF 独立生成摘要与直方图。

    数值口径与冻结核心一致：均值/分位都用 NumPy（``np.mean``、
    ``np.percentile(..., method='linear')``），直方图直接调用核心的 ``svg_hist``，
    因此与核心「若正常导出」应得到的文件逐字节一致；不含任何旧运行的缓存。
    """
    import numpy as np

    boot_path = out / "bootstrap_macro.csv"
    oof_path = out / "oof_predictions.csv"
    if not boot_path.is_file() or not oof_path.is_file():
        die(3, "核心未写出 bootstrap_macro.csv 或 oof_predictions.csv，无法补写摘要")
    rows = read_csv(boot_path)
    if len(rows) != 2000:
        die(3, f"bootstrap_macro.csv 行数 {len(rows)} != 2000")
    values, seen = [], set()
    for r in rows:
        b = r.get("b", "").strip()
        if not b.isdigit() or int(b) in seen:
            die(3, f"bootstrap_macro.csv 的 b 列非法或重复：{b!r}")
        seen.add(int(b))
        values.append(fnum(r.get("macro_formula_mae", ""), "bootstrap_macro.macro_formula_mae"))
    if sorted(seen) != list(range(2000)):
        die(3, "bootstrap_macro.csv 的 b 不是 0..1999 的完整集合")

    # 本次 group-Ridge OOF 的 14 个 formula MAE（与核心 formula_mae 同口径：按式排序、np.mean）
    by_formula = {}
    for r in read_csv(oof_path):
        if r.get("protocol") != "group" or r.get("model") != "ridge":
            continue
        f = r.get("formula", "")
        y = fnum(r.get("y", ""), "oof.y")
        yh = fnum(r.get("yhat", ""), "oof.yhat")
        by_formula.setdefault(f, []).append(abs(y - yh))
    if len(by_formula) != 14:
        die(3, f"group-Ridge OOF 的 formula 数 {len(by_formula)} != 14")
    maes = np.array([float(np.mean(by_formula[f])) for f in sorted(by_formula)], dtype=float)
    observed = float(np.mean(maes))

    vals = np.array(values, dtype=float)
    lo, hi = np.percentile(vals, [2.5, 97.5], method="linear")
    summary = {
        "protocol": "group",
        "model": "ridge",
        "unit": "formula",
        "n_units": 14,
        "B": 2000,
        "seed": SEED_BOOTSTRAP,
        "percentile_method": "numpy linear",
        "observed_macro_formula_mae": observed,
        "boot_mean": float(vals.mean()),
        "ci_low_2.5": float(lo),
        "ci_high_97.5": float(hi),
        "note": "固定 OOF 误差表的成分重采样示例区间；未重训/未重调参，不保证总体 95% 覆盖",
        "export": {
            "by": "code_v5/run_v5.py",
            "reason": "冻结核心在全新目录不写 summary/hist（已知导出缺陷，见 README 第 6 节）",
            "source": "本次 bootstrap_macro.csv + 本次 group-Ridge OOF",
            "hist": "core.svg_hist（冻结核心自带渲染器），40 个等宽箱",
        },
    }
    core = _load_core_module()
    try:
        (out / "bootstrap_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        core.svg_hist(out / "bootstrap_hist.svg", [float(v) for v in vals],
                      float(lo), float(hi), observed,
                      "固定 OOF 误差的成分重采样：macro-formula MAE 的示例区间")
    except OSError as exc:
        die(3, f"写 bootstrap 摘要/直方图失败（{exc}）；目标未发布，源目录未被修改")
    return summary


def collect_outputs(out: Path, names: list) -> dict:
    got = {}
    for name in names:
        p = out / name
        if not p.is_file():
            die(3, f"核心未生成预期输出：{name}")
        got[name] = {"bytes": p.stat().st_size, "sha256": sha256(p)}
    return got


def run_core(stage_out: Path, protocol: str, outer_fold, no_bootstrap: bool) -> tuple:
    cmd = [sys.executable, "-X", "utf8", str(CORE),
           "--data", str(DATA), "--output-dir", str(stage_out),
           "--protocol", protocol]
    if outer_fold is not None:
        cmd += ["--outer-fold", str(outer_fold)]
    if no_bootstrap:
        cmd += ["--no-bootstrap"]
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=str(HERE), env=env, capture_output=True,
                          text=True, encoding="utf-8", errors="replace")
    elapsed = time.time() - t0
    tail = "\n".join((proc.stdout or "").strip().splitlines()[-20:])
    if proc.returncode != 0:
        tail += "\n" + "\n".join((proc.stderr or "").strip().splitlines()[-20:])
        die(3, f"核心运行失败（exit {proc.returncode}）：\n{tail}")
    return cmd, elapsed, tail


def main() -> int:
    ap = argparse.ArgumentParser(description="第 8 讲 V5 安全运行入口")
    ap.add_argument("--output-dir", required=True, help="全新输出目录（必须不存在）")
    ap.add_argument("--mode", choices=["full", "single"], default="full")
    ap.add_argument("--protocol", choices=["all", "random", "group"], default=None)
    ap.add_argument("--outer-fold", type=int, default=None)
    args = ap.parse_args()

    mode = args.mode
    if mode == "full":
        if args.protocol not in (None, "all"):
            die(2, "full 模式固定跑 random + group 两协议，不接受 --protocol 单选")
        if args.outer_fold is not None:
            die(2, "full 模式不接受 --outer-fold；单折请用 --mode single")
        protocol = "all"
        outer_fold = None
    else:
        if args.protocol not in ("random", "group"):
            die(2, "single 模式必须显式指定 --protocol random 或 group（不接受 all）")
        if args.outer_fold is None:
            die(2, "single 模式必须指定 --outer-fold 0—4")
        if args.outer_fold not in range(5):
            die(2, f"--outer-fold 必须在 0—4：{args.outer_fold}")
        protocol = args.protocol
        outer_fold = args.outer_fold

    target = Path(args.output_dir).expanduser()
    if not target.is_absolute():
        target = (Path.cwd() / target)
    target = target.resolve()
    guard_target(target)
    inputs = check_inputs()

    # 暂存目录放在目标所在卷的最近已存在祖先下，保证 rename 同卷
    probe = target.parent
    while not probe.exists():
        probe = probe.parent
    stage = Path(tempfile.mkdtemp(prefix=f".run_v5_{uuid.uuid4().hex[:8]}_", dir=str(probe)))
    stage_out = stage / "out"
    stage_out.mkdir()
    t0 = time.time()
    try:
        cmd, core_elapsed, tail = run_core(
            stage_out, protocol, outer_fold, no_bootstrap=(mode == "single"))

        if mode == "full":
            got = collect_outputs(stage_out, CORE_FULL)
            summary = write_bootstrap(stage_out)
            got.update(collect_outputs(stage_out, WRAP_FULL))
            expected = CORE_FULL + WRAP_FULL
            oof_rows = sum(1 for _ in read_csv(stage_out / "oof_predictions.csv"))
            coverage = {"n_records": 379, "n_formula": 14, "oof_rows": oof_rows,
                        "complete_oof": oof_rows == 1516,
                        "protocols": ["random", "group"]}
            boot_meta = {"status": "wrapper_export", "source": "bootstrap_macro.csv",
                         "B": 2000, "seed": SEED_BOOTSTRAP,
                         "percentile_method": "numpy linear",
                         "hist": {"renderer": "core.svg_hist", "bins": 40},
                         "observed_macro_formula_mae": summary["observed_macro_formula_mae"],
                         "ci_low_2.5": summary["ci_low_2.5"],
                         "ci_high_97.5": summary["ci_high_97.5"]}
        else:
            names = CORE_SINGLE[protocol]
            expected = names
            actual = sorted(p.name for p in stage_out.iterdir())
            if actual != sorted(names):
                die(3, f"single 输出集合与协议模板不符：多 {sorted(set(actual) - set(names))}；"
                       f"缺 {sorted(set(names) - set(actual))}")
            got = collect_outputs(stage_out, names)
            oof = read_csv(stage_out / "oof_predictions.csv")
            want_rows = 2 * EVAL_N[protocol][outer_fold]
            if len(oof) != want_rows:
                die(3, f"{protocol} 外层折 {outer_fold} 的 OOF 行数 {len(oof)} != {want_rows}")
            coverage = {"n_records": 379, "n_formula": 14, "oof_rows": len(oof),
                        "complete_oof": False,
                        "protocols": [protocol], "outer_fold": outer_fold,
                        "expected_oof_rows": want_rows,
                        "note": "single 模式只含一个外层评价折，不是完整 OOF；不得混入 full 目录"}
            boot_meta = {"status": "not_applicable",
                         "note": "single 模式不生成 full-bootstrap 摘要或直方图"}

        outputs = collect_outputs(stage_out, expected)
        workflow = {
            "schema": "lec8-v5-workflow/1",
            "lecture": 8,
            "title": "可信评估、数据划分与外推",
            "entry": "code_v5/run_v5.py",
            "entry_version": VERSION,
            "mode": mode,
            "protocol": protocol,
            "outer_fold": outer_fold,
            "inner_folds": 3,
            "seeds": {"outer_random": SEED_OUTER_RANDOM, "outer_group": SEED_OUTER_GROUP,
                      "inner_base": SEED_INNER_BASE, "bootstrap": SEED_BOOTSTRAP},
            "lambda_grid": LAMBDA_GRID,
            "invocation": {
                "argv": sys.argv,
                "orig_argv": getattr(sys, "orig_argv", []),
                "command": subprocess.list2cmdline(getattr(sys, "orig_argv", sys.argv)),
                "cwd": str(Path.cwd()),
                "utf8_mode": int(getattr(sys.flags, "utf8_mode", 0)),
                "python": sys.version.split()[0],
                "platform": platform.platform(),
            },
            "exit_code": 0,
            "elapsed_s": round(time.time() - t0, 3),
            "core_elapsed_s": round(core_elapsed, 3),
            "inputs": {
                "snapshot": {"path": "code_v5/core/data/nomad_snapshot.csv",
                             "bytes": inputs["bytes"]["data"], "sha256": inputs["data"]},
                "elements": {"path": "code_v5/core/data/element_properties.csv",
                             "bytes": inputs["bytes"]["elements"], "sha256": inputs["elements"]},
            },
            "code": {
                "core": {"path": "code_v5/core/lec8_nested_cv.py",
                         "bytes": inputs["bytes"]["core"], "sha256": inputs["core"]},
                "wrapper": {"path": "code_v5/run_v5.py", "sha256": inputs["wrapper"]},
            },
            "coverage": coverage,
            "bootstrap": boot_meta,
            "outputs": outputs,
            "core_stdout_tail": tail.splitlines()[-6:],
            "notes": [
                "外层折只叫“外层评价折”；379 条在第 6 讲已展示，本讲没有新增封存测试集。",
                "full 模式的 4 行指标来自 5 个不同训练集的 OOF 预测，不是一个全数据模型。",
                "bootstrap 摘要由本入口从本次 bootstrap_macro.csv 与本次 group-Ridge OOF 计算；"
                "直方图调用核心自带 svg_hist；冻结核心不写 summary/hist（已知导出缺陷）。",
            ],
        }
        # workflow.json 不自引用：outputs 只列科学/图/日志文件，workflow 自身由检查器单独核对。
        (stage_out / "workflow.json").write_text(
            json.dumps(workflow, ensure_ascii=False, indent=2), encoding="utf-8")

        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.rename(stage_out, target)
        except FileExistsError:
            die(2, f"发布时目标被并发创建，已保留既有目标：{target}")
        except OSError as exc:
            die(3, f"原子发布失败（{exc}）；既有目标未被修改：{target}")
        print(f"[run_v5] ok mode={mode} protocol={protocol} outer_fold={outer_fold} -> {target}")
        print(f"[run_v5] files={len(expected) + 1} elapsed={workflow['elapsed_s']}s")
        return 0
    finally:
        shutil.rmtree(stage, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
