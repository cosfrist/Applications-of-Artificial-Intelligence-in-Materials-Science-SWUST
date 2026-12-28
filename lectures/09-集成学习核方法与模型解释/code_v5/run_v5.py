# -*- coding: utf-8 -*-
"""第 9 讲 V5 安全运行入口（学生只用这一个脚本跑 full / single / development）。

- 冻结核心 ``core/lec9_models.py``、冻结独立检查器 ``core/student_check.py`` 原字节不改；
- 目标必须是**不存在**的新目录；不写 data/core/课前 outputs，不覆盖输入；
- 在**目标父目录**建私有暂存目录，成功后一次 ``os.rename`` 发布（同目录必然同卷）；
- 任何写入/建目录/调用/收集/发布 OSError → exit 3；参数、保护、输入错误 → exit 2。

workflow.json 记录：模式与协议、四组种子与规则、两输入 SHA、四个代码 SHA
（核心 / 独立检查器 / 本入口 / 检查入口）、覆盖率、逐输出 SHA、真实起止时间与退出码。
本文件是运行记录，不是验收结论。

用法（包根，路径整体加引号）：
  python "code_v5/run_v5.py" --mode full --output-dir "学生运行/完整01"
  python "code_v5/run_v5.py" --mode single --protocol group --outer-fold 0 --output-dir "学生运行/单折01"
  python "code_v5/run_v5.py" --mode development --output-dir "学生运行/开发01"
"""
from __future__ import annotations

import argparse
import csv
import datetime as _dt
import hashlib
import json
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
CORE = HERE / "core" / "lec9_models.py"
CHECKER = HERE / "core" / "student_check.py"
CHECK_ENTRY = HERE / "check_v5.py"
DATA = HERE / "core" / "data" / "nomad_snapshot.csv"
ELEM = HERE / "core" / "data" / "element_properties.csv"
DEMO = HERE / "outputs"

VERSION = "1.0.1"
CORE_SHA = "f0c0714d2471cf4f81c67d3b0c8831cbb5521c1a646698c254efc4f608c86f3d"
CHECK_SHA = "ef549bdedd71b392a3c964a51a06f397594cefe950eaab8347b6226984378d0d"
DATA_SHA = "166edc1597faa6aa2bd4d4f7011a07e7a406cd61d41aad2a7e60e59bf152cfb3"
ELEM_SHA = "35d43a8c7f3263364a893b0ebbb50da6f31a5514a8d658d3fec1a4d7413fe3ce"

SEEDS = {
    "outer_random": 2029,
    "outer_group": 2030,
    "inner_base": 2031,
    "cart": 9040,
    "refit": 9041,
    "permutation": 9042,
    "development": 9043,
}
SEED_RULES = {
    "outer_random": "np.random.default_rng(2029).permutation(379) 后 array_split(·,5)",
    "outer_group": "14 个 formula 排序后按 default_rng(2030).permutation(14) 分 5 折",
    "inner_base": "外层折 k 的内层用 default_rng(2031+k)，3 折",
    "cart": "内层 8 组 RF 候选：SeedSequence([9040, protocol_index, outer, inner, tree])",
    "refit": "外层全训练重 fit：SeedSequence([9041, protocol_index, outer, 3, tree])",
    "permutation": "置换重要性：SeedSequence([9042, feature_index, repeat])",
    "development": "开发解释模型：SeedSequence([9043, 1, 0, 0, tree])",
}

EVAL_N = {"random": [76, 76, 76, 76, 75], "group": [95, 76, 37, 68, 103]}

AUDIT = ["rf_audit/README.txt", "rf_audit/bootstrap_members.csv.gz",
         "rf_audit/entry_index.csv", "rf_audit/trees.jsonl.gz"]

FULL_FILES = [
    "data_card.json", "development_manifest.csv", "development_model.json",
    "feature_correlation.csv", "fold_manifest.csv", "fold_metrics.csv", "fold_models.json",
    "formula_metrics.csv", "inner_cv_scores.csv", "inner_fold_manifest.csv",
    "oof_group_rf.svg", "oof_predictions.csv", "pdp.csv", "pdp_mean_Z.svg",
    "permutation_importance.csv", "permutation_importance.svg", "permutation_summary.json",
    "protocol_comparison.csv", "protocol_macro.svg", "protocol_mae.svg",
    "run_log.txt", "support_meanZ_varZ.svg", "versions.json",
]
SINGLE_FILES = [
    "data_card.json", "fold_manifest.csv", "fold_metrics.csv", "fold_models.json",
    "formula_metrics.csv", "inner_cv_scores.csv", "inner_fold_manifest.csv",
    "oof_predictions.csv", "protocol_comparison.csv", "run_log.txt", "versions.json",
]
DEV_FILES = [
    "data_card.json", "development_manifest.csv", "development_model.json",
    "feature_correlation.csv", "pdp.csv", "pdp_mean_Z.svg",
    "permutation_importance.csv", "permutation_importance.svg", "permutation_summary.json",
    "run_log.txt", "support_meanZ_varZ.svg", "versions.json",
]
MODE_FILES = {"full": FULL_FILES, "single": SINGLE_FILES, "development": DEV_FILES}


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


SYMBOLS = {"ŷ": "yhat", "→": "->", "←": "<-", "≥": ">=", "≤": "<=",
           "×": "x", "…": "...", "\u2011": "-", "\u2013": "-", "\u2014": "-"}


def _console(text) -> str:
    text = str(text)
    for k, v in SYMBOLS.items():
        text = text.replace(k, v)
    enc = getattr(sys.stderr, "encoding", None) or "utf-8"
    try:
        text.encode(enc)
        return text
    except (UnicodeEncodeError, LookupError):
        return text.encode(enc, "replace").decode(enc, "replace")


def _say(text, err=False) -> None:
    print(_console(text), file=sys.stderr if err else sys.stdout)


def _norm(p: Path) -> str:
    try:
        q = p.resolve(strict=False)
    except OSError:
        q = p.absolute()
    return os.path.normcase(str(q))


def die(code: int, msg: str) -> "None":
    _say(f"[run_v5] {msg}", err=True)
    raise SystemExit(code)


def covered(child: Path, parent: Path) -> bool:
    c, p = _norm(child), _norm(parent)
    return c == p or c.startswith(p + os.sep)


def guard_target(target: Path) -> None:
    if os.path.lexists(target):
        die(2, f"目标已存在（空目录/文件都不覆盖）：{target}")
    if target.parent == target:
        die(2, f"拒绝把磁盘根目录当作输出：{target}")
    protected = [HERE, CORE.parent, DATA.parent, DEMO]
    old_code = HERE.parent / "code"
    if old_code.exists():
        protected.append(old_code)
    for root in protected:
        if covered(target, root):
            die(2, f"目标位于受保护目录内，拒绝写入：{root}")
        if covered(root, target):
            die(2, f"目标包含受保护的代码/数据目录，拒绝写入：{target}")


def check_inputs() -> dict:
    for p in (CORE, CHECKER, CHECK_ENTRY, DATA, ELEM):
        if not p.is_file():
            die(2, f"缺少必需文件：{p}")
    got = {"core": sha256(CORE), "checker": sha256(CHECKER),
           "check_entry": sha256(CHECK_ENTRY),
           "data": sha256(DATA), "elements": sha256(ELEM)}
    if got["core"] != CORE_SHA:
        die(2, f"冻结核心 SHA 不符：{got['core']}")
    if got["checker"] != CHECK_SHA:
        die(2, f"独立检查器 SHA 不符：{got['checker']}")
    if got["data"] != DATA_SHA:
        die(2, f"冻结快照 SHA 不符：{got['data']}")
    if got["elements"] != ELEM_SHA:
        die(2, f"元素表 SHA 不符：{got['elements']}")
    got["wrapper"] = sha256(Path(__file__).resolve())
    return got


def read_csv(path: Path) -> list:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def run_core(stage: Path, mode: str, protocol: str, fold) -> tuple:
    cmd = [sys.executable, "-X", "utf8", str(CORE), "--data", str(DATA),
           "--output-dir", str(stage)]
    if mode == "full":
        cmd += ["--protocol", "all", "--stage", "all"]
    elif mode == "single":
        cmd += ["--protocol", protocol, "--outer-fold", str(fold),
                "--stage", "models", "--no-development"]
    else:
        cmd += ["--protocol", "group", "--outer-fold", "0", "--stage", "development"]
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    t0 = time.time()
    try:
        proc = subprocess.run(cmd, cwd=str(HERE), env=env, capture_output=True, text=True,
                              encoding="utf-8", errors="replace")
    except OSError as exc:
        die(3, f"无法启动冻结核心（{exc}）；目标未创建：{stage.parent.parent}")
    elapsed = time.time() - t0
    if proc.returncode != 0:
        tail = "\n".join((proc.stderr or proc.stdout or "").strip().splitlines()[-15:])
        die(3, f"核心运行失败（exit {proc.returncode}）：\n{tail}")
    return cmd, elapsed


def collect(stage: Path, names: list) -> dict:
    out = {}
    for rel in names:
        p = stage / rel
        try:
            if not p.is_file():
                die(3, f"核心未生成预期输出：{rel}")
            out[rel] = {"bytes": p.stat().st_size, "sha256": sha256(p)}
        except OSError as exc:
            die(3, f"读取输出失败（{exc}）：{rel}")
    return out


def _publish(stage: Path, target: Path) -> str:
    """同目录 os.rename 发布；仅对 Windows 共享冲突（5/32/33）做有限重试。

    返回 'ok' / 'exists' / 'error:<msg>'。
    """
    last = None
    for attempt in range(4):
        try:
            os.rename(stage, target)
            return "ok"
        except FileExistsError:
            return "exists"
        except OSError as exc:
            last = exc
            if getattr(exc, "winerror", None) in (5, 32, 33) and attempt < 3:
                time.sleep(0.2)
                continue
            return f"error:{exc}"
    return f"error:{last}"


def _now() -> str:
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass
    ap = argparse.ArgumentParser(description="第 9 讲 V5 安全运行入口")
    ap.add_argument("--mode", choices=["full", "single", "development"], default="full")
    ap.add_argument("--protocol", choices=["random", "group"], default=None)
    ap.add_argument("--outer-fold", type=int, default=None)
    ap.add_argument("--output-dir", required=True)
    args = ap.parse_args()

    if args.mode == "single":
        if args.protocol is None:
            die(2, "single 模式必须显式指定 --protocol random 或 group")
        if args.outer_fold is None or args.outer_fold not in range(5):
            die(2, "single 模式必须指定 --outer-fold 0—4")
        protocol, fold = args.protocol, args.outer_fold
    else:
        if args.protocol is not None or args.outer_fold is not None:
            die(2, f"{args.mode} 模式不接受 --protocol / --outer-fold")
        protocol, fold = ("all", None) if args.mode == "full" else ("group", 0)

    target = Path(args.output_dir).expanduser()
    if not target.is_absolute():
        target = Path.cwd() / target
    target = target.resolve()
    guard_target(target)
    inputs = check_inputs()

    started = _now()
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        stage_root = Path(tempfile.mkdtemp(prefix=f".run_v5_{uuid.uuid4().hex[:8]}_",
                                          dir=str(target.parent)))
    except OSError as exc:
        die(3, f"无法在目标父目录创建暂存目录（{exc}）；目标未创建：{target}")

    stage = stage_root / "out"
    t0 = time.time()
    try:
        try:
            stage.mkdir()
        except OSError as exc:
            die(3, f"无法创建暂存子目录（{exc}）；目标未创建：{target}")
        cmd, core_elapsed = run_core(stage, args.mode, protocol, fold)
        names = MODE_FILES[args.mode]
        try:
            entries = sorted(p.name for p in stage.iterdir())
        except OSError as exc:
            die(3, f"无法列出暂存输出（{exc}）；目标未创建：{target}")
        want = sorted(names + ["rf_audit"])
        if entries != want:
            die(3, f"{args.mode} 输出集合不符：多 {sorted(set(entries) - set(want))}；"
                   f"缺 {sorted(set(want) - set(entries))}")
        outputs = collect(stage, names + AUDIT)
        oof_path = stage / "oof_predictions.csv"
        oof_rows = len(read_csv(oof_path)) if oof_path.is_file() else 0
        versions = json.loads((stage / "versions.json").read_text(encoding="utf-8"))

        workflow = {
            "schema": "lec9-v5-workflow/1",
            "lecture": 9,
            "title": "集成学习、核方法与模型解释",
            "entry": "code_v5/run_v5.py",
            "entry_version": VERSION,
            "task": {"full": "两协议 5 折模型评价 + 解释诊断",
                     "single": "单个外层折的模型层观察（不完整）",
                     "development": "开发解释诊断（group 外层 0 → inner0）"}[args.mode],
            "mode": args.mode,
            "protocol": protocol,
            "outer_fold": fold,
            "seeds": dict(SEEDS),
            "seed_rules": dict(SEED_RULES),
            "invocation": {
                "orig_argv": getattr(sys, "orig_argv", sys.argv),
                "command": subprocess.list2cmdline(getattr(sys, "orig_argv", sys.argv)),
                "cwd": str(Path.cwd()),
                "python": sys.version.split()[0],
                "utf8_mode": int(getattr(sys.flags, "utf8_mode", 0)),
                "platform": platform.platform(),
            },
            "started_at_local": started,
            "finished_at_local": _now(),
            "exit_code": 0,
            "elapsed_s": round(time.time() - t0, 3),
            "core_elapsed_s": round(core_elapsed, 3),
            "versions": {"python": versions.get("python"),
                         "numpy": versions.get("numpy"),
                         "platform": versions.get("platform")},
            "inputs": {
                "snapshot": {"path": "code_v5/core/data/nomad_snapshot.csv",
                             "sha256": inputs["data"]},
                "elements": {"path": "code_v5/core/data/element_properties.csv",
                             "sha256": inputs["elements"]},
            },
            "code": {
                "core": {"path": "code_v5/core/lec9_models.py", "sha256": inputs["core"]},
                "checker": {"path": "code_v5/core/student_check.py",
                            "sha256": inputs["checker"]},
                "wrapper": {"path": "code_v5/run_v5.py", "sha256": inputs["wrapper"]},
                "check_entry": {"path": "code_v5/check_v5.py",
                                "sha256": inputs["check_entry"]},
            },
            "coverage": {"n_records": 379, "n_formula": 14, "oof_rows": oof_rows,
                         "complete_oof": args.mode == "full",
                         "includes_development": args.mode in ("full", "development"),
                         "eval_folds": EVAL_N if args.mode == "full" else
                         {protocol: EVAL_N[protocol]},
                         "core_elapsed_s": versions.get("elapsed_s")},
            "acceptance": {
                "status": "pending_independent_review",
                "note": "本文件由运行入口自动生成，只记录本次执行事实；不构成验收结论。"
                        "独立复算见 code_v5/check_v5.py。",
            },
            "outputs": outputs,
            "core_stdout_tail": [],
            "notes": [
                "外层评价折不是新测试集；379 条在前期已展示。",
                "group 协议不是 LOCO/LOGO/家族外推。",
                "single 只跑模型层；development 只跑解释诊断；full 含两者。",
                "随机数种子按 seeds/seed_rules 固定；改种子即改协议，需重新记录。",
            ],
        }
        log = (stage / "run_log.txt")
        if log.is_file():
            workflow["core_stdout_tail"] = (log.read_text(encoding="utf-8", errors="replace")
                                            .strip().splitlines()[-6:])
        try:
            (stage / "workflow.json").write_text(
                json.dumps(workflow, ensure_ascii=False, indent=2), encoding="utf-8")
        except OSError as exc:
            die(3, f"写 workflow.json 失败（{exc}）；目标未发布，源目录未被修改")
        status = _publish(stage, target)
        if status == "exists":
            die(2, f"发布时目标被并发创建，已保留既有目标：{target}")
        if status != "ok":
            die(3, f"原子发布失败（{status[6:]}）；既有目标未被修改：{target}")
        _say(f"[run_v5] ok mode={args.mode} protocol={protocol} fold={fold} -> {target}")
        _say(f"[run_v5] files={len(names) + 4 + 1} elapsed={workflow['elapsed_s']}s")
        return 0
    finally:
        shutil.rmtree(stage_root, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
