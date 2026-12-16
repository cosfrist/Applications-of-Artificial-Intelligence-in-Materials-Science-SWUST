# -*- coding: utf-8 -*-
"""第 7 讲 V5 学生安全入口：校验冻结核心与数据，调用核心，把结果发布到全新目录。

设计约束（对应 V5 任务书 §科学协议与安全学生入口）：
  * 只调用 `core/lec7_classification.py`（字节与 V4 原核心相同），不改模型/协议/参数；
  * 先校验核心与冻结数据的 SHA256，再检查 numpy；不一致直接拒绝（exit 2）；
  * `--out` 必须是尚不存在的目录；已存在（含空目录）、指向源目录或其内部、
    `data/` 或其子孙、随包 `outputs/` 或其子孙、父路径是文件，一律拒绝（大小写不敏感）；
  * 核心只写本包装器给的私有暂存目录，全部成功后才一次 rename 发布；
    失败或发布时目标被并发创建则保全既有目标与输入、清理本次暂存，不留半套正式目录。

用法（任意 cwd；路径可含中文与空格）：
    python run_v5.py --out "学生输出/运行01"

`--perturb-test` 只属于教师私有 QA（翻转 test 标签自检），不是学生步骤，本入口不提供。
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

WRAPPER_VERSION = "1.0.1"

HERE = Path(__file__).resolve().parent
CORE = HERE / "core" / "lec7_classification.py"
DATA = HERE / "data" / "photovoltaic_synthetic.csv"
SHIPPED = HERE / "outputs"
STAGED = SHIPPED / "demo_run"

CORE_SHA256 = "7e3615318b4b1310642c982e8529defe63624f22c1b00e1a31b2bb52363655be"
DATA_SHA256 = "f244c24a516e33167d67c4e9a11f76731785bfa742368fb89db25503351c09e1"

EXPECTED_OUTPUTS = (
    "convergence_log.json",
    "data_card.json",
    "model.json",
    "reliability.svg",
    "run_log.txt",
    "split_manifest.csv",
    "test_predictions.csv",
    "test_strategy_comparison.csv",
    "threshold_cost.svg",
    "val_calibration_bins.csv",
    "val_cost_sensitivity.csv",
    "val_predictions.csv",
    "val_roc_pr.csv",
    "val_threshold_cost.csv",
    "versions.json",
)


class Refuse(Exception):
    """输入/目标不合法：exit 2，不写任何东西。"""


class Failure(Exception):
    """执行或写入失败：exit 3，清理本次暂存，不留正式目录。"""


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _norm(path: Path) -> str:
    """大小写与分隔符归一，用于 Windows 上识别同一路径的不同写法。"""
    return os.path.normcase(os.path.normpath(str(path)))


def _same(a: Path, b: Path) -> bool:
    return _norm(a) == _norm(b)


def _inside(child: Path, parent: Path) -> bool:
    """child 等于 parent 或在其内部（大小写不敏感）。"""
    c, p = _norm(child), _norm(parent)
    if c == p:
        return True
    p_sep = p if p.endswith(os.sep) else p + os.sep
    return c.startswith(p_sep)


def check_inputs() -> str:
    if not CORE.is_file():
        raise Refuse(f"缺少冻结核心：{CORE}")
    if not DATA.is_file():
        raise Refuse(f"缺少冻结数据：{DATA}")
    core_sha = _sha256(CORE)
    if core_sha != CORE_SHA256:
        raise Refuse(f"核心被改动：{core_sha}（应为 {CORE_SHA256}）")
    data_sha = _sha256(DATA)
    if data_sha != DATA_SHA256:
        raise Refuse(f"数据被改动：{data_sha}（应为 {DATA_SHA256}）")
    try:
        import numpy  # noqa: F401
    except Exception as exc:  # pragma: no cover - 环境缺失
        raise Refuse(f"缺少 numpy：{exc}") from exc
    import numpy as _np

    return _np.__version__


def check_out(raw: str) -> Path:
    if not isinstance(raw, str) or not raw.strip():
        raise Refuse("--out 必须是非空路径")
    target = Path(raw).expanduser().resolve()

    if target.exists() or target.is_symlink():
        raise Refuse(f"目标已存在：{target}（本入口不覆盖任何已有目录/文件）")

    # 源目录本身及其内部、数据目录、随包 outputs（含其子孙）都不得作为输出；
    # 目标也不得是源目录的上级（那会在发布时覆盖源）。
    if _inside(target, HERE):
        raise Refuse(f"--out 不能指向或写进代码目录：{target}")
    if _inside(HERE, target):
        raise Refuse(f"--out 不能是代码目录的上级：{target}")
    if _inside(target, DATA.parent):
        raise Refuse(f"--out 不能指向或写进 data 目录：{target}")
    if _inside(target, SHIPPED):
        raise Refuse(f"--out 不能指向或写进随包 outputs：{target}")
    if _same(target, DATA):
        raise Refuse("--out 不能是输入文件本身")

    parent = target.parent
    if parent.exists() and not parent.is_dir():
        raise Refuse(f"父路径不是目录：{parent}")
    if not parent.exists():
        try:
            parent.mkdir(parents=True)
        except OSError as exc:
            raise Refuse(f"无法创建父目录：{parent}（{exc}）") from exc
    if target.name in ("", ".", ".."):
        raise Refuse(f"--out 不是合法目录名：{target}")
    return target


def _publish(temp: Path, target: Path) -> None:
    """一次 rename 发布；对 Windows 上偶发的共享/扫描占用做有限重试，绝不覆盖既有目标。"""
    last: OSError | None = None
    for attempt in range(3):
        if target.exists() or target.is_symlink():
            raise Refuse(f"发布时目标已存在：{target}（保留目标，不覆盖）")
        try:
            os.rename(str(temp), str(target))
            return
        except OSError as exc:
            last = exc
            if target.exists() or target.is_symlink():
                raise Refuse(f"发布时目标已存在：{target}（保留目标，不覆盖）") from exc
            if getattr(exc, "winerror", None) not in (5, 32, 33):
                raise Failure(f"发布失败（{exc}）；未留下正式目录") from exc
            time.sleep(0.06 * (attempt + 1))
    raise Failure(f"发布失败（{last}）；未留下正式目录")


def _split_summary(out_dir: Path) -> dict:
    path = out_dir / "split_manifest.csv"
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    summary = {}
    for split in ("train", "val", "test"):
        sub = [r for r in rows if r["split"] == split]
        summary[split] = {
            "n_batches": len(sub),
            "n_records": sum(int(r["n_records"]) for r in sub),
            "n_positive": sum(int(r["n_positive"]) for r in sub),
            "batches": [r["batch_id"] for r in sub],
        }
    return summary


def _invocation(argv: list[str] | None, entry: Path) -> dict:
    """记录真实执行方式：解释器、标志、脚本路径与脚本后的参数。

    CLI 调用时 `sys.orig_argv` 是进程收到的完整命令行（含 `-X utf8` 等）；
    程序内调用（测试或私有构建）没有真实命令行，明确标 programmatic 并不伪造。
    """
    via_cli = argv is None
    args = list(sys.argv[1:]) if via_cli else list(argv or [])
    orig = list(getattr(sys, "orig_argv", [])) if via_cli else None
    command = orig if orig else [sys.executable, str(entry)] + args
    return {
        "via": "cli" if via_cli else "programmatic",
        "entry": entry.name,
        "entry_path": str(entry),
        "command": command,
        "argv": args,
        "orig_argv": orig,
        "python": sys.executable,
        "utf8_mode": bool(sys.flags.utf8_mode),
        "cwd": os.getcwd(),
        "exit_code": 0,
        "note": "command 为实际入口命令（CLI 取 sys.orig_argv）；exit_code=0 表示包装器成功返回。"
                "失败时本文件不发布；程序内调用时 orig_argv 为 null。",
    }


def _write_workflow(out_dir: Path, target: Path, invocation: dict, numpy_version: str,
                    started: str, t0: float, core_command: list[str]) -> None:
    files = sorted(p for p in out_dir.rglob("*") if p.is_file() and p.name != "workflow.json")
    outputs = {p.relative_to(out_dir).as_posix(): {"bytes": p.stat().st_size, "sha256": _sha256(p)}
               for p in files}
    wf = {
        "lecture": 7,
        "entry": "run_v5.py",
        "wrapper_version": WRAPPER_VERSION,
        "wrapper_sha256": _sha256(Path(__file__).resolve()),
        "command": invocation["command"],
        "invocation": invocation,
        "wrapper_command": {"entry": "run_v5.py", "argv": invocation["argv"],
                            "exit_code": invocation["exit_code"]},
        "core_command": core_command,
        "out_dir": str(target),
        "cwd": os.getcwd(),
        "started_at": started,
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_s": round(time.time() - t0, 2),
        "python": sys.version.split()[0],
        "numpy": numpy_version,
        "platform": platform.platform(),
        "core": {"path": "core/lec7_classification.py", "bytes": CORE.stat().st_size,
                 "sha256": CORE_SHA256},
        "data": {"path": "data/photovoltaic_synthetic.csv", "bytes": DATA.stat().st_size,
                 "sha256": DATA_SHA256},
        "split": _split_summary(out_dir),
        "outputs": outputs,
        "task": {
            "lecture": 7,
            "protocol": "train fit（λ=0.1，截距不罚）→ val 网格 0,0.05,…,1.00,1.01 选 t"
                        "（min 2·FP+10·FN，平分取大）→ 同模型冻结 → test 只评一次",
            "acceptance": "四格计数与代价可逐条复算；阈值只来自 val；test 不参与选择",
        },
        "manual_changes": [
            "V5 只新增包装器与文档：核心与数据按原 SHA 原样复制，模型/参数/协议未改。",
            "旧默认命令会覆盖 outputs、gen_data 会覆盖 data；V5 学生入口只写 --out 指定目录。",
            "1.0.1：核心子进程显式 -X utf8 + PYTHONIOENCODING=utf-8，读取编码同为 utf-8"
            "（原先 UTF-8 模式的父进程按 utf-8 读 GBK 输出，后台 _readerthread 报错）。",
            "1.0.1：workflow 记真实入口命令（sys.orig_argv）、解释器与 utf8 标志、成功退出码；"
            "原先只记 --out 之后的 argv 尾段。",
        ],
        "note": "workflow.json 不含自身 SHA；输出清单里也不含上级清单与 ZIP。",
        "independent_review": "待 Codex 独立复核（本文件不预写「已通过」）",
    }
    (out_dir / "workflow.json").write_text(json.dumps(wf, ensure_ascii=False, indent=2),
                                           encoding="utf-8")


def _print_summary(target: Path, numpy_version: str) -> None:
    with (target / "test_strategy_comparison.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    pick = next((r for r in rows if r["strategy"] == "logreg_val_t"), None)
    print(f"[run_v5] 已发布：{target}")
    print(f"[run_v5] 核心 {CORE_SHA256[:12]}… / 数据 2 份校验通过 / numpy {numpy_version}")
    if pick:
        print(f"[run_v5] val 选中阈值 {pick['note']}；test 代价 {pick['cost']}，"
              f"TP={pick['TP']} FP={pick['FP']} FN={pick['FN']} TN={pick['TN']}")
    print("[run_v5] 文件：" + "、".join(sorted(p.name for p in target.iterdir())))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="第 7 讲 V5 安全入口（只调用冻结核心）")
    ap.add_argument("--out", required=True, help="全新的输出目录（不得已存在）")
    args = ap.parse_args(argv)

    target = None
    temp = None
    try:
        numpy_version = check_inputs()
        target = check_out(args.out)
        started = time.strftime("%Y-%m-%d %H:%M:%S")
        t0 = time.time()

        temp = Path(tempfile.mkdtemp(prefix=f".{target.name or 'run'}.tmp-",
                                     dir=str(target.parent)))
        # 子进程与读取两端都固定 UTF-8：父进程若在 UTF-8 模式（-X utf8），
        # 默认读取编码会与核心的本地编码不一致，后台 _readerthread 会抛 UnicodeDecodeError。
        child_env = os.environ.copy()
        child_env["PYTHONIOENCODING"] = "utf-8"
        child_env["PYTHONUTF8"] = "1"
        core_command = [sys.executable, "-X", "utf8", str(CORE), "--data", str(DATA),
                        "--output-dir", str(temp)]
        proc = subprocess.run(core_command, capture_output=True, text=True,
                              encoding="utf-8", errors="replace",
                              cwd=str(HERE), env=child_env)
        if proc.returncode != 0:
            tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-4:]
            raise Failure("冻结核心执行失败：" + " / ".join(tail))
        if proc.stdout:
            print(proc.stdout.strip())

        missing = [n for n in EXPECTED_OUTPUTS if not (temp / n).is_file()]
        if missing:
            raise Failure("核心未产出预期文件：" + "、".join(missing))

        _write_workflow(temp, target, _invocation(argv, Path(__file__).resolve()),
                        numpy_version, started, t0, core_command)

        _publish(temp, target)
        temp = None

        _print_summary(target, numpy_version)
        return 0
    except Refuse as exc:
        print(f"[run_v5] 拒绝（exit 2）：{exc}", file=sys.stderr)
        return 2
    except Failure as exc:
        print(f"[run_v5] 失败（exit 3）：{exc}", file=sys.stderr)
        return 3
    except KeyboardInterrupt:
        print("[run_v5] 已中断；未发布正式目录", file=sys.stderr)
        return 130
    except Exception:  # noqa: BLE001
        import traceback

        traceback.print_exc()
        print("[run_v5] 运行异常（exit 3）；未发布正式目录", file=sys.stderr)
        return 3
    finally:
        if temp is not None and Path(temp).exists():
            shutil.rmtree(temp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
