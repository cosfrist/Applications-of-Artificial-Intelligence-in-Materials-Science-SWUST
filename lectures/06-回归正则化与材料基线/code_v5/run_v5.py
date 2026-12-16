# -*- coding: utf-8 -*-
"""第 6 讲 V5 学生安全入口：校验冻结核心与数据，调用原核心，发布到全新目录。

设计约束（对应 V5 任务书）：
  * 只调用同目录的冻结核心 `lec6_baselines.py`，不改任何模型函数、参数或数值；
  * 先校验核心与两份数据的 SHA256，再检查 numpy 可用；不一致直接拒绝；
  * `--out` 必须是尚不存在的目录；已存在目录/文件、代码目录本身、数据目录及其所有子孙、
    随包 `outputs/`（无论当前是否存在，含其所有子孙）一律拒绝；
  * 全部输出先写同父目录的临时目录，成功后一次 rename 发布；失败或目标被抢占则保全目标、
    清理自己的临时目录，非零退出，不留半套正式目录。

用法：
    python run_v5.py --out my_run
    python run_v5.py --out "D:/课程 实验/第6讲 run01" --perturb-test

`--perturb-test` 只用于审查「测试标签是否参与选择」的隔离自检，不是调参手段。
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import os
import platform
import shutil
import sys
import tempfile
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
CORE = HERE / "lec6_baselines.py"
DATA = HERE / "data"
SHIPPED_OUT = HERE / "outputs"

CORE_SHA256 = "51f27207885177c6b91f14d4e4c5343700978649d984cd8ce5dfacc6413147c3"
DATA_SHA256 = {
    "nomad_snapshot.csv": "166edc1597faa6aa2bd4d4f7011a07e7a406cd61d41aad2a7e60e59bf152cfb3",
    "element_properties.csv": "35d43a8c7f3263364a893b0ebbb50da6f31a5514a8d658d3fec1a4d7413fe3ce",
}
WRAPPER_VERSION = "1.0.1"

EXPECTED_OUTPUTS = [
    "baseline_comparison.csv",
    "test_predictions.csv",
    "residual_plot.html",
    "val_curves.csv",
    "ridge_path.csv",
    "lasso_path.csv",
    "coef_stability.csv",
    "convergence_log.csv",
    "split_manifest.csv",
    "versions.json",
    "run_log.txt",
]


class Refuse(Exception):
    """输入/路径不合法：退出码 2。"""


class Failure(Exception):
    """运行或发布失败：退出码 3。"""


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_inputs() -> str:
    """核心与数据按字节校验；返回 numpy 版本。"""
    problems = []
    if not CORE.is_file():
        problems.append("缺少核心 lec6_baselines.py")
    else:
        got = _sha256(CORE)
        if got != CORE_SHA256:
            problems.append(f"核心 SHA 不符：{got}（应为 {CORE_SHA256}）——文件被改过，拒绝运行")
    for name, want in DATA_SHA256.items():
        p = DATA / name
        if not p.is_file():
            problems.append(f"缺少数据 {name}")
            continue
        got = _sha256(p)
        if got != want:
            problems.append(f"数据 {name} SHA 不符：{got}（应为 {want}）")
    if problems:
        raise Refuse("；".join(problems))
    try:
        import numpy as np
    except Exception as exc:  # noqa: BLE001
        raise Refuse(f"需要 numpy（{exc}）；本讲不联网、不安装依赖") from exc
    return np.__version__


def check_out(raw: str) -> Path:
    if not isinstance(raw, str) or not raw.strip():
        raise Refuse("--out 必须是非空路径")
    target = Path(raw).expanduser().resolve()

    # 随包 outputs：课前真实结果，目录本身与全部子孙都不可作为输出目标。
    # 不看它当前是否存在——即使被删掉，也不允许学生跑回这个位置覆盖随包结果。
    if target == SHIPPED_OUT or target.is_relative_to(SHIPPED_OUT):
        raise Refuse(f"--out 不能指向或写进随包 outputs：{target}")

    # 输入侧（核心所在目录、数据目录）本身及全部子孙都禁止：不能把输出写进输入。
    # 注意只封 data/ 这棵子树；code_v5/my_run 这类普通输出目录仍然允许。
    if target == DATA or target.is_relative_to(DATA):
        raise Refuse(f"--out 不能指向或写进数据目录：{target}")
    if target == HERE:
        raise Refuse(f"--out 不能指向代码目录：{target}")

    if target.exists() or target.is_symlink():
        raise Refuse(f"目标已存在：{target}（本包装器不覆盖任何已有目录/文件）")

    # 反向：目标不能是核心/数据的上级目录（否则会把输入包进一个新目录里）。
    for p, label in ((CORE, "核心"), (DATA, "数据")):
        if p.is_relative_to(target):
            raise Refuse(f"--out 不能是{label}所在目录或其上级：{target}")

    parent = target.parent
    if parent.exists() and not parent.is_dir():
        raise Refuse(f"父路径不是目录：{parent}")
    if not parent.exists():
        parent.mkdir(parents=True, exist_ok=True)
    return target


def _load_core():
    spec = importlib.util.spec_from_file_location("lec6_core_frozen", CORE)
    if spec is None or spec.loader is None:
        raise Failure("无法加载核心模块")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _split_summary(out_dir: Path) -> dict:
    summary: dict[str, dict] = {}
    with (out_dir / "split_manifest.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            s = summary.setdefault(row["split"], {"formulas": [], "records": 0, "seed": None})
            s["formulas"].append(row["formula"])
            s["records"] += int(row["n_records"])
            s["seed"] = int(row["seed"])
    for s in summary.values():
        s["n_formula"] = len(s["formulas"])
    return summary


def _write_workflow(out_dir: Path, target: Path, out_arg: str, perturb: bool, numpy_version: str,
                    started: str, t0: float) -> None:
    files = sorted(p for p in out_dir.rglob("*") if p.is_file() and p.name != "workflow.json")
    outputs = {p.relative_to(out_dir).as_posix(): {"bytes": p.stat().st_size, "sha256": _sha256(p)}
               for p in files}
    data = {name: {"bytes": (DATA / name).stat().st_size, "sha256": _sha256(DATA / name)}
            for name in DATA_SHA256}
    # 两条命令必须分开记：学生实际敲的是包装器；核心是包装器内部调用。
    extra = ["--perturb-test"] if perturb else []
    wrapper_argv = ["run_v5.py", "--out", out_arg] + extra
    core_argv = ["lec6_baselines.py"] + extra
    wf = {
        "lecture": 6,
        "entry": "run_v5.py",
        "wrapper_version": WRAPPER_VERSION,
        "wrapper_sha256": _sha256(Path(__file__).resolve()),
        "wrapper_command": {
            "entry": "run_v5.py",
            "argv": wrapper_argv,
        },
        "core_command": core_argv,
        "command": wrapper_argv,
        "out_dir": str(target),
        "started_at": started,
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_s": round(time.time() - t0, 2),
        "python": sys.version.split()[0],
        "numpy": numpy_version,
        "platform": platform.platform(),
        "core": {"path": "lec6_baselines.py", "bytes": CORE.stat().st_size, "sha256": CORE_SHA256},
        "data": data,
        "split": _split_summary(out_dir),
        "outputs": outputs,
        "note": "command 与 wrapper_command.argv 是学生实际执行的入口命令；core_command 是包装器内部调用；"
                "workflow.json 不含自身 SHA。",
    }
    (out_dir / "workflow.json").write_text(json.dumps(wf, ensure_ascii=False, indent=2),
                                           encoding="utf-8")


def _print_summary(target: Path, numpy_version: str) -> None:
    with (target / "baseline_comparison.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    sel = next((r for r in rows if r["selected"] == "yes"), None)
    print(f"[run_v5] 已发布：{target}")
    print(f"[run_v5] 核心 {CORE_SHA256[:12]}… / 数据 2 份校验通过 / numpy {numpy_version}")
    if sel:
        print(f"[run_v5] 选中模型 {sel['model']}（λ={sel['lambda'] or '—'}），"
              f"test MAE {sel['test_MAE_eV']} eV；共 {len(rows)} 个候选")
    print("[run_v5] 文件：" + "、".join(sorted(p.name for p in target.iterdir())))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="第 6 讲 V5 安全入口（只调用冻结核心）")
    ap.add_argument("--out", required=True, help="全新的输出目录（不得已存在）")
    ap.add_argument("--perturb-test", action="store_true",
                    help="审查用：扰动 test 标签重跑，检查选择是否改变（不用于调参）")
    args = ap.parse_args(argv)

    target = None
    temp = None
    try:
        numpy_version = check_inputs()
        target = check_out(args.out)
        started = time.strftime("%Y-%m-%d %H:%M:%S")
        t0 = time.time()

        temp = Path(tempfile.mkdtemp(prefix=f".{target.name or 'run'}.tmp-", dir=str(target.parent)))
        core = _load_core()
        core.OUT = temp
        core.DATA = DATA

        old_argv = sys.argv
        sys.argv = [CORE.name] + (["--perturb-test"] if args.perturb_test else [])
        try:
            core.main()
        finally:
            sys.argv = old_argv

        missing = [n for n in EXPECTED_OUTPUTS if not (temp / n).is_file()]
        if missing:
            raise Failure("核心未产出预期文件：" + "、".join(missing))

        _write_workflow(temp, target, args.out, bool(args.perturb_test),
                        numpy_version, started, t0)

        if target.exists():
            raise Refuse(f"目标已被其它进程创建：{target}（保留目标，不覆盖）")
        try:
            os.rename(str(temp), str(target))
        except OSError as exc:
            if target.exists():
                raise Refuse(f"发布时目标已存在：{target}（保留目标，不覆盖）") from exc
            raise Failure(f"发布失败（{exc}）；未留下正式目录") from exc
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
        traceback.print_exc()
        print("[run_v5] 运行异常（exit 3）；未发布正式目录", file=sys.stderr)
        return 3
    finally:
        if temp is not None and Path(temp).exists():
            shutil.rmtree(temp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
