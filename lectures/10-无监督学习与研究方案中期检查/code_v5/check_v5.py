# -*- coding: utf-8 -*-
"""第10讲 V5 自检入口（包装冻结 code/student_check.py）。

- 显式处理 stdout/stderr 编码（UTF-8, errors=replace），Windows GBK 重定向可正常打印。
- 拒绝两侧不对称的 --report 组合（未提供 --compare 时），避免冻结检查器对 None 崩溃。
- --report 只允许独立新文件：不覆盖已有文件、不写 code/、code_v5/、结果目录或数据。
- 通过 runpy 调用冻结源码，只读检查；不改算法、容差或原始返回码。
"""
from __future__ import annotations

import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CODE_DIR = ROOT / "code"
MAIN = CODE_DIR / "student_check.py"


def _configure_stdio() -> None:
    for name in ("stdout", "stderr"):
        stream = getattr(sys, name, None)
        if stream is not None and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def _reject(msg: str, code: int = 2) -> int:
    print(msg, file=sys.stderr)
    return code


def _get_option(argv, name):
    val = None
    present = False
    for i, a in enumerate(argv):
        if a == name:
            present = True
            if i + 1 < len(argv) and not argv[i + 1].startswith("--"):
                val = argv[i + 1]
        elif a.startswith(name + "="):
            present = True
            val = a.split("=", 1)[1]
    return present, val


def _is_within(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def _bad_component(raw: str):
    for part in Path(raw).parts:
        if part in (".", "..") or part.endswith(("\\", "/")):
            continue
        if part.rstrip(". ") != part:
            return part
    return None


def _guard_report(argv):
    has_results, results_raw = _get_option(argv, "--results")
    has_compare, compare_raw = _get_option(argv, "--compare")
    has_report, report_raw = _get_option(argv, "--report")
    if not has_report:
        return None
    if has_results and results_raw is None:
        return None  # 交由原 argparse 报缺值
    if not has_compare:
        return _reject("拒绝写入 --report：单侧 --report 需要同时提供 --compare；"
                       "冻结检查器只在两尺度比较时生成报告。")
    if not report_raw or not report_raw.strip():
        return _reject("拒绝写入 --report：报告路径不能为空。")
    bad = _bad_component(report_raw)
    if bad is not None:
        return _reject(f"拒绝写入 --report：路径含 Windows 尾点/尾空格分量：{bad!r}。")
    try:
        rp = Path(report_raw).expanduser().resolve()
    except (OSError, ValueError) as exc:
        return _reject(f"拒绝写入 --report：路径无效：{report_raw!r}（{exc}）。")
    for protected in (CODE_DIR, ROOT / "code_v5"):
        if rp == protected or _is_within(rp, protected):
            return _reject(f"拒绝写入 --report：不能写入受保护目录：{protected}。")
    try:
        if rp.exists():
            return _reject(f"拒绝写入 --report：目标已存在：{rp}；本工具不覆盖任何已有文件。")
        if not rp.parent.exists() or not rp.parent.is_dir():
            return _reject(f"拒绝写入 --report：父目录不存在：{rp.parent}。")
    except OSError as exc:
        return _reject(f"拒绝写入 --report：无法访问目标路径：{rp}（{exc}）。")
    return None


def main() -> int:
    _configure_stdio()
    sys.dont_write_bytecode = True
    argv = list(sys.argv[1:])
    if not any(a in ("-h", "--help") for a in argv):
        rc = _guard_report(argv)
        if rc is not None:
            return rc
    if not MAIN.is_file():
        return _reject(f"拒绝运行：找不到冻结检查器：{MAIN}")
    sys.argv = [str(MAIN)] + argv
    try:
        runpy.run_path(str(MAIN), run_name="__main__")
    except SystemExit as exc:
        code = exc.code
        if code is None:
            return 0
        if isinstance(code, int):
            return code
        print(code, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
