# -*- coding: utf-8 -*-
"""第10讲 V5 运行入口（包装冻结 code/lec10_unsupervised.py）。

- 显式处理 stdout/stderr 编码（UTF-8, errors=replace），Windows GBK 重定向可正常打印。
- 仅允许写到包根下的新目录/空目录；拒绝 code/、code_v5/、课前 outputs 与既有非空目录。
- 通过 runpy 调用冻结源码，不改算法、种子、数据、自检容差或原始错误码。
"""
from __future__ import annotations

import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CODE_DIR = ROOT / "code"
MAIN = CODE_DIR / "lec10_unsupervised.py"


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


def _guard_output_dir(argv):
    present, raw = _get_option(argv, "--output-dir")
    if not present:
        return _reject("拒绝运行：必须用 --output-dir 指定包根下的新目录，例如 \"学生运行/raw01\"；"
                       "默认写入 code/outputs 被禁止。")
    if raw is None or not raw.strip():
        return _reject("拒绝运行：--output-dir 不能为空。")
    bad = _bad_component(raw)
    if bad is not None:
        return _reject(f"拒绝运行：--output-dir 含 Windows 尾点/尾空格路径分量：{bad!r}。")
    try:
        target = Path(raw).expanduser().resolve()
    except (OSError, ValueError) as exc:
        return _reject(f"拒绝运行：--output-dir 路径无效：{raw!r}（{exc}）。")
    for protected in (CODE_DIR, ROOT / "code_v5"):
        if target == protected or _is_within(target, protected):
            return _reject(f"拒绝运行：不允许写入受保护目录：{protected}。")
    if target == ROOT or not _is_within(target, ROOT):
        return _reject("拒绝运行：--output-dir 必须在包根内且不能是包根本身（例如 学生运行/raw01）。")
    try:
        if target.exists():
            if not target.is_dir():
                return _reject(f"拒绝运行：--output-dir 已存在且不是目录：{target}。")
            if any(target.iterdir()):
                return _reject(f"拒绝运行：输出目录非空：{target}\n"
                               f"本入口不提供 --force 覆盖；请换新目录（重复运行请另开目录）。")
        else:
            anc = target.parent
            while not anc.exists() and anc != anc.parent:
                anc = anc.parent
            if anc.exists() and not anc.is_dir():
                return _reject(f"拒绝运行：输出目录的父路径不是目录：{anc}。")
    except OSError as exc:
        return _reject(f"拒绝运行：无法访问 --output-dir：{target}（{exc}）。")
    return None


def main() -> int:
    _configure_stdio()
    sys.dont_write_bytecode = True
    argv = list(sys.argv[1:])
    if not any(a in ("-h", "--help") for a in argv):
        rc = _guard_output_dir(argv)
        if rc is not None:
            return rc
    if not MAIN.is_file():
        return _reject(f"拒绝运行：找不到冻结核心源码：{MAIN}")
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
