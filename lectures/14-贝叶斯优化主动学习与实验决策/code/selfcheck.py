# -*- coding: utf-8 -*-
"""课堂自查包装：一条单行命令调用 check.py，避免 PowerShell 反斜杠续行问题。

    python "code/selfcheck.py" "运行/L14-01" "复算/L14-01.json"
    python "code/selfcheck.py" "运行/L14-ALL" "复算/L14-all.json" --tuning-dir "运行/L14-T2"
    python "code/selfcheck.py" "运行/L14-ALL" "复算/L14-all.json" --tuning-dir "运行/L14-T1" --tuning-final-dir "运行/L14-T2"

`--tuning-dir` 给分步 final（T2）时会按它 workflow 登记的上游指纹自动找 T1；
也可显式 `--tuning-dir T1 --tuning-final-dir T2`。错误与 check.py 一样可读非零。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / 'core'))

import json  # noqa: E402

import check as checker  # noqa: E402
import lec14_core as core  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(add_help=True)
    ap.add_argument('run', help='run.py 或 replay.py 的输出目录')
    ap.add_argument('report', nargs='?', default='',
                    help='复算报告路径（省略时写 复算/<run名>-check.json）')
    ap.add_argument('--tuning-dir', default='')
    ap.add_argument('--tuning-final-dir', default='')
    ap.add_argument('--acq-dir', default='')
    ap.add_argument('--manual-legal', default='')
    ap.add_argument('--manual-bad', default='')
    ap.add_argument('--manual-mixed', default='')
    ap.add_argument('--protocol', default=str(HERE / 'protocol.json'))
    args = ap.parse_args(argv)
    report = args.report
    if not report:
        name = Path(args.run).name or 'run'
        report = str(HERE.parent / '复算' / f'{name}-check.json')
    cmd = ['--run-dir', args.run, '--report', report, '--protocol', args.protocol]
    for flag, val in (('--tuning-dir', args.tuning_dir),
                      ('--tuning-final-dir', args.tuning_final_dir),
                      ('--acq-dir', args.acq_dir),
                      ('--manual-legal', args.manual_legal),
                      ('--manual-bad', args.manual_bad),
                      ('--manual-mixed', args.manual_mixed)):
        if val:
            cmd += [flag, val]
    return checker.main(cmd)


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except core.DataError as exc:
        core.safe_print(f'数据或报告错误：{exc}', file=sys.stderr)
        raise SystemExit(2)
    except (json.JSONDecodeError, KeyError, TypeError, IndexError) as exc:
        core.safe_print(f'文件结构错误：{type(exc).__name__}: {exc}', file=sys.stderr)
        raise SystemExit(2)
    except OSError as exc:
        core.safe_print(f'写盘失败：{exc}', file=sys.stderr)
        raise SystemExit(3)
