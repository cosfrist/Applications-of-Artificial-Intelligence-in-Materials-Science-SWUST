# -*- coding: utf-8 -*-
"""核 K/s 列：字段存在、861 行、每行有限、逐行等于 20*R（t0=1 s 的尺度）。

    python tests/test_export.py --csv <diagnostics_export.csv>

显式检查（不用 assert，避免 python -O 移除；NaN 也不会被 max 静默忽略）。
失败 exit 1 并给出可读原因；通过 exit 0。教学构造测试，不是生产 PDE 科学验证。
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

FIELDS = ['id', 'xi', 'tau', 'R', 'r_K_per_s']


class TestFailure(Exception):
    pass


def fail(msg):
    raise TestFailure(msg)


def main(argv=None):
    ap = argparse.ArgumentParser(add_help=True)
    ap.add_argument('--csv', required=True)
    args = ap.parse_args(argv)
    path = Path(args.csv)
    if not path.exists():
        fail(f'CSV 不存在：{path}')
    try:
        with path.open(encoding='utf-8', newline='') as f:
            reader = csv.DictReader(f)
            header = reader.fieldnames or []
            rows = list(reader)
    except OSError as exc:
        fail(f'CSV 不可读：{exc}')
    except UnicodeDecodeError as exc:
        fail(f'CSV 编码不是 UTF-8：{exc}')

    missing = [k for k in FIELDS if k not in header]
    if missing:
        fail(f'缺列 {missing}（现有列 {header}）')
    if len(rows) != 861:
        fail(f'rows {len(rows)} != 861')

    worst = 0.0
    worst_id = ''
    for i, r in enumerate(rows, start=2):
        try:
            R = float(r['R'])
            got = float(r['r_K_per_s'])
        except (TypeError, ValueError):
            fail(f'第 {i} 行 R/r_K_per_s 不是数值：{r.get("R")!r}/{r.get("r_K_per_s")!r}')
        if not (math.isfinite(R) and math.isfinite(got)):
            fail(f'第 {i} 行 R/r_K_per_s 非有限：{R!r}/{got!r}')
        diff = abs(got - 20.0 * R)
        if not math.isfinite(diff):
            fail(f'第 {i} 行差值非有限')
        if diff > worst:
            worst = diff
            worst_id = r.get('id', f'row{i}')
    if not worst < 1e-9:
        fail(f'r_K_per_s != 20*R，max abs diff {worst:.6g}（行 {worst_id}）')
    print(f'PASS rows={len(rows)} max_abs_diff={worst:.3g}')
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except TestFailure as exc:
        print(f'FAIL {exc}', file=sys.stderr)
        raise SystemExit(1)
    except Exception as exc:                      # 可读失败，不漏 Traceback
        print(f'FAIL unexpected {type(exc).__name__}: {exc}', file=sys.stderr)
        raise SystemExit(1)
