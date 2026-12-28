# -*- coding: utf-8 -*-
"""教学 fixture：导出诊断点残差。三个版本只在 K/s 列的写法不同。

冻结物理/点表/权重只读；输出必须全新目录，经暂存原子发布，不覆盖已有结果。
    python diagnose_export.py --weights <step5000_balanced.json> --out <dir>
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CODE = HERE.parents[1]
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(CODE / 'core'))

import lec15_core as core            # noqa: E402
import lec15_data as data_io         # noqa: E402

FIELDS = ['id', 'xi', 'tau', 'R', 'r_K_per_s']


def load_theta(path):
    d = json.loads(Path(path).read_text(encoding='utf-8'))
    p = d['params']
    return np.concatenate([np.array(p['wx'], float), np.array(p['wt'], float),
                           np.array(p['a'], float), np.array(p['b'], float),
                           np.array([float(p['c'])])])


def build(stage, theta, xi, tau, R):
    path = Path(stage) / 'diagnostics_export.csv'
    with path.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for k in range(xi.size):
            w.writerow({'id': f'D{k + 1:04d}', 'xi': xi[k], 'tau': tau[k], 'R': R[k],
                        # intentional_bad: 漏了 20/t0 尺度
                        'r_K_per_s': R[k]})


def main(argv=None):
    ap = argparse.ArgumentParser(add_help=True)
    ap.add_argument('--weights', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args(argv)
    theta = load_theta(args.weights)
    pts = data_io.load_points(CODE / 'data')['diag_arrays']
    xi, tau = pts['interior']
    _, _, _, R = core.derivs(theta, xi, tau)
    try:
        target = core.require_new_dir(Path(args.out), [CODE])
    except core.DataError as exc:
        core.safe_print(f'输出路径被拒绝：{exc}', file=sys.stderr)
        return 2
    try:
        core.publish_dir(target, lambda stage: build(stage, theta, xi, tau, R))
    except core.DataError as exc:
        core.safe_print(f'数据或输出错误：{exc}', file=sys.stderr)
        return 2
    except OSError as exc:
        core.safe_print(f'写盘失败：{exc}', file=sys.stderr)
        return 3
    print(f'wrote {Path(args.out).as_posix()}/diagnostics_export.csv rows={xi.size}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
