# -*- coding: utf-8 -*-
"""一次性生成并冻结 `core/data/transfer_data.csv`。

本脚本只在制作阶段运行，正式 `run_v5.py` **不会**调用它；核心只读取 CSV 并校验。
用法：python code_v5/make_data.py
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / 'core' / 'data'
SPEC = DATA / 'transfer_spec.json'
OUT = DATA / 'transfer_data.csv'

FORMULAS = {
    'srcA': 'sin(2*x1)+0.5*x2',
    'srcB': 'sin(3*x2)-0.5*x1',
    'target': '0.8*sin(2*x1)+0.3*x2+0.2+0.03*cos(7*x1+3*x2)',
}


def main():
    spec = json.loads(SPEC.read_text(encoding='utf-8'))
    if spec['formulas'] != FORMULAS:
        raise SystemExit('spec 公式与本脚本不一致，拒绝生成')
    n_src = int(spec['n']['source'])
    n_tgt = int(spec['n']['target'])
    n_tr = int(spec['n']['target_train'])
    n_val = int(spec['n']['target_val'])
    seed = int(spec['seeds']['data'])
    rng = np.random.default_rng(seed)
    Xs = rng.uniform(-1.0, 1.0, (n_src, 2))
    Xt = rng.uniform(-1.0, 1.0, (n_tgt, 2))
    ysA = np.sin(2.0 * Xs[:, 0]) + 0.5 * Xs[:, 1]
    ysB = np.sin(3.0 * Xs[:, 1]) - 0.5 * Xs[:, 0]
    yt = 0.8 * np.sin(2.0 * Xt[:, 0]) + 0.3 * Xt[:, 1] + 0.2 + 0.03 * np.cos(
        7.0 * Xt[:, 0] + 3.0 * Xt[:, 1])

    rows = []
    for i in range(n_src):
        rows.append({
            'id': f'S{i:03d}', 'orig_row': i, 'split': 'source',
            'x1': repr(float(Xs[i, 0])), 'x2': repr(float(Xs[i, 1])),
            'y_srcA': repr(float(ysA[i])), 'y_srcB': repr(float(ysB[i])), 'y_target': '',
            'formula_srcA': FORMULAS['srcA'], 'formula_srcB': FORMULAS['srcB'],
            'formula_target': '',
            'canonical_identity': f'{float(Xs[i, 0]).hex()}|{float(Xs[i, 1]).hex()}',
        })
    for i in range(n_tgt):
        split = 'target_train' if i < n_tr else ('target_val' if i < n_tr + n_val else 'target_test')
        rows.append({
            'id': f'T{i:03d}', 'orig_row': i, 'split': split,
            'x1': repr(float(Xt[i, 0])), 'x2': repr(float(Xt[i, 1])),
            'y_srcA': '', 'y_srcB': '', 'y_target': repr(float(yt[i])),
            'formula_srcA': '', 'formula_srcB': '', 'formula_target': FORMULAS['target'],
            'canonical_identity': f'{float(Xt[i, 0]).hex()}|{float(Xt[i, 1]).hex()}',
        })

    with OUT.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print('wrote', OUT, OUT.stat().st_size, 'bytes', len(rows), 'rows',
          'sha256', hashlib.sha256(OUT.read_bytes()).hexdigest())


if __name__ == '__main__':
    main()
