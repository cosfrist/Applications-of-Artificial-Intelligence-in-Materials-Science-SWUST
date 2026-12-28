# -*- coding: utf-8 -*-
"""生成第13讲冻结教学数据（一次性，seed 202613）。

随机调用顺序严格按协议：先 6 个 standard_normal（O01—O05 + O06），
再 101 个 standard_normal（D000—D100 的新观测噪声）。
已存在且内容一致则不覆盖；不一致则拒绝。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'core'))
import lec13_core as core  # noqa: E402

PROTO = HERE / 'protocol.json'
DATA = HERE / 'data'
FIELDS = ['id', 'source_row', 'role', 'x', 'T_degC', 'y', 'true_f', 'noise_eps', 'noise_std']


def f(x):
    return 0.4 + 0.6 * np.sin(2 * np.pi * x) + 0.3 * x


def build(proto):
    seed = int(proto['data']['seed'])
    sig = float(proto['data']['true_sigma'])
    rng = np.random.default_rng(seed)
    eps6 = rng.standard_normal(6)
    eps_grid = rng.standard_normal(101)
    xi = np.array(proto['data']['training_initial']['x'], float)
    ids = proto['data']['training_initial']['ids']
    rows_tr = []
    for i, (pid, x) in enumerate(zip(ids, xi), 1):
        rows_tr.append({'id': pid, 'source_row': i, 'role': 'training_initial',
                        'x': repr(float(x)), 'T_degC': repr(400.0 + 200.0 * float(x)),
                        'y': repr(float(f(x) + sig * eps6[i - 1])), 'true_f': repr(float(f(x))),
                        'noise_eps': repr(float(eps6[i - 1])), 'noise_std': repr(sig)})
    nx = float(proto['data']['new_observation']['x'])
    row_new = {'id': proto['data']['new_observation']['id'], 'source_row': 1,
               'role': 'new_observation', 'x': repr(nx), 'T_degC': repr(400.0 + 200.0 * nx),
               'y': repr(float(f(nx) + sig * eps6[5])), 'true_f': repr(float(f(nx))),
               'noise_eps': repr(float(eps6[5])), 'noise_std': repr(sig)}
    rows_grid = []
    for j in range(101):
        x = j / 100.0
        rows_grid.append({'id': f'D{j:03d}', 'source_row': j + 1, 'role': 'diagnostic_grid',
                          'x': repr(x), 'T_degC': repr(400.0 + 200.0 * x),
                          'y': repr(float(f(x) + sig * eps_grid[j])), 'true_f': repr(float(f(x))),
                          'noise_eps': repr(float(eps_grid[j])), 'noise_std': repr(sig)})
    return rows_tr, row_new, rows_grid


def main():
    proto = core.load_protocol(PROTO)
    tr, new, grid = build(proto)
    DATA.mkdir(parents=True, exist_ok=True)
    plan = [('training_initial.csv', tr, FIELDS),
            ('new_observation.csv', [new], FIELDS),
            ('diagnostic_grid.csv', grid, FIELDS)]
    for name, rows, fields in plan:
        path = DATA / name
        txt = _render(rows, fields)
        if path.exists():
            if path.read_text(encoding='utf-8') == txt:
                core.safe_print(f'{name}: exists, identical')
                continue
            core.safe_print(f'{name}: exists but differs -> refuse to overwrite', file=sys.stderr)
            return 2
        path.write_text(txt, encoding='utf-8')
        core.safe_print(f'{name}: written {path.stat().st_size} B sha={core.sha256(path)[:16]}')
    return 0


def _render(rows, fields):
    import io
    import csv as _csv
    buf = io.StringIO()
    w = _csv.DictWriter(buf, fieldnames=fields, lineterminator='\n')
    w.writeheader()
    for r in rows:
        w.writerow({k: r[k] for k in fields})
    return buf.getvalue()


if __name__ == '__main__':
    raise SystemExit(main())
