# -*- coding: utf-8 -*-
"""第15讲 训练点与独立诊断点：按冻结规则生成、落盘、加载并核身份。

训练：内部 12×12=144（ξ=i/13, τ=j/13）、IC 21（ξ=i/20）、左右 BC 各 21（τ=j/20）。
诊断：内部 41×21=861（ξ=(i+.5)/41, τ=(j+.5)/21）、IC 41（ξ=i/43）、左右 BC 各 21（τ=j/23）。
诊断点与训练点不重合（精确比较），用于教学独立诊断，不称新封存 test。

load_points 逐行核：列名、ID 完整集合与顺序、角色/index/side、坐标与物理尺度、有限值、
训练/诊断不重合。任何一项不符都抛 DataError（可读中文），不删除重复、不补缺、不静默展平。
"""
from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np

import lec15_core as core

TRAIN_FIELDS = ['role', 'index', 'id', 'xi', 'tau', 'x_m', 't_s']
DIAG_I_FIELDS = ['id', 'xi', 'tau', 'x_m', 't_s']
DIAG_IC_FIELDS = ['id', 'xi', 'tau', 'x_m', 't_s']
DIAG_BC_FIELDS = ['id', 'side', 'xi', 'tau', 'x_m', 't_s']
TOL = 1e-15


def build_training():
    rows = []
    i = 0
    for a in range(1, 13):
        for b in range(1, 13):
            i += 1
            rows.append({'role': 'interior', 'index': i, 'xi': a / 13, 'tau': b / 13,
                         'id': f'T-I{i:03d}'})
    ic = []
    for k in range(0, 21):
        ic.append({'role': 'ic', 'index': k + 1, 'xi': k / 20, 'tau': 0.0,
                   'id': f'T-C{k + 1:03d}'})
    bl, br = [], []
    for j in range(0, 21):
        bl.append({'role': 'bc_left', 'index': j + 1, 'xi': 0.0, 'tau': j / 20,
                   'id': f'T-BL{j + 1:03d}'})
        br.append({'role': 'bc_right', 'index': j + 1, 'xi': 1.0, 'tau': j / 20,
                   'id': f'T-BR{j + 1:03d}'})
    rows += ic + bl + br
    for r in rows:
        r['x_m'] = r['xi'] * core.L_M
        r['t_s'] = r['tau'] * core.T0_S
    return rows


def build_diag():
    inner = []
    k = 0
    for i in range(0, 41):
        for j in range(0, 21):
            k += 1
            inner.append({'id': f'D{k:04d}', 'xi': (i + 0.5) / 41,
                          'tau': (j + 0.5) / 21})
    ic = []
    for i in range(1, 42):
        ic.append({'id': f'IC{i:03d}', 'xi': i / 43, 'tau': 0.0})
    bc = []
    for j in range(1, 22):
        bc.append({'id': f'BCL{j:02d}', 'side': 'left', 'xi': 0.0, 'tau': j / 23})
        bc.append({'id': f'BCR{j:02d}', 'side': 'right', 'xi': 1.0, 'tau': j / 23})
    for r in inner + ic + bc:
        r['x_m'] = r['xi'] * core.L_M
        r['t_s'] = r['tau'] * core.T0_S
    return {'interior': inner, 'ic': ic, 'bc': bc}


def arrays(rows):
    xi = np.array([float(r['xi']) for r in rows], dtype=float)
    tau = np.array([float(r['tau']) for r in rows], dtype=float)
    return xi, tau


def ids(rows):
    return [r['id'] for r in rows]


def training_arrays(rows):
    by = {'interior': [], 'ic': [], 'bc_left': [], 'bc_right': []}
    for r in rows:
        if r['role'] not in by:
            raise core.DataError(f'training_points.csv 角色非法：{r["role"]!r}')
        by[r['role']].append(r)
    xi_i, tau_i = arrays(by['interior'])
    xi_c, tau_c = arrays(by['ic'])
    xi_l, tau_l = arrays(by['bc_left'])
    xi_r, tau_r = arrays(by['bc_right'])
    xi_b = np.concatenate([xi_l, xi_r])
    tau_b = np.concatenate([tau_l, tau_r])
    side = np.array(['left'] * len(xi_l) + ['right'] * len(xi_r))
    return {'interior': (xi_i, tau_i), 'ic': (xi_c, tau_c),
            'bc': (xi_b, tau_b), 'bc_side': side}


def diag_arrays(d):
    xi_i, tau_i = arrays(d['interior'])
    xi_c, tau_c = arrays(d['ic'])
    xi_b, tau_b = arrays(d['bc'])
    side = np.array([r['side'] for r in d['bc']])
    return {'interior': (xi_i, tau_i), 'ic': (xi_c, tau_c),
            'bc': (xi_b, tau_b), 'bc_side': side,
            'ids': {'interior': ids(d['interior']), 'ic': ids(d['ic']),
                    'bc': ids(d['bc'])}}


def write_points(root, train_rows, diag):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    core.write_csv(root / 'training_points.csv', train_rows, TRAIN_FIELDS)
    core.write_csv(root / 'diagnostic_interior.csv', diag['interior'], DIAG_I_FIELDS)
    core.write_csv(root / 'diagnostic_ic.csv', diag['ic'], DIAG_IC_FIELDS)
    core.write_csv(root / 'diagnostic_bc.csv', diag['bc'], DIAG_BC_FIELDS)


# ── 严格读取 ─────────────────────────────────────────────────
def _header(path):
    try:
        with Path(path).open(encoding='utf-8-sig', newline='') as f:
            return next(csv.reader(f), [])
    except OSError as exc:
        raise core.DataError(f'点表不可读：{path}（{exc}）') from None


def _require_fields(path, fields, role):
    got = _header(path)
    if got != fields:
        raise core.DataError(f'{role} 列名不符：期望 {fields}，得到 {got}')


def _cell(row, key, path, lineno, role):
    if key not in row or row[key] is None:
        raise core.DataError(f'{role} 第 {lineno} 行缺列 {key}')
    raw = str(row[key]).strip()
    if raw == '':
        raise core.DataError(f'{role} 第 {lineno} 行 {key} 为空')
    try:
        v = float(raw)
    except ValueError:
        raise core.DataError(f'{role} 第 {lineno} 行 {key} 不是数值：{raw!r}') from None
    if not math.isfinite(v):
        raise core.DataError(f'{role} 第 {lineno} 行 {key} 非有限：{raw!r}')
    return v


def _int_cell(row, key, path, lineno, role):
    raw = str(row.get(key, '')).strip()
    if raw == '':
        raise core.DataError(f'{role} 第 {lineno} 行 {key} 为空')
    try:
        v = int(raw)
    except ValueError:
        raise core.DataError(f'{role} 第 {lineno} 行 {key} 不是整数：{raw!r}') from None
    return v


def _cmp(name, got, want, where):
    if abs(got - want) > TOL:
        raise core.DataError(f'{where} {name}={got!r} 与冻结网格 {want!r} 不一致')


def _check_rows(rows, expected, role, fields):
    if len(rows) != len(expected):
        raise core.DataError(f'{role} 行数应为 {len(expected)}，得到 {len(rows)}')
    for k, (r, e) in enumerate(zip(rows, expected), start=2):
        if r['id'] != e['id']:
            raise core.DataError(f'{role} 第 {k} 行 id={r["id"]!r}，按冻结顺序应为 {e["id"]!r}')
        if 'role' in fields and r['role'] != e['role']:
            raise core.DataError(f'{role} 第 {k} 行 role={r["role"]!r}，应为 {e["role"]!r}')
        if 'index' in fields and _int_cell(r, 'index', role, k, role) != e['index']:
            raise core.DataError(f'{role} 第 {k} 行 index 与冻结顺序不一致')
        if 'side' in fields and r.get('side') != e['side']:
            raise core.DataError(f'{role} 第 {k} 行 side={r.get("side")!r}，应为 {e["side"]!r}')
        for key in ('xi', 'tau', 'x_m', 't_s'):
            _cmp(key, _cell(r, key, role, k, role), e[key], f'{role} 第 {k} 行')


def load_points(root, train_rows=None):
    root = Path(root)
    tp = root / 'training_points.csv'
    ip = root / 'diagnostic_interior.csv'
    cp = root / 'diagnostic_ic.csv'
    bp = root / 'diagnostic_bc.csv'
    _require_fields(tp, TRAIN_FIELDS, 'training_points.csv')
    _require_fields(ip, DIAG_I_FIELDS, 'diagnostic_interior.csv')
    _require_fields(cp, DIAG_IC_FIELDS, 'diagnostic_ic.csv')
    _require_fields(bp, DIAG_BC_FIELDS, 'diagnostic_bc.csv')

    tr = core.read_csv(tp)
    diag = {'interior': core.read_csv(ip), 'ic': core.read_csv(cp), 'bc': core.read_csv(bp)}

    _check_rows(tr, build_training(), 'training_points.csv', TRAIN_FIELDS)
    exp = build_diag()
    _check_rows(diag['interior'], exp['interior'], 'diagnostic_interior.csv', DIAG_I_FIELDS)
    _check_rows(diag['ic'], exp['ic'], 'diagnostic_ic.csv', DIAG_IC_FIELDS)
    _check_rows(diag['bc'], exp['bc'], 'diagnostic_bc.csv', DIAG_BC_FIELDS)

    # 诊断点不得与训练点重合（坐标逐一比较，不用集合去重掩盖重复）
    train_xy = {(round(float(r['xi']), 15), round(float(r['tau']), 15)) for r in tr}
    for key in ('interior', 'ic', 'bc'):
        for r in diag[key]:
            xy = (round(float(r['xi']), 15), round(float(r['tau']), 15))
            if xy in train_xy:
                raise core.DataError(f'诊断点与训练点重合：{key} {r["id"]} {xy}')
        pairs = [(round(float(r['xi']), 15), round(float(r['tau']), 15)) for r in diag[key]]
        if len(set(pairs)) != len(pairs):
            raise core.DataError(f'{key} 诊断点存在重复坐标')
    return {'train_rows': tr, 'train': training_arrays(tr),
            'diag': diag, 'diag_arrays': diag_arrays(diag)}
