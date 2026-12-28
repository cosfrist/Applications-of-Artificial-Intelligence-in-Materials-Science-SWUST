# -*- coding: utf-8 -*-
"""第13讲严格数据加载器：三入口共用，角色/ID/列/行数/冻结值一致性校验。

设计要点
- 每个文件只允许一个角色；训练入口只拿到 training 数组，诊断真值不进入 fit。
- ID 在文件内唯一且跨文件不冲突；source_row 必须是 1..n 的顺序原行号。
- x/T/true_f/y/噪声按冻结协议核对；不把“同位置”与“同 ID”混为一谈。
- 所有数值有限；列缺失/多角色/错行数/错值都抛 DataError。
"""
from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np

from lec13_core import DataError, num

REQUIRED = ['id', 'source_row', 'role', 'x', 'T_degC', 'y', 'true_f', 'noise_eps', 'noise_std']
ROLES = {'training_initial': 'training_initial.csv',
         'new_observation': 'new_observation.csv',
         'diagnostic_grid': 'diagnostic_grid.csv'}


def _read(path):
    path = Path(path)
    if not path.exists():
        raise DataError(f'缺少数据文件：{path.name}')
    with path.open(encoding='utf-8', newline='') as f:
        reader = csv.reader(f)
        try:
            header = [h.strip() for h in next(reader)]
        except StopIteration:
            raise DataError(f'{path.name} 为空') from None
        if len(set(header)) != len(header):
            dup = sorted({h for h in header if header.count(h) > 1})
            raise DataError(f'{path.name} 存在重复表头：{dup}')
        missing = [c for c in REQUIRED if c not in header]
        if missing:
            raise DataError(f'{path.name} 缺列：{missing}')
        rows = []
        for lineno, vals in enumerate(reader, start=2):
            if len(vals) != len(header):
                raise DataError(f'{path.name} 第 {lineno} 行有 {len(vals)} 列，'
                                f'表头为 {len(header)} 列；行列数量歧义')
            vals = [v.strip() for v in vals]
            if all(v == '' for v in vals):
                raise DataError(f'{path.name} 第 {lineno} 行为空行')
            rows.append(dict(zip(header, vals)))
    if not rows:
        raise DataError(f'{path.name} 为空')
    return rows


def _fnum(value, role, i, col):
    if value is None or str(value).strip() == '':
        raise DataError(f'{role} 第 {i} 行列 {col} 缺值')
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise DataError(f'{role} 第 {i} 行列 {col} 不是数值：{value!r}') from None
    return num(v, f'{role}.{col}[{i}]')


def _check_ids(rows, role, seen):
    ids = []
    for r in rows:
        pid = (r['id'] or '').strip()
        if not pid:
            raise DataError(f'{role} 存在空 ID')
        if any(ch.isspace() for ch in pid):
            raise DataError(f'{role} ID 含空白：{pid!r}')
        if pid in ids:
            raise DataError(f'{role} 内重复 ID：{pid}')
        if pid in seen:
            raise DataError(f'跨文件重复 ID：{pid}')
        ids.append(pid)
        seen.add(pid)
    return ids


def _check_rows(rows, role, n, x_expected, proto):
    if len(rows) != n:
        raise DataError(f'{role} 行数 {len(rows)} != {n}')
    sig = float(proto['data']['true_sigma'])
    for i, r in enumerate(rows, 1):
        if r['role'] != role:
            raise DataError(f'{role} 第 {i} 行角色为 {r["role"]!r}，角色混入')
        try:
            src = int(r['source_row'])
        except (TypeError, ValueError):
            raise DataError(f'{role} 第 {i} 行 source_row 不是整数')
        if src != i:
            raise DataError(f'{role} source_row 必须为 1..{n} 顺序，第 {i} 行为 {src}')
        x = _fnum(r['x'], role, i, 'x')
        if x_expected is not None and abs(x - x_expected[i - 1]) > 1e-12:
            raise DataError(f'{role} 第 {i} 行 x={x!r} 与冻结协议 {x_expected[i-1]!r} 不一致')
        T = _fnum(r['T_degC'], role, i, 'T_degC')
        if abs(T - (400.0 + 200.0 * x)) > 1e-9:
            raise DataError(f'{role} 第 {i} 行 T 与 400+200x 不一致')
        f = _fnum(r['true_f'], role, i, 'true_f')
        f_expect = 0.4 + 0.6 * math.sin(2 * math.pi * x) + 0.3 * x
        if abs(f - f_expect) > 1e-9:
            raise DataError(f'{role} 第 {i} 行 true_f 与冻结函数不一致')
        y = _fnum(r['y'], role, i, 'y')
        eps = _fnum(r['noise_eps'], role, i, 'noise_eps')
        sd = _fnum(r['noise_std'], role, i, 'noise_std')
        if abs(sd - sig) > 1e-12:
            raise DataError(f'{role} 第 {i} 行 noise_std={sd} 与协议 {sig} 不一致')
        if abs(y - (f + sig * eps)) > 1e-9:
            raise DataError(f'{role} 第 {i} 行 y 与 true_f+σ·eps 不一致')


def load_all(data_dir, proto):
    data_dir = Path(data_dir)
    tr_rows = _read(data_dir / 'training_initial.csv')
    new_rows = _read(data_dir / 'new_observation.csv')
    grid_rows = _read(data_dir / 'diagnostic_grid.csv')
    seen = set()
    _check_ids(tr_rows, 'training_initial', seen)
    _check_ids(new_rows, 'new_observation', seen)
    _check_ids(grid_rows, 'diagnostic_grid', seen)
    xi = proto['data']['training_initial']['x']
    nx = proto['data']['new_observation']['x']
    _check_rows(tr_rows, 'training_initial', len(xi), [float(v) for v in xi], proto)
    _check_rows(new_rows, 'new_observation', 1, [float(nx)], proto)
    _check_rows(grid_rows, 'diagnostic_grid', 101, [j / 100.0 for j in range(101)], proto)
    X = np.array([[_fnum(r['x'], 'training_initial', i, 'x')] for i, r in enumerate(tr_rows, 1)])
    y = np.array([_fnum(r['y'], 'training_initial', i, 'y') for i, r in enumerate(tr_rows, 1)])
    Xn = np.array([[_fnum(r['x'], 'new_observation', i, 'x')] for i, r in enumerate(new_rows, 1)])
    yn = _fnum(new_rows[0]['y'], 'new_observation', 1, 'y')
    Xg = np.array([[_fnum(r['x'], 'diagnostic_grid', i, 'x')] for i, r in enumerate(grid_rows, 1)])
    fg = np.array([_fnum(r['true_f'], 'diagnostic_grid', i, 'true_f') for i, r in enumerate(grid_rows, 1)])
    yg = np.array([_fnum(r['y'], 'diagnostic_grid', i, 'y') for i, r in enumerate(grid_rows, 1)])
    # 训练入口只暴露训练数组；诊断真值另存，调用方不能把它传给 fit
    return {'train_rows': tr_rows, 'new_rows': new_rows, 'grid_rows': grid_rows,
            'X': X, 'y': y, 'Xn': Xn, 'yn': yn, 'Xg': Xg, 'fg': fg, 'yg': yg,
            'ids': {'train': [r['id'] for r in tr_rows], 'new': [r['id'] for r in new_rows],
                    'grid': [r['id'] for r in grid_rows]}}
