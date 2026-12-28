# -*- coding: utf-8 -*-
"""第14讲严格数据加载器：列/行数/ID/角色/冻结值一致性，全部报 DataError。"""
from __future__ import annotations

import csv
import math
from pathlib import Path

import lec14_core as core


def _read(path, required):
    path = Path(path)
    if not path.exists():
        raise core.DataError(f'找不到数据文件：{path}')
    with path.open(encoding='utf-8', newline='') as f:
        rd = csv.reader(f)
        raw = list(rd)
    if not raw:
        raise core.DataError(f'{path.name} 为空')
    header = [h.strip() for h in raw[0]]
    if len(set(header)) != len(header):
        raise core.DataError(f'{path.name} 表头重复：{header}')
    missing = [k for k in required if k not in header]
    if missing:
        raise core.DataError(f'{path.name} 缺必需列：{missing}')
    rows = []
    for i, line in enumerate(raw[1:], 2):
        if not line or all(not c.strip() for c in line):
            continue
        if len(line) != len(header):
            raise core.DataError(f'{path.name} 第 {i} 行列数 {len(line)} != 表头 {len(header)}')
        rows.append({k: line[j].strip() for j, k in enumerate(header)})
    return rows


def _fnum(row, key, name):
    raw = row.get(key, '')
    if raw == '':
        raise core.DataError(f'{name}.{key} 为空')
    try:
        v = float(raw)
    except (TypeError, ValueError):
        raise core.DataError(f'{name}.{key} 非数值：{raw!r}')
    if not math.isfinite(v):
        raise core.DataError(f'{name}.{key} 非有限：{raw!r}')
    return v


def _int(row, key, name):
    v = _fnum(row, key, name)
    if abs(v - round(v)) > 0:
        raise core.DataError(f'{name}.{key} 必须是整数：{v!r}')
    return int(round(v))


def load_candidates(path):
    rows = _read(path, ['id', 'source_row', 'x', 'T', 'feasible', 'unit_cost'])
    if len(rows) != 41:
        raise core.DataError(f'candidates 必须 41 行，得到 {len(rows)}')
    out = []
    for i, r in enumerate(rows):
        cid = r['id']
        if cid != f'C{i:03d}':
            raise core.DataError(f'candidates 第 {i + 1} 行 ID 应为 C{i:03d}，得到 {cid!r}')
        src = _int(r, 'source_row', cid)
        if src != i:
            raise core.DataError(f'{cid}.source_row 应为 {i}，得到 {src}')
        x = _fnum(r, 'x', cid)
        T = _fnum(r, 'T', cid)
        if abs(x - i / 40.0) > 1e-12:
            raise core.DataError(f'{cid}.x 应为 i/40={i / 40.0!r}，得到 {x!r}')
        if abs(T - (400.0 + 200.0 * x)) > 1e-9:
            raise core.DataError(f'{cid}.T 应为 400+200x，得到 {T!r}')
        feas = _int(r, 'feasible', cid)
        if feas != int(420.0 <= T <= 580.0):
            raise core.DataError(f'{cid}.feasible 与 420—580°C 不一致')
        cost = _fnum(r, 'unit_cost', cid)
        if cost != 1.0:
            raise core.DataError(f'{cid}.unit_cost 必须为 1')
        out.append({'id': cid, 'source_row': src, 'x': x, 'T': T,
                    'feasible': bool(feas), 'unit_cost': cost})
    feas_ids = [r['id'] for r in out if r['feasible']]
    if feas_ids != [f'C{i:03d}' for i in range(4, 37)]:
        raise core.DataError('可行候选必须是 C004—C036 共 33 个')
    return out


def load_oracle(path, candidates):
    rows = _read(path, ['id', 'x', 'T', 'f', 'eps', 'y', 'feasible'])
    if len(rows) != 41:
        raise core.DataError(f'oracle 必须 41 行，得到 {len(rows)}')
    ids = [r['id'] for r in rows]
    expected_ids = [f'C{i:03d}' for i in range(41)]
    if sorted(ids) != expected_ids or len(set(ids)) != 41:
        raise core.DataError('oracle ID 必须唯一且完整覆盖 C000—C040')
    import numpy as np
    expected_eps = np.random.default_rng(202614).standard_normal(41)
    by_id = {c['id']: c for c in candidates}
    out = []
    for r in rows:
        cid = r['id']
        if cid not in by_id:
            raise core.DataError(f'oracle 未知 ID {cid!r}')
        c = by_id[cid]
        x, T = _fnum(r, 'x', cid), _fnum(r, 'T', cid)
        if abs(x - c['x']) > 1e-15 or abs(T - c['T']) > 1e-12:
            raise core.DataError(f'{cid} 的 x/T 与公开特征不一致')
        f = _fnum(r, 'f', cid)
        eps = _fnum(r, 'eps', cid)
        y = _fnum(r, 'y', cid)
        if abs(f - (0.4 + 0.6 * math.sin(2 * math.pi * x) + 0.3 * x)) > 1e-12:
            raise core.DataError(f'{cid}.f 与冻结函数不一致')
        if abs(y - (f + 0.08 * eps)) > 1e-12:
            raise core.DataError(f'{cid}.y 与 f+0.08eps 不一致')
        if abs(eps - float(expected_eps[int(cid[1:])])) > 1e-12:
            raise core.DataError(f'{cid}.eps 与冻结 seed 202614 的噪声序列不一致')
        flag = _int(r, 'feasible', cid)
        if bool(flag) != c['feasible']:
            raise core.DataError(f'{cid}.feasible 与公开特征不一致')
        out.append({'id': cid, 'x': x, 'T': T, 'f': f, 'eps': eps, 'y': y,
                    'feasible': bool(flag)})
    return out


def load_initial(path):
    rows = _read(path, ['group', 'slot', 'id', 'random_seed'])
    if len(rows) != 15:
        raise core.DataError(f'initial_designs 必须 15 行，得到 {len(rows)}')
    out = []
    for r in rows:
        g = _int(r, 'group', 'initial')
        slot = _int(r, 'slot', 'initial')
        cid = r['id']
        seed = _int(r, 'random_seed', 'initial')
        core.validate_candidate_id(cid)
        if g not in (1, 2, 3, 4, 5) or slot not in (1, 2, 3):
            raise core.DataError(f'initial 组/槽位非法：group={g}, slot={slot}')
        out.append({'group': g, 'slot': slot, 'id': cid, 'random_seed': seed})
    if len({(r['group'], r['slot']) for r in out}) != 15:
        raise core.DataError('initial 每组槽位必须唯一（1—3）')
    for g in range(1, 6):
        rs = sorted([r for r in out if r['group'] == g], key=lambda r: r['slot'])
        if [r['slot'] for r in rs] != [1, 2, 3]:
            raise core.DataError(f'第 {g} 组槽位必须为 1/2/3')
    return out


def load_pareto(path):
    rows = _read(path, ['id', 'strength_MPa', 'cost_unit'])
    if len(rows) != 6:
        raise core.DataError(f'pareto_points 必须 6 行，得到 {len(rows)}')
    expected = {'P1': (500, 2), 'P2': (600, 3), 'P3': (550, 4),
               'P4': (650, 5), 'P5': (600, 3), 'P6': (700, 7)}
    out = []
    seen = set()
    for r in rows:
        pid = r['id']
        if pid not in expected:
            raise core.DataError(f'未知 Pareto ID {pid!r}')
        if pid in seen:
            raise core.DataError(f'Pareto ID 重复：{pid}')
        seen.add(pid)
        s = _fnum(r, 'strength_MPa', pid)
        c = _fnum(r, 'cost_unit', pid)
        if (s, c) != expected[pid]:
            raise core.DataError(f'{pid} 的强度/成本与冻结主例不一致：{(s, c)}')
        out.append([pid, s, c])
    if seen != set(expected):
        raise core.DataError('Pareto 必须完整包含 P1—P6')
    return out


def load_tuning(path, expected=60, offset=0):
    rows = _read(path, ['id', 'group', 'rep', 'x', 'y'])
    if len(rows) != expected:
        raise core.DataError(f'tuning 必须 {expected} 行，得到 {len(rows)}')
    out = []
    for i, r in enumerate(rows):
        row = offset + i
        hid = r['id']
        if hid != f'H{row:03d}':
            raise core.DataError(f'tuning 第 {i + 1} 行 ID 应为 H{row:03d}，得到 {hid!r}')
        g = _int(r, 'group', hid)
        rep = _int(r, 'rep', hid)
        if g != row // 3 or rep != row % 3:
            raise core.DataError(f'{hid} 的 group/rep 与 row=3g+r 不一致')
        x = _fnum(r, 'x', hid)
        if abs(x - row / 59.0) > 1e-12:
            raise core.DataError(f'{hid}.x 应为 row/59，得到 {x!r}')
        out.append({'id': hid, 'group': g, 'rep': rep, 'x': x,
                    'y': _fnum(r, 'y', hid)})
    return out


def load_manual(path, required):
    return _read(path, required)


def load_all(data_dir, proto):
    data_dir = Path(data_dir)
    cand = load_candidates(data_dir / 'candidates.csv')
    oracle = load_oracle(data_dir / 'oracle.csv', cand)
    init = load_initial(data_dir / 'initial_designs.csv')
    if len({(r['group'], r['random_seed']) for r in init}) != 5:
        raise core.DataError('initial_designs 必须有 5 组不同随机种子')
    proto_groups = {d['group']: d for d in proto['initial_designs']}
    for g, d in proto_groups.items():
        rs = sorted([r for r in init if r['group'] == g], key=lambda r: r['slot'])
        if [r['id'] for r in rs] != list(d['ids']):
            raise core.DataError(f'第 {g} 组初始点/顺序与协议不一致：{[r["id"] for r in rs]}')
        if any(r['random_seed'] != d['random_seed'] for r in rs):
            raise core.DataError(f'第 {g} 组 random_seed 与协议不一致')
    pareto = load_pareto(data_dir / 'pareto_points.csv')
    return {'candidates': cand, 'oracle': oracle, 'initial': init, 'pareto': pareto}
