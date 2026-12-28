# -*- coding: utf-8 -*-
"""生成第14讲冻结数据（候选/公开特征、oracle、初始设计、Pareto、调参、回填样例）。"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'

FIELDS_CAND = ['id', 'source_row', 'x', 'T', 'feasible', 'unit_cost']
FIELDS_ORACLE = ['id', 'x', 'T', 'f', 'eps', 'y', 'feasible']


def write_csv(path, rows, fields):
    with Path(path).open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(202614)
    eps = rng.standard_normal(41)
    cand, oracle = [], []
    for i in range(41):
        cid = f'C{i:03d}'
        x = i / 40.0
        T = 400.0 + 200.0 * x
        feasible = 420.0 <= T <= 580.0
        f = 0.4 + 0.6 * math.sin(2 * math.pi * x) + 0.3 * x
        y = f + 0.08 * float(eps[i])
        cand.append({'id': cid, 'source_row': i, 'x': repr(x), 'T': repr(T),
                     'feasible': int(feasible), 'unit_cost': '1'})
        oracle.append({'id': cid, 'x': repr(x), 'T': repr(T), 'f': repr(f),
                       'eps': repr(float(eps[i])), 'y': repr(y),
                       'feasible': int(feasible)})
    write_csv(DATA / 'candidates.csv', cand, FIELDS_CAND)
    write_csv(DATA / 'oracle.csv', oracle, FIELDS_ORACLE)

    designs = [(1, ['C004', 'C020', 'C036'], 20261401),
               (2, ['C006', 'C018', 'C032'], 20261402),
               (3, ['C008', 'C022', 'C034'], 20261403),
               (4, ['C010', 'C024', 'C030'], 20261404),
               (5, ['C011', 'C026', 'C035'], 20261405)]
    rows = []
    for g, ids, seed in designs:
        for slot, cid in enumerate(ids, 1):
            rows.append({'group': g, 'slot': slot, 'id': cid, 'random_seed': seed})
    write_csv(DATA / 'initial_designs.csv', rows,
              ['group', 'slot', 'id', 'random_seed'])

    pareto = [('P1', 500, 2), ('P2', 600, 3), ('P3', 550, 4),
              ('P4', 650, 5), ('P5', 600, 3), ('P6', 700, 7)]
    write_csv(DATA / 'pareto_points.csv',
              [{'id': a, 'strength_MPa': b, 'cost_unit': c} for a, b, c in pareto],
              ['id', 'strength_MPa', 'cost_unit'])

    trng = np.random.default_rng(20261499)
    teps = trng.standard_normal(60)
    trows = []
    for i in range(60):
        g, r = divmod(i, 3)
        x = i / 59.0
        y = 0.5 + 1.2 * x - 0.7 * x * x + 0.05 * float(teps[i])
        trows.append({'id': f'H{i:03d}', 'group': g, 'rep': r,
                      'x': repr(x), 'y': repr(y)})
    write_csv(DATA / 'tuning.csv', trows, ['id', 'group', 'rep', 'x', 'y'])
    write_csv(DATA / 'tuning_dev.csv', [r for r in trows if r['group'] < 16],
              ['id', 'group', 'rep', 'x', 'y'])
    write_csv(DATA / 'tuning_test.csv', [r for r in trows if r['group'] >= 16],
              ['id', 'group', 'rep', 'x', 'y'])

    legal = [
        {'request_id': 'R001', 'candidate_id': 'C004', 'measurement_id': 'M001',
         'status': 'available', 'request_tick': 0, 'available_tick': 1,
         'value': '0.52', 'unit': '无量纲代理', 'cost': 1, 'source': 'L14课堂回放',
         'operator_verified': 'yes', 'note': ''},
        {'request_id': 'R002', 'candidate_id': 'C020', 'measurement_id': 'M002',
         'status': 'available', 'request_tick': 2, 'available_tick': 3,
         'value': '0.60', 'unit': '无量纲代理', 'cost': 1, 'source': 'L14课堂回放',
         'operator_verified': 'yes', 'note': ''},
        {'request_id': 'R003', 'candidate_id': 'C012', 'measurement_id': 'M003',
         'status': 'failed', 'request_tick': 4, 'available_tick': 5,
         'value': '', 'unit': '', 'cost': 1, 'source': '预设服务失败',
         'operator_verified': 'yes', 'note': '教学协议预冻失败，不重试'},
        {'request_id': 'R004', 'candidate_id': 'C028', 'measurement_id': 'M004',
         'status': 'pending', 'request_tick': 6, 'available_tick': 8,
         'value': '', 'unit': '', 'cost': 1, 'source': 'L14课堂回放',
         'operator_verified': 'yes', 'note': '2 tick 延迟，未出标签'},
    ]
    fields = ['request_id', 'candidate_id', 'measurement_id', 'status',
              'request_tick', 'available_tick', 'value', 'unit', 'cost',
              'source', 'operator_verified', 'note']
    write_csv(DATA / 'manual_fill_legal.csv', legal, fields)

    def bad(**kw):
        base = {'request_id': 'R9', 'candidate_id': 'C004', 'measurement_id': 'M9',
                'status': 'available', 'request_tick': 8, 'available_tick': 9,
                'value': '0.5', 'unit': '无量纲代理', 'cost': 1,
                'source': '错误样例', 'operator_verified': 'yes', 'note': ''}
        base.update(kw)
        return base
    bads = [
        bad(request_id='R005', measurement_id='M005'),                    # 合法基线
        bad(request_id='R006', candidate_id='C999', measurement_id='M005'),  # 未知候选 + 重复
        bad(request_id='R007', measurement_id='M006', request_tick=10, available_tick=9),
        bad(request_id='R008', measurement_id='M007', value='nan'),       # 非有限
        bad(request_id='R009', measurement_id='M008', status='pending', value='0.5'),
        bad(request_id='R010', measurement_id='M009', status='success'),
        bad(request_id='R011', measurement_id='M010', value=''),
        bad(request_id='R012', measurement_id='M011', unit='eV',
            operator_verified='no'),
    ]
    write_csv(DATA / 'manual_fill_bad.csv', bads, fields)
    mixed = [legal[0],
             bad(request_id='R999', candidate_id='C004', measurement_id='M999',
                 value='nan', unit='eV')]
    write_csv(DATA / 'manual_fill_mixed.csv', mixed, fields)

    repeats = [
        {'sample_id': 'S020', 'measurement_id': 'R020-1', 'candidate_id': 'C020',
         'x': '0.5', 'T': '500', 'unit': '无量纲代理', 'y': '0.58', 'cost': 1,
         'request_tick': 0, 'available_tick': 1, 'same_condition': 1},
        {'sample_id': 'S020', 'measurement_id': 'R020-2', 'candidate_id': 'C020',
         'x': '0.5', 'T': '500', 'unit': '无量纲代理', 'y': '0.62', 'cost': 1,
         'request_tick': 2, 'available_tick': 3, 'same_condition': 1},
        {'sample_id': 'S020', 'measurement_id': 'R020-3', 'candidate_id': 'C020',
         'x': '0.5', 'T': '500', 'unit': '无量纲代理', 'y': '0.55', 'cost': 1,
         'request_tick': 4, 'available_tick': 5, 'same_condition': 1},
        {'sample_id': 'S026', 'measurement_id': 'R026-1', 'candidate_id': 'C026',
         'x': '0.65', 'T': '530', 'unit': '无量纲代理', 'y': '0.41', 'cost': 1,
         'request_tick': 6, 'available_tick': 7, 'same_condition': 0},
    ]
    write_csv(DATA / 'repeat_fixture.csv', repeats,
              ['sample_id', 'measurement_id', 'candidate_id', 'x', 'T', 'unit',
               'y', 'cost', 'request_tick', 'available_tick', 'same_condition'])

    meta = {'candidates': 41, 'feasible': 33, 'oracle_seed': 202614,
            'noise_std': 0.08, 'tuning_seed': 20261499,
            'tuning_rows': 60,
            'files': {}}
    for name in ('candidates.csv', 'oracle.csv', 'initial_designs.csv',
                 'pareto_points.csv', 'tuning.csv', 'tuning_dev.csv', 'tuning_test.csv',
                 'manual_fill_legal.csv', 'manual_fill_bad.csv',
                 'manual_fill_mixed.csv', 'repeat_fixture.csv'):
        p = DATA / name
        import hashlib
        meta['files'][name] = {'bytes': p.stat().st_size,
                               'sha256': hashlib.sha256(p.read_bytes()).hexdigest()}
    (DATA / 'data_manifest.json').write_text(
        json.dumps(meta, ensure_ascii=False, indent=1), encoding='utf-8')
    print('data written; feasible pool y_max =',
          max(float(r['y']) for r in oracle if int(r['feasible']) == 1 and r['id'] != 'C012'))
    print('oracle head', oracle[0], 'C004', oracle[4])


if __name__ == '__main__':
    main()
