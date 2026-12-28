# -*- coding: utf-8 -*-
"""HW3 离线日志复算（CPU，零训练）。

作者固定提交 457b4d48 的 aflow__ael_shear_modulus_vrh：
  train 3428 / val 732 / test 736；单元素过滤规则 drop_unary（`len(_element_composition)!=1`）
  后有效 train 3390、val 727、test 732；mat2vec/onehot/RF 的 test 日志各 732，val 日志各 727。
  缺行全部是单元素 formula（Te1/Er1/Sn1/Re1；As1/K1/P1/Tb1/Yb1），是已核默认过滤规则的结果，
  不称作者数据错误、不填补日志。

覆盖校验（不只是“同序”）：
  · 每个日志的 formula 集合必须**恰好等于**该 split 过滤后的集合；
  · 少一条多元素、多一条未过滤记录、任一测试日志覆盖不同 → DataError，入口 exit 2；
  · 缺行 reason 只在 `len(elements(f))==1` 时记为 single_element_filtered，且逐条重核。

对齐（不按日志行号硬配，也不按化学式猜配）：
  1) 每个 split 内 formula 唯一；
  2) 日志每行按唯一 formula 映射回原始 0 基行号；
  3) 核 `|actual − target| ≤ 1e-4 + 1e-6·|target|`（float32 日志 vs float64 CSV）；
  4) 非有限/空/重复/未知/actual 不符属于**输入损坏**，抛 DataError，不跳过、不缩子集。
"""
from __future__ import annotations

import csv
import json
import math
import re
import time
from pathlib import Path

ATOL = 1e-4
RTOL = 1e-6
TOK = re.compile(r'([A-Z][a-z]?)')


class DataError(ValueError):
    pass


def elements(formula):
    syms = TOK.findall(formula or '')
    return sorted(set(syms))


def read_split(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise DataError(f'{Path(path).name} 为空')
    out, seen = [], set()
    for k, r in enumerate(rows):
        f = (r.get('formula') or '').strip()
        if not f:
            raise DataError(f'{Path(path).name} 第 {k} 行 formula 为空')
        if not TOK.findall(f):
            raise DataError(f'{Path(path).name} 第 {k} 行 formula 非法：{f}')
        if f in seen:
            raise DataError(f'{Path(path).name} formula 重复：{f}')
        seen.add(f)
        try:
            t = float(r['target'])
        except (KeyError, TypeError, ValueError) as exc:
            raise DataError(f'{Path(path).name} 第 {k} 行 target 非法') from exc
        if not math.isfinite(t):
            raise DataError(f'{Path(path).name} 第 {k} 行 target 非有限')
        out.append((f, t, k))
    return out


def read_log(path, pred_key=None):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise DataError(f'{Path(path).name} 为空')
    keys = set(rows[0])
    fcol = 'formula' if 'formula' in keys else 'composition'
    acol = 'actual' if 'actual' in keys else 'target'
    pcol = pred_key or ('predicted' if 'predicted' in keys else 'pred-0')
    out, seen = [], set()
    for k, r in enumerate(rows):
        f = (r.get(fcol) or '').strip()
        if not f:
            raise DataError(f'{Path(path).name} 第 {k} 行 formula 为空')
        if f in seen:
            raise DataError(f'{Path(path).name} formula 重复：{f}')
        seen.add(f)
        try:
            a = float(r[acol]); p = float(r[pcol])
        except (KeyError, TypeError, ValueError) as exc:
            raise DataError(f'{Path(path).name} 第 {k} 行 actual/predicted 非法') from exc
        if not (math.isfinite(a) and math.isfinite(p)):
            raise DataError(f'{Path(path).name} 第 {k} 行 actual/predicted 非有限')
        out.append((f, a, p, k))
    return out


def effective_rows(split_rows):
    """作者默认 drop_unary 后的有效集合：元素种类 ≠ 1。"""
    return [(f, t, row) for f, t, row in split_rows if len(elements(f)) != 1]


def unary_rows(split_rows):
    return [(f, t, row) for f, t, row in split_rows if len(elements(f)) == 1]


def align(split_rows, log_rows, split_name):
    """日志必须恰好覆盖过滤后集合；缺行只能是单元素，且逐条重核。"""
    expected = {f: (row, t) for f, t, row in effective_rows(split_rows)}
    log_map = {f: (a, p) for f, a, p, _ in log_rows}
    log_set, exp_set = set(log_map), set(expected)
    if log_set != exp_set:
        extra = sorted(log_set - exp_set)[:6]
        missing = sorted(exp_set - log_set)[:6]
        raise DataError(
            f'{split_name} 日志覆盖不等于过滤后集合（日志 {len(log_set)}，应为 {len(exp_set)}）：'
            f'多出 {extra}；缺少 {missing}。不得用共同子集悄悄缩小评价范围')
    pairs = []
    for f, t, row in split_rows:
        if f not in log_map:
            continue
        actual, pred = log_map[f]
        if abs(actual - t) > ATOL + RTOL * abs(t):
            raise DataError(f'{split_name} actual 与 target 不符：{f} {actual} vs {t}')
        pairs.append({'split': split_name, 'row': row, 'formula': f,
                      'target': t, 'actual': actual, 'pred': pred})
    # 缺行必须能由已核过滤规则解释
    missing = []
    for f, t, row in split_rows:
        if f in log_map:
            continue
        if len(elements(f)) != 1:
            raise DataError(f'{split_name} 缺少多元素记录 {f}，不能标成单元素过滤')
        missing.append({'split': split_name, 'row': row, 'formula': f,
                        'reason': 'single_element_filtered'})
    # 同序只作信息，不作为通过条件
    filtered = [f for f, _, _ in effective_rows(split_rows)]
    log_order = [f for f, _, _, _ in log_rows]
    order_ok = sum(1 for a, b in zip(filtered, log_order) if a == b)
    return pairs, {'split': split_name, 'log_rows': len(log_rows),
                   'expected_rows': len(expected), 'split_rows': len(split_rows),
                   'coverage_match': True, 'line_order_matches': order_ok,
                   'missing': missing, 'missing_count': len(missing)}


def metrics(pairs):
    n = len(pairs)
    if n == 0:
        return {'n': 0}
    ae = sorted(abs(p['pred'] - p['target']) for p in pairs)
    mae = sum(ae) / n
    rmse = math.sqrt(sum((p['pred'] - p['target']) ** 2 for p in pairs) / n)
    if n % 2:
        med = ae[n // 2]
    else:
        med = (ae[n // 2 - 1] + ae[n // 2]) / 2
    return {'n': n, 'mae': mae, 'rmse': rmse, 'max_abs': max(ae), 'median_abs': med}


def top_errors(pairs, k=3):
    order = sorted(range(len(pairs)), key=lambda i: (-abs(pairs[i]['pred'] - pairs[i]['target']),
                                                     pairs[i]['row']))
    return [{'row': pairs[i]['row'], 'formula': pairs[i]['formula'],
             'target': pairs[i]['target'], 'pred': pairs[i]['pred'],
             'abs_err': abs(pairs[i]['pred'] - pairs[i]['target'])} for i in order[:k]]


def overlap_check(splits):
    fs = {k: [f for f, _, _ in v] for k, v in splits.items()}
    return {'unique': {k: len(set(v)) == len(v) for k, v in fs.items()},
            'overlap': {f'{a}-{b}': len(set(fs[a]) & set(fs[b]))
                        for a in fs for b in fs if a < b},
            'counts': {k: len(v) for k, v in fs.items()}}


def run(root):
    root = Path(root)
    t0 = time.perf_counter()
    base = root / 'data/benchmark_data/aflow__ael_shear_modulus_vrh'
    pred = root / 'publication_predictions'
    splits = {'train': read_split(base / 'train.csv'),
              'val': read_split(base / 'val.csv'),
              'test': read_split(base / 'test.csv')}
    logs = {
        'mat2vec_test': read_log(pred / 'mat2vec_benchmark__predictions/aflow__ael_shear_modulus_vrh_test_output.csv'),
        'onehot_test': read_log(pred / 'onehot_benchmark__predictions/aflow__ael_shear_modulus_vrh_test_output.csv'),
        'rf_test': read_log(pred / 'rf_benchmark__predictions/aflow__ael_shear_modulus_vrh_test_output.csv'),
        'mat2vec_val': read_log(pred / 'mat2vec_benchmark__predictions/aflow__ael_shear_modulus_vrh_val_output.csv'),
        'onehot_val': read_log(pred / 'onehot_benchmark__predictions/aflow__ael_shear_modulus_vrh_val_output.csv'),
    }
    aligned, meta = {}, {}
    for name, lg in logs.items():
        sp = name.split('_')[-1]
        aligned[name], meta[name] = align(splits[sp], lg, sp)

    test732 = aligned['mat2vec_test']
    test_sets = [set(p['formula'] for p in aligned[n]) for n in ('mat2vec_test', 'onehot_test', 'rf_test')]
    val_sets = [set(p['formula'] for p in aligned[n]) for n in ('mat2vec_val', 'onehot_val')]
    if not (test_sets[0] == test_sets[1] == test_sets[2]):
        raise DataError('三份 test 日志覆盖的 formula 集合不一致')
    if val_sets[0] != val_sets[1]:
        raise DataError('两份 val 日志覆盖的 formula 集合不一致')
    same_order = (len(aligned['mat2vec_test']) == len(aligned['onehot_test']) == len(aligned['rf_test'])
                  and all(a['formula'] == b['formula'] == c['formula']
                          for a, b, c in zip(test732, aligned['onehot_test'], aligned['rf_test'])))
    oh = {p['formula']: p['pred'] for p in aligned['onehot_test']}
    rf = {p['formula']: p['pred'] for p in aligned['rf_test']}
    common = [{'row': a['row'], 'formula': a['formula'], 'target': a['target'],
               'mat2vec': a['pred'], 'onehot': oh[a['formula']], 'rf': rf[a['formula']],
               'actual': a['actual']}
              for a in test732]

    def m_of(key):
        return metrics([{'pred': r[key], 'target': r['target'], 'row': r['row']} for r in common])
    mt, ot, rt = m_of('mat2vec'), m_of('onehot'), m_of('rf')

    multi = effective_rows(splits['train'])
    unary = unary_rows(splits['train'])
    mu_eff = sum(t for _, t, _ in multi) / len(multi)
    mu_all = sum(t for _, t, _ in splits['train']) / len(splits['train'])
    idx732 = {r['formula']: r for r in common}
    mean_eff732 = metrics([{'pred': mu_eff, 'target': r['target'], 'row': r['row']} for r in common])
    mean_all736 = metrics([{'pred': mu_all, 'target': t, 'row': row}
                           for f, t, row in splits['test']])
    mean_all732 = metrics([{'pred': mu_all, 'target': idx732[f]['target'], 'row': row}
                           for f, t, row in splits['test'] if f in idx732])

    win = sum(1 for r in common if abs(r['mat2vec'] - r['target']) < abs(r['onehot'] - r['target']))
    tie = sum(1 for r in common if abs(r['mat2vec'] - r['target']) == abs(r['onehot'] - r['target']))
    missing = meta['mat2vec_test']['missing'] + meta['mat2vec_val']['missing']
    log_coverage = {name: {'log_rows': meta[name]['log_rows'],
                           'expected_rows': meta[name]['expected_rows'],
                           'coverage_match': meta[name]['coverage_match'],
                           'missing_count': meta[name]['missing_count']}
                    for name in logs}
    return {
        'schema': 'lec11-hw3/1.2',
        'revision': '457b4d4835737ecbe4dd33e53174bd818bd82143',
        'counts': {'train': len(splits['train']), 'val': len(splits['val']), 'test': len(splits['test']),
                   'train_multi': len(multi), 'train_unary': len(unary),
                   'mat2vec_test_log': len(logs['mat2vec_test']), 'onehot_test_log': len(logs['onehot_test']),
                   'rf_test_log': len(logs['rf_test']), 'mat2vec_val_log': len(logs['mat2vec_val']),
                   'onehot_val_log': len(logs['onehot_val'])},
        'coverage': {'test_aligned': len(test732), 'test_total': len(splits['test']),
                     'test_missing': len(splits['test']) - len(test732),
                     'test_expected_after_filter': len(effective_rows(splits['test'])),
                     'val_aligned': len(aligned['mat2vec_val']), 'val_total': len(splits['val']),
                     'val_missing': len(splits['val']) - len(aligned['mat2vec_val']),
                     'val_expected_after_filter': len(effective_rows(splits['val']))},
        'overlap': overlap_check(splits),
        'order_check': {'three_logs_same_order': bool(same_order),
                        'line_order_matches': {'test': meta['mat2vec_test']['line_order_matches'],
                                               'val': meta['mat2vec_val']['line_order_matches']},
                        'align_strategy': 'split 内唯一 formula 映射回原始 0 基行号；'
                                          '日志集合必须等于过滤后集合；核 actual 与 target 容差'},
        'log_coverage': log_coverage,
        'missing_records': {'test': [m for m in meta['mat2vec_test']['missing']],
                            'val': [m for m in meta['mat2vec_val']['missing']]},
        'filter_rule': {'source': 'crabnet/model.py drop_unary=True → utils/utils.py '
                                  "df['count']=len(_element_composition(formula)); df[df['count']!=1]",
                        'train_multi_3390': len(multi), 'train_unary_38': len(unary),
                        'note': '与已核默认过滤规则一致；已发布日志的完整训练过程不可逐版追溯'},
        'metrics': {'mat2vec': mt, 'onehot': ot, 'rf': rt,
                    'mean_eff3390_732': mean_eff732,
                    'mean_all3428_736': mean_all736, 'mean_all3428_732': mean_all732},
        'val_metrics': {'mat2vec': metrics(aligned['mat2vec_val']),
                        'onehot': metrics(aligned['onehot_val'])},
        'ablation': {'common_n': len(common), 'mae_mat2vec': mt['mae'], 'mae_onehot': ot['mae'],
                     'd_mae': mt['mae'] - ot['mae'], 'rmse_mat2vec': mt['rmse'],
                     'rmse_onehot': ot['rmse'], 'd_rmse': mt['rmse'] - ot['rmse'],
                     'mat2vec_better': win, 'tie': tie, 'onehot_better': len(common) - win - tie},
        'top_errors': top_errors(test732, 3),
        'mu_eff_train': mu_eff, 'mu_all_train': mu_all,
        'unit': 'GPa（AFLOW ael_shear_modulus_vrh；官方文档与 schema UNIT 均为 GPa；'
                '不是实验值/硬度，也不是 Matbench 的 log10(GPa)）',
        'issues': [], 'issue_counts': {},
        'cpu_seconds': time.perf_counter() - t0,
        'boundary': ('已发布日志的离线复算；不重建历史训练预算，不声称同训练预算性能胜负；'
                     '本机未运行 CrabNet，未加载预训练权重；外部预训练重叠未知。'
                     '评价范围为日志可核的 732 条 test / 727 条 val，不是完整 736/732。'),
        'missing_list': missing,
    }, common, missing


if __name__ == '__main__':
    import sys
    r, _, _ = run(sys.argv[1] if len(sys.argv) > 1 else '.')
    print(json.dumps(r, ensure_ascii=False, indent=1)[:2500])
