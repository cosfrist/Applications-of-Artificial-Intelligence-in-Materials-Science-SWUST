# -*- coding: utf-8 -*-
"""第 9 讲学生复算入口：不调用主模型代码，直接由底表独立复算并核对全部摘要。

做的事（任一不通过 → 非零退出）：
  1. 只用 seeds 2029/2030（外层）与 2031+outer（内层）**独立重建**冻结折成员，
     不读本讲 manifest 当真值；核对 OOF 表每条的 formula、外层折号与重建结果一致。
  2. 每个协议 × 模型组合必须恰好覆盖 379 条唯一 entry_id，y 与源 CSV 一致，ŷ 有限，
     abs_error 若给出必须等于 |y−ŷ|。
  3. 由 OOF 独立算 pooled MAE / RMSE / R²（全 OOF 一次算）与 14 式等权 macro，
     与 protocol_comparison.csv 六行逐项比对；formula_metrics.csv 必须 6×14 全覆盖唯一。
  4. group 协议下同一 formula 不得跨外层折。
  5. 由 permutation_importance.csv 的 40 行逐次记录复算每特征的 mean/std(ddof0)/min/max，
     与 permutation_summary.json 比对；PDP 网格数与摘要一致、网格严格递增、值有限；
     相关矩阵对称、对角为 1、元素在 [−1,1]。
  6. development_manifest.csv 的 train/eval 必须与「group 外层 0 → inner0」重建成员一致，
     两集合不交、并集等于外层 0 训练集。

用法：
    python student_check.py
    python student_check.py --oof outputs/oof_predictions.csv --out outputs/student_check.json
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

SEED_OUTER_RANDOM = 2029
SEED_OUTER_GROUP = 2030
SEED_INNER_BASE = 2031
N_OUTER = 5
N_INNER = 3
N_EXPECT = 379
N_FORMULA = 14
MODELS = ('mean', 'ridge', 'rf')
PROTOCOLS = ('random', 'group')
TOL = 5e-9


def read_csv(path: Path) -> list:
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def load_source(data_path: Path) -> list:
    """按源 CSV 行序读入（跳过无 band_gap 行），只取 identity 与 y，不做特征工程。"""
    out = []
    with Path(data_path).open(encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            gap = (r.get('band_gap') or '').strip()
            if not gap:
                continue
            out.append({'entry_id': r['entry_id'].strip(), 'formula': r['formula'].strip(),
                        'y': float(gap)})
    return out


def outer_folds(rows: list, protocol: str) -> list:
    """独立重建外层折（与主脚本同一规则，但这里只依赖 identity 与 y）。"""
    n = len(rows)
    if protocol == 'random':
        perm = np.random.default_rng(SEED_OUTER_RANDOM).permutation(n)
        parts = np.array_split(perm, N_OUTER)
        return [{'fold': k, 'eval_idx': np.sort(p),
                 'train_idx': np.sort(np.setdiff1d(np.arange(n), p))}
                for k, p in enumerate(parts)]
    if protocol == 'group':
        formulas = sorted({r['formula'] for r in rows})
        perm = np.random.default_rng(SEED_OUTER_GROUP).permutation(len(formulas))
        shuffled = [formulas[i] for i in perm]
        parts = np.array_split(np.arange(len(formulas)), N_OUTER)
        out = []
        for k, gi in enumerate(parts):
            ev_groups = {shuffled[i] for i in gi}
            ev = np.array([i for i, r in enumerate(rows) if r['formula'] in ev_groups])
            tr = np.array([i for i, r in enumerate(rows) if r['formula'] not in ev_groups])
            out.append({'fold': k, 'eval_idx': ev, 'train_idx': tr,
                        'eval_groups': sorted(ev_groups)})
        return out
    raise ValueError(protocol)


def inner_folds(rows: list, protocol: str, train_idx, outer: int) -> list:
    seed = SEED_INNER_BASE + outer
    if protocol == 'random':
        idx = np.sort(train_idx)
        perm = np.random.default_rng(seed).permutation(len(idx))
        parts = np.array_split(perm, N_INNER)
        return [{'inner': j, 'eval_idx': np.sort(idx[p]),
                 'train_idx': np.sort(np.setdiff1d(idx, idx[p]))} for j, p in enumerate(parts)]
    if protocol == 'group':
        formulas = sorted({rows[i]['formula'] for i in train_idx})
        perm = np.random.default_rng(seed).permutation(len(formulas))
        shuffled = [formulas[i] for i in perm]
        parts = np.array_split(np.arange(len(formulas)), N_INNER)
        out = []
        for j, gi in enumerate(parts):
            ev_groups = {shuffled[i] for i in gi}
            ev = np.array([i for i in train_idx if rows[i]['formula'] in ev_groups])
            tr = np.array([i for i in train_idx if rows[i]['formula'] not in ev_groups])
            out.append({'inner': j, 'eval_idx': ev, 'train_idx': tr})
        return out
    raise ValueError(protocol)


def main() -> int:
    ap = argparse.ArgumentParser(description='第9讲 OOF 与解释底表独立复算')
    ap.add_argument('--oof', default=str(HERE / 'outputs' / 'oof_predictions.csv'))
    ap.add_argument('--data', default=str(HERE / 'data' / 'nomad_snapshot.csv'))
    ap.add_argument('--comparison', default=None)
    ap.add_argument('--formula-metrics', default=None)
    ap.add_argument('--perm', default=None)
    ap.add_argument('--summary', default=None)
    ap.add_argument('--pdp', default=None)
    ap.add_argument('--corr', default=None)
    ap.add_argument('--dev-manifest', default=None)
    ap.add_argument('--audit-dir', default=None, help='rf_audit 目录（默认与 OOF 同级）')
    ap.add_argument('--out', default=None)
    args = ap.parse_args()

    oof_path = Path(args.oof).expanduser().resolve()
    base = oof_path.parent
    pick = lambda v, name: Path(v) if v else base / name  # noqa: E731
    comp_path = pick(args.comparison, 'protocol_comparison.csv')
    fmet_path = pick(args.formula_metrics, 'formula_metrics.csv')
    perm_path = pick(args.perm, 'permutation_importance.csv')
    sum_path = pick(args.summary, 'permutation_summary.json')
    pdp_path = pick(args.pdp, 'pdp.csv')
    corr_path = pick(args.corr, 'feature_correlation.csv')
    man_path = pick(args.dev_manifest, 'development_manifest.csv')

    fails, notes = [], []

    def check(ok: bool, msg: str):
        if not ok:
            fails.append(msg)
        return ok

    src = load_source(Path(args.data).expanduser().resolve())
    check(len(src) == N_EXPECT, f'源数据记录数 {len(src)} != {N_EXPECT}')
    formulas = sorted({r['formula'] for r in src})
    check(len(formulas) == N_FORMULA, f'源数据 formula 数 {len(formulas)} != {N_FORMULA}')

    # ── 独立重建冻结成员：protocol×(entry_id) → 外层折
    ev_fold = {}
    for p in PROTOCOLS:
        folds = outer_folds(src, p)
        for f in folds:
            for i in f['eval_idx']:
                ev_fold[(p, src[i]['entry_id'])] = f['fold']
        check(sorted(int(v) for v in np.concatenate([f['eval_idx'] for f in folds])) ==
              list(range(N_EXPECT)), f'{p} 外层评价覆盖不是 1—379 各一次')
    grp_eval = {p: {f['fold']: {src[i]['formula'] for i in f['eval_idx']}
                    for f in outer_folds(src, p)} for p in ('group',)}

    # ── OOF：覆盖、唯一、identity、折号、有限性
    rows = read_csv(oof_path)
    check(bool(rows), 'OOF 表为空')
    groups = {}
    fold_seen = {}          # (protocol, model, formula) → {fold}，用于组互斥（不依赖覆盖是否完整）
    for r in rows:
        key = (r['protocol'], r['model'])
        if not check(key[0] in PROTOCOLS, f'未知协议 {key[0]}'):
            continue
        if not check(key[1] in MODELS, f'未知模型 {key[1]}'):
            continue
        eid = r['entry_id'].strip()
        bucket = groups.setdefault(key, {})
        if not check(eid not in bucket, f'{key} 出现重复 entry_id {eid}'):
            continue
        try:
            yv, yh = float(r['y']), float(r['yhat'])
        except ValueError:
            fails.append(f'{key} {eid} y/ŷ 不是数字')
            continue
        if not (check(math.isfinite(yv), f'{key} {eid} y 非有限值') and
                check(math.isfinite(yh), f'{key} {eid} ŷ 非有限值')):
            continue
        row_src = next((s for s in src if s['entry_id'] == eid), None)
        if not check(row_src is not None, f'{key} {eid} 不在源数据中'):
            continue
        if not check(abs(yv - row_src['y']) < 1e-12,
                     f'{key} {eid} y={yv} 与源数据 {row_src["y"]} 不一致'):
            continue
        if not check(r['formula'].strip() == row_src['formula'],
                     f'{key} {eid} formula={r["formula"]!r} 与源数据 {row_src["formula"]!r} 不一致'):
            continue
        fold = int(r['outer_fold'])
        fold_seen.setdefault((key[0], key[1], row_src['formula']), set()).add(fold)
        if not check(0 <= fold < N_OUTER, f'{key} {eid} 折号 {fold} 不在 0—4'):
            continue
        want = ev_fold.get((key[0], eid))
        if not check(fold == want, f'{key} {eid} 折号 {fold} != 冻结成员 {want}'):
            continue
        ae = (r.get('abs_error') or '').strip()
        if ae:
            try:
                if not check(abs(float(ae) - abs(yv - yh)) <= 1e-9,
                             f'{key} {eid} abs_error={ae} 与 |y−ŷ|={abs(yv - yh):.12g} 不一致'):
                    continue
            except ValueError:
                fails.append(f'{key} {eid} abs_error 不是数字')
                continue
        bucket[eid] = {'formula': row_src['formula'], 'y': yv, 'yhat': yh, 'fold': fold}

    for p in PROTOCOLS:
        for m in MODELS:
            got = groups.get((p, m), {})
            check(len(got) == N_EXPECT, f'{(p, m)} 覆盖 {len(got)} 条 != {N_EXPECT}')

    # 组互斥：按源数据 formula 统计（即使覆盖或数值有问题也照查）
    for m in MODELS:
        bad = {f: sorted(v) for (p, mm, f), v in fold_seen.items()
               if p == 'group' and mm == m and len(v) > 1}
        check(not bad, f'group·{m} 同一 formula 跨折：{bad}')

    if fails:
        print('失败：')
        for f in fails:
            print(' -', f)
        if args.out:
            Path(args.out).write_text(json.dumps({'ok': False, 'failures': fails},
                                                 ensure_ascii=False, indent=2), encoding='utf-8')
        return 1

    for p, per_fold in (('group', grp_eval['group']),):
        allf = set().union(*per_fold.values())
        check(allf == set(formulas), f'{p} 外层评价未覆盖全部 formula')

    # ── 六行指标独立复算
    computed = {}
    for (p, m), bucket in groups.items():
        ys = [bucket[e]['y'] for e in bucket]
        yh = [bucket[e]['yhat'] for e in bucket]
        n = len(ys)
        mae = sum(abs(a - b) for a, b in zip(ys, yh)) / n
        rmse = math.sqrt(sum((a - b) ** 2 for a, b in zip(ys, yh)) / n)
        ybar = sum(ys) / n
        sst = sum((a - ybar) ** 2 for a in ys)
        sse = sum((a - b) ** 2 for a, b in zip(ys, yh))
        r2 = 1.0 - sse / sst if sst > 0 else float('nan')
        per = {}
        for e in bucket:
            per.setdefault(bucket[e]['formula'], []).append(abs(bucket[e]['y'] - bucket[e]['yhat']))
        fmae = {f: sum(v) / len(v) for f, v in per.items()}
        check(len(per) == N_FORMULA, f'{p}·{m} 覆盖 {len(per)} 个 formula != {N_FORMULA}')
        computed[(p, m)] = {'n': n, 'pooled_mae': mae, 'rmse': rmse, 'r2': r2,
                            'macro_formula_mae': sum(fmae.values()) / len(fmae),
                            'formula_mae': fmae}

    if comp_path.exists():
        seen_keys = set()
        for r in read_csv(comp_path):
            key = (r['protocol'], r['model'])
            if not check(key in computed, f'汇总表含未复算组合 {key}'):
                continue
            seen_keys.add(key)
            c = computed[key]
            for field, val in (('pooled_mae', c['pooled_mae']), ('rmse', c['rmse']),
                               ('r2', c['r2']), ('macro_formula_mae', c['macro_formula_mae'])):
                check(abs(float(r[field]) - val) <= TOL,
                      f'{key} {field} 汇总 {r[field]} != 复算 {val:.12g}')
            check(int(r['n']) == c['n'], f'{key} n 汇总 {r["n"]} != {c["n"]}')
            check(int(r['n_formula']) == N_FORMULA, f'{key} n_formula 汇总 {r["n_formula"]} != 14')
        check(seen_keys == set(computed), f'汇总表组合集合不一致：缺 {set(computed) - seen_keys}')
    else:
        fails.append(f'缺少 {comp_path.name}，无法核对六行摘要')

    if fmet_path.exists():
        seen = set()
        for r in read_csv(fmet_path):
            key = (r['protocol'], r['model'])
            if key not in computed:
                fails.append(f'formula 表含未复算组合 {key}')
                continue
            fp = (key, r['formula'])
            if not check(fp not in seen, f'formula 表重复行 {fp}'):
                continue
            seen.add(fp)
            want = computed[key]['formula_mae'].get(r['formula'])
            if want is None:
                fails.append(f'{key} 汇总含未覆盖 formula {r["formula"]}')
            else:
                check(abs(float(r['mae']) - want) <= 1e-8,
                      f'{key} {r["formula"]} MAE 汇总 {r["mae"]} != 复算 {want:.12g}')
        check(len(seen) == len(computed) * N_FORMULA,
              f'formula 表覆盖 {len(seen)} 行 != {len(computed) * N_FORMULA}')
    else:
        fails.append(f'缺少 {fmet_path.name}，无法核对 formula 表')

    # ── 冻结清单：必须存在，且与独立重建逐条一致（缺失不跳过）
    man_paths = {'fold_manifest.csv': base / 'fold_manifest.csv',
                 'inner_fold_manifest.csv': base / 'inner_fold_manifest.csv'}
    want_outer = set()
    for p in PROTOCOLS:
        for f in outer_folds(src, p):
            for i in f['train_idx']:
                want_outer.add((p, f['fold'], 'train', src[i]['entry_id']))
            for i in f['eval_idx']:
                want_outer.add((p, f['fold'], 'eval', src[i]['entry_id']))
    want_inner = set()
    for p in PROTOCOLS:
        for f in outer_folds(src, p):
            for inn in inner_folds(src, p, f['train_idx'], f['fold']):
                for i in inn['train_idx']:
                    want_inner.add((p, f['fold'], inn['inner'], 'train', src[i]['entry_id']))
                for i in inn['eval_idx']:
                    want_inner.add((p, f['fold'], inn['inner'], 'eval', src[i]['entry_id']))
    for name, path in man_paths.items():
        if not check(path.exists(), f'缺少 {name}（必须存在，不能跳过）'):
            continue
        rows_m = read_csv(path)
        got = set()
        dup = 0
        inner_file = 'inner_fold' in rows_m[0]
        for r in rows_m:
            if inner_file:
                key = (r['protocol'], int(r['outer_fold']), int(r['inner_fold']),
                       r['role'], r['entry_id'])
            else:
                key = (r['protocol'], int(r['outer_fold']), r['role'], r['entry_id'])
            if key in got:
                dup += 1
            got.add(key)
        check(dup == 0, f'{name} 存在重复成员行 {dup} 条')
        want = want_outer if name == 'fold_manifest.csv' else want_inner
        check(got == want, f'{name} 与独立重建不一致（多 {len(got - want)}、缺 {len(want - got)}）')

    # ── 解释底表复核（自写树遍历，不调用主模型）
    def parse_formula_min(f):
        import re as _re
        tok = _re.compile(r'([A-Z][a-z]?)(\d*)')
        counts, pos = {}, 0
        while pos < len(f):
            m = tok.match(f, pos)
            if not m:
                raise ValueError(f)
            sym, num = m.group(1), m.group(2)
            counts[sym] = counts.get(sym, 0) + (int(num) if num else 1)
            pos = m.end()
        return counts

    def feats_of(f, els):
        c = parse_formula_min(f)
        syms = list(c)
        nn = np.array([c[k] for k in syms], dtype=float)
        fr = nn / nn.sum()
        z = np.array([els[k][0] for k in syms], dtype=float)
        en = np.array([els[k][1] for k in syms], dtype=float)
        mz = float((fr * z).sum())
        return np.array([mz, float((fr * (z - mz) ** 2).sum()),
                         float((fr * en).sum()), float(en.max() - en.min())])

    els_path = Path(args.data).expanduser().resolve().parent / 'element_properties.csv'
    if els_path.exists():
        els = {r['element']: (float(r['Z']), float(r['electronegativity_pauling']))
               for r in read_csv(els_path)}
    else:
        els = None
        fails.append(f'缺少 {els_path.name}，无法独立重建特征')

    perm_checked = 0
    if perm_path.exists() and sum_path.exists():
        prow = read_csv(perm_path)
        summ = json.loads(sum_path.read_text(encoding='utf-8'))
        by = {}
        for r in prow:
            by.setdefault(r['feature'], []).append((int(r['repeat']), float(r['mae']),
                                                    float(r['delta_mae'])))
        check(len(by) == 4, f'置换表覆盖 {len(by)} 个特征 != 4')
        base_mae = float(summ.get('development', {}).get('base_mae_eV', float('nan')))
        check(math.isfinite(base_mae), '摘要缺少有限 base_mae_eV')
        for s0 in summ.get('permutation', []):
            vals = by.get(s0['feature'])
            if not check(vals is not None, f'摘要含置换表中不存在的特征 {s0["feature"]}'):
                continue
            reps = sorted(v[0] for v in vals)
            check(reps == list(range(10)), f'{s0["feature"]} 重复序号不是 0—9 各一次：{reps}')
            for rep, m_, d_ in vals:
                check(abs(m_ - (d_ + base_mae)) <= 1e-9,
                      f'{s0["feature"]}#{rep} mae={m_:.12g} != delta+base={d_ + base_mae:.12g}')
            deltas = [v[2] for v in vals]
            check(len(deltas) == s0['n_repeats'],
                  f'{s0["feature"]} 重复次数 {len(deltas)} != {s0["n_repeats"]}')
            m = float(np.mean(deltas))
            sd = float(np.std(deltas, ddof=0))
            for field, wantv in (('delta_mean', m), ('delta_std_ddof0', sd),
                                 ('delta_min', min(deltas)), ('delta_max', max(deltas))):
                check(abs(float(s0[field]) - wantv) <= 1e-12,
                      f'{s0["feature"]} {field} 摘要 {s0[field]} != 底表复算 {wantv:.15g}')
            perm_checked += 1
        feats_sum = [x['feature'] for x in summ.get('permutation', [])]
        check(len(feats_sum) == 4 and len(set(feats_sum)) == 4, '置换摘要不是 4 个唯一特征')
        # 六行汇总不得有重复组合
        if comp_path.exists():
            keys = [(r['protocol'], r['model']) for r in read_csv(comp_path)]
            check(len(keys) == len(set(keys)), f'六行汇总存在重复组合行：{len(keys) - len(set(keys))}')
    else:
        fails.append('缺少置换底表或摘要')

    # 开发 train 特征（用于 PDP 与相关矩阵独立复算）
    Xtr = None
    if man_path.exists() and els is not None:
        dev_rows = read_csv(man_path)
        tr_ids = [r['entry_id'] for r in dev_rows if r['role'] == 'train']
        fmap = {r['entry_id']: r['formula'] for r in src}
        if all(e in fmap for e in tr_ids) and tr_ids:
            Xtr = np.vstack([feats_of(fmap[e], els) for e in tr_ids])

    if pdp_path.exists() and sum_path.exists() and Xtr is not None:
        pdp = read_csv(pdp_path)
        dev = json.loads(sum_path.read_text(encoding='utf-8')).get('development', {})
        audit = Path(args.audit_dir).expanduser().resolve() if args.audit_dir else base / 'rf_audit'
        trees_path = audit / 'trees.jsonl.gz'
        if not check(trees_path.exists(), '缺少 rf_audit/trees.jsonl.gz，无法复算 PDP'):
            pass
        else:
            import gzip as _gz
            forest = None
            with _gz.open(trees_path, 'rt', encoding='utf-8') as f:
                for line in f:
                    d = json.loads(line)
                    if d['meta'].get('stage') == 'dev':
                        forest = d
                        break
            if not check(forest is not None, 'rf_audit 中找不到 stage=dev 的森林'):
                pass
            else:
                idx_map = {r['entry_id']: int(r['global_idx'])
                           for r in read_csv(audit / 'entry_index.csv')}
                want_fit = sorted(idx_map[e] for e in tr_ids)
                check(forest['meta']['fit_global_indices'] == want_fit,
                      'dev 森林的 fit_global_indices 与开发 train 成员不一致')

                def pred(x):
                    vals = []
                    for t in forest['trees']:
                        node = t
                        while not node.get('leaf'):
                            node = (node['left'] if x[node['feature']] <= node['threshold']
                                    else node['right'])
                        vals.append(node['value'])
                    return float(np.mean(vals))

                qs = np.linspace(0.05, 0.95, 11)
                grid = np.unique(np.quantile(Xtr[:, 0], qs, method='linear'))
                check(len(pdp) == len(grid), f'PDP 行数 {len(pdp)} != 独立重建网格 {len(grid)}')
                if len(pdp) == len(grid):
                    for (r, g) in zip(pdp, grid):
                        X2 = Xtr.copy()
                        X2[:, 0] = g
                        want_v = float(np.mean([pred(x) for x in X2]))
                        check(abs(float(r['mean_Z']) - float(g)) <= 1e-12,
                              f'PDP 网格值 {r["mean_Z"]} != 重建 {g}')
                        check(abs(float(r['pdp_eV']) - want_v) <= 1e-9,
                              f'PDP@{g:.3f} 值 {r["pdp_eV"]} != 重建 {want_v:.12g}')
    else:
        fails.append('缺少 PDP 底表或无法重建开发 train 特征')

    if corr_path.exists() and Xtr is not None:
        crow = read_csv(corr_path)
        names = [r['feature'] for r in crow]
        mat = {r['feature']: {k: float(v) for k, v in r.items() if k != 'feature'} for r in crow}
        check(len(names) == 4, f'相关矩阵维度 {len(names)} != 4')
        C = np.corrcoef(Xtr, rowvar=False)
        feats4 = ['mean_Z', 'var_Z', 'mean_EN', 'range_EN']
        for a in names:
            for b in names:
                if a in mat and b in mat[a]:
                    check(abs(mat[a][b] - mat[b][a]) <= 1e-12, f'相关矩阵不对称 {a}/{b}')
                    check(-1.0 <= mat[a][b] <= 1.0, f'相关系数越界 {a}/{b}={mat[a][b]}')
                    if a in feats4 and b in feats4:
                        check(abs(mat[a][b] - float(C[feats4.index(a), feats4.index(b)])) <= 1e-9,
                              f'相关系数 {a}/{b} 与底表复算不一致')
            check(abs(mat[a][a] - 1.0) <= 1e-12, f'对角不为 1：{a}={mat[a][a]}')
    else:
        fails.append('缺少相关矩阵底表或无法重建开发 train 特征')

    # ── 开发解释成员：必须等于 group 外层 0 → inner0
    if man_path.exists():
        dev_rows = read_csv(man_path)
        anchor = next(f for f in outer_folds(src, 'group') if f['fold'] == 0)
        in0 = next(f for f in inner_folds(src, 'group', anchor['train_idx'], 0) if f['inner'] == 0)
        want_tr = {src[i]['entry_id'] for i in in0['train_idx']}
        want_ev = {src[i]['entry_id'] for i in in0['eval_idx']}
        got_tr = {r['entry_id'] for r in dev_rows if r['role'] == 'train'}
        got_ev = {r['entry_id'] for r in dev_rows if r['role'] == 'eval'}
        check(got_tr == want_tr,
              f'开发 train 成员不一致（多 {len(got_tr - want_tr)}、缺 {len(want_tr - got_tr)}）')
        check(got_ev == want_ev,
              f'开发 eval 成员不一致（多 {len(got_ev - want_ev)}、缺 {len(want_ev - got_ev)}）')
        check(not (got_tr & got_ev), '开发 train / eval 存在交集')
        check(got_tr | got_ev == {src[i]['entry_id'] for i in anchor['train_idx']},
              '开发 train+eval 不等于 group 外层 0 训练集')
    else:
        fails.append('缺少 development_manifest.csv')

    result = {
        'ok': not fails, 'n_records': N_EXPECT, 'n_formula': N_FORMULA,
        'rows_checked': sum(len(v) for v in groups.values()),
        'metrics': {f'{p}·{m}': {k: v for k, v in d.items() if k != 'formula_mae'}
                    for (p, m), d in computed.items()},
        'permutation_features_checked': perm_checked,
        'notes': notes, 'failures': fails,
    }
    print('六行指标（由 OOF 独立复算）')
    for (p, m), d in computed.items():
        print(f"  {p:<6} {m:<5} n={d['n']} MAE={d['pooled_mae']:.4f} RMSE={d['rmse']:.4f} "
              f"R2={d['r2']:.4f} macro={d['macro_formula_mae']:.4f}")
    for n in notes:
        print('注意：', n)
    if fails:
        print(f'失败 {len(fails)} 项：')
        for f in fails:
            print(' -', f)
    else:
        print(f'通过：{result["rows_checked"]} 行 OOF 与冻结成员逐条一致（formula/折号/覆盖/abs_error）；'
              f'{len(computed)} 个组合与 6×14 formula 表一致；置换 {perm_checked} 特征摘要、'
              f'PDP 网格、相关矩阵与开发成员均与底表一致。')
    if args.out:
        Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    return 0 if not fails else 1


if __name__ == '__main__':
    sys.exit(main())
