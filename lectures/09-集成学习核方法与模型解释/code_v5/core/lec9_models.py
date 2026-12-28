# -*- coding: utf-8 -*-
"""第 9 讲核心实践：树 / 随机森林 / 核方法的同协议比较与解释诊断。

只用 NumPy + 标准库（CPU 离线，不联网，不装 sklearn / xgboost / shap）。
数据：`data/nomad_snapshot.csv`（379 条 / 14 个 formula，计算带隙 eV）与
`data/element_properties.csv`（Z、Pauling 电负性近似值），从第 8 讲冻结复制。

协议与第 8 讲逐条一致（冻结，不看 y）：
  random : default_rng(2029).permutation(379) → array_split 5 → 76/76/76/76/75
  group  : 14 个 formula 排序 → default_rng(2030).permutation(14) → array_split 5
           → 3/3/3/3/2 个 formula；同一 formula 只落在一个外层评价折
内层（只在外层训练集内）：
  random : 外层训练索引升序 → default_rng(2031+outer) 打乱 → array_split 3
  group  : 外层训练 formula 排序 → default_rng(2031+outer) 打乱 → array_split 3（按组）

模型：
  均值基线、Ridge          —— 与第 8 讲完全相同（λ 网格、内层 OOF pooled MAE 选择）
  小型回归 CART + 随机森林 —— 本讲新增；树不需要缩放；固定 32 棵树
  RF 候选 8 组：max_depth ∈ [2,4] × min_leaf ∈ [10,3] × mtry ∈ [2,4]（按此顺序嵌套）
  以三内折 OOF pooled MAE 最小选；误差 ≤1e-12 取前序（浅树、较大叶、较小 mtry）

用法：
    python lec9_models.py                                  # 两协议全跑 + 开发解释
    python lec9_models.py --protocol group                 # 只跑分组协议
    python lec9_models.py --protocol group --outer-fold 0  # 单折（课堂验证/扰动自检）
    python lec9_models.py --stage development              # 只跑开发解释诊断
    python student_check.py                                # 由 OOF 表独立复算六行指标

数据限制（必须随结果一起报告）：379 条快照记录已在第 6 讲展示，本讲没有新的封存独立
测试集；外层折只称「外层评价折」，OOF 预测来自 5 个不同训练集。标签是 NOMAD 计算带隙，
不是实验值；结构、泛函、截断等元数据不全。
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import platform
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_DATA = HERE / 'data' / 'nomad_snapshot.csv'
DEFAULT_OUT = HERE / 'outputs'

# ── 第 8 讲继承：外层 / 内层 / λ ────────────────────────────────
SEED_OUTER_RANDOM = 2029
SEED_OUTER_GROUP = 2030
SEED_INNER_BASE = 2031
N_OUTER = 5
N_INNER = 3
LAMBDA_GRID = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]
TIE_TOL = 1e-12

# ── 本讲新增：CART / RF 冻结参数 ───────────────────────────────
SEED_CART = 9040          # 内层候选与单折森林
SEED_REFIT = 9041         # 外层全训练重 fit（inner 位固定为 3）
SEED_PERM = 9042          # 置换重要性
SEED_DEV = 9043           # 开发解释模型（inner 位固定为 0）
N_TREES = 32
RF_GRID = [(d, l, m) for d in (2, 4) for l in (10, 3) for m in (2, 4)]
DEV_OUTER = 0             # 解释锚点：group 协议外层 0
DEV_INNER = 0             # 解释模型用 inner0 的 train / eval

MODELS = ('mean', 'ridge', 'rf')
FORMULA_TOKEN = re.compile(r'([A-Z][a-z]?)(\d*)')
FEATURE_NAMES = ['mean_Z', 'var_Z', 'mean_EN', 'range_EN']
FEATURE_ZH = ['平均原子序数', '原子序数加权方差', '平均电负性', '电负性极差']


# ─────────────── 化学式与特征（第 4/6/8 讲同一实现） ───────────────
def load_elements(path: Path) -> dict:
    rows = list(csv.DictReader(path.open(encoding='utf-8-sig')))
    return {r['element']: (float(r['Z']), float(r['electronegativity_pauling'])) for r in rows}


def parse_formula(formula: str, elements: dict) -> dict:
    """只接受「元素 + 整数下标」的简单式；整串必须被完全消费，未知元素报错。"""
    counts, pos = {}, 0
    while pos < len(formula):
        m = FORMULA_TOKEN.match(formula, pos)
        if not m:
            raise ValueError(f'化学式无法解析：{formula!r}（位置 {pos}）')
        sym, num = m.group(1), m.group(2)
        if sym not in elements:
            raise ValueError(f'未知元素 {sym}（化学式 {formula!r}）')
        n = int(num) if num else 1
        if n <= 0:
            raise ValueError(f'非正计数 {n}（化学式 {formula!r}）')
        counts[sym] = counts.get(sym, 0) + n
        pos = m.end()
    if not counts:
        raise ValueError(f'空化学式：{formula!r}')
    return counts


def features(counts: dict, elements: dict) -> np.ndarray:
    """四维成分特征：原子分数加权 mean/var(Z)、mean/range(EN)。不触碰标签。"""
    syms = list(counts)
    n = np.array([counts[s] for s in syms], dtype=float)
    frac = n / n.sum()
    z = np.array([elements[s][0] for s in syms], dtype=float)
    en = np.array([elements[s][1] for s in syms], dtype=float)
    mean_z = float((frac * z).sum())
    var_z = float((frac * (z - mean_z) ** 2).sum())      # 加权总体方差（不除 n-1）
    mean_en = float((frac * en).sum())
    range_en = float(en.max() - en.min())
    return np.array([mean_z, var_z, mean_en, range_en])


def load_rows(data_path: Path, elements: dict) -> list:
    rows = []
    with data_path.open(encoding='utf-8-sig') as f:
        for i, r in enumerate(csv.DictReader(f)):
            gap = (r.get('band_gap') or '').strip()
            if not gap:
                continue
            formula = r['formula'].strip()
            rows.append({
                'idx': i,
                'entry_id': r['entry_id'].strip(),
                'formula': formula,
                'y': float(gap),
                'x': features(parse_formula(formula, elements), elements),
            })
    return rows


# ─────────────── 外层 / 内层折（与第 8 讲逐条一致） ───────────────
def outer_folds(rows: list, protocol: str) -> list:
    n = len(rows)
    if protocol == 'random':
        perm = np.random.default_rng(SEED_OUTER_RANDOM).permutation(n)
        parts = np.array_split(perm, N_OUTER)
        folds = []
        for k, ev in enumerate(parts):
            ev = np.sort(ev)
            tr = np.sort(np.setdiff1d(np.arange(n), ev))
            folds.append({'fold': k, 'eval_idx': ev, 'train_idx': tr,
                          'eval_groups': sorted({rows[i]['formula'] for i in ev})})
        return folds
    if protocol == 'group':
        formulas = sorted({r['formula'] for r in rows})
        perm = np.random.default_rng(SEED_OUTER_GROUP).permutation(len(formulas))
        shuffled = [formulas[i] for i in perm]
        parts = np.array_split(np.arange(len(formulas)), N_OUTER)
        folds = []
        for k, gi in enumerate(parts):
            ev_groups = sorted(shuffled[i] for i in gi)
            tr_groups = sorted(set(formulas) - set(ev_groups))
            ev = np.array([r['idx'] for r in rows if r['formula'] in ev_groups])
            tr = np.array([r['idx'] for r in rows if r['formula'] in tr_groups])
            folds.append({'fold': k, 'eval_idx': ev, 'train_idx': tr,
                          'eval_groups': ev_groups})
        return folds
    raise ValueError(protocol)


def inner_folds(rows: list, protocol: str, train_idx: np.ndarray, outer: int) -> list:
    seed = SEED_INNER_BASE + outer
    if protocol == 'random':
        idx = np.sort(train_idx)
        perm = np.random.default_rng(seed).permutation(len(idx))
        parts = np.array_split(perm, N_INNER)
        out = []
        for j, p in enumerate(parts):
            ev = np.sort(idx[p])
            tr = np.sort(np.setdiff1d(idx, ev))
            out.append({'inner': j, 'train_idx': tr, 'eval_idx': ev,
                        'eval_groups': sorted({rows[i]['formula'] for i in ev})})
        return out
    if protocol == 'group':
        formulas = sorted({rows[i]['formula'] for i in train_idx})
        perm = np.random.default_rng(seed).permutation(len(formulas))
        shuffled = [formulas[i] for i in perm]
        parts = np.array_split(np.arange(len(formulas)), N_INNER)
        out = []
        for j, gi in enumerate(parts):
            ev_groups = sorted(shuffled[i] for i in gi)
            tr_groups = sorted(set(formulas) - set(ev_groups))
            ev = np.array([rows[i]['idx'] for i in train_idx if rows[i]['formula'] in ev_groups])
            tr = np.array([rows[i]['idx'] for i in train_idx if rows[i]['formula'] in tr_groups])
            out.append({'inner': j, 'train_idx': tr, 'eval_idx': ev, 'eval_groups': ev_groups})
        return out
    raise ValueError(protocol)


# ─────────────── 均值 / Ridge（第 8 讲实现） ───────────────
def standardize_fit(X: np.ndarray):
    mu = X.mean(axis=0)
    sd = X.std(axis=0, ddof=0)
    sd[sd == 0] = 1.0
    return mu, sd


def fit_mean(y: np.ndarray) -> dict:
    return {'kind': 'mean', 'intercept': float(y.mean()), 'coef': [0.0] * len(FEATURE_NAMES)}


def fit_ridge(Z: np.ndarray, y: np.ndarray, lam: float) -> dict:
    n = len(y)
    zm, ym = Z.mean(axis=0), y.mean()
    Zc, yc = Z - zm, y - ym
    A = Zc.T @ Zc + n * lam * np.eye(Z.shape[1])
    b = np.linalg.solve(A, Zc.T @ yc)
    return {'kind': 'ridge', 'intercept': float(ym - zm @ b), 'coef': b.tolist(), 'lam': float(lam)}


def predict_linear(model: dict, Z: np.ndarray) -> np.ndarray:
    return model['intercept'] + Z @ np.asarray(model['coef'], dtype=float)


def mae(y, yhat) -> float:
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(yhat))))


def rmse(y, yhat) -> float:
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(yhat)) ** 2)))


def r2(y, yhat) -> float:
    y = np.asarray(y, dtype=float)
    sst = float(np.sum((y - y.mean()) ** 2))
    return float('nan') if sst == 0 else float(1.0 - np.sum((y - yhat) ** 2) / sst)


# ─────────────── 小型回归 CART ───────────────
def _sse(v: np.ndarray) -> float:
    """直接残差平方和：先取均值再逐项平方，不做 sum(y²)−(sum y)²/n 的消减。"""
    if v.size == 0:
        return 0.0
    return max(0.0, float(np.sum((v - v.mean()) ** 2)))


def _best_split(Xn: np.ndarray, yn: np.ndarray, feats, min_leaf: int):
    """在抽中特征的**全部**合法候选阈值上比较 SSE，返回 (sse, feature, threshold, n_left)。

    本冻结数据的四特征只在 14 个成分上取不同值，每节点候选数最多十来个，
    因此直接对每个候选计算两侧的直接残差平方和（float64，无前缀和消减），
    不做任何带宽预筛。并列（总 SSE 差 ≤1e-12）按较小特征下标、再按较小阈值确定。
    left = {x_f <= threshold}，right = {x_f > threshold}；计数含 bootstrap 重复。
    """
    n = len(yn)
    if n == 0:
        return None
    y64 = np.asarray(yn, dtype=float)
    cands = []
    for f in feats:
        x = Xn[:, f]
        order = np.argsort(x, kind='stable')
        xs = x[order]
        ys = y64[order]
        k = np.nonzero(xs[:-1] < xs[1:])[0] + 1        # 相邻不同值 → 可切位置
        k = k[(k >= min_leaf) & (k <= n - min_leaf)]
        for kk in k.tolist():
            direct = _sse(ys[:kk]) + _sse(ys[kk:])
            cands.append((direct, int(f), float(0.5 * (xs[kk - 1] + xs[kk])), int(kk)))
    if not cands:
        return None
    best = min(c[0] for c in cands)
    near = [c for c in cands if c[0] - best <= TIE_TOL]
    return min(near, key=lambda c: (c[1], c[2]))


def build_tree(Xn: np.ndarray, yn: np.ndarray, params: dict, rng, depth: int = 0,
               audit: list | None = None) -> dict:
    """深度优先（先左后右）建树；叶预测该节点 bootstrap 样本的 y 均值。

    停长顺序固定：深度达标或样本数 < 2×min_leaf → 直接成叶（不消耗特征抽样）；
    否则**先**抽 mtry 个特征（消耗 rng），再判断能否分割。
    固定数据与种子可确保确定性；修改固定外层评价折的标签不会影响该折的训练与预测
    （训练成员不变），但不能推广为「训练标签任意改变而树结构不变」。
    """
    max_depth, min_leaf, mtry = params['max_depth'], params['min_leaf'], params['mtry']
    node = {'depth': depth, 'n': int(len(yn)), 'mean': float(yn.mean())}
    if audit is not None:
        audit.append(node)
    stop = (depth >= max_depth) or (len(yn) < 2 * min_leaf)
    if not stop:
        feats = sorted(rng.choice(len(FEATURE_NAMES), size=mtry, replace=False).tolist())
        node['feats'] = feats
        split = _best_split(Xn, yn, feats, min_leaf)
        if split is not None:
            sse_p = _sse(yn)
            node['sse'] = sse_p
            node['best_sse'] = split[0]
            if sse_p - split[0] > TIE_TOL:
                f, thr = split[1], split[2]
                mask = Xn[:, f] <= thr
                node.update({'feature': f, 'threshold': thr, 'n_left': int(mask.sum())})
                node['left'] = build_tree(Xn[mask], yn[mask], params, rng, depth + 1, audit)
                node['right'] = build_tree(Xn[~mask], yn[~mask], params, rng, depth + 1, audit)
    if 'left' not in node:
        node['leaf'] = True
        node['value'] = float(yn.mean())
    return node


def tree_predict(node: dict, x: np.ndarray) -> float:
    while not node.get('leaf'):
        node = node['left'] if x[node['feature']] <= node['threshold'] else node['right']
    return node['value']


def fit_rf(X: np.ndarray, y: np.ndarray, params: dict, protocol: str, outer: int,
           inner: int, seed_base: int, stage: str, audit_sink=None,
           candidate: str = '', fit_global=None) -> dict:
    """固定 32 棵树；每树独立 SeedSequence([seed_base, protocol_index, outer, inner, tree])。

    先 bootstrap（有放回抽 n_fit 条，记录 local 位置与全局成员，含重复），再用同一 rng
    逐节点抽特征；不对外层 y 做任何调参。
    audit_sink（list）会收到一条森林记录：protocol/outer/stage/candidate/参数/种子/
    排序后的 fit_global_indices/每树节点结构/每树 bootstrap local 与全局成员。
    """
    pid = 0 if protocol == 'random' else 1
    n = len(y)
    trees, members = [], []
    for t in range(N_TREES):
        rng = np.random.default_rng(np.random.SeedSequence([seed_base, pid, outer, inner, t]))
        boot = rng.integers(0, n, n)
        members.append(boot.copy())
        trees.append(build_tree(X[boot], y[boot], params, rng, 0, None))
    if audit_sink is not None:
        fg = None if fit_global is None else [int(v) for v in fit_global]
        audit_sink.append({
            'meta': {'protocol': protocol, 'outer_fold': int(outer), 'stage': stage,
                     'candidate': candidate, 'params': params, 'seed_base': int(seed_base),
                     'protocol_index': pid, 'inner_slot': int(inner), 'n_trees': N_TREES,
                     'n_fit': int(n),
                     'fit_global_indices': sorted(fg) if fg is not None else None},
            'trees': trees,
            'members': members,
        })
    return {'kind': 'rf', 'params': params, 'trees': trees, 'n_trees': N_TREES}


def predict_rf(model: dict, X: np.ndarray) -> np.ndarray:
    out = np.empty(len(X))
    for i, x in enumerate(X):
        out[i] = float(np.mean([tree_predict(t, x) for t in model['trees']]))
    return out


def rf_label(params: dict) -> str:
    return f"d{params['max_depth']}-l{params['min_leaf']}-m{params['mtry']}"


# ─────────────── 单个外层折 ───────────────
def run_outer_fold(rows, X, y, protocol: str, fold: dict, audit_sink=None) -> dict:
    tr_idx, ev_idx = fold['train_idx'], fold['eval_idx']
    in_folds = inner_folds(rows, protocol, tr_idx, fold['fold'])
    t0 = time.time()

    # ── 内层：均值、6 个 λ 的 Ridge、8 组 RF 候选，全部在三内折评价集上累计残差
    mean_res = []
    ridge_res = {lam: [] for lam in LAMBDA_GRID}
    rf_res = {k: [] for k in range(len(RF_GRID))}
    for f in in_folds:
        itr, iev = f['train_idx'], f['eval_idx']
        mu, sd = standardize_fit(X[itr])
        Ztr, Zev = (X[itr] - mu) / sd, (X[iev] - mu) / sd
        mean_res.extend((y[iev] - predict_linear(fit_mean(y[itr]), Zev)).tolist())
        for lam in LAMBDA_GRID:
            ridge_res[lam].extend((y[iev] - predict_linear(fit_ridge(Ztr, y[itr], lam), Zev)).tolist())
        for ci, (d, l, m) in enumerate(RF_GRID):
            params = {'max_depth': d, 'min_leaf': l, 'mtry': m}
            rf = fit_rf(X[itr], y[itr], params, protocol, fold['fold'], f['inner'],
                        SEED_CART, f'inner{f["inner"]}', audit_sink,
                        candidate=rf_label(params), fit_global=itr)
            rf_res[ci].extend((y[iev] - predict_rf(rf, X[iev])).tolist())

    inner_rows = []
    for lam in LAMBDA_GRID:
        inner_rows.append({'model': 'ridge', 'param': f'lambda={lam}',
                           'pooled_mae': float(np.mean(np.abs(ridge_res[lam]))),
                           'n_oof': len(ridge_res[lam])})
    for ci, (d, l, m) in enumerate(RF_GRID):
        inner_rows.append({'model': 'rf', 'param': rf_label({'max_depth': d, 'min_leaf': l, 'mtry': m}),
                           'pooled_mae': float(np.mean(np.abs(rf_res[ci]))),
                           'n_oof': len(rf_res[ci])})
    inner_rows.append({'model': 'mean', 'param': 'train-mean',
                       'pooled_mae': float(np.mean(np.abs(mean_res))), 'n_oof': len(mean_res)})

    # Ridge：λ 最小者胜平局
    ridge_cands = [r for r in inner_rows if r['model'] == 'ridge']
    best_lam_mae = min(r['pooled_mae'] for r in ridge_cands)
    chosen_lam = min([r for r in ridge_cands if r['pooled_mae'] - best_lam_mae <= TIE_TOL],
                     key=lambda r: float(r['param'].split('=')[1]))
    # RF：按网格固定顺序取前序（浅树、较大叶、较小 mtry）
    rf_cands = [r for r in inner_rows if r['model'] == 'rf']
    best_rf_mae = min(r['pooled_mae'] for r in rf_cands)
    order = {rf_label({'max_depth': d, 'min_leaf': l, 'mtry': m}): i
             for i, (d, l, m) in enumerate(RF_GRID)}
    chosen_rf_label = min([r['param'] for r in rf_cands
                           if r['pooled_mae'] - best_rf_mae <= TIE_TOL], key=lambda p: order[p])
    chosen_rf_params = next({'max_depth': d, 'min_leaf': l, 'mtry': m}
                            for (d, l, m) in RF_GRID
                            if rf_label({'max_depth': d, 'min_leaf': l, 'mtry': m}) == chosen_rf_label)

    # ── 选完后：整个外层训练集重 fit（Ridge 重 fit scaler；RF 用 base 9041、inner 位 3）
    mu, sd = standardize_fit(X[tr_idx])
    Ztr, Zev = (X[tr_idx] - mu) / sd, (X[ev_idx] - mu) / sd
    m_mean = fit_mean(y[tr_idx])
    m_ridge = fit_ridge(Ztr, y[tr_idx], float(chosen_lam['param'].split('=')[1]))
    m_rf = fit_rf(X[tr_idx], y[tr_idx], chosen_rf_params, protocol, fold['fold'], 3,
                  SEED_REFIT, 'outer', audit_sink,
                  candidate=chosen_rf_label, fit_global=tr_idx)
    pred_mean = predict_linear(m_mean, Zev)
    pred_ridge = predict_linear(m_ridge, Zev)
    pred_rf = predict_rf(m_rf, X[ev_idx])

    tr_groups = sorted({rows[i]['formula'] for i in tr_idx})
    return {
        'protocol': protocol, 'outer_fold': fold['fold'],
        'n_train': int(len(tr_idx)), 'n_eval': int(len(ev_idx)),
        'n_train_formula': len(tr_groups), 'n_eval_formula': len(fold['eval_groups']),
        'eval_groups': fold['eval_groups'],
        'formula_overlap': sorted(set(tr_groups) & set(fold['eval_groups'])),
        'chosen_lambda': float(chosen_lam['param'].split('=')[1]),
        'chosen_rf': chosen_rf_label, 'chosen_rf_params': chosen_rf_params,
        'inner_rows': inner_rows,
        'ridge_model': m_ridge, 'mean_model': m_mean,
        'rf_params': chosen_rf_params,
        'scaler': {'mean': mu.tolist(), 'scale': sd.tolist()},
        'eval_idx': ev_idx.tolist(), 'train_idx': tr_idx.tolist(),
        'pred_mean': pred_mean.tolist(), 'pred_ridge': pred_ridge.tolist(),
        'pred_rf': pred_rf.tolist(),
        'y_eval': y[ev_idx].tolist(),
        'mae_mean': mae(y[ev_idx], pred_mean),
        'mae_ridge': mae(y[ev_idx], pred_ridge),
        'mae_rf': mae(y[ev_idx], pred_rf),
        'rmse_ridge': rmse(y[ev_idx], pred_ridge),
        'rmse_rf': rmse(y[ev_idx], pred_rf),
        'seconds': round(time.time() - t0, 3),
    }


def run_protocol(rows, X, y, protocol: str, only_fold=None, audit_sink=None) -> dict:
    results = []
    folds = outer_folds(rows, protocol)
    for fold in folds:
        if only_fold is not None and fold['fold'] != only_fold:
            continue
        results.append(run_outer_fold(rows, X, y, protocol, fold, audit_sink))
    return {'results': results}


# ─────────────── 汇总 ───────────────
def collect_oof(rows, run: dict, model: str, complete: bool = True) -> dict:
    out = {}
    for r in run['results']:
        pred = {'mean': r['pred_mean'], 'ridge': r['pred_ridge'], 'rf': r['pred_rf']}[model]
        for k, i in enumerate(r['eval_idx']):
            out[i] = {'yhat': float(pred[k]), 'outer_fold': r['outer_fold'],
                      'abs_error': abs(float(rows[i]['y'] - pred[k]))}
    if complete:
        assert sorted(out) == list(range(len(rows))), 'OOF 覆盖不完整'
    return out


def formula_mae(rows, oof: dict) -> list:
    bucket = {}
    for i, rec in oof.items():
        bucket.setdefault(rows[i]['formula'], []).append(rec['abs_error'])
    return [{'formula': f, 'n': len(v), 'mae': float(np.mean(v))} for f, v in sorted(bucket.items())]


def pooled_metrics(rows, oof: dict) -> dict:
    ys = np.array([rows[i]['y'] for i in sorted(oof)], dtype=float)
    yh = np.array([oof[i]['yhat'] for i in sorted(oof)], dtype=float)
    return {'n': len(ys), 'mae': mae(ys, yh), 'rmse': rmse(ys, yh), 'r2': r2(ys, yh)}


# ─────────────── 开发解释诊断（锚点：group 外层 0 训练成员） ───────────────
def development(rows, X, y, out: Path, audit_sink=None) -> dict:
    folds = outer_folds(rows, 'group')
    anchor = next(f for f in folds if f['fold'] == DEV_OUTER)
    ins = inner_folds(rows, 'group', anchor['train_idx'], DEV_OUTER)
    dev_in = next(f for f in ins if f['inner'] == DEV_INNER)

    # 用该外层训练集内的三折选择 RF 参数（与外层 fold0 的选型一致，这里独立重算以便单跑）
    scores = {}
    for ci, (d, l, m) in enumerate(RF_GRID):
        params = {'max_depth': d, 'min_leaf': l, 'mtry': m}
        res = []
        for f in ins:
            rf = fit_rf(X[f['train_idx']], y[f['train_idx']], params, 'group', DEV_OUTER,
                        f['inner'], SEED_CART, f'dev-inner{f["inner"]}', audit_sink,
                        candidate=rf_label(params), fit_global=f['train_idx'])
            res.extend((y[f['eval_idx']] - predict_rf(rf, X[f['eval_idx']])).tolist())
        scores[rf_label(params)] = float(np.mean(np.abs(res)))
    best = min(scores.values())
    order = {rf_label({'max_depth': d, 'min_leaf': l, 'mtry': m}): i
             for i, (d, l, m) in enumerate(RF_GRID)}
    label = min([k for k, v in scores.items() if v - best <= TIE_TOL], key=lambda k: order[k])
    params = next({'max_depth': d, 'min_leaf': l, 'mtry': m} for (d, l, m) in RF_GRID
                  if rf_label({'max_depth': d, 'min_leaf': l, 'mtry': m}) == label)

    model = fit_rf(X[dev_in['train_idx']], y[dev_in['train_idx']], params, 'group',
                   DEV_OUTER, DEV_INNER, SEED_DEV, 'dev', audit_sink,
                   candidate=rf_label(params), fit_global=dev_in['train_idx'])
    Xtr, ytr = X[dev_in['train_idx']], y[dev_in['train_idx']]
    Xev, yev = X[dev_in['eval_idx']], y[dev_in['eval_idx']]
    base_pred = predict_rf(model, Xev)
    base_mae = mae(yev, base_pred)

    # 置换重要性：逐特征独立打乱评价列，repeat=10，每次从原 X 复制
    perm_rows, perm_summary = [], []
    for fi, name in enumerate(FEATURE_NAMES):
        deltas = []
        for rep in range(10):
            rng = np.random.default_rng(np.random.SeedSequence([SEED_PERM, fi, rep]))
            Xp = Xev.copy()
            Xp[:, fi] = Xp[rng.permutation(len(Xp)), fi]
            d = mae(yev, predict_rf(model, Xp)) - base_mae
            deltas.append(d)
            perm_rows.append({'feature': name, 'feature_zh': FEATURE_ZH[fi], 'repeat': rep,
                              'mae': mae(yev, predict_rf(model, Xp)),
                              'delta_mae': d})
        perm_summary.append({'feature': name, 'feature_zh': FEATURE_ZH[fi],
                             'delta_mean': float(np.mean(deltas)),
                             'delta_std_ddof0': float(np.std(deltas, ddof=0)),
                             'delta_min': float(np.min(deltas)), 'delta_max': float(np.max(deltas)),
                             'n_repeats': len(deltas)})

    # PDP：mean_Z 的 0.05—0.95 共 11 个等距分位（linear），去重；背景只用解释模型 train
    qs = np.linspace(0.05, 0.95, 11)
    grid = np.quantile(Xtr[:, 0], qs, method='linear')
    grid = np.unique(grid)
    pdp = []
    for g in grid:
        Xb = Xtr.copy()
        Xb[:, 0] = g
        pdp.append({'mean_Z': float(g), 'pdp_eV': float(np.mean(predict_rf(model, Xb)))})

    # 相关矩阵（解释模型 train 上的 Pearson）
    corr = np.corrcoef(Xtr, rowvar=False)

    dev = {
        'protocol': 'group', 'outer_fold': DEV_OUTER, 'inner_fold': DEV_INNER,
        'n_train': int(len(dev_in['train_idx'])), 'n_eval': int(len(dev_in['eval_idx'])),
        'eval_groups': dev_in['eval_groups'],
        'rf_params': params, 'rf_label': label,
        'inner_scores': scores,
        'seed_base': SEED_DEV, 'inner_slot': DEV_INNER,
        'base_mae_eV': base_mae,
        'permutation_repeats': 10, 'permutation_seed': SEED_PERM,
        'pdp_quantiles': [float(q) for q in qs], 'pdp_n_grid': int(len(grid)),
        'note': ('解释模型只用 group 外层 0 的 inner0 train 训练、在其 inner0 eval 上诊断；'
                 '这些标签参与过内层选型，因此是开发诊断，不是独立性能验证；'
                 '该模型也不是外层全训练重 fit 的评价模型。'),
        'limits': ('置换误差条只反映置换随机性，不是模型或泛化置信区间；'
                   '相关特征会稀释重要性，打乱也会破坏联合支持；PDP 在相关输入下会用到'
                   '不真实或低支持的特征组合，不能当可实施的干预。'),
    }
    return {'dev': dev, 'perm_rows': perm_rows, 'perm_summary': perm_summary,
            'pdp': pdp, 'corr': corr,
            'train_idx': dev_in['train_idx'].tolist(), 'eval_idx': dev_in['eval_idx'].tolist()}


# ─────────────── 自包含 SVG ───────────────
def _svg_head(w, h, title, sub=''):
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
         '<rect width="100%" height="100%" fill="#ffffff"/>',
         f'<text x="24" y="28" font-family="Microsoft YaHei, sans-serif" font-size="16" '
         f'fill="#0E3F8C" font-weight="bold">{title}</text>']
    if sub:
        s.append(f'<text x="24" y="48" font-family="Microsoft YaHei, sans-serif" font-size="11" '
                 f'fill="#6B7889">{sub}</text>')
    return s


def svg_bars(path: Path, labels, values, title, ylabel, color='#1E4FA8', w=760, h=430,
             ref=None, value_fmt='{:.3f}', sub=''):
    L, R, T, B = 78, 24, 62, 84
    vmax = max(values) * 1.18 if values and max(values) > 0 else 1.0
    def X(i): return L + (i + 0.5) * (w - L - R) / len(labels)
    def Y(v): return h - B - v / vmax * (h - T - B)
    s = _svg_head(w, h, title, sub)
    for k in range(5):
        gy = vmax * k / 4
        s.append(f'<line x1="{L}" y1="{Y(gy):.1f}" x2="{w-R}" y2="{Y(gy):.1f}" stroke="#E6EBF2"/>')
        s.append(f'<text x="{L-8}" y="{Y(gy)+4:.1f}" font-size="11" fill="#6B7889" '
                 f'text-anchor="end">{gy:.2f}</text>')
    bw = (w - L - R) / len(labels) * 0.56
    for i, v in enumerate(values):
        s.append(f'<rect x="{X(i)-bw/2:.1f}" y="{Y(v):.1f}" width="{bw:.1f}" '
                 f'height="{h-B-Y(v):.1f}" fill="{color}" fill-opacity="0.85"/>')
        s.append(f'<text x="{X(i):.1f}" y="{Y(v)-5:.1f}" font-size="10" fill="#3A4759" '
                 f'text-anchor="middle">{value_fmt.format(v)}</text>')
        s.append(f'<text x="{X(i):.1f}" y="{h-B+18}" font-size="10" fill="#3A4759" '
                 f'text-anchor="middle" transform="rotate(-28 {X(i):.1f} {h-B+18})">{labels[i]}</text>')
    if ref is not None:
        s.append(f'<line x1="{L}" y1="{Y(ref):.1f}" x2="{w-R}" y2="{Y(ref):.1f}" '
                 f'stroke="#B3261E" stroke-dasharray="6,4"/>')
    s.append(f'<line x1="{L}" y1="{h-B}" x2="{w-R}" y2="{h-B}" stroke="#B8C2D0"/>')
    s.append(f'<text x="16" y="{(T+h-B)/2}" font-size="12" fill="#3A4759" '
             f'transform="rotate(-90 16 {(T+h-B)/2})" text-anchor="middle">{ylabel}</text>')
    s.append('</svg>')
    path.write_text('\n'.join(s), encoding='utf-8')


def svg_errorbars(path: Path, labels, means, errs, title, ylabel, w=780, h=440, sub=''):
    """柱 = 均值，线段 = mean±std（带端帽）；纵轴覆盖全部 mean±std，负值保留。

    labels: [(中文名, 特征名)]，两行用两个 <text> 绘制（SVG 文本不会自动换行）。
    """
    L, R, T, B = 84, 24, 64, 104
    lo_all = [m - e for m, e in zip(means, errs)] + [0.0]
    hi_all = [m + e for m, e in zip(means, errs)] + [0.0]
    lo, hi = min(lo_all), max(hi_all)
    pad = (hi - lo) * 0.16 or 0.1
    lo, hi = lo - pad, hi + pad
    def Y(v): return h - B - (v - lo) / (hi - lo) * (h - T - B)
    def X(i): return L + (i + 0.5) * (w - L - R) / len(labels)
    s = _svg_head(w, h, title, sub)
    for k in range(5):
        gv = lo + (hi - lo) * k / 4
        s.append(f'<line x1="{L}" y1="{Y(gv):.1f}" x2="{w-R}" y2="{Y(gv):.1f}" stroke="#E6EBF2"/>')
        s.append(f'<text x="{L-8}" y="{Y(gv)+4:.1f}" font-size="11" fill="#6B7889" '
                 f'text-anchor="end">{gv:.2f}</text>')
    s.append(f'<line x1="{L}" y1="{Y(0):.1f}" x2="{w-R}" y2="{Y(0):.1f}" stroke="#8C99AA"/>')
    bw = (w - L - R) / len(labels) * 0.46
    for i, (m, e) in enumerate(zip(means, errs)):
        xc = X(i)
        s.append(f'<rect x="{xc-bw/2:.1f}" y="{min(Y(m), Y(0)):.1f}" width="{bw:.1f}" '
                 f'height="{abs(Y(m)-Y(0)):.1f}" fill="#1E4FA8" fill-opacity="0.82"/>')
        y_hi, y_lo = Y(m + e), Y(m - e)
        s.append(f'<line x1="{xc:.1f}" y1="{y_hi:.1f}" x2="{xc:.1f}" y2="{y_lo:.1f}" '
                 f'stroke="#0B1B33" stroke-width="1.6"/>')
        for yy in (y_hi, y_lo):
            s.append(f'<line x1="{xc-7:.1f}" y1="{yy:.1f}" x2="{xc+7:.1f}" y2="{yy:.1f}" '
                     f'stroke="#0B1B33" stroke-width="1.6"/>')
        s.append(f'<text x="{xc:.1f}" y="{min(Y(m),Y(0))-6:.1f}" font-size="10" fill="#3A4759" '
                 f'text-anchor="middle">{m:.2f}</text>')
        line1, line2 = labels[i]
        s.append(f'<text x="{xc:.1f}" y="{h-B+20}" font-size="10.5" fill="#3A4759" '
                 f'text-anchor="middle">{line1}</text>')
        s.append(f'<text x="{xc:.1f}" y="{h-B+34}" font-size="9.5" fill="#6B7889" '
                 f'text-anchor="middle">{line2}</text>')
    s.append(f'<line x1="{L}" y1="{h-B}" x2="{w-R}" y2="{h-B}" stroke="#B8C2D0"/>')
    s.append(f'<text x="16" y="{(T+h-B)/2}" font-size="12" fill="#3A4759" '
             f'transform="rotate(-90 16 {(T+h-B)/2})" text-anchor="middle">{ylabel}</text>')
    s.append('</svg>')
    path.write_text('\n'.join(s), encoding='utf-8')


def svg_grouped(path: Path, labels, series, title, ylabel, w=780, h=430, sub=''):
    """series: [(name, values, color)]；用于置换重要性均值±重复 std。"""
    L, R, T, B = 82, 24, 62, 92
    allv = [v for _, vals, _ in series for v in vals]
    lo, hi = min(0.0, min(allv)), max(0.0, max(allv))
    span = (hi - lo) or 1.0
    hi += span * 0.18
    def Y(v): return h - B - (v - lo) / (hi - lo) * (h - T - B)
    def X(i): return L + (i + 0.5) * (w - L - R) / len(labels)
    s = _svg_head(w, h, title, sub)
    for k in range(5):
        gv = lo + (hi - lo) * k / 4
        s.append(f'<line x1="{L}" y1="{Y(gv):.1f}" x2="{w-R}" y2="{Y(gv):.1f}" stroke="#E6EBF2"/>')
        s.append(f'<text x="{L-8}" y="{Y(gv)+4:.1f}" font-size="11" fill="#6B7889" '
                 f'text-anchor="end">{gv:.2f}</text>')
    s.append(f'<line x1="{L}" y1="{Y(0):.1f}" x2="{w-R}" y2="{Y(0):.1f}" stroke="#8C99AA"/>')
    n = len(series)
    bw = (w - L - R) / len(labels) * 0.62 / max(n, 1)
    for si, (name, vals, color) in enumerate(series):
        for i, v in enumerate(vals):
            x0 = X(i) - (n * bw) / 2 + si * bw
            s.append(f'<rect x="{x0:.1f}" y="{min(Y(v), Y(0)):.1f}" width="{bw*0.86:.1f}" '
                     f'height="{abs(Y(v)-Y(0)):.1f}" fill="{color}" fill-opacity="0.88"/>')
            s.append(f'<text x="{x0+bw*0.43:.1f}" y="{min(Y(v),Y(0))-4:.1f}" font-size="9" '
                     f'fill="#3A4759" text-anchor="middle">{v:.2f}</text>')
    for i, lb in enumerate(labels):
        s.append(f'<text x="{X(i):.1f}" y="{h-B+18}" font-size="10" fill="#3A4759" '
                 f'text-anchor="middle">{lb}</text>')
    s.append(f'<line x1="{L}" y1="{h-B}" x2="{w-R}" y2="{h-B}" stroke="#B8C2D0"/>')
    s.append(f'<text x="16" y="{(T+h-B)/2}" font-size="12" fill="#3A4759" '
             f'transform="rotate(-90 16 {(T+h-B)/2})" text-anchor="middle">{ylabel}</text>')
    lx = L
    for name, _, color in series:
        s.append(f'<rect x="{lx}" y="{T-24}" width="10" height="10" fill="{color}"/>'
                 f'<text x="{lx+14}" y="{T-15}" font-size="11" fill="#3A4759">{name}</text>')
        lx += 22 + 12 * len(name)
    s.append('</svg>')
    path.write_text('\n'.join(s), encoding='utf-8')


def svg_scatter(path: Path, pts, title, xlabel, ylabel, color='#1E4FA8', w=720, h=440,
                diagonal=None, sub=''):
    L, R, T, B = 74, 22, 62, 66
    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
    x0, x1 = min(xs), max(xs); y0, y1 = min(ys), max(ys)
    pxd = (x1 - x0) * 0.06 or 0.1; pyd = (y1 - y0) * 0.06 or 0.1
    x0, x1, y0, y1 = x0 - pxd, x1 + pxd, y0 - pyd, y1 + pyd
    def X(v): return L + (v - x0) / (x1 - x0) * (w - L - R)
    def Y(v): return h - B - (v - y0) / (y1 - y0) * (h - T - B)
    s = _svg_head(w, h, title, sub)
    for k in range(5):
        gx = x0 + (x1 - x0) * k / 4
        gy = y0 + (y1 - y0) * k / 4
        s.append(f'<text x="{X(gx):.1f}" y="{h-B+18}" font-size="11" fill="#6B7889" '
                 f'text-anchor="middle">{gx:.2f}</text>')
        s.append(f'<text x="{L-8}" y="{Y(gy)+4:.1f}" font-size="11" fill="#6B7889" '
                 f'text-anchor="end">{gy:.2f}</text>')
        s.append(f'<line x1="{L}" y1="{Y(gy):.1f}" x2="{w-R}" y2="{Y(gy):.1f}" stroke="#E6EBF2"/>')
    if diagonal:
        t0 = max(min(diagonal), x0, y0); t1 = min(max(diagonal), x1, y1)
        if t1 > t0:
            s.append(f'<line x1="{X(t0):.1f}" y1="{Y(t0):.1f}" x2="{X(t1):.1f}" '
                     f'y2="{Y(t1):.1f}" stroke="#9AA6B6" stroke-dasharray="5,4"/>')
    for (xv, yv) in pts:
        s.append(f'<circle cx="{X(xv):.1f}" cy="{Y(yv):.1f}" r="2.9" fill="{color}" fill-opacity="0.78"/>')
    s.append(f'<line x1="{L}" y1="{h-B}" x2="{w-R}" y2="{h-B}" stroke="#B8C2D0"/>')
    s.append(f'<line x1="{L}" y1="{T}" x2="{L}" y2="{h-B}" stroke="#B8C2D0"/>')
    s.append(f'<text x="{(L+w-R)/2}" y="{h-20}" font-size="12" fill="#3A4759" '
             f'text-anchor="middle">{xlabel}</text>')
    s.append(f'<text x="16" y="{(T+h-B)/2}" font-size="12" fill="#3A4759" '
             f'transform="rotate(-90 16 {(T+h-B)/2})" text-anchor="middle">{ylabel}</text>')
    s.append('</svg>')
    path.write_text('\n'.join(s), encoding='utf-8')


def svg_line(path: Path, pts, title, xlabel, ylabel, w=720, h=420, sub='', rug=None):
    L, R, T, B = 76, 22, 62, 66
    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
    x0, x1 = min(xs), max(xs); y0, y1 = min(ys), max(ys)
    x0, x1 = x0 - (x1 - x0) * 0.04, x1 + (x1 - x0) * 0.04
    y0, y1 = y0 - (y1 - y0) * 0.12, y1 + (y1 - y0) * 0.12
    def X(v): return L + (v - x0) / (x1 - x0) * (w - L - R)
    def Y(v): return h - B - (v - y0) / (y1 - y0) * (h - T - B)
    s = _svg_head(w, h, title, sub)
    for k in range(5):
        gv = y0 + (y1 - y0) * k / 4
        s.append(f'<line x1="{L}" y1="{Y(gv):.1f}" x2="{w-R}" y2="{Y(gv):.1f}" stroke="#E6EBF2"/>')
        s.append(f'<text x="{L-8}" y="{Y(gv)+4:.1f}" font-size="11" fill="#6B7889" '
                 f'text-anchor="end">{gv:.2f}</text>')
    for k in range(5):
        gx = x0 + (x1 - x0) * k / 4
        s.append(f'<text x="{X(gx):.1f}" y="{h-B+18}" font-size="11" fill="#6B7889" '
                 f'text-anchor="middle">{gx:.1f}</text>')
    if rug:
        for v in rug:
            s.append(f'<line x1="{X(v):.1f}" y1="{h-B}" x2="{X(v):.1f}" y2="{h-B-7}" '
                     f'stroke="#C3CCD9"/>')
    d = ' '.join(f'{"M" if i == 0 else "L"}{X(px):.1f},{Y(py):.1f}' for i, (px, py) in enumerate(pts))
    s.append(f'<path d="{d}" fill="none" stroke="#1E4FA8" stroke-width="2.2"/>')
    for (px, py) in pts:
        s.append(f'<circle cx="{X(px):.1f}" cy="{Y(py):.1f}" r="3.2" fill="#1E4FA8"/>')
    s.append(f'<line x1="{L}" y1="{h-B}" x2="{w-R}" y2="{h-B}" stroke="#B8C2D0"/>')
    s.append(f'<line x1="{L}" y1="{T}" x2="{L}" y2="{h-B}" stroke="#B8C2D0"/>')
    s.append(f'<text x="{(L+w-R)/2}" y="{h-20}" font-size="12" fill="#3A4759" '
             f'text-anchor="middle">{xlabel}</text>')
    s.append(f'<text x="16" y="{(T+h-B)/2}" font-size="12" fill="#3A4759" '
             f'transform="rotate(-90 16 {(T+h-B)/2})" text-anchor="middle">{ylabel}</text>')
    s.append('</svg>')
    path.write_text('\n'.join(s), encoding='utf-8')


def _fmt(v, nd=4):
    return 'NA' if v is None or (isinstance(v, float) and math.isnan(v)) else f'{v:.{nd}f}'


def write_csv(path: Path, rows: list, cols: list | None = None, nd: int | None = 4):
    """nd=4 供人读；nd=None 写 17 位有效数字，供学生逐项精确复算。"""
    if not rows:
        path.write_text('', encoding='utf-8-sig')
        return
    cols = cols or list(rows[0])

    def conv(v):
        if not isinstance(v, float):
            return v
        if math.isnan(v):
            return 'NA'
        return f'{v:.{nd}f}' if nd is not None else f'{v:.17g}'

    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: conv(v) for k, v in r.items()})


def write_csv_full(path: Path, cols, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow(cols)
        w.writerows(rows)


# ─────────────── 主流程 ───────────────
def main():
    ap = argparse.ArgumentParser(description='第9讲 树/集成与同协议模型比较（NumPy 离线）')
    ap.add_argument('--data', default=str(DEFAULT_DATA))
    ap.add_argument('--output-dir', default=str(DEFAULT_OUT))
    ap.add_argument('--protocol', default='all', choices=['random', 'group', 'all'])
    ap.add_argument('--outer-fold', type=int, default=None, help='只跑指定外层折（0 起）')
    ap.add_argument('--stage', default='all', choices=['all', 'models', 'development'])
    ap.add_argument('--no-development', action='store_true')
    args = ap.parse_args()

    t0 = time.time()
    data_path = Path(args.data).expanduser().resolve()
    out = Path(args.output_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    elements = load_elements(HERE / 'data' / 'element_properties.csv')
    rows = load_rows(data_path, elements)
    X = np.vstack([r['x'] for r in rows])
    y = np.array([r['y'] for r in rows], dtype=float)
    n = len(rows)
    formulas = sorted({r['formula'] for r in rows})
    assert n == 379, f'记录数 {n} != 379'
    assert len({r['entry_id'] for r in rows}) == n, 'entry_id 不唯一'
    assert len(formulas) == 14, f'formula 数 {len(formulas)} != 14'

    protocols = ['random', 'group'] if args.protocol == 'all' else [args.protocol]
    audit_sink = []
    runs, comparison, formula_rows, fold_rows, inner_rows = {}, [], [], [], []
    oof_all, fold_manifest, inner_manifest = {}, [], []

    if args.stage in ('all', 'models'):
        for p in protocols:
            runs[p] = run_protocol(rows, X, y, p, args.outer_fold, audit_sink)
        for p in protocols:
            for r in runs[p]['results']:
                fold_rows.append({
                    'protocol': p, 'outer_fold': r['outer_fold'],
                    'n_train': r['n_train'], 'n_eval': r['n_eval'],
                    'n_train_formula': r['n_train_formula'], 'n_eval_formula': r['n_eval_formula'],
                    'overlap_formula': ';'.join(r['formula_overlap']),
                    'chosen_lambda': r['chosen_lambda'], 'chosen_rf': r['chosen_rf'],
                    'mae_mean': r['mae_mean'], 'mae_ridge': r['mae_ridge'], 'mae_rf': r['mae_rf'],
                    'rmse_ridge': r['rmse_ridge'], 'rmse_rf': r['rmse_rf'],
                    'eval_groups': ';'.join(r['eval_groups']), 'seconds': r['seconds'],
                })
                for s in r['inner_rows']:
                    inner_rows.append({'protocol': p, 'outer_fold': r['outer_fold'],
                                       'model': s['model'], 'param': s['param'],
                                       'n_oof': s['n_oof'], 'pooled_mae': s['pooled_mae']})
                if r['n_eval_formula'] > 1:
                    assert not r['formula_overlap'] or p == 'random', 'group 协议出现 formula 交叉'
                for i in r['train_idx']:
                    fold_manifest.append({'protocol': p, 'outer_fold': r['outer_fold'], 'role': 'train',
                                          'entry_id': rows[i]['entry_id'], 'formula': rows[i]['formula'],
                                          'y': rows[i]['y']})
                for i in r['eval_idx']:
                    fold_manifest.append({'protocol': p, 'outer_fold': r['outer_fold'], 'role': 'eval',
                                          'entry_id': rows[i]['entry_id'], 'formula': rows[i]['formula'],
                                          'y': rows[i]['y']})
                for f in inner_folds(rows, p, np.array(r['train_idx']), r['outer_fold']):
                    for role, idxs in (('train', f['train_idx']), ('eval', f['eval_idx'])):
                        for i in idxs:
                            inner_manifest.append({'protocol': p, 'outer_fold': r['outer_fold'],
                                                   'inner_fold': f['inner'], 'role': role,
                                                   'entry_id': rows[i]['entry_id'],
                                                   'formula': rows[i]['formula']})
            for m in MODELS:
                oof = collect_oof(rows, runs[p], m, complete=(args.outer_fold is None))
                oof_all[(p, m)] = oof
                met = pooled_metrics(rows, oof)
                fm = formula_mae(rows, oof)
                comparison.append({'protocol': p, 'model': m, 'n': met['n'],
                                   'pooled_mae': met['mae'], 'rmse': met['rmse'], 'r2': met['r2'],
                                   'macro_formula_mae': float(np.mean([x['mae'] for x in fm])),
                                   'n_formula': len(fm)})
                for x in fm:
                    formula_rows.append({'protocol': p, 'model': m, 'formula': x['formula'],
                                         'n': x['n'], 'mae': x['mae']})

    # ── 开发解释
    dev = None
    if (not args.no_development and args.stage in ('all', 'development')
            and 'group' in protocols and args.outer_fold in (None, DEV_OUTER)):
        dev = development(rows, X, y, out, audit_sink)

    # ── 落盘：模型层
    if args.stage in ('all', 'models'):
        write_csv(out / 'fold_metrics.csv', fold_rows)
        write_csv(out / 'inner_cv_scores.csv', inner_rows)
        write_csv(out / 'protocol_comparison.csv', comparison, nd=None)
        write_csv(out / 'formula_metrics.csv', formula_rows, nd=None)
        write_csv(out / 'fold_manifest.csv',
                  fold_manifest, ['protocol', 'outer_fold', 'role', 'entry_id', 'formula', 'y'])
        write_csv(out / 'inner_fold_manifest.csv',
                  inner_manifest, ['protocol', 'outer_fold', 'inner_fold', 'role', 'entry_id', 'formula'])
        oof_rows = []
        for (p, m), oof in oof_all.items():
            for i in sorted(oof):
                oof_rows.append([p, m, rows[i]['entry_id'], rows[i]['formula'],
                                 oof[i]['outer_fold'], f"{rows[i]['y']:.17g}",
                                 f"{oof[i]['yhat']:.17g}", f"{oof[i]['abs_error']:.17g}"])
        write_csv_full(out / 'oof_predictions.csv',
                       ['protocol', 'model', 'entry_id', 'formula', 'outer_fold',
                        'y', 'yhat', 'abs_error'], oof_rows)
        models = {p: [{'outer_fold': r['outer_fold'], 'chosen_lambda': r['chosen_lambda'],
                       'chosen_rf': r['chosen_rf'], 'rf_params': r['rf_params'],
                       'scaler': r['scaler'], 'ridge': r['ridge_model'], 'mean': r['mean_model'],
                       'n_train': r['n_train'], 'n_eval': r['n_eval'],
                       'inner_scores': r['inner_rows']} for r in runs[p]['results']]
                  for p in protocols}
        (out / 'fold_models.json').write_text(
            json.dumps(models, ensure_ascii=False, indent=1), encoding='utf-8')

    # ── RF 审计：无条件写出（models / development 独立入口各自从空目录也能跑）
    adir = out / 'rf_audit'
    adir.mkdir(exist_ok=True)
    with (adir / 'entry_index.csv').open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow(['global_idx', 'entry_id', 'formula', 'csv_row_1based', 'y'])
        for gi, r in enumerate(rows):
            w.writerow([gi, r['entry_id'], r['formula'], r['idx'] + 1, f"{r['y']:.17g}"])
    with gzip.open(adir / 'bootstrap_members.csv.gz', 'wt', encoding='utf-8', newline='') as f:
        w = csv.writer(f)
        w.writerow(['protocol', 'outer_fold', 'stage', 'candidate', 'tree', 'n_fit',
                    'fit_global_indices_sha256', 'local_positions', 'global_indices'])
        for forest in audit_sink:
            m = forest['meta']
            fg = m['fit_global_indices'] or []
            fg_sha = hashlib.sha256((' '.join(str(v) for v in fg)).encode()).hexdigest()[:16]
            for t, arr in enumerate(forest['members']):
                glob = [fg[int(v)] for v in arr]
                w.writerow([m['protocol'], m['outer_fold'], m['stage'], m['candidate'], t,
                            m['n_fit'], fg_sha,
                            ' '.join(str(int(v)) for v in arr),
                            ' '.join(str(int(v)) for v in glob)])
    with gzip.open(adir / 'trees.jsonl.gz', 'wt', encoding='utf-8') as f:
        for forest in audit_sink:
            f.write(json.dumps({'meta': forest['meta'], 'trees': forest['trees']},
                               ensure_ascii=False, separators=(',', ':')) + '\n')
    (adir / 'README.txt').write_text(
        '本目录为第9讲随机森林的独立审计数据（gzip）。\n'
        'entry_index.csv：global_idx（0—378，本讲 379 条快照的行序）↔ entry_id / formula /\n'
        '  csv_row_1based（源 CSV 的 1 起行号）/ y。下面所有「global」编号都指这一列。\n'
        'bootstrap_members.csv.gz：每棵树一行。local_positions 是相对**本森林 fit 子集**\n'
        '  （见 trees.jsonl.gz 的 meta.fit_global_indices，升序）的位置序号，global_indices\n'
        '  是把 local_positions 映射回 entry_index.csv 的全局行号；两者都含重复（有放回抽样）。\n'
        'trees.jsonl.gz：每个森林一行 JSON，meta 含 protocol / outer_fold / stage / candidate /\n'
        '  params / seed_base / protocol_index / inner_slot / n_trees / n_fit /\n'
        '  fit_global_indices（升序全局行号）；trees 为 32 棵树的节点结构（feats、feature、\n'
        '  threshold、n、mean、sse、n_left、left/right；leaf=true 时给 value）。\n'
        'stage 与 candidate：inner0..inner2（内层候选选择，candidate = 8 组之一）、\n'
        '  outer（外层全训练重 fit，candidate = 选中组）、dev-inner0..dev-inner2 与 dev\n'
        '  （开发解释的选型与最终模型）。同一 stage 下有 8 个候选时靠 candidate 区分。\n'
        '读法：gzip.open(path, "rt", encoding="utf-8")，逐行 csv / json.loads。\n',
        encoding='utf-8')

    # ── 落盘：开发解释层
    if dev:
        d = dev['dev']
        man = [{'role': 'train', 'entry_id': rows[i]['entry_id'], 'formula': rows[i]['formula'],
                'y': rows[i]['y']} for i in dev['train_idx']]
        man += [{'role': 'eval', 'entry_id': rows[i]['entry_id'], 'formula': rows[i]['formula'],
                 'y': rows[i]['y']} for i in dev['eval_idx']]
        write_csv(out / 'development_manifest.csv', man, nd=None)
        write_csv(out / 'permutation_importance.csv', dev['perm_rows'],
                  ['feature', 'feature_zh', 'repeat', 'mae', 'delta_mae'], nd=None)
        write_csv(out / 'pdp.csv', dev['pdp'], ['mean_Z', 'pdp_eV'], nd=None)
        corr_rows = []
        for i, a in enumerate(FEATURE_NAMES):
            row = {'feature': a}
            for j, b in enumerate(FEATURE_NAMES):
                row[b] = float(dev['corr'][i, j])
            corr_rows.append(row)
        write_csv(out / 'feature_correlation.csv', corr_rows, ['feature'] + FEATURE_NAMES, nd=None)
        summary = {'development': d, 'permutation': dev['perm_summary']}
        (out / 'permutation_summary.json').write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
        (out / 'development_model.json').write_text(
            json.dumps({'development': d,
                        'audit': {
                            'trees': 'rf_audit/trees.jsonl.gz（stage=dev / dev-inner0..2）',
                            'bootstrap': 'rf_audit/bootstrap_members.csv.gz',
                            'index': 'rf_audit/entry_index.csv（global_idx ↔ entry_id）'}},
                       ensure_ascii=False, indent=2), encoding='utf-8')

        # ── 图
        svg_errorbars(out / 'permutation_importance.svg',
                      [(zh, n) for n, zh in zip(FEATURE_NAMES, FEATURE_ZH)],
                      [s['delta_mean'] for s in dev['perm_summary']],
                      [s['delta_std_ddof0'] for s in dev['perm_summary']],
                      '开发集置换重要性：基准 MAE {:.4f} eV，ΔMAE = 置换后 − 基准'.format(d['base_mae_eV']),
                      'ΔMAE（eV）',
                      sub='柱=10 次置换的均值，线段=均值±标准差(ddof0)，带端帽；负值保留未裁零；'
                          '只反映置换随机性，不是模型或泛化置信区间')
        svg_line(out / 'pdp_mean_Z.svg',
                 [(p['mean_Z'], p['pdp_eV']) for p in dev['pdp']],
                 'PDP：mean_Z（背景 = 解释模型训练成员 {} 条）'.format(d['n_train']),
                 'mean_Z（无量纲，原子序数加权平均）', '平均预测带隙（eV）',
                 sub='网格为训练集 0.05—0.95 的 11 个等距分位（去重后 {} 点）；底部刻线为训练集实际取值'.format(d['pdp_n_grid']),
                 rug=[float(v) for v in X[dev['train_idx'], 0]])
        svg_scatter(out / 'support_meanZ_varZ.svg',
                    [(float(a), float(b)) for a, b in X[dev['train_idx'], :][:, [0, 1]]],
                    '开发解释模型训练成员的实际支持（{} 条）'.format(d['n_train']),
                    'mean_Z（无量纲）', 'var_Z（无量纲）',
                    color='#2E7D32', sub='PDP 沿 mean_Z 取值时其余三列仍取原值，拼接点未必有真实材料支持')
        if args.stage in ('all', 'models') and oof_all.get(('group', 'rf')):
            oof = oof_all[('group', 'rf')]
            ys = [rows[i]['y'] for i in sorted(oof)]
            yh = [oof[i]['yhat'] for i in sorted(oof)]
            lo, hi = min(min(ys), min(yh)), max(max(ys), max(yh))
            svg_scatter(out / 'oof_group_rf.svg', list(zip(ys, yh)),
                        f'group 协议随机森林：OOF 预测 vs 观测（n={len(ys)}）',
                        '观测带隙 y（eV）', 'OOF 预测 ŷ（eV）', diagonal=(lo, hi))
        if args.stage in ('all', 'models') and comparison:
            svg_grouped(out / 'protocol_mae.svg',
                        [f"{c['protocol']}\n{c['model']}" for c in comparison],
                        [('pooled OOF MAE', [c['pooled_mae'] for c in comparison], '#1E4FA8')],
                        '六行同协议比较：pooled OOF MAE（379 条）', 'MAE（eV）',
                        sub='同一协议内比较模型；不同协议回答不同研究问题，不能据图排名')
            svg_grouped(out / 'protocol_macro.svg',
                        [f"{c['protocol']}\n{c['model']}" for c in comparison],
                        [('macro-formula MAE', [c['macro_formula_mae'] for c in comparison], '#B26A00')],
                        '六行同协议比较：14 式等权 macro-formula MAE', 'MAE（eV）',
                        sub='与 pooled 不同的加权口径：每式等权，小样本式被放大')

    # ── 元信息
    input_sha = hashlib.sha256(data_path.read_bytes()).hexdigest()
    ref_sha = hashlib.sha256((HERE / 'data' / 'nomad_snapshot.csv').read_bytes()).hexdigest()
    elem_sha = hashlib.sha256((HERE / 'data' / 'element_properties.csv').read_bytes()).hexdigest()
    card = {
        'dataset': data_path.name, 'n_records': n, 'n_formula': len(formulas),
        'label': {'name': 'band_gap', 'unit': 'eV',
                  'meaning': '计算带隙（NOMAD 快照），不是实验值；未做 J/eV 换算'},
        'features': {'names': FEATURE_NAMES,
                     'element_properties': 'Z 为原子序数（整数定义量）；Pauling 电负性采用继承第 4/6 讲教学表的近似值，'
                                           '非权威数据源；可复现本讲结果，但不能当作元素性质的权威取值。'},
        'source': {'input_file': str(data_path), 'input_sha256': input_sha,
                   'reference_snapshot_file': 'data/nomad_snapshot.csv',
                   'reference_snapshot_sha256': ref_sha,
                   'element_properties_file': 'data/element_properties.csv',
                   'element_properties_sha256': elem_sha,
                   'note': 'input_sha256 为本次实际读入文件指纹；reference_snapshot_sha256 仅确认仓库内默认快照未改。'},
        'provenance_limits': {
            'source': 'NOMAD 快照（历史文件名含 mp，实际来源 NOMAD，不是 Materials Project）。',
            'method_metadata': '泛函、截断、结构弛豫等计算元数据不完整；同式不同记录可能方法不同。',
            'license': '快照未附完整原始许可与出处记录；使用前请自行确认来源与授权。',
            'aggregation': '14 个 formula 不等于 14 个独立材料；同式多条记录描述符相同，不能当独立实验重复。',
        },
        'protocols': {
            'random': {'seed': SEED_OUTER_RANDOM, 'outer_folds': N_OUTER,
                       'folds': 'array_split(permutation(379),5)'},
            'group': {'seed': SEED_OUTER_GROUP, 'outer_folds': N_OUTER, 'unit': 'formula',
                      'n_groups': 14},
        },
        'inner': {'folds': N_INNER, 'seed_base': SEED_INNER_BASE, 'lambda_grid': LAMBDA_GRID,
                  'rf_grid': [rf_label({'max_depth': d, 'min_leaf': l, 'mtry': m})
                              for d, l, m in RF_GRID], 'rf_trees': N_TREES},
        'models': {'mean': '训练折 y 均值', 'ridge': '标准化后 L2 惩罚，截距不罚',
                   'rf': 'NumPy 实现的回归 CART + Bagging(32 树) + 每节点 mtry 特征抽样'},
        'not_implemented': ['SVR / 核脊回归（本讲只讲选型，未训练）', 'Boosting（只讲机制）',
                            'SHAP（只讲概念，未运行 shap 包）', '结构/图表示特征', 'density / spg / 目标代理'],
        'note': '379 条已在第 6 讲展示；本讲没有新增封存独立测试集，外层折只作「外层评价折」。',
    }
    (out / 'data_card.json').write_text(json.dumps(card, ensure_ascii=False, indent=2), encoding='utf-8')
    versions = {'python': platform.python_version(), 'numpy': np.__version__,
                'platform': platform.platform(),
                'seeds': {'outer_random': SEED_OUTER_RANDOM, 'outer_group': SEED_OUTER_GROUP,
                          'inner_base': SEED_INNER_BASE, 'cart': SEED_CART, 'refit': SEED_REFIT,
                          'permutation': SEED_PERM, 'development': SEED_DEV},
                'lambda_grid': LAMBDA_GRID, 'rf_grid': [rf_label({'max_depth': d, 'min_leaf': l, 'mtry': m})
                                                        for d, l, m in RF_GRID],
                'n_outer': N_OUTER, 'n_inner': N_INNER, 'n_trees': N_TREES,
                'n_records': n, 'n_formula': len(formulas),
                'elapsed_s': None, 'input_file': str(data_path),
                'data_sha256': input_sha, 'element_properties_sha256': elem_sha}
    versions['elapsed_s'] = round(time.time() - t0, 3)
    (out / 'versions.json').write_text(json.dumps(versions, ensure_ascii=False, indent=2),
                                       encoding='utf-8')

    lines = [f'data={data_path}', f'output={out}',
             f'n={n} formulas={len(formulas)}',
             f'python={platform.python_version()} numpy={np.__version__}',
             f'protocols={",".join(protocols)} outer={N_OUTER} inner={N_INNER} trees={N_TREES}']
    for c in comparison:
        lines.append(f"  {c['protocol']:<6} {c['model']:<5} n={c['n']} MAE={c['pooled_mae']:.4f} "
                     f"RMSE={c['rmse']:.4f} R2={c['r2']:.4f} macro={c['macro_formula_mae']:.4f}")
    if dev:
        lines.append(f"dev: group outer{DEV_OUTER}/inner{DEV_INNER} train={dev['dev']['n_train']} "
                     f"eval={dev['dev']['n_eval']} rf={dev['dev']['rf_label']} "
                     f"base_MAE={dev['dev']['base_mae_eV']:.4f}")
        for s in dev['perm_summary']:
            lines.append(f"  perm {s['feature']:<9} dMAE={s['delta_mean']:+.4f} "
                         f"sd={s['delta_std_ddof0']:.4f} range=[{s['delta_min']:+.4f},{s['delta_max']:+.4f}]")
    lines.append(f'elapsed={versions["elapsed_s"]}s')
    (out / 'run_log.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    sys.exit(main())
