# -*- coding: utf-8 -*-
"""第 8 讲 核心实践：随机 / 分组两种 5 折外层 × 3 折内层的嵌套交叉验证。

只用 NumPy + 标准库（CPU 离线，不联网、不装 sklearn、不读任何 test 概念）。
数据：`data/nomad_snapshot.csv`（379 条 / 14 个 formula，计算带隙 eV）与
`data/element_properties.csv`（Z、Pauling 电负性近似值）。两者均沿用第 6 讲。

协议（先固定，不看 y）：
  random : default_rng(2029).permutation(379) → array_split 5 → 76/76/76/76/75
  group  : 14 个 formula 排序 → default_rng(2030).permutation(14) → array_split 5
           → 3/3/3/3/2 个 formula；同一 formula 只落在一个外层评价折
内层（只在外层训练集内）：
  random : 外层训练索引按原 CSV 次序升序 → default_rng(2031+outer) 打乱 → array_split 3
  group  : 外层训练 formula 排序 → default_rng(2031+outer) 打乱 → array_split 3（按组）
模型：训练均值基线、Ridge。
  Ridge: SSE/(2n) + λ‖b‖²/2，截距不罚 → (Xc'Xc + nλI)b = Xc'yc
  λ 网格：1e-4, 1e-3, 1e-2, 1e-1, 1, 10；按内层 OOF 记录的 pooled MAE 选，
  平分（差 ≤1e-12）取较小 λ。选后在整个外层训练集上重 fit 标准化与 Ridge。

用法：
    python lec8_nested_cv.py                          # 两协议全跑，写 outputs/
    python lec8_nested_cv.py --protocol group
    python lec8_nested_cv.py --protocol group --outer-fold 0 --output-dir ../qa/base
    python student_check.py                           # 由 OOF 表独立复算四行指标

注意：379 条在第 6 讲已展示，本讲没有新增的封存独立测试集；外层折只是
「外层评价折」，OOF 预测来自 5 个不同的训练集，不是同一个全数据模型的预测。
"""
from __future__ import annotations

import argparse
import csv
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

SEED_OUTER_RANDOM = 2029
SEED_OUTER_GROUP = 2030
SEED_INNER_BASE = 2031
SEED_BOOTSTRAP = 2032
N_OUTER = 5
N_INNER = 3
LAMBDA_GRID = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]
TIE_TOL = 1e-12
MODELS = ('mean', 'ridge')
FORMULA_TOKEN = re.compile(r'([A-Z][a-z]?)(\d*)')
FEATURE_NAMES = ['mean_Z', 'var_Z', 'mean_EN', 'range_EN']


# ───────────────────────────── 化学式与特征（沿用第 4/6 讲） ─────────────────────────────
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
    """按 CSV 原始行序读入；idx 即行号，fold 生成只用 idx / formula，不读 y。"""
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


# ───────────────────────────── 外层 / 内层折 ─────────────────────────────
def outer_folds(rows: list, protocol: str) -> list:
    """返回 [{fold, eval_idx, train_idx, eval_groups}]；只用行号与 formula。"""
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
    """只在外层训练集内切 3 折；random 按行号，group 按 formula。"""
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


# ───────────────────────────── 模型 ─────────────────────────────
def standardize_fit(X: np.ndarray):
    mu = X.mean(axis=0)
    sd = X.std(axis=0, ddof=0)      # 总体标准差
    sd[sd == 0] = 1.0
    return mu, sd


def fit_mean(y: np.ndarray) -> dict:
    return {'kind': 'mean', 'intercept': float(y.mean()), 'coef': [0.0] * len(FEATURE_NAMES)}


def fit_ridge(Z: np.ndarray, y: np.ndarray, lam: float) -> dict:
    """中心化后解 (Zc'Zc + nλI)b = Zc'yc；截距 = ȳ − z̄·b（不罚截距）。"""
    n = len(y)
    zm, ym = Z.mean(axis=0), y.mean()
    Zc, yc = Z - zm, y - ym
    A = Zc.T @ Zc + n * lam * np.eye(Z.shape[1])
    b = np.linalg.solve(A, Zc.T @ yc)
    return {'kind': 'ridge', 'intercept': float(ym - zm @ b), 'coef': b.tolist(), 'lam': float(lam)}


def predict(model: dict, Z: np.ndarray) -> np.ndarray:
    return model['intercept'] + Z @ np.asarray(model['coef'], dtype=float)


def mae(y, yhat) -> float:
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(yhat))))


def rmse(y, yhat) -> float:
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(yhat)) ** 2)))


def r2(y, yhat) -> float:
    y = np.asarray(y, dtype=float)
    sst = float(np.sum((y - y.mean()) ** 2))
    return float('nan') if sst == 0 else float(1.0 - np.sum((y - yhat) ** 2) / sst)


# ───────────────────────────── 单个外层折 ─────────────────────────────
def run_outer_fold(rows, X, y, protocol: str, fold: dict, notes: dict) -> dict:
    tr_idx, ev_idx = fold['train_idx'], fold['eval_idx']
    in_folds = inner_folds(rows, protocol, tr_idx, fold['fold'])

    # ── 内层：每个 λ 都做完整 3 折，累计 OOF 残差（不按折平均）
    inner_scores = []
    mean_inner_res, ridge_inner_res = [], {lam: [] for lam in LAMBDA_GRID}
    for f in in_folds:
        itr, iev = f['train_idx'], f['eval_idx']
        mu, sd = standardize_fit(X[itr])
        Ztr, Zev = (X[itr] - mu) / sd, (X[iev] - mu) / sd
        m_mean = fit_mean(y[itr])
        mean_inner_res.extend((y[iev] - predict(m_mean, Zev)).tolist())
        for lam in LAMBDA_GRID:
            m = fit_ridge(Ztr, y[itr], lam)
            ridge_inner_res[lam].extend((y[iev] - predict(m, Zev)).tolist())
        notes['inner_fits'] += 1 + len(LAMBDA_GRID)
    for lam in LAMBDA_GRID:
        inner_scores.append({'lam': lam, 'pooled_mae': float(np.mean(np.abs(ridge_inner_res[lam]))),
                             'n_oof': len(ridge_inner_res[lam])})
    best = min(inner_scores, key=lambda s: (s['pooled_mae'], s['lam']))
    # 平分取较小 λ：在 tie 容差内的最小 λ
    cands = [s for s in inner_scores if s['pooled_mae'] - best['pooled_mae'] <= TIE_TOL]
    chosen = min(cands, key=lambda s: s['lam'])

    # ── 选完 λ 后：在整个外层训练集上重 fit 标准化与 Ridge
    mu, sd = standardize_fit(X[tr_idx])
    Ztr, Zev = (X[tr_idx] - mu) / sd, (X[ev_idx] - mu) / sd
    m_mean = fit_mean(y[tr_idx])
    m_ridge = fit_ridge(Ztr, y[tr_idx], chosen['lam'])
    pred_mean = predict(m_mean, Zev)
    pred_ridge = predict(m_ridge, Zev)

    # ── 距离诊断：用同一外层训练集的 μ/σ 标准化，评价点到训练点最小欧氏距离
    d = []
    for z in Zev:
        d.append(float(np.min(np.sqrt(((Ztr - z) ** 2).sum(axis=1)))))
    notes['outer_fits'] += 2

    f_groups = fold['eval_groups']
    tr_groups = sorted({rows[i]['formula'] for i in tr_idx})
    return {
        'protocol': protocol,
        'outer_fold': fold['fold'],
        'n_train': int(len(tr_idx)), 'n_eval': int(len(ev_idx)),
        'n_train_formula': len(tr_groups), 'n_eval_formula': len(f_groups),
        'eval_groups': f_groups,
        'formula_overlap': sorted(set(tr_groups) & set(f_groups)),
        'chosen_lambda': chosen['lam'],
        'inner_mean_mae': float(np.mean(np.abs(mean_inner_res))),
        'inner_scores': inner_scores,
        'ridge_model': m_ridge,
        'mean_model': m_mean,
        'scaler': {'mean': mu.tolist(), 'scale': sd.tolist()},
        'eval_idx': ev_idx.tolist(),
        'train_idx': tr_idx.tolist(),
        'pred_mean': pred_mean.tolist(),
        'pred_ridge': pred_ridge.tolist(),
        'distance': d,
        'mae_mean': mae(y[ev_idx], pred_mean),
        'mae_ridge': mae(y[ev_idx], pred_ridge),
        'rmse_ridge': rmse(y[ev_idx], pred_ridge),
    }


def run_protocol(rows, X, y, protocol: str) -> dict:
    notes = {'inner_fits': 0, 'outer_fits': 0}
    results = []
    for fold in outer_folds(rows, protocol):
        results.append(run_outer_fold(rows, X, y, protocol, fold, notes))
    return {'results': results, 'fits': notes}


# ───────────────────────────── 汇总 ─────────────────────────────
def collect_oof(rows, run: dict, model: str, complete: bool = True) -> dict:
    """把各外层折的预测拼成 OOF 表（每条每协议恰好一次）。"""
    out = {}
    for r in run['results']:
        ev = r['eval_idx']
        pred = r['pred_mean'] if model == 'mean' else r['pred_ridge']
        dist = r['distance']
        for k, i in enumerate(ev):
            out[i] = {'yhat': float(pred[k]), 'abs_error': abs(float(y_of(rows, i) - pred[k])),
                      'distance': float(dist[k]), 'outer_fold': r['outer_fold']}
    if complete:
        assert sorted(out) == list(range(len(rows))), 'OOF 覆盖不完整'
    return out


def y_of(rows, i):
    return rows[i]['y']


def formula_mae(rows, oof: dict) -> list:
    bucket = {}
    for i, rec in oof.items():
        bucket.setdefault(rows[i]['formula'], []).append(rec['abs_error'])
    return [{'formula': f, 'n': len(v), 'mae': float(np.mean(v))} for f, v in sorted(bucket.items())]


def pooled_metrics(rows, oof: dict) -> dict:
    ys = np.array([y_of(rows, i) for i in sorted(oof)], dtype=float)
    yh = np.array([oof[i]['yhat'] for i in sorted(oof)], dtype=float)
    return {'n': len(ys), 'mae': mae(ys, yh), 'rmse': rmse(ys, yh), 'r2': r2(ys, yh)}


# ───────────────────────────── 自包含 SVG ─────────────────────────────
def _svg_header(w, h, title):
    return [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
            '<rect width="100%" height="100%" fill="#ffffff"/>',
            f'<text x="24" y="28" font-family="Microsoft YaHei, sans-serif" font-size="16" fill="#0E3F8C" font-weight="bold">{title}</text>']


def svg_scatter(path, series, xlabel, ylabel, title, w=720, h=440, diagonal=None):
    """series: [(name, [(x,y)], color)]；用于 OOF 预测图和距离—误差图。"""
    L, R, T, B = 70, 20, 56, 64
    xs = [p[0] for _, pts, _ in series for p in pts]
    ys = [p[1] for _, pts, _ in series for p in pts]
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)
    pad_x = (x1 - x0) * 0.05 or 0.1
    pad_y = (y1 - y0) * 0.05 or 0.1
    x0, x1, y0, y1 = x0 - pad_x, x1 + pad_x, y0 - pad_y, y1 + pad_y
    def X(v): return L + (v - x0) / (x1 - x0) * (w - L - R)
    def Y(v): return h - B - (v - y0) / (y1 - y0) * (h - T - B)
    s = _svg_header(w, h, title)
    for k in range(6):
        gx = x0 + (x1 - x0) * k / 5
        gy = y0 + (y1 - y0) * k / 5
        s.append(f'<line x1="{X(gx):.1f}" y1="{T}" x2="{X(gx):.1f}" y2="{h-B}" stroke="#E6EBF2"/>')
        s.append(f'<line x1="{L}" y1="{Y(gy):.1f}" x2="{w-R}" y2="{Y(gy):.1f}" stroke="#E6EBF2"/>')
        s.append(f'<text x="{X(gx):.1f}" y="{h-B+18}" font-size="11" fill="#6B7889" text-anchor="middle">{gx:.3g}</text>')
        s.append(f'<text x="{L-8}" y="{Y(gy)+4:.1f}" font-size="11" fill="#6B7889" text-anchor="end">{gy:.3g}</text>')
    s.append(f'<line x1="{L}" y1="{h-B}" x2="{w-R}" y2="{h-B}" stroke="#B8C2D0"/>')
    s.append(f'<line x1="{L}" y1="{T}" x2="{L}" y2="{h-B}" stroke="#B8C2D0"/>')
    if diagonal:
        # 只画「对角线 ∩ 绘图区」，避免线越出坐标框进入标题/图例
        t0 = max(min(diagonal), x0, y0)
        t1 = min(max(diagonal), x1, y1)
        if t1 > t0:
            s.append(f'<line x1="{X(t0):.1f}" y1="{Y(t0):.1f}" x2="{X(t1):.1f}" y2="{Y(t1):.1f}" stroke="#9AA6B6" stroke-dasharray="5,4"/>')
    for name, pts, color in series:
        for (xv, yv) in pts:
            s.append(f'<circle cx="{X(xv):.1f}" cy="{Y(yv):.1f}" r="2.8" fill="{color}" fill-opacity="0.75"/>')
    s.append(f'<text x="{(L+w-R)/2}" y="{h-22}" font-size="12" fill="#3A4759" text-anchor="middle">{xlabel}</text>')
    s.append(f'<text x="16" y="{(T+h-B)/2}" font-size="12" fill="#3A4759" transform="rotate(-90 16 {(T+h-B)/2})" text-anchor="middle">{ylabel}</text>')
    lx = L + 10
    for name, _, color in series:
        s.append(f'<rect x="{lx}" y="{T-26}" width="10" height="10" fill="{color}"/><text x="{lx+14}" y="{T-17}" font-size="11" fill="#3A4759">{name}</text>')
        lx += 18 + 12 * len(name)
    s.append('</svg>')
    path.write_text('\n'.join(s), encoding='utf-8')


def svg_bars(path, labels, values, title, ylabel, color='#1E4FA8', w=760, h=420, ref=None):
    L, R, T, B = 70, 20, 56, 76
    vmax = max(values) if values else 1.0
    vmax = vmax * 1.15 if vmax else 1.0
    def X(i): return L + (i + 0.5) * (w - L - R) / len(labels)
    def Y(v): return h - B - v / vmax * (h - T - B)
    s = _svg_header(w, h, title)
    for k in range(5):
        gy = vmax * k / 4
        s.append(f'<line x1="{L}" y1="{Y(gy):.1f}" x2="{w-R}" y2="{Y(gy):.1f}" stroke="#E6EBF2"/>')
        s.append(f'<text x="{L-8}" y="{Y(gy)+4:.1f}" font-size="11" fill="#6B7889" text-anchor="end">{gy:.2f}</text>')
    bw = (w - L - R) / len(labels) * 0.6
    for i, v in enumerate(values):
        s.append(f'<rect x="{X(i)-bw/2:.1f}" y="{Y(v):.1f}" width="{bw:.1f}" height="{h-B-Y(v):.1f}" fill="{color}" fill-opacity="0.85"/>')
        s.append(f'<text x="{X(i):.1f}" y="{h-B+16}" font-size="10" fill="#3A4759" text-anchor="middle" transform="rotate(-30 {X(i):.1f} {h-B+16})">{labels[i]}</text>')
    if ref is not None:
        s.append(f'<line x1="{L}" y1="{Y(ref):.1f}" x2="{w-R}" y2="{Y(ref):.1f}" stroke="#B3261E" stroke-dasharray="6,4"/>')
        s.append(f'<text x="{w-R-4}" y="{Y(ref)-6:.1f}" font-size="11" fill="#B3261E" text-anchor="end">macro-formula MAE {ref:.3f} eV</text>')
    s.append(f'<line x1="{L}" y1="{h-B}" x2="{w-R}" y2="{h-B}" stroke="#B8C2D0"/>')
    s.append(f'<text x="16" y="{(T+h-B)/2}" font-size="12" fill="#3A4759" transform="rotate(-90 16 {(T+h-B)/2})" text-anchor="middle">{ylabel}</text>')
    s.append('</svg>')
    path.write_text('\n'.join(s), encoding='utf-8')


def svg_hist(path, values, lo, hi, obs, title, w=720, h=400):
    L, R, T, B = 70, 24, 56, 64
    vmin, vmax = min(values), max(values)
    nb = 40
    edges = np.linspace(vmin, vmax, nb + 1)
    counts, _ = np.histogram(values, bins=edges)
    cmax = counts.max()
    def X(v): return L + (v - vmin) / (vmax - vmin) * (w - L - R)
    def Y(c): return h - B - c / cmax * (h - T - B)
    s = _svg_header(w, h, title)
    for i in range(nb):
        s.append(f'<rect x="{X(edges[i]):.1f}" y="{Y(counts[i]):.1f}" width="{X(edges[i+1])-X(edges[i])-1:.1f}" height="{h-B-Y(counts[i]):.1f}" fill="#1E4FA8" fill-opacity="0.8"/>')
    for v, col, lab in ((lo, '#B3261E', f'2.5% = {lo:.3f}'), (hi, '#B3261E', f'97.5% = {hi:.3f}'), (obs, '#2E7D32', f'观测 = {obs:.3f}')):
        s.append(f'<line x1="{X(v):.1f}" y1="{T}" x2="{X(v):.1f}" y2="{h-B}" stroke="{col}" stroke-width="1.5" stroke-dasharray="5,4"/>')
        s.append(f'<text x="{X(v)+3:.1f}" y="{T+14}" font-size="10" fill="{col}">{lab}</text>')
    s.append(f'<line x1="{L}" y1="{h-B}" x2="{w-R}" y2="{h-B}" stroke="#B8C2D0"/>')
    for k in range(5):
        gv = vmin + (vmax - vmin) * k / 4
        s.append(f'<text x="{X(gv):.1f}" y="{h-B+18}" font-size="11" fill="#6B7889" text-anchor="middle">{gv:.3f}</text>')
    s.append(f'<text x="{(L+w-R)/2}" y="{h-22}" font-size="12" fill="#3A4759" text-anchor="middle">重采样得到的 macro-formula MAE（eV）</text>')
    s.append(f'<text x="16" y="{(T+h-B)/2}" font-size="12" fill="#3A4759" transform="rotate(-90 16 {(T+h-B)/2})" text-anchor="middle">频数（B=2000）</text>')
    s.append('</svg>')
    path.write_text('\n'.join(s), encoding='utf-8')


# ───────────────────────────── 主流程 ─────────────────────────────
def fmt(v, nd=4):
    return 'NA' if v is None or (isinstance(v, float) and math.isnan(v)) else f'{v:.{nd}f}'


def write_csv(path: Path, rows: list, cols: list = None):
    if not rows:
        path.write_text('', encoding='utf-8-sig')
        return
    cols = cols or list(rows[0])
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: (fmt(v) if isinstance(v, float) else v) for k, v in r.items()})


def main():
    ap = argparse.ArgumentParser(description='第8讲 嵌套交叉验证（NumPy 离线）')
    ap.add_argument('--data', default=str(DEFAULT_DATA))
    ap.add_argument('--output-dir', default=str(DEFAULT_OUT))
    ap.add_argument('--protocol', default='all', choices=['random', 'group', 'all'])
    ap.add_argument('--outer-fold', type=int, default=None,
                    help='只跑指定外层折（0 起）；用于单折扰动自检')
    ap.add_argument('--no-bootstrap', action='store_true')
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
    runs = {}
    for p in protocols:
        if args.outer_fold is not None:
            fold = outer_folds(rows, p)[args.outer_fold]
            notes = {'inner_fits': 0, 'outer_fits': 0}
            one = run_outer_fold(rows, X, y, p, fold, notes)
            runs[p] = {'results': [one], 'fits': notes}
        else:
            runs[p] = run_protocol(rows, X, y, p)

    # ── OOF、指标、formula 误差
    oof_all = {}
    comparison, formula_rows, fold_rows, inner_rows, inner_manifest, fold_manifest = [], [], [], [], [], []
    fold_models = {}
    for p in protocols:
        run = runs[p]
        fold_models[p] = [{
            'outer_fold': r['outer_fold'],
            'chosen_lambda': r['chosen_lambda'],
            'scaler': r['scaler'],
            'ridge': r['ridge_model'],
            'mean': r['mean_model'],
            'n_train': r['n_train'], 'n_eval': r['n_eval'],
            'n_train_formula': r['n_train_formula'], 'n_eval_formula': r['n_eval_formula'],
            'formula_overlap': r['formula_overlap'],
            'inner_scores': r['inner_scores'],
        } for r in run['results']]

        for r in run['results']:
            fold_rows.append({
                'protocol': p, 'outer_fold': r['outer_fold'],
                'n_train': r['n_train'], 'n_eval': r['n_eval'],
                'n_train_formula': r['n_train_formula'], 'n_eval_formula': r['n_eval_formula'],
                'overlap_formula': ';'.join(r['formula_overlap']) if r['formula_overlap'] else '',
                'chosen_lambda': r['chosen_lambda'],
                'mae_mean': r['mae_mean'], 'mae_ridge': r['mae_ridge'],
                'rmse_ridge': r['rmse_ridge'],
                'eval_groups': ';'.join(r['eval_groups']),
            })
            for s in r['inner_scores']:
                inner_rows.append({'protocol': p, 'outer_fold': r['outer_fold'],
                                   'lam': s['lam'], 'n_oof': s['n_oof'],
                                   'pooled_mae': s['pooled_mae']})
            if r['n_eval_formula'] > 1:
                assert not r['formula_overlap'] or p == 'random', 'group 协议出现 formula 交叉'
        for m in MODELS:
            oof = collect_oof(rows, run, m, complete=(args.outer_fold is None))
            oof_all[(p, m)] = oof
            met = pooled_metrics(rows, oof)
            fm = formula_mae(rows, oof)
            macro = float(np.mean([x['mae'] for x in fm]))
            comparison.append({'protocol': p, 'model': m, 'n': met['n'],
                               'pooled_mae': met['mae'], 'rmse': met['rmse'], 'r2': met['r2'],
                               'macro_formula_mae': macro, 'n_formula': len(fm)})
            for x in fm:
                formula_rows.append({'protocol': p, 'model': m, 'formula': x['formula'],
                                     'n': x['n'], 'mae': x['mae']})

    # ── OOF 明细
    oof_rows = []
    for (p, m), oof in oof_all.items():
        for i in sorted(oof):
            rec = oof[i]
            oof_rows.append({'protocol': p, 'model': m, 'entry_id': rows[i]['entry_id'],
                             'formula': rows[i]['formula'], 'outer_fold': rec['outer_fold'],
                             'y': rows[i]['y'], 'yhat': rec['yhat'],
                             'abs_error': rec['abs_error'],
                             'nearest_train_distance': rec['distance']})

    # ── bootstrap：固定 group×ridge 的 14 个 formula MAE 等权重采样
    boot_rows, boot_summary = [], {}
    if not args.no_bootstrap and 'group' in protocols and args.outer_fold is None:
        fm = [x for x in formula_rows if x['protocol'] == 'group' and x['model'] == 'ridge']
        vals = np.array([x['mae'] for x in fm], dtype=float)
        assert len(vals) == 14
        rng = np.random.default_rng(SEED_BOOTSTRAP)
        means = np.empty(2000)
        for b in range(2000):
            idx = rng.integers(0, len(vals), len(vals))
            means[b] = vals[idx].mean()
        lo, hi = np.percentile(means, [2.5, 97.5], method='linear')
        boot_summary = {
            'protocol': 'group', 'model': 'ridge',
            'unit': 'formula', 'n_units': int(len(vals)), 'B': 2000,
            'seed': SEED_BOOTSTRAP, 'percentile_method': 'numpy linear',
            'observed_macro_formula_mae': float(vals.mean()),
            'boot_mean': float(means.mean()),
            'ci_low_2.5': float(lo), 'ci_high_97.5': float(hi),
            'note': '固定 OOF 误差表的成分重采样示例区间；未重训/未重调参，不保证总体 95% 覆盖',
        }
        # 全精度保存，供直方图分箱与 CSV 边界一致（不做 4 位舍入）
        with (out / 'bootstrap_macro.csv').open('w', encoding='utf-8-sig', newline='') as f:
            w = csv.writer(f)
            w.writerow(['b', 'macro_formula_mae'])
            for b in range(2000):
                w.writerow([b, f'{float(means[b]):.17g}'])

    # ── 落盘
    write_csv(out / 'fold_metrics.csv', fold_rows)
    write_csv(out / 'protocol_comparison.csv', comparison)
    write_csv(out / 'inner_cv_scores.csv', inner_rows)
    write_csv(out / 'formula_metrics.csv', formula_rows)
    # OOF 表按 17 位有效数字写出，供学生逐条复算（不受 4 位显示精度影响）
    oof_cols = ['protocol', 'model', 'entry_id', 'formula', 'outer_fold',
                'y', 'yhat', 'abs_error', 'nearest_train_distance']
    with (out / 'oof_predictions.csv').open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow(oof_cols)
        for r in oof_rows:
            w.writerow([r['protocol'], r['model'], r['entry_id'], r['formula'], r['outer_fold'],
                        f"{r['y']:.17g}", f"{r['yhat']:.17g}", f"{r['abs_error']:.17g}",
                        f"{r['nearest_train_distance']:.17g}"])
    if boot_rows:
        (out / 'bootstrap_summary.json').write_text(
            json.dumps(boot_summary, ensure_ascii=False, indent=2), encoding='utf-8')

    man, inm = [], []
    for p in protocols:
        for r in runs[p]['results']:
            for i in r['train_idx']:
                man.append({'protocol': p, 'outer_fold': r['outer_fold'], 'role': 'train',
                            'entry_id': rows[i]['entry_id'], 'formula': rows[i]['formula'],
                            'y': rows[i]['y']})
            for i in r['eval_idx']:
                man.append({'protocol': p, 'outer_fold': r['outer_fold'], 'role': 'eval',
                            'entry_id': rows[i]['entry_id'], 'formula': rows[i]['formula'],
                            'y': rows[i]['y']})
            for f in inner_folds(rows, p, np.array(r['train_idx']), r['outer_fold']):
                for i in f['train_idx']:
                    inm.append({'protocol': p, 'outer_fold': r['outer_fold'], 'inner_fold': f['inner'],
                                'role': 'train', 'entry_id': rows[i]['entry_id'],
                                'formula': rows[i]['formula']})
                for i in f['eval_idx']:
                    inm.append({'protocol': p, 'outer_fold': r['outer_fold'], 'inner_fold': f['inner'],
                                'role': 'eval', 'entry_id': rows[i]['entry_id'],
                                'formula': rows[i]['formula']})
    write_csv(out / 'fold_manifest.csv', man)
    write_csv(out / 'inner_fold_manifest.csv', inm)

    (out / 'fold_models.json').write_text(json.dumps(fold_models, ensure_ascii=False, indent=2), encoding='utf-8')

    input_sha = hashlib.sha256(data_path.read_bytes()).hexdigest()
    ref_snap_sha = hashlib.sha256((HERE / 'data' / 'nomad_snapshot.csv').read_bytes()).hexdigest()
    elem_sha = hashlib.sha256((HERE / 'data' / 'element_properties.csv').read_bytes()).hexdigest()
    card = {
        'dataset': data_path.name,
        'n_records': n, 'n_formula': len(formulas),
        'label': {'name': 'band_gap', 'unit': 'eV',
                  'meaning': '计算带隙（NOMAD 快照），不是实验值；未做 J/eV 换算'},
        'features': {
            'names': FEATURE_NAMES,
            'element_properties': 'Z 为原子序数（整数定义量）；Pauling 电负性采用继承第 4/6 讲教学表的近似值，非权威数据源；'
                                  '可复现本讲结果，但不能当作元素性质的权威取值。',
        },
        'source': {
            'input_file': str(data_path),
            'input_sha256': input_sha,
            'reference_snapshot_file': 'data/nomad_snapshot.csv',
            'reference_snapshot_sha256': ref_snap_sha,
            'element_properties_file': 'data/element_properties.csv',
            'element_properties_sha256': elem_sha,
            'note': 'input_sha256 是本次实际读入文件的指纹（用 --data 换文件时会变）；'
                    'reference_snapshot_sha256 仅用于确认仓库内默认快照未被改动，二者不可混用。',
        },
        'provenance_limits': {
            'source': 'NOMAD 快照（历史文件名含 mp，但实际来源 NOMAD，不是 Materials Project）。',
            'method_metadata': '泛函、截断、结构弛豫等计算元数据不完整；同式不同记录可能方法不同。',
            'license': '快照未附完整原始许可与出处记录，本讲未核验具体授权条件；使用前请自行确认来源与授权。',
            'aggregation': '14 个 formula 不等于 14 个独立材料；同式多条记录描述符相同，不能当独立实验重复。',
        },
        'protocols': {
            'random': {'seed': SEED_OUTER_RANDOM, 'outer_folds': N_OUTER, 'folds': 'array_split(permutation(379),5)'},
            'group': {'seed': SEED_OUTER_GROUP, 'outer_folds': N_OUTER, 'unit': 'formula', 'n_groups': 14},
        },
        'inner': {'folds': N_INNER, 'seed_base': SEED_INNER_BASE, 'lambda_grid': LAMBDA_GRID},
        'note': '379 条已在第 6 讲展示；本讲没有新增封存独立测试集，外层折只作“外层评价折”。',
    }
    (out / 'data_card.json').write_text(json.dumps(card, ensure_ascii=False, indent=2), encoding='utf-8')

    versions = {
        'python': platform.python_version(), 'numpy': np.__version__,
        'platform': platform.platform(),
        'seeds': {'outer_random': SEED_OUTER_RANDOM, 'outer_group': SEED_OUTER_GROUP,
                  'inner_base': SEED_INNER_BASE, 'bootstrap': SEED_BOOTSTRAP},
        'lambda_grid': LAMBDA_GRID, 'n_outer': N_OUTER, 'n_inner': N_INNER,
        'n_records': n, 'n_formula': len(formulas),
        'elapsed_s': None,
        'input_file': str(data_path),
        'data_sha256': input_sha,
        'element_properties_sha256': elem_sha,
    }

    # ── 图（自包含 SVG，无 CDN）
    for p in protocols:
        for m in MODELS:
            oof = oof_all[(p, m)]
            ys = [rows[i]['y'] for i in sorted(oof)]
            yh = [oof[i]['yhat'] for i in sorted(oof)]
            lo = min(min(ys), min(yh)); hi = max(max(ys), max(yh))
            svg_scatter(out / f'oof_scatter_{p}_{m}.svg',
                        [(f'{p}·{"均值" if m == "mean" else "Ridge"} OOF', list(zip(ys, yh)), '#1E4FA8')],
                        '观测带隙 y（eV）', 'OOF 预测 ŷ（eV）',
                        f'{p} 协议：OOF 预测 vs 观测（n={len(ys)}）', diagonal=(lo, hi))
    gr = [x for x in formula_rows if x['protocol'] == 'group' and x['model'] == 'ridge']
    if gr:
        svg_bars(out / 'formula_mae_group_ridge.svg', [x['formula'] for x in gr],
                 [x['mae'] for x in gr], 'group 协议 Ridge：各 formula 的 OOF MAE',
                 'MAE（eV）', ref=float(np.mean([x['mae'] for x in gr])))
    if 'group' in protocols and ('group', 'ridge') in oof_all:
        oof = oof_all[('group', 'ridge')]
        pts = [(oof[i]['distance'], oof[i]['abs_error']) for i in sorted(oof)]
        svg_scatter(out / 'distance_error.svg', [('group·Ridge 评价点', pts, '#B26A00')],
                    '到外层训练点的最小欧氏距离（标准化 4 维，无量纲）', '绝对误差 |y−ŷ|（eV）',
                    'group 协议：最近训练距离与绝对误差（零距离现象见 random）')
    if boot_rows:
        svg_hist(out / 'bootstrap_hist.svg', [r['macro_formula_mae'] for r in boot_rows],
                 boot_summary['ci_low_2.5'], boot_summary['ci_high_97.5'],
                 boot_summary['observed_macro_formula_mae'],
                 '固定 OOF 误差的成分重采样：macro-formula MAE 的示例区间')

    versions['elapsed_s'] = round(time.time() - t0, 3)
    (out / 'versions.json').write_text(json.dumps(versions, ensure_ascii=False, indent=2), encoding='utf-8')

    lines = [f'data={data_path}', f'output={out}', f'n={n} formulas={len(formulas)}',
             f'python={platform.python_version()} numpy={np.__version__}',
             f'protocols={",".join(protocols)} outer_folds={N_OUTER} inner_folds={N_INNER}',
             f'lambda_grid={LAMBDA_GRID}', 'comparison (pooled OOF):']
    for c in comparison:
        lines.append(f"  {c['protocol']:<6} {c['model']:<6} n={c['n']} "
                     f"MAE={c['pooled_mae']:.4f} RMSE={c['rmse']:.4f} R2={c['r2']:.4f} "
                     f"macro={c['macro_formula_mae']:.4f}")
    if boot_summary:
        lines.append(f"bootstrap: macro={boot_summary['observed_macro_formula_mae']:.4f} "
                     f"CI=[{boot_summary['ci_low_2.5']:.4f}, {boot_summary['ci_high_97.5']:.4f}] B=2000")
    lines.append(f'elapsed={versions["elapsed_s"]}s')
    (out / 'run_log.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    sys.exit(main())
