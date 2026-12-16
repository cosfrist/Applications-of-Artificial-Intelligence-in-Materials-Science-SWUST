# -*- coding: utf-8 -*-
"""第 6 讲 核心实践：同一数据、同一特征、同一固定划分下比较四类回归基线。

只用 numpy + 标准库（本机无 scikit-learn / pandas / matplotlib 也能完整跑通）。
不联网、不用 GPU、不读 test 标签做任何选择。

运行：
    python lec6_baselines.py                # 完整流程，写 outputs/
    python lec6_baselines.py --perturb-test # 追加「真实扰动 test 标签」的端到端自检

约定（与第 6 讲第 20、23 页一致）：
    Ridge 目标：SSE/(2n) + λ‖b‖²/2      → 解 (X'X + nλI) b = X'y（截距不罚）
    Lasso 目标：SSE/(2n) + λ‖b‖₁        → 坐标下降 + soft-threshold（截距不罚，KKT 校验）
    λ 网格：1e-4, 1e-3, 1e-2, 1e-1, 1, 10；按 validation MAE 选，平分取网格中较小 λ

两个阶段的样本量（务必区分）：
    选模阶段：n_train_tuning = 289（8 个化学式）、n_val = 17（3 个化学式）
    最终拟合：n_fit_final  = 306（train+val 合并）、n_test = 73（3 个化学式）
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / 'data'
OUT = HERE / 'outputs'

SEED = 2026
LAMBDA_GRID = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]
N_TRAIN_FORMULA, N_VAL_FORMULA, N_TEST_FORMULA = 8, 3, 3
FORMULA_TOKEN = re.compile(r'([A-Z][a-z]?)(\d*)')
FEATURE_NAMES = ['mean_Z', 'var_Z', 'mean_EN', 'range_EN']
KKT_TOL = 1e-7
CONV = []          # 所有 Lasso 拟合的收敛记录


# ──────────────────────────────────────────────────────────────
# 1. 化学式与元素性质
# ──────────────────────────────────────────────────────────────
def load_elements():
    rows = list(csv.DictReader((DATA / 'element_properties.csv').open(encoding='utf-8-sig')))
    return {r['element']: (float(r['Z']), float(r['electronegativity_pauling'])) for r in rows}


def parse_formula(formula: str, elements: dict) -> dict:
    """只接受「元素 + 整数下标」的简单式；整串必须被完全消费，未知元素直接报错。"""
    counts, pos = {}, 0
    while pos < len(formula):
        m = FORMULA_TOKEN.match(formula, pos)
        if not m:
            raise ValueError(f'化学式无法解析：{formula!r}（位置 {pos}）')
        sym, num = m.group(1), m.group(2)
        if sym not in elements:
            raise ValueError(f'未知元素 {sym}（化学式 {formula!r}）')
        counts[sym] = counts.get(sym, 0) + (int(num) if num else 1)
        pos = m.end()
    if not counts:
        raise ValueError(f'空化学式：{formula!r}')
    return counts


def features(counts: dict, elements: dict) -> np.ndarray:
    """四维成分特征：原子分数加权 mean/var(Z)、mean/range(EN)。不触碰任何标签。"""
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


# ──────────────────────────────────────────────────────────────
# 2. 数据与固定划分
# ──────────────────────────────────────────────────────────────
def load_data(elements):
    rows = []
    with (DATA / 'nomad_snapshot.csv').open(encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            gap = (r.get('band_gap') or '').strip()
            if not gap:
                continue
            rows.append({
                'formula': r['formula'].strip(),
                'band_gap': float(gap),
                'entry_id': r['entry_id'].strip(),
            })
    for r in rows:
        r['x'] = features(parse_formula(r['formula'], elements), elements)
    return rows


def make_split(rows):
    """排序 formula → default_rng(2026).permutation → 8/3/3 组；组间 formula 不交叉。"""
    formulas = sorted({r['formula'] for r in rows})
    if len(formulas) != N_TRAIN_FORMULA + N_VAL_FORMULA + N_TEST_FORMULA:
        raise RuntimeError(f'formula 数量 {len(formulas)} 与本讲固定 8/3/3 不符')
    order = np.random.default_rng(SEED).permutation(len(formulas))
    shuffled = [formulas[i] for i in order]
    groups = {
        'train': shuffled[:N_TRAIN_FORMULA],
        'val': shuffled[N_TRAIN_FORMULA:N_TRAIN_FORMULA + N_VAL_FORMULA],
        'test': shuffled[N_TRAIN_FORMULA + N_VAL_FORMULA:],
    }
    for r in rows:
        r['split'] = next(k for k, v in groups.items() if r['formula'] in v)
    return groups


def subset(rows, split):
    sel = [r for r in rows if r['split'] == split]
    X = np.vstack([r['x'] for r in sel])
    y = np.array([r['band_gap'] for r in sel], dtype=float)
    return sel, X, y


# ──────────────────────────────────────────────────────────────
# 3. 四个模型（numpy 实现）
# ──────────────────────────────────────────────────────────────
def standardize_fit(X):
    mu = X.mean(axis=0)
    sd = X.std(axis=0, ddof=0)
    sd[sd == 0] = 1.0
    return mu, sd


def fit_mean(X, y, **kw):
    return {'kind': 'mean', 'const': float(y.mean()), 'coef': np.zeros(X.shape[1])}


def fit_ols(X, y, **kw):
    A = np.column_stack([np.ones(len(y)), X])
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    return {'kind': 'ols', 'const': float(beta[0]), 'coef': beta[1:]}


def fit_ridge(X, y, lam, **kw):
    """中心化后解 (Xc'Xc + nλI) b = Xc'yc；截距 = 训练均值（不惩罚）。"""
    n = len(y)
    xm, ym = X.mean(axis=0), y.mean()
    Xc, yc = X - xm, y - ym
    A = Xc.T @ Xc + n * lam * np.eye(X.shape[1])
    b = np.linalg.solve(A, Xc.T @ yc)
    return {'kind': 'ridge', 'const': float(ym - xm @ b), 'coef': b, 'lam': lam}


def _soft(v, t):
    return np.sign(v) * max(abs(v) - t, 0.0)


def fit_lasso(X, y, lam, max_iter=200000, tol=1e-12, stage=''):
    """坐标下降 + KKT 校验；未达收敛阈值直接报错，不静默返回未收敛结果。"""
    n, p = X.shape
    xm, ym = X.mean(axis=0), y.mean()
    Xc, yc = X - xm, y - ym
    b = np.zeros(p)
    col_sq = (Xc ** 2).sum(axis=0) / n
    it = 0
    for it in range(1, max_iter + 1):
        max_delta = 0.0
        for j in range(p):
            r = yc - Xc @ b + Xc[:, j] * b[j]
            rho = Xc[:, j] @ r / n
            new = _soft(rho, lam) / col_sq[j] if col_sq[j] > 0 else 0.0
            max_delta = max(max_delta, abs(new - b[j]))
            b[j] = new
        if max_delta < tol:
            break
    # KKT：非零系数处梯度应等于 ±λ；零系数处梯度绝对值 ≤ λ
    grad = Xc.T @ (yc - Xc @ b) / n
    viol = 0.0
    for j in range(p):
        if b[j] != 0:
            viol = max(viol, abs(grad[j] - lam * np.sign(b[j])))
        else:
            viol = max(viol, max(abs(grad[j]) - lam, 0.0))
    CONV.append({'stage': stage, 'lambda': lam, 'iters': it,
                 'max_delta': max_delta, 'kkt_violation': viol,
                 'n_nonzero': int(np.sum(np.abs(b) > 1e-12))})
    if not np.isfinite(viol) or viol > KKT_TOL:
        raise RuntimeError(f'Lasso 未收敛：{stage} λ={lam} 迭代 {it} 次，'
                           f'KKT 违反 {viol:.3e} > {KKT_TOL:.0e}')
    return {'kind': 'lasso', 'const': float(ym - xm @ b), 'coef': b, 'lam': lam,
            'iters': it, 'kkt': float(viol)}


def predict(model, X):
    return model['const'] + X @ model['coef']


FITTERS = {'mean': fit_mean, 'ols': fit_ols, 'ridge': fit_ridge, 'lasso': fit_lasso}
MODEL_ORDER = ['mean', 'ols', 'ridge', 'lasso']


# ──────────────────────────────────────────────────────────────
# 4. 指标
# ──────────────────────────────────────────────────────────────
def mae(y, yhat):
    return float(np.mean(np.abs(y - yhat)))


def rmse(y, yhat):
    return float(np.sqrt(np.mean((y - yhat) ** 2)))


def r2(y, yhat):
    sst = float(np.sum((y - y.mean()) ** 2))
    if sst == 0:
        return float('nan')
    return float(1.0 - np.sum((y - yhat) ** 2) / sst)


# ──────────────────────────────────────────────────────────────
# 5. 完整流程（选择 + 冻结 + 测试），可被自检脚本重复调用
# ──────────────────────────────────────────────────────────────
def run_pipeline(rows, groups, *, test_labels=None, tag='主流程'):
    """选择只用 train/val；test_labels 仅用于最终评价（可用于扰动自检）。"""
    tr, Xtr, ytr = subset(rows, 'train')
    va, Xva, yva = subset(rows, 'val')
    te, Xte, yte = subset(rows, 'test')
    if test_labels is not None:
        yte = np.asarray(test_labels, dtype=float)

    mu, sd = standardize_fit(Xtr)
    Ztr, Zva = (Xtr - mu) / sd, (Xva - mu) / sd

    curves, best = [], {}
    for name in ('ridge', 'lasso'):
        scores = []
        for lam in LAMBDA_GRID:
            m = FITTERS[name](Ztr, ytr, lam, stage=f'{tag}|select|{name}|{lam:g}')
            v = mae(yva, predict(m, Zva))
            scores.append(v)
            curves.append({'model': name, 'lambda': lam, 'val_MAE_eV': v,
                           'n_nonzero': int(np.sum(np.abs(m['coef']) > 1e-12))})
        best[name] = LAMBDA_GRID[int(np.argmin(scores))]      # 平分取较小 λ

    train_mae, val_mae = {}, {}
    for name in MODEL_ORDER:
        lam = best.get(name)
        m = FITTERS[name](Ztr, ytr, lam, stage=f'{tag}|select-final|{name}') \
            if lam is not None else FITTERS[name](Ztr, ytr)
        train_mae[name] = mae(ytr, predict(m, Ztr))
        val_mae[name] = mae(yva, predict(m, Zva))
    chosen = min(MODEL_ORDER, key=lambda m: (val_mae[m], MODEL_ORDER.index(m)))

    # 规则冻结：train+val 重拟合（预处理与模型），test 只评一次
    Xfit = np.vstack([Xtr, Xva])
    yfit = np.concatenate([ytr, yva])
    mu2, sd2 = standardize_fit(Xfit)
    Zfit, Zte = (Xfit - mu2) / sd2, (Xte - mu2) / sd2
    models, scores_test = {}, {}
    for name in MODEL_ORDER:
        lam = best.get(name)
        m = FITTERS[name](Zfit, yfit, lam, stage=f'{tag}|final|{name}') \
            if lam is not None else FITTERS[name](Zfit, yfit)
        models[name] = m
        yhat = predict(m, Zte)
        scores_test[name] = {'MAE': mae(yte, yhat), 'RMSE': rmse(yte, yhat), 'R2': r2(yte, yhat)}
    return {'groups': groups, 'tr': tr, 'va': va, 'te': te, 'yte': yte,
            'Ztr': Ztr, 'Zte': Zte, 'Xtr': Xtr, 'ytr': ytr,
            'best': best, 'curves': curves, 'chosen': chosen,
            'train_mae': train_mae, 'val_mae': val_mae,
            'scores_test': scores_test, 'models': models,
            'n_train_tuning': len(ytr), 'n_val': len(yva),
            'n_fit_final': len(yfit), 'n_test': len(yte)}


# ──────────────────────────────────────────────────────────────
# 6. 学生可用的残差图（自包含 HTML，无 CDN）
# ──────────────────────────────────────────────────────────────
def write_residual_html(path, points, title='测试集残差（y − ŷ）'):
    """points: [(formula, yhat, residual, entry_id)]。输出可直接双击打开的 SVG 图。"""
    W, H = 900, 520
    ml, mr, mt, mb = 90, 40, 60, 90
    xs = [p[1] for p in points] + [0.0]
    ys = [p[2] for p in points] + [0.0]
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)
    padx = (x1 - x0) * 0.08 or 0.5
    pady = (y1 - y0) * 0.12 or 0.5
    x0, x1, y0, y1 = x0 - padx, x1 + padx, y0 - pady, y1 + pady

    def sx(v):
        return ml + (v - x0) / (x1 - x0) * (W - ml - mr)

    def sy(v):
        return H - mb - (v - y0) / (y1 - y0) * (H - mt - mb)

    colors = ['#0E3F8C', '#B26A00', '#2E7D32', '#B3261E', '#6B7889']
    formulas = sorted({p[0] for p in points})
    cmap = {f: colors[i % len(colors)] for i, f in enumerate(formulas)}

    def ticks(lo, hi, n=6):
        step = (hi - lo) / (n - 1)
        return [lo + i * step for i in range(n)]

    parts = [f'<svg viewBox="0 0 {W} {H}" width="100%" style="max-width:{W}px;font-family:'
             f'Microsoft YaHei,Segoe UI,sans-serif">',
             f'<rect width="{W}" height="{H}" fill="white"/>',
             f'<text x="{ml}" y="32" font-size="18" fill="#1F2937" font-weight="700">{title}</text>']
    # 网格与刻度
    for t in ticks(x0, x1):
        parts.append(f'<line x1="{sx(t):.1f}" y1="{mt}" x2="{sx(t):.1f}" y2="{H-mb}" '
                     f'stroke="#EEF2F8"/>')
        parts.append(f'<text x="{sx(t):.1f}" y="{H-mb+22}" font-size="12" fill="#6B7889" '
                     f'text-anchor="middle">{t:.2f}</text>')
    for t in ticks(y0, y1):
        parts.append(f'<line x1="{ml}" y1="{sy(t):.1f}" x2="{W-mr}" y2="{sy(t):.1f}" '
                     f'stroke="#EEF2F8"/>')
        parts.append(f'<text x="{ml-10}" y="{sy(t)+4:.1f}" font-size="12" fill="#6B7889" '
                     f'text-anchor="end">{t:.2f}</text>')
    # 坐标轴与零线
    parts.append(f'<line x1="{ml}" y1="{sy(0):.1f}" x2="{W-mr}" y2="{sy(0):.1f}" '
                 f'stroke="#8A94A6" stroke-width="1.5"/>')
    parts.append(f'<text x="{W-mr}" y="{sy(0)-8:.1f}" font-size="12" fill="#8A94A6" '
                 f'text-anchor="end">残差 = 0</text>')
    parts.append(f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{H-mb}" stroke="#B8C2D0"/>')
    parts.append(f'<line x1="{ml}" y1="{H-mb}" x2="{W-mr}" y2="{H-mb}" stroke="#B8C2D0"/>')
    parts.append(f'<text x="{(ml+W-mr)/2}" y="{H-28}" font-size="14" fill="#3A4759" '
                 f'text-anchor="middle">预测带隙 ŷ / eV</text>')
    parts.append(f'<text x="24" y="{(mt+H-mb)/2}" font-size="14" fill="#3A4759" '
                 f'transform="rotate(-90 24 {(mt+H-mb)/2})" text-anchor="middle">'
                 f'残差 y − ŷ / eV</text>')
    # 数据点
    for f, xv, yv, eid in points:
        parts.append(f'<circle cx="{sx(xv):.1f}" cy="{sy(yv):.1f}" r="5" fill="{cmap[f]}" '
                     f'fill-opacity="0.85"><title>{f} {eid} ŷ={xv:.3f} r={yv:.3f}</title></circle>')
    # 图例
    lx = ml
    for f in formulas:
        parts.append(f'<circle cx="{lx}" cy="{H-58}" r="5" fill="{cmap[f]}"/>')
        parts.append(f'<text x="{lx+12}" y="{H-54}" font-size="13" fill="#3A4759">{f}</text>')
        lx += 30 + 14 * len(f)
    parts.append('</svg>')
    body = '\n'.join(parts)
    html = ('<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8">'
            f'<title>{title}</title><body style="margin:0;padding:16px;background:#fff">'
            f'{body}<p style="font-family:Microsoft YaHei;color:#6B7889;font-size:13px">'
            f'数据：code/outputs/test_predictions.csv；单位 eV；横轴为预测值，纵轴为残差。'
            f'把鼠标移到点上可看到 formula / entry_id / ŷ / 残差。</p></body></html>')
    path.write_text(html, encoding='utf-8')


# ──────────────────────────────────────────────────────────────
# 7. 主流程
# ──────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--perturb-test', action='store_true',
                    help='把 test 标签真实扰动后重跑整条流水线，检查选择是否变化')
    args = ap.parse_args()
    t0 = time.time()
    OUT.mkdir(exist_ok=True)

    elements = load_elements()
    rows = load_data(elements)
    groups = make_split(rows)

    # —— 划分自检
    ids = {k: {r['entry_id'] for r in rows if r['split'] == k} for k in ('train', 'val', 'test')}
    assert not (ids['train'] & ids['val']) and not (ids['train'] & ids['test']) \
        and not (ids['val'] & ids['test']), 'entry_id 在集合间交叉'

    # —— 特征手算校核（Al2O3 不在数据里，作为独立单位检查）
    al2o3 = features(parse_formula('Al2O3', elements), elements)
    assert abs(al2o3[0] - 10.0) < 1e-12 and abs(al2o3[1] - 6.0) < 1e-12, al2o3

    res = run_pipeline(rows, groups)

    # —— 真实扰动自检：改标签 → 重跑整条流水线 → 选择必须不变、test 指标必须变
    perturb = None
    if args.perturb_test:
        rng = np.random.default_rng(SEED + 1)
        yte_pert = res['yte'][rng.permutation(len(res['yte']))]
        res_p = run_pipeline(rows, groups, test_labels=yte_pert, tag='扰动自检')
        same_lambda = res_p['best'] == res['best']
        same_model = res_p['chosen'] == res['chosen']
        test_changed = abs(res_p['scores_test'][res['chosen']]['MAE']
                           - res['scores_test'][res['chosen']]['MAE']) > 1e-9
        perturb = {'lambda_ridge': res_p['best']['ridge'], 'lambda_lasso': res_p['best']['lasso'],
                   'chosen': res_p['chosen'], 'selection_unchanged': bool(same_lambda and same_model),
                   'test_MAE_original': res['scores_test'][res['chosen']]['MAE'],
                   'test_MAE_perturbed': res_p['scores_test'][res['chosen']]['MAE'],
                   'test_metrics_changed': bool(test_changed)}
        assert same_lambda and same_model, '扰动 test 标签改变了选择——说明存在泄漏'
        assert test_changed, '扰动未生效：test 指标没有变化，自检无效'

    # —— 物理/数学自检
    Ztr, ytr = res['Ztr'], res['ytr']
    tr_rows, Xtr, _ = subset(rows, 'train')
    sse_mean = float(np.sum((ytr - ytr.mean()) ** 2))
    sse_ols = float(np.sum((ytr - predict(fit_ols(Ztr, ytr), Ztr)) ** 2))
    assert sse_ols <= sse_mean + 1e-9, (sse_ols, sse_mean)
    for name, v in res['scores_test'].items():
        assert v['RMSE'] >= v['MAE'] - 1e-12, (name, v)

    # —— 输出：比较表
    with (OUT / 'baseline_comparison.csv').open('w', encoding='utf-8', newline='') as f:
        w = csv.writer(f)
        w.writerow(['model', 'lambda', 'train_MAE_eV', 'val_MAE_eV', 'test_MAE_eV',
                    'test_RMSE_eV', 'test_R2', 'n_train_tuning', 'n_val',
                    'n_fit_final', 'n_test', 'selected', 'stage_note'])
        for name in MODEL_ORDER:
            lam = res['best'].get(name)
            w.writerow([name, '' if lam is None else f'{lam:g}',
                        f"{res['train_mae'][name]:.6f}", f"{res['val_mae'][name]:.6f}",
                        f"{res['scores_test'][name]['MAE']:.6f}",
                        f"{res['scores_test'][name]['RMSE']:.6f}",
                        f"{res['scores_test'][name]['R2']:.6f}",
                        res['n_train_tuning'], res['n_val'], res['n_fit_final'], res['n_test'],
                        'yes' if name == res['chosen'] else 'no',
                        'train/val = 选模阶段；test = train+val 重拟合后评价'])

    # —— 逐点预测与残差
    chosen_model = res['models'][res['chosen']]
    te_rows, Xte, _ = subset(rows, 'test')
    Zte = res['Zte']
    yhat = predict(chosen_model, Zte)
    with (OUT / 'test_predictions.csv').open('w', encoding='utf-8', newline='') as f:
        w = csv.writer(f)
        w.writerow(['entry_id', 'formula', 'y_true_eV', 'yhat_eV', 'residual_eV'])
        for r, yt, yh in zip(te_rows, res['yte'], yhat):
            w.writerow([r['entry_id'], r['formula'], f'{yt:.6f}', f'{yh:.6f}', f'{yt - yh:.6f}'])

    # —— 学生可用的残差图（自包含 HTML）
    write_residual_html(OUT / 'residual_plot.html',
                        [(r['formula'], float(yh), float(yt - yh), r['entry_id'])
                         for r, yt, yh in zip(te_rows, res['yte'], yhat)])

    # —— 验证曲线与系数路径
    with (OUT / 'val_curves.csv').open('w', encoding='utf-8', newline='') as f:
        w = csv.writer(f)
        w.writerow(['model', 'lambda', 'val_MAE_eV', 'n_nonzero'])
        for c in res['curves']:
            w.writerow([c['model'], f"{c['lambda']:g}", f"{c['val_MAE_eV']:.6f}", c['n_nonzero']])

    Ztr_std = res['Ztr']
    for name, fitter in (('ridge', fit_ridge), ('lasso', fit_lasso)):
        with (OUT / f'{name}_path.csv').open('w', encoding='utf-8', newline='') as f:
            w = csv.writer(f)
            w.writerow(['lambda'] + FEATURE_NAMES)
            for lam in LAMBDA_GRID:
                b = fitter(Ztr_std, ytr, lam, stage=f'path|{name}|{lam:g}')['coef']
                w.writerow([f'{lam:g}'] + [f'{v:.6f}' for v in b])

    # —— 按化学式分组的重抽样（8 个训练组，教学示意）
    group_list = sorted({r['formula'] for r in tr_rows})
    with (OUT / 'coef_stability.csv').open('w', encoding='utf-8', newline='') as f:
        w = csv.writer(f)
        w.writerow(['resample', 'sampled_groups'] + FEATURE_NAMES)
        rng = np.random.default_rng(SEED + 7)
        for k in range(5):
            pick = [group_list[i] for i in rng.integers(0, len(group_list), len(group_list))]
            idx = [i for i, r in enumerate(tr_rows) if r['formula'] in pick]
            b = fit_ols(Ztr_std[idx], ytr[idx])['coef']
            w.writerow([f'B{k + 1}', '|'.join(sorted(set(pick)))] + [f'{v:.4f}' for v in b])

    # —— 收敛摘要（所有 Lasso 拟合）
    with (OUT / 'convergence_log.csv').open('w', encoding='utf-8', newline='') as f:
        w = csv.writer(f)
        w.writerow(['stage', 'lambda', 'iters', 'max_delta', 'kkt_violation', 'n_nonzero'])
        for c in CONV:
            w.writerow([c['stage'], f"{c['lambda']:g}", c['iters'],
                        f"{c['max_delta']:.3e}", f"{c['kkt_violation']:.3e}", c['n_nonzero']])

    # —— 划分清单
    with (OUT / 'split_manifest.csv').open('w', encoding='utf-8', newline='') as f:
        w = csv.writer(f)
        w.writerow(['split', 'formula', 'n_records', 'seed'])
        for split in ('train', 'val', 'test'):
            for fm in groups[split]:
                n = sum(1 for r in rows if r['formula'] == fm)
                w.writerow([split, fm, n, SEED])

    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    versions = {
        'run_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'python': sys.version.split()[0], 'numpy': np.__version__,
        'platform': platform.platform(), 'seed': SEED, 'lambda_grid': LAMBDA_GRID,
        'kkt_tol': KKT_TOL,
        'n_records': len(rows), 'n_formulas': len({r['formula'] for r in rows}),
        'gap_range_eV': [min(r['band_gap'] for r in rows), max(r['band_gap'] for r in rows)],
        'sha256': {'nomad_snapshot.csv': sha(DATA / 'nomad_snapshot.csv'),
                   'element_properties.csv': sha(DATA / 'element_properties.csv')},
        'selected_model': res['chosen'], 'lambda_ridge': res['best']['ridge'],
        'lambda_lasso': res['best']['lasso'],
        'n_train_tuning': res['n_train_tuning'], 'n_val': res['n_val'],
        'n_fit_final': res['n_fit_final'], 'n_test': res['n_test'],
        'lasso_fits': len(CONV), 'lasso_max_kkt': max(c['kkt_violation'] for c in CONV),
        'perturb_test': perturb, 'elapsed_s': round(time.time() - t0, 2),
    }
    (OUT / 'versions.json').write_text(json.dumps(versions, ensure_ascii=False, indent=2),
                                      encoding='utf-8')

    lines = [f'数据：{len(rows)} 条 / {versions["n_formulas"]} 个 formula，'
             f'带隙 {versions["gap_range_eV"][0]:.3f}–{versions["gap_range_eV"][1]:.3f} eV',
             f'选模阶段：n_train_tuning={res["n_train_tuning"]}（8 式）/ n_val={res["n_val"]}（3 式）',
             f'最终拟合：n_fit_final={res["n_fit_final"]}（train+val）；测试：n_test={res["n_test"]}（3 式）',
             '',
             '模型        λ        trainMAE   valMAE    testMAE   testRMSE  testR2']
    for name in MODEL_ORDER:
        lam = res['best'].get(name)
        lines.append(f'{name:<9} {"" if lam is None else f"{lam:g}":>7}  '
                     f'{res["train_mae"][name]:8.4f}  {res["val_mae"][name]:8.4f}  '
                     f'{res["scores_test"][name]["MAE"]:8.4f}  '
                     f'{res["scores_test"][name]["RMSE"]:8.4f}  '
                     f'{res["scores_test"][name]["R2"]:7.4f}')
    lines += ['',
              f'按 validation MAE 选中的模型：{res["chosen"]}（λ_ridge={res["best"]["ridge"]:g}，'
              f'λ_lasso={res["best"]["lasso"]:g}）',
              f'注意：测试集上均值基线 MAE {res["scores_test"]["mean"]["MAE"]:.4f} 低于选中模型 '
              f'{res["scores_test"][res["chosen"]]["MAE"]:.4f}；四个模型 test R² 均为负——'
              f'验证集只有 3 个化学式，选择不稳定，且成分表示无法覆盖未见成分。',
              f'自检：OLS 训练 SSE {sse_ols:.4f} ≤ 均值 {sse_mean:.4f}；每模型 RMSE ≥ MAE；'
              f'Al2O3 特征正确；组间 ID 不交叉；Lasso KKT 最大违反 '
              f'{versions["lasso_max_kkt"]:.2e} ≤ {KKT_TOL:.0e}（共 {len(CONV)} 次拟合）']
    if perturb:
        lines.append(f'扰动自检：λ/模型不变={perturb["selection_unchanged"]}；'
                     f'test MAE {perturb["test_MAE_original"]:.4f} → '
                     f'{perturb["test_MAE_perturbed"]:.4f}（已变化={perturb["test_metrics_changed"]}）')
    lines.append(f'耗时 {versions["elapsed_s"]} s')
    report = '\n'.join(lines)
    (OUT / 'run_log.txt').write_text(report + '\n', encoding='utf-8')
    print(report)


if __name__ == '__main__':
    main()
