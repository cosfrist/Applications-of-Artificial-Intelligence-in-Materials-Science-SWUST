# -*- coding: utf-8 -*-
"""第7讲 核心实践：逻辑回归 + 阈值选择 + 冻结测试（仅 numpy，CPU 离线）。

协议（与讲义、PPT 完全一致）：
  1) 数据：data/photovoltaic_synthetic.csv（gen_data.py 生成，seed 2027）
  2) 划分：30 个 batch 排序后 default_rng(2028).permutation(30)
           前 18 → train（360 条），接着 6 → val（120 条），最后 6 → test（120 条）
  3) 特征：temperature_C, precursor_ratio, thickness_nm（顺序固定）
     标准化只在 train 上 fit，零尺度设为 1
  4) 模型：逻辑回归，lambda = 0.1（固定，不调参）
     J(b) = mean(logaddexp(0, z) - y*z) + lambda/2 * ||b_slopes||²，截距不罚
  5) 多数类基线：类别由 train 标签数决定（平分取 0），概率为 train 正类比例
  6) 阈值：t ∈ {0, 0.05, …, 1.00, 1.01}；1.01 是全拒绝哨兵（不是概率）
     主代价 C = 2*FP + 10*FN（教学相对代价），val 上最小；平分取较大 t
  7) 冻结：同一个 train 拟合的缩放器、系数与阈值 → test 只评一次
     选阈值后**不** refit train+val，避免概率变化使阈值失效
  8) 成本敏感性：仅 val，Cfp:Cfn = 1:1 / 2:10 / 10:2，概率不变

用法：
    python lec7_classification.py
    python lec7_classification.py --data data/photovoltaic_synthetic.csv --output-dir outputs
    python lec7_classification.py --data perturbed.csv --output-dir outputs_perturbed
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_DATA = HERE / 'data' / 'photovoltaic_synthetic.csv'
DEFAULT_OUT = HERE / 'outputs'

SEED_SPLIT = 2028
LAMBDA = 0.1
FEATURES = ['temperature_C', 'precursor_ratio', 'thickness_nm']
THRESHOLDS = [round(0.05 * i, 2) for i in range(21)] + [1.01]
COST_FP, COST_FN = 2.0, 10.0
COST_RATIOS = [(1.0, 1.0), (2.0, 10.0), (10.0, 2.0)]
BIN_EDGES = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]


# ───────────────────────────── 基础 IO
def load_rows(path):
    with open(path, encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r['x'] = np.array([float(r[k]) for k in FEATURES], dtype=float)
        r['y'] = int(r['qualified'])
    return rows


def split_rows(rows):
    batches = sorted({r['batch_id'] for r in rows})
    perm = np.random.default_rng(SEED_SPLIT).permutation(len(batches))
    order = [batches[i] for i in perm]
    train_b, val_b, test_b = order[:18], order[18:24], order[24:]
    for r in rows:
        if r['batch_id'] in train_b:
            r['split'] = 'train'
        elif r['batch_id'] in val_b:
            r['split'] = 'val'
        else:
            r['split'] = 'test'
    return rows, {'train': train_b, 'val': val_b, 'test': test_b}, order


def subset(rows, split):
    sel = [r for r in rows if r['split'] == split]
    X = np.vstack([r['x'] for r in sel])
    y = np.array([r['y'] for r in sel], dtype=float)
    return sel, X, y


# ───────────────────────────── 模型
def standardize_fit(X):
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd = np.where(sd == 0, 1.0, sd)
    return mu, sd


def design(X, mu, sd):
    Z = (X - mu) / sd
    return np.column_stack([np.ones(len(Z)), Z])


def sigmoid(z):
    """数值稳定：z>=0 与 z<0 分开，避免 exp 溢出。"""
    out = np.empty_like(z, dtype=float)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def loss_and_grad(A, y, b, lam=LAMBDA):
    z = A @ b
    # mean(logaddexp(0,z) - y*z) 是稳定写法
    loss = np.mean(np.logaddexp(0.0, z) - y * z)
    pen = 0.5 * lam * float(np.sum(b[1:] ** 2))
    p = sigmoid(z)
    g = A.T @ (p - y) / len(y)
    g[1:] += lam * b[1:]
    return loss + pen, g


def fit_logistic(A, y, lam=LAMBDA, max_iter=100, tol=1e-10, grad_tol=1e-8):
    """阻尼 Newton；返回系数、收敛日志。未收敛会标记 converged=False。"""
    n, k = A.shape
    b = np.zeros(k)
    log = []
    converged = False
    for it in range(1, max_iter + 1):
        loss, g = loss_and_grad(A, y, b, lam)
        ginf = float(np.max(np.abs(g)))
        if ginf <= grad_tol:          # 先判达标，避免最后一步被强行拒绝
            converged = True
            log.append({'iter': it, 'loss': round(loss, 12), 'grad_inf': ginf,
                        'step_scale': 0.0, 'delta_coef': 0.0, 'note': 'grad_tol reached'})
            break
        p = sigmoid(A @ b)
        w = np.clip(p * (1 - p), 1e-12, None)
        H = (A.T * w) @ A / n
        H[1:, 1:] += lam * np.eye(k - 1)
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(H, g, rcond=None)[0]
        t = 1.0
        accepted = False
        for _ in range(40):
            cand = b - t * step
            new_loss, _ = loss_and_grad(A, y, cand, lam)
            if new_loss <= loss:      # 允许非增步；收敛由梯度判定
                accepted = True
                break
            t *= 0.5
        if not accepted:
            log.append({'iter': it, 'loss': round(loss, 10), 'grad_inf': ginf,
                        'step_scale': 0.0, 'delta_loss': 0.0, 'note': 'no descent'})
            break
        dl = float(np.max(np.abs(cand - b)))
        log.append({'iter': it, 'loss': round(float(new_loss), 10),
                    'grad_inf': ginf, 'step_scale': t, 'delta_coef': round(dl, 10)})
        b = cand
    _, gfin = loss_and_grad(A, y, b, lam)
    ginf = float(np.max(np.abs(gfin)))
    converged = bool(ginf <= grad_tol)
    return b, log, ginf, converged


# ───────────────────────────── 指标
def confusion(y, yhat):
    y = np.asarray(y).astype(int)
    yhat = np.asarray(yhat).astype(int)
    tp = int(np.sum((y == 1) & (yhat == 1)))
    fp = int(np.sum((y == 0) & (yhat == 1)))
    fn = int(np.sum((y == 1) & (yhat == 0)))
    tn = int(np.sum((y == 0) & (yhat == 0)))
    return tn, fp, fn, tp


def metrics_from_counts(tn, fp, fn, tp, cfp=COST_FP, cfn=COST_FN):
    n = tn + fp + fn + tp
    acc = (tp + tn) / n if n else float('nan')
    prec = tp / (tp + fp) if (tp + fp) else None
    rec = tp / (tp + fn) if (tp + fn) else None
    denom = 2 * tp + fp + fn
    f1 = 2 * tp / denom if denom else None
    spec = tn / (tn + fp) if (tn + fp) else None
    cost = cfp * fp + cfn * fn
    return {
        'TN': tn, 'FP': fp, 'FN': fn, 'TP': tp,
        'accuracy': acc, 'precision': prec, 'recall': rec, 'F1': f1,
        'specificity': spec,
        'cost': cost, 'cost_per_sample': cost / n if n else float('nan'),
        'selected_count': tp + fp, 'n': n,
    }


def fmt(v, nd=4):
    if v is None:
        return 'NA'
    if isinstance(v, float) and math.isnan(v):
        return 'NA'
    if isinstance(v, float):
        return f'{v:.{nd}f}'
    return str(v)


# ───────────────────────────── 阈值扫描
def scan_thresholds(p, y, cfp=COST_FP, cfn=COST_FN, thresholds=THRESHOLDS):
    out = []
    for t in thresholds:
        yhat = (p >= t).astype(int)
        tn, fp, fn, tp = confusion(y, yhat)
        m = metrics_from_counts(tn, fp, fn, tp, cfp, cfn)
        out.append({'t': t, **m})
    return out


def choose_threshold(scan):
    """最小代价；平分取较大 t（确定性且趋少筛入）。"""
    best = min(x['cost'] for x in scan)
    cands = [x for x in scan if x['cost'] == best]
    return max(cands, key=lambda x: x['t']), best


# ───────────────────────────── 校准与排序指标
def calibration_bins(p, y):
    rows = []
    for i in range(len(BIN_EDGES) - 1):
        lo, hi = BIN_EDGES[i], BIN_EDGES[i + 1]
        last = (i == len(BIN_EDGES) - 2)
        idx = (p >= lo) & ((p <= hi) if last else (p < hi))
        n = int(idx.sum())
        rows.append({
            'bin': f'[{lo:.1f}, {hi:.1f}' + (']' if last else ')'),
            'lo': lo, 'hi': hi, 'n': n,
            'mean_p': float(p[idx].mean()) if n else None,
            'obs_freq': float(y[idx].mean()) if n else None,
        })
    return rows


def roc_pr_points(p, y):
    """按不同阈值给 (FPR, TPR, precision, recall)。

    端点约定：
      - 起始 (0,0)：阈值 +inf，一条都不选；
      - 末尾 (1,1)：阈值 -inf，全选，precision = P/(P+N)；
      - PR 的 (Recall=0, Precision=1) 只是绘图锚点，不是实测 precision，
        AP 计算会跳过该锚点。
    """
    order = np.argsort(-p, kind='mergesort')
    ps, ys = p[order], y[order]
    P, N = float(ys.sum()), float(len(ys) - ys.sum())
    pts = [{'threshold': float('inf'), 'TP': 0, 'FP': 0, 'TPR': 0.0, 'FPR': 0.0,
            'precision': None, 'recall': 0.0, 'note': 'roc_start'}]
    tp = fp = 0
    i = 0
    while i < len(ps):
        j = i
        while j < len(ps) and ps[j] == ps[i]:
            tp += int(ys[j] == 1)
            fp += int(ys[j] == 0)
            j += 1
        pts.append({'threshold': float(ps[i]),
                    'TP': tp, 'FP': fp,
                    'TPR': tp / P if P else None,
                    'FPR': fp / N if N else None,
                    'precision': tp / (tp + fp) if (tp + fp) else None,
                    'recall': tp / P if P else None})
        i = j
    pts.append({'threshold': float('-inf'), 'TP': int(P), 'FP': int(N),
                'TPR': 1.0 if P else None, 'FPR': 1.0 if N else None,
                'precision': (P / (P + N)) if (P + N) else None,
                'recall': 1.0 if P else None, 'note': 'all_selected'})
    return pts, P, N


def auc_rank(p, y):
    """秩统计 AUC，ties 取平均秩。"""
    y = np.asarray(y).astype(int)
    P, N = int(y.sum()), int(len(y) - y.sum())
    if P == 0 or N == 0:
        return None
    order = np.argsort(p, kind='mergesort')
    ranks = np.empty(len(p), dtype=float)
    sp = p[order]
    i = 0
    while i < len(sp):
        j = i
        while j < len(sp) and sp[j] == sp[i]:
            j += 1
        ranks[order[i:j]] = (i + 1 + j) / 2.0
        i = j
    return float((ranks[y == 1].sum() - P * (P + 1) / 2.0) / (P * N))


def average_precision(pts, P):
    """阶梯加权 AP：Σ (R_k - R_{k-1}) * P_k（P_k 为该召回处的精确率）。"""
    prev_r = 0.0
    ap = 0.0
    for x in pts:
        if x.get('note') == 'pr_plot_anchor':
            continue
        if x['recall'] is None or x['precision'] is None:
            continue
        ap += (x['recall'] - prev_r) * x['precision']
        prev_r = x['recall']
    return float(ap)


# ───────────────────────────── 输出
def write_csv(path, rows, cols=None):
    if not rows:
        return
    cols = cols or list(rows[0].keys())
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: (fmt(v) if isinstance(v, float) or v is None else v)
                        for k, v in r.items()})


def write_predictions(path, rows):
    """rows: [(sample_id, batch_id, y, p, yhat)]；p 用 17 位有效数字，便于逐点复算。"""
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow(['sample_id', 'batch_id', 'y', 'p', 'yhat_selected'])
        for sid, bid, y, pv, yh in rows:
            w.writerow([sid, bid, int(y), f'{float(pv):.17g}', int(yh)])


def svg_line_plot(xs, ys, path, xt, yt, marker=None, width=760, height=380):
    """自包含阈值—代价折线（无 CDN）。"""
    pad_l, pad_b, pad_t, pad_r = 64, 46, 20, 18
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = 0.0, max(ys) * 1.08
    W, H = width, height
    def X(v):
        return pad_l + (v - xmin) / (xmax - xmin) * (W - pad_l - pad_r)
    def Y(v):
        return H - pad_b - (v - ymin) / (ymax - ymin) * (H - pad_b - pad_t)
    pts = ' '.join(f'{X(x):.1f},{Y(y):.1f}' for x, y in zip(xs, ys))
    grid = []
    for k in range(5):
        v = ymax * k / 4
        grid.append(f'<line x1="{pad_l}" y1="{Y(v):.1f}" x2="{W-pad_r}" y2="{Y(v):.1f}" stroke="#E3E9F2"/>')
        grid.append(f'<text x="{pad_l-8}" y="{Y(v)+4:.0f}" text-anchor="end" font-size="11" fill="#6B7889">{v:.0f}</text>')
    ticks = []
    for k in range(6):
        v = xmin + (xmax - xmin) * k / 5
        ticks.append(f'<line x1="{X(v):.1f}" y1="{H-pad_b}" x2="{X(v):.1f}" y2="{H-pad_b+4}" stroke="#9AA6B6"/>')
        ticks.append(f'<text x="{X(v):.0f}" y="{H-pad_b+18}" text-anchor="middle" font-size="11" fill="#6B7889">{v:.2f}</text>')
    mk = ''
    if marker is not None:
        mx, my = marker
        mk = (f'<circle cx="{X(mx):.1f}" cy="{Y(my):.1f}" r="5" fill="#B3261E"/>'
              f'<text x="{X(mx)+8:.0f}" y="{Y(my)-8:.0f}" font-size="12" fill="#B3261E">选中 t={mx:g}</text>')
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H+34}" viewBox="0 0 {W} {H+34}">
<rect width="{W}" height="{H+34}" fill="#FFFFFF"/>
<text x="{pad_l}" y="16" font-size="13" fill="#1F2937">验证集阈值—代价（教学合成数据，val n=120）</text>
{''.join(grid)}{''.join(ticks)}
<polyline points="{pts}" fill="none" stroke="#0E3F8C" stroke-width="2.4"/>
{mk}
<line x1="{pad_l}" y1="{H-pad_b}" x2="{W-pad_r}" y2="{H-pad_b}" stroke="#9AA6B6"/>
<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{H-pad_b}" stroke="#9AA6B6"/>
<text x="{(pad_l+W-pad_r)/2:.0f}" y="{H-10}" text-anchor="middle" font-size="12" fill="#3A4759">{xt}</text>
<text x="14" y="{(pad_t+H-pad_b)/2:.0f}" font-size="12" fill="#3A4759" transform="rotate(-90 14 {(pad_t+H-pad_b)/2:.0f})">{yt}</text>
<text x="{pad_l}" y="{H+26}" font-size="11" fill="#6B7889">合成标签，仅用于教学；不是实验测量</text>
</svg>'''
    path.write_text(svg, encoding='utf-8')


def svg_reliability(bins, path, width=620, height=420):
    pad_l, pad_b, pad_t, pad_r = 66, 52, 46, 20
    W, H = width, height
    def X(v):
        return pad_l + v * (W - pad_l - pad_r)
    def Y(v):
        return H - pad_b - v * (H - pad_b - pad_t)
    g = []
    for v in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        g.append(f'<line x1="{pad_l}" y1="{Y(v):.1f}" x2="{W-pad_r}" y2="{Y(v):.1f}" stroke="#E3E9F2"/>')
        g.append(f'<text x="{pad_l-8}" y="{Y(v)+4:.0f}" text-anchor="end" font-size="11" fill="#6B7889">{v:.1f}</text>')
        g.append(f'<line x1="{X(v):.1f}" y1="{H-pad_b}" x2="{X(v):.1f}" y2="{H-pad_b+4}" stroke="#9AA6B6"/>')
        g.append(f'<text x="{X(v):.0f}" y="{H-pad_b+18}" text-anchor="middle" font-size="11" fill="#6B7889">{v:.1f}</text>')
    diag = f'<line x1="{X(0):.0f}" y1="{Y(0):.0f}" x2="{X(1):.0f}" y2="{Y(1):.0f}" stroke="#9AA6B6" stroke-dasharray="5 4"/>'
    dots = []
    for b in bins:
        if b['n'] and b['mean_p'] is not None:
            dots.append(f'<circle cx="{X(b["mean_p"]):.1f}" cy="{Y(b["obs_freq"]):.1f}" r="5" fill="#0E3F8C"/>'
                        f'<text x="{X(b["mean_p"])+8:.0f}" y="{Y(b["obs_freq"])-7:.0f}" font-size="11" fill="#3A4759">n={b["n"]}</text>')
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">
<rect width="{W}" height="{H}" fill="#FFFFFF"/>
<text x="{pad_l}" y="20" font-size="13" fill="#1F2937">可靠性图：验证集 5 个等宽 bin（教学合成标签）</text>
<text x="{pad_l}" y="36" font-size="11" fill="#6B7889">val n=120，正类 23；空 bin 不画点，虚线为 y=x</text>
{''.join(g)}{diag}{''.join(dots)}
<line x1="{pad_l}" y1="{H-pad_b}" x2="{W-pad_r}" y2="{H-pad_b}" stroke="#9AA6B6"/>
<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{H-pad_b}" stroke="#9AA6B6"/>
<text x="{(pad_l+W-pad_r)/2:.0f}" y="{H-12}" text-anchor="middle" font-size="12" fill="#3A4759">预测概率（bin 均值，0—1）</text>
<text x="16" y="{(pad_t+H-pad_b)/2:.0f}" font-size="12" fill="#3A4759" transform="rotate(-90 16 {(pad_t+H-pad_b)/2:.0f})">观测正类频率（合成标签）</text>
</svg>'''
    path.write_text(svg, encoding='utf-8')


# ───────────────────────────── 扰动自检
def snapshot(rows):
    """只用 train/val 拟合与选阈值，并用同一模型算一次 test 代价（用于对比）。"""
    _, Xtr, ytr = subset(rows, 'train')
    _, Xva, yva = subset(rows, 'val')
    mu, sd = standardize_fit(Xtr)
    b, _, ginf, _ = fit_logistic(design(Xtr, mu, sd), ytr)
    p_va = sigmoid(design(Xva, mu, sd) @ b)
    scan = scan_thresholds(p_va, yva)
    pick, _ = choose_threshold(scan)
    _, Xte, yte = subset(rows, 'test')
    p_te = sigmoid(design(Xte, mu, sd) @ b)
    tn, fp, fn, tp = confusion(yte, (p_te >= pick['t']).astype(int))
    return {'mu': mu, 'sd': sd, 'b': b, 't': pick['t'], 'grad_inf': ginf,
            'val_cost': pick['cost'], 'test_cost': COST_FP * fp + COST_FN * fn,
            'val_scan': [(x['t'], x['cost'], x['TP'], x['FP']) for x in scan]}


# ───────────────────────────── 主流程
def main():
    ap = argparse.ArgumentParser(description='第7讲 逻辑回归 + 阈值选择（numpy 离线）')
    ap.add_argument('--data', default=str(DEFAULT_DATA))
    ap.add_argument('--output-dir', default=str(DEFAULT_OUT))
    ap.add_argument('--perturb-test', action='store_true',
                    help='把 test 标签整体翻转后重跑，用于证明训练/阈值不依赖 test')
    args = ap.parse_args()
    data_path = Path(args.data).expanduser().resolve()
    out = Path(args.output_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    rows = load_rows(data_path)
    rows, batch_split, order = split_rows(rows)
    ref = snapshot(rows) if args.perturb_test else None
    if args.perturb_test:
        for r in rows:
            if r['split'] == 'test':
                r['y'] = 1 - r['y']
    tr, Xtr, ytr = subset(rows, 'train')
    va, Xva, yva = subset(rows, 'val')
    te, Xte, yte = subset(rows, 'test')

    # ── 数据自检
    assert len(rows) == 600, len(rows)
    assert len({r['sample_id'] for r in rows}) == 600
    assert len({r['batch_id'] for r in rows}) == 30
    for k in ('train', 'val', 'test'):
        ids = [r['sample_id'] for r in rows if r['split'] == k]
        assert len(set(ids)) == len(ids)

    mu, sd = standardize_fit(Xtr)
    Atr = design(Xtr, mu, sd)
    Ava = design(Xva, mu, sd)
    Ate = design(Xte, mu, sd)

    b, conv_log, ginf, converged = fit_logistic(Atr, ytr)
    assert np.all(np.isfinite(b)), '系数出现非有限值'
    assert converged and ginf <= 1e-8, f'未收敛：|grad|={ginf:.3e}'

    p_tr = sigmoid(Atr @ b)
    p_va = sigmoid(Ava @ b)
    p_te = sigmoid(Ate @ b)
    assert p_va.min() > 0 and p_va.max() < 1

    # ── 多数类基线（只看 train）
    n_pos, n_neg = int(ytr.sum()), int(len(ytr) - ytr.sum())
    base_class = 1 if n_pos > n_neg else 0
    base_rate = n_pos / len(ytr)

    # ── val 阈值扫描与选择
    scan = scan_thresholds(p_va, yva)
    chosen, best_cost = choose_threshold(scan)
    t_star = chosen['t']
    yhat_va = (p_va >= t_star).astype(int)

    # 单调性自检：t 降低时 TP / FP 不减
    for a, c in zip(scan, scan[1:]):
        assert a['t'] < c['t']
        assert a['TP'] >= c['TP'] and a['FP'] >= c['FP']
    for x in scan:
        assert x['TN'] + x['FP'] + x['FN'] + x['TP'] == len(yva)
        assert x['cost'] == COST_FP * x['FP'] + COST_FN * x['FN']

    # ── 冻结后 test 一次
    strategies = []
    def add_strategy(name, yhat, note=''):
        tn, fp, fn, tp = confusion(yte, yhat)
        m = metrics_from_counts(tn, fp, fn, tp)
        strategies.append({'strategy': name, **m, 'note': note})

    add_strategy('majority_baseline', np.full(len(yte), base_class),
                 f'train 多数类={base_class}')
    add_strategy('logreg_t0.5', (p_te >= 0.5).astype(int), '默认 0.5')
    add_strategy('logreg_val_t', (p_te >= t_star).astype(int), f'val 选中 t={t_star:g}')
    add_strategy('all_pass', np.ones(len(yte), dtype=int), '全通过')
    add_strategy('all_reject', np.zeros(len(yte), dtype=int), '全拒绝')

    official = next(x for x in strategies if x['strategy'] == 'logreg_val_t')
    rank = sorted(strategies, key=lambda x: x['cost'])
    assert official['TN'] + official['FP'] + official['FN'] + official['TP'] == len(yte)

    # ── 成本敏感性（仅 val，概率不变）
    sens = []
    for cfp, cfn in COST_RATIOS:
        s = scan_thresholds(p_va, yva, cfp, cfn)
        pick, _ = choose_threshold(s)
        sens.append({'Cfp': cfp, 'Cfn': cfn, 't_selected': pick['t'],
                     'val_cost': pick['cost'], 'TP': pick['TP'], 'FP': pick['FP'],
                     'FN': pick['FN'], 'TN': pick['TN'],
                     'selected_count': pick['selected_count']})

    # ── 概率质量与排序指标（val）
    brier = float(np.mean((p_va - yva) ** 2))
    logloss = float(np.mean(np.logaddexp(0.0, Ava @ b) - yva * (Ava @ b)))
    bins = calibration_bins(p_va, yva)
    pts, P, N = roc_pr_points(p_va, yva)
    auc = auc_rank(p_va, yva)
    ap_score = average_precision(pts, P)

    # ── 落盘
    manifest = [{'batch_id': bid, 'split': sp, 'n_records': sum(1 for r in rows if r['batch_id'] == bid),
                 'n_positive': sum(1 for r in rows if r['batch_id'] == bid and r['y'] == 1)}
                for sp in ('train', 'val', 'test') for bid in batch_split[sp]]
    write_csv(out / 'split_manifest.csv', manifest)

    write_csv(out / 'val_threshold_cost.csv', scan)
    write_csv(out / 'test_strategy_comparison.csv', strategies)
    write_csv(out / 'val_cost_sensitivity.csv', sens)
    write_csv(out / 'val_calibration_bins.csv', bins)
    write_csv(out / 'val_roc_pr.csv', pts)
    write_predictions(out / 'val_predictions.csv',
                      [(r['sample_id'], r['batch_id'], r['y'], p, int(p >= t_star))
                       for r, p in zip(va, p_va)])
    write_predictions(out / 'test_predictions.csv',
                      [(r['sample_id'], r['batch_id'], r['y'], p, int(p >= t_star))
                       for r, p in zip(te, p_te)])

    cards = {
        'dataset': data_path.name,
        'n_records': len(rows), 'n_batches': 30,
        'features': FEATURES,
        'label': {'name': 'qualified', 'positive': 1,
                  'meaning': '教学合成情景中的「合格状态」标签（1=合格，0=不合格）'},
        'seed_data': 2027, 'seed_split': SEED_SPLIT,
        'n_by_split': {'train': len(tr), 'val': len(va), 'test': len(te)},
        'pos_by_split': {'train': n_pos, 'val': int(yva.sum()), 'test': int(yte.sum())},
        'ratio_by_split': {'train': base_rate, 'val': float(yva.mean()), 'test': float(yte.mean())},
        'ranges': {k: {'min': min(float(r[k]) for r in rows),
                       'max': max(float(r[k]) for r in rows), 'unit': u}
                   for k, u in (('temperature_C', '摄氏度'), ('precursor_ratio', '无量纲'),
                                ('thickness_nm', 'nm'))},
        'sha256': hashlib.sha256(data_path.read_bytes()).hexdigest(),
        'perturbed_test_labels': bool(args.perturb_test),
        'note': '教学合成数据：数值与关系无物理验证，不可当作真实工艺建议',
    }
    (out / 'data_card.json').write_text(json.dumps(cards, ensure_ascii=False, indent=2), encoding='utf-8')

    model = {
        'features': FEATURES, 'lambda': LAMBDA, 'penalize_intercept': False,
        'scaler': {'mean': mu.tolist(), 'scale': sd.tolist(), 'fit_on': 'train'},
        'coef_standardized': {'intercept': float(b[0]), **{k: float(v) for k, v in zip(FEATURES, b[1:])}},
        'coef_original_units': {k: float(v / s) for k, v, s in zip(FEATURES, b[1:], sd)},
        'threshold': t_star, 'threshold_rule': 'min val cost 2FP+10FN; tie -> larger t',
        'majority_baseline_class': base_class, 'baseline_positive_rate': base_rate,
        'frozen': 'same train-fitted scaler/coefs/threshold; no refit after threshold selection',
    }
    (out / 'model.json').write_text(json.dumps(model, ensure_ascii=False, indent=2), encoding='utf-8')

    conv = {'lambda': LAMBDA, 'max_iter': 100, 'grad_tol': 1e-8,
            'final_grad_inf': ginf, 'converged': bool(converged),
            'n_iter': len(conv_log), 'history': conv_log}
    (out / 'convergence_log.json').write_text(json.dumps(conv, ensure_ascii=False, indent=2), encoding='utf-8')

    versions = {
        'python': platform.python_version(), 'numpy': np.__version__,
        'platform': platform.platform(), 'seed_data': 2027, 'seed_split': SEED_SPLIT,
        'lambda': LAMBDA, 'threshold_grid': THRESHOLDS,
        'data_sha256': cards['sha256'], 'n_records': len(rows),
        'n_by_split': cards['n_by_split'], 'selected_threshold': t_star,
        'val_brier': brier, 'val_logloss': logloss, 'val_auc': auc, 'val_ap': ap_score,
        'elapsed_s': round(time.time() - t0, 3),
    }
    (out / 'versions.json').write_text(json.dumps(versions, ensure_ascii=False, indent=2), encoding='utf-8')

    svg_line_plot([x['t'] for x in scan], [x['cost'] for x in scan],
                  out / 'threshold_cost.svg', '阈值 t（无量纲）', '验证集相对代价 C=2FP+10FN',
                  marker=(t_star, chosen['cost']))
    svg_reliability(bins, out / 'reliability.svg')

    lines = [
        f'data={data_path}', f'output={out}', f'numpy={np.__version__} python={platform.python_version()}',
        f'n train/val/test={len(tr)}/{len(va)}/{len(te)} ; pos={n_pos}/{int(yva.sum())}/{int(yte.sum())}',
        f'lambda={LAMBDA} iters={len(conv_log)} final|grad|={ginf:.3e}',
        f'baseline class={base_class} rate={base_rate:.4f}',
        f'selected t={t_star} val cost={chosen["cost"]:.1f}',
        f'val brier={brier:.4f} logloss={logloss:.4f} auc={auc:.4f} ap={ap_score:.4f}',
        'test:',
    ] + [f'  {s["strategy"]:<20} cost={s["cost"]:.0f} acc={s["accuracy"]:.3f} '
         f'prec={fmt(s["precision"],3)} rec={fmt(s["recall"],3)} F1={fmt(s["F1"],3)}' for s in strategies]
    (out / 'run_log.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')

    if ref is not None:
        same = (abs(ref['t'] - t_star) < 1e-12
                and np.allclose(ref['b'], b, atol=0, rtol=0)
                and np.allclose(ref['mu'], mu, atol=0, rtol=0)
                and np.allclose(ref['sd'], sd, atol=0, rtol=0))
        same_val = all(abs(a[1] - c['cost']) < 1e-9 for a, c in zip(ref['val_scan'], scan))
        changed = True  # 翻转后 test 标签必然变化，指标是否变化由下方记录
        chk = {
            'test_labels_flipped': True,
            'same_scaler': bool(np.allclose(ref['mu'], mu, atol=0, rtol=0) and np.allclose(ref['sd'], sd, atol=0, rtol=0)),
            'same_coefs': bool(np.allclose(ref['b'], b, atol=0, rtol=0)),
            'same_val_table': bool(same_val),
            'same_threshold': bool(abs(ref['t'] - t_star) < 1e-12),
            'all_unchanged': bool(same),
            'test_metrics_changed': bool(abs(ref['test_cost'] - official['cost']) > 1e-9),
            'test_cost_before': ref['test_cost'], 'test_cost_after': official['cost'],
        }
        assert same, 'perturb-test: 训练/阈值依赖了 test 标签'
        assert chk['test_metrics_changed'], 'perturb-test: 翻转 test 标签后指标未变'
        lines.append(f'perturb-test: scaler/coef/val/t unchanged={same}；'
                     f'test cost {ref["test_cost"]:.0f} -> {official["cost"]:.0f}')
        (out / 'perturb_check.json').write_text(
            json.dumps(chk, ensure_ascii=False, indent=2), encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    sys.exit(main())
