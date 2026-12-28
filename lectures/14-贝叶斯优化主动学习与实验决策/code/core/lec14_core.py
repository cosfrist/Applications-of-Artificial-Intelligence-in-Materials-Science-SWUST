# -*- coding: utf-8 -*-
"""第14讲决策核心（NumPy/float64，离线 CPU）。

数值核继承第13讲已核 `lec13_core.py`（SHA256 见 code/meta.json
`inherited_core_sha256`），本讲独立命名并保留原函数字节语义；只在文件末尾
追加 BO 选择/状态/指标函数，不改第13讲源文件。第13讲原核的严格校验、
Cholesky+jitter、latent/future 方差分离、发布/报告保护全部原样保留。

设计原则
- 只用 Cholesky + 三角求解，全程不出现显式 inv；
- 训练噪声 sigma_n 与数值 jitter 分离；latent 方差与未来观测方差分离；
- 所有输入严格校验（bool/字符串/NaN/Inf/维度/ID/角色），不以 clip 吞错；
- 小负特征值只在 tau 内裁剪并记录，超过 -tau 一律报错。
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np

Z95 = 1.959963984540054
LOG2PI = math.log(2.0 * math.pi)
_FMAX = float(np.finfo(np.float64).max)
_SQRT_FMAX = math.sqrt(_FMAX)


class DataError(ValueError):
    """输入/协议不合法（非数值崩溃）。"""


# ── 基础校验 ────────────────────────────────────────────────
def num(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float, np.floating, np.integer)):
        raise DataError(f'{name} 必须是数值，得到 {type(value).__name__}')
    v = float(value)
    if not math.isfinite(v):
        raise DataError(f'{name} 必须是有限数，得到 {value!r}')
    return v


def checked_square(value, name):
    """先核对表示范围再平方；有限但平方不可表示的值明确拒绝。

    本讲只承诺“可表示的有限数”内建模，不承诺任意大数都能算。
    """
    v = num(value, name)
    if abs(v) > _SQRT_FMAX:
        raise DataError(f'{name}={v!r} 的平方超出 float64 可表示范围；'
                        f'请改用可表示的量级')
    sq = v * v
    if not math.isfinite(sq) or sq < 0.0:
        raise DataError(f'{name}={v!r} 的平方非有限或为负')
    if sq == 0.0 and v != 0.0:
        raise DataError(f'{name}={v!r} 的平方下溢为 0；请改用可表示的量级')
    return sq


def as_X(value, name, min_rows=1):
    arr = np.asarray(value, dtype=object)
    if arr.ndim != 2:
        raise DataError(f'{name} 必须是二维 (n,d)，得到 ndim={arr.ndim}')
    if arr.shape[0] < min_rows:
        raise DataError(f'{name} 至少 {min_rows} 行，得到 {arr.shape[0]}')
    if arr.shape[1] < 1:
        raise DataError(f'{name} 至少 1 列')
    out = np.empty(arr.shape, dtype=float)
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            out[i, j] = num(arr[i, j], f'{name}[{i},{j}]')
    return out


def as_y(value, n):
    arr = np.asarray(value, dtype=object)
    if arr.ndim != 1 or arr.shape[0] != n:
        raise DataError(f'y 必须是一维长度 {n}，得到 shape={arr.shape}')
    return np.array([num(v, f'y[{i}]') for i, v in enumerate(arr)], dtype=float)


def check_ids(ids, n, roles=None):
    if len(ids) != n:
        raise DataError(f'ID 数量 {len(ids)} 与样本数 {n} 不一致')
    if len(set(ids)) != len(ids):
        raise DataError('ID 必须唯一')
    if roles is not None:
        for i, r in enumerate(roles):
            if r not in ('training_initial', 'new_observation', 'diagnostic_grid'):
                raise DataError(f'未知角色 {r!r}（第 {i} 行）')


def check_duplicates(X, sigma_n):
    """按完整输入向量判重；零噪声下任何重复位置一律拒绝（不论 y）。"""
    if sigma_n == 0.0 and np.unique(X, axis=0).shape[0] != X.shape[0]:
        raise DataError('sigma_n=0 时重复输入一律拒绝（按完整输入向量判重）')


def _finite(a, name):
    arr = np.asarray(a)
    if not np.all(np.isfinite(arr)):
        raise DataError(f'{name} 含非有限值（NaN/Inf）')
    return arr


# ── 核函数 ──────────────────────────────────────────────────
def _pairwise(X1, X2):
    if X1.shape[1] != X2.shape[1]:
        raise DataError('X 与 X* 维度不一致')
    with np.errstate(over='ignore', invalid='ignore'):
        d = X1[:, None, :] - X2[None, :, :]
        r2 = (d ** 2).sum(axis=2)
    if not np.all(np.isfinite(d)):
        raise DataError('输入差出现非有限值（可能溢出）')
    if not np.all(np.isfinite(r2)):
        raise DataError('距离平方溢出')
    return np.sqrt(r2)


def kernel_matrix(X1, X2, sigma_f, length_scale, kernel='rbf'):
    # 先对原值做符号检查，再平方：否则 -1 平方后变成 1 会被误接受。
    sigma_f = num(sigma_f, 'sigma_f')
    length_scale = num(length_scale, 'length_scale')
    if sigma_f <= 0:
        raise DataError('sigma_f 必须 > 0')
    if length_scale <= 0:
        raise DataError('length_scale 必须 > 0')
    sf2 = checked_square(sigma_f, 'sigma_f')
    ls2 = checked_square(length_scale, 'length_scale')
    r = _pairwise(X1, X2)
    if kernel == 'rbf':
        K = sf2 * np.exp(-(r ** 2) / (2.0 * ls2))
    elif kernel == 'matern32':
        a = math.sqrt(3.0) * r / length_scale
        if not np.all(np.isfinite(a)):
            raise DataError('Matérn 缩放距离溢出')
        K = sf2 * (1.0 + a) * np.exp(-a)
    else:
        raise DataError(f'未知 kernel: {kernel!r}')
    return _finite(K, '核矩阵')


def _symmetrize(K, tau, name):
    asym = np.max(np.abs(K - K.T)) if K.size else 0.0
    if asym > tau:
        raise DataError(f'{name} 不对称，最大残差 {asym:.3e} > tau={tau:.1e}')
    return (K + K.T) / 2.0, float(asym)


def _check_variance(v, tau, name, log):
    vmin = float(np.min(v)) if v.size else 0.0
    if vmin < -tau:
        raise DataError(f'{name} 出现负值 {vmin:.6e} < -tau={-tau:.1e}')
    bad = v < 0
    if np.any(bad):
        log.append({'object': name, 'clipped': int(bad.sum()), 'min': vmin, 'tau': tau})
        v = np.where(bad, 0.0, v)
    return v, vmin


# ── Cholesky + jitter（只做训练稳定化） ─────────────────────
def cholesky_stable(C, sigma_f, tau, jitter_scales=(1e-12, 1e-10, 1e-8), log=None):
    log = log if log is not None else []
    _finite(C, 'C')
    attempts = []
    sigma_f = num(sigma_f, 'sigma_f')
    if sigma_f <= 0:
        raise DataError('sigma_f 必须 > 0')
    base = checked_square(sigma_f, 'sigma_f')
    tau = num(tau, 'tau')
    if not 0.0 < tau <= 1e-10 * max(1.0, base):
        raise DataError('tau 必须为正且不超过冻结容差上限 1e-10·max(1,σ_f²)')
    if isinstance(jitter_scales, (str, bytes)) or not isinstance(jitter_scales, (tuple, list)):
        raise DataError('jitter_scales 必须是数值序列（不接受字符串）')
    if not jitter_scales:
        raise DataError('jitter_scales 不能为空')
    scales = tuple(num(v, f'jitter_scales[{i}]') for i, v in enumerate(jitter_scales))
    if any(v < 0 for v in scales):
        raise DataError('jitter_scales 必须非负有限')
    if any(scales[i] >= scales[i + 1] for i in range(len(scales) - 1)):
        raise DataError('jitter_scales 必须严格递增')
    if scales[-1] > 1e-8:
        raise DataError('jitter 超出冻结上限 1e-8')
    for scale in (0.0, *scales):
        jitter = base * scale
        if not math.isfinite(jitter):
            raise DataError('jitter 数值非有限')
        try:
            L = np.linalg.cholesky(C + jitter * np.eye(C.shape[0]))
        except np.linalg.LinAlgError as exc:
            attempts.append({'jitter': jitter, 'ok': False, 'error': str(exc)})
            continue
        if not np.all(np.isfinite(L)):
            attempts.append({'jitter': jitter, 'ok': False, 'error': 'non-finite L'})
            continue
        _finite(L, 'Cholesky 因子')
        attempts.append({'jitter': jitter, 'ok': True})
        return L, jitter, attempts
    raise DataError(f'Cholesky 在 jitter 上限内仍失败：{attempts}')


def fit_gp(X, y, mean=0.5, sigma_f=0.8, length_scale=0.2, sigma_n=0.08,
           kernel='rbf', tau=None, jitter_scales=(1e-12, 1e-10, 1e-8)):
    X = as_X(X, 'X')
    y = as_y(y, X.shape[0])
    mean = num(mean, 'mean')
    sigma_f = num(sigma_f, 'sigma_f')
    length_scale = num(length_scale, 'length_scale')
    sigma_n = num(sigma_n, 'sigma_n')
    if sigma_f <= 0:
        raise DataError('sigma_f 必须 > 0')
    if length_scale <= 0:
        raise DataError('length_scale 必须 > 0')
    if sigma_n < 0:
        raise DataError('sigma_n 必须 >= 0')
    sf2 = checked_square(sigma_f, 'sigma_f')
    checked_square(length_scale, 'length_scale')
    sn2 = checked_square(sigma_n, 'sigma_n')
    check_duplicates(X, sigma_n)
    cap = 1e-10 * max(1.0, sf2)
    tau = cap if tau is None else num(tau, 'tau')
    if not (0.0 < tau <= cap):
        raise DataError('tau 必须为正有限且不超过冻结容差上限')
    K = kernel_matrix(X, X, sigma_f, length_scale, kernel)
    K, asym = _symmetrize(K, tau, 'K(X,X)')
    C = K + sn2 * np.eye(X.shape[0])
    C, asym_c = _symmetrize(C, tau, 'C')
    clip_log = []
    L, jitter, attempts = cholesky_stable(C, sigma_f, tau, jitter_scales, clip_log)
    r = y - mean
    _finite(r, 'r')
    with np.errstate(over='ignore', invalid='ignore'):
        alpha = _cho_solve(L, r)
        lml = float(-0.5 * r @ alpha - np.log(np.diag(L)).sum() - 0.5 * len(y) * LOG2PI)
    _finite(alpha, 'alpha')
    if not math.isfinite(lml):
        raise DataError('边际似然非有限（可能上溢）')
    return {'X': X, 'y': y, 'mean': mean, 'sigma_f': sigma_f,
            'length_scale': length_scale, 'sigma_n': sigma_n, 'kernel': kernel,
            'K': K, 'C': C, 'L': L, 'alpha': alpha, 'r': r, 'jitter': jitter,
            'jitter_attempts': attempts, 'tau': tau, 'asym': max(asym, asym_c),
            'clip_log': clip_log, 'lml': lml}


def _cho_solve(L, b):
    z = np.linalg.solve(L, b)
    return np.linalg.solve(L.T, z)


def predict(fit, Xstar, add_noise=True):
    Xs = as_X(Xstar, 'X*')
    if Xs.shape[1] != fit['X'].shape[1]:
        raise DataError('X* 与训练 X 维度不一致')
    Ks = kernel_matrix(fit['X'], Xs, fit['sigma_f'], fit['length_scale'], fit['kernel'])
    Kss = kernel_matrix(Xs, Xs, fit['sigma_f'], fit['length_scale'], fit['kernel'])
    _finite(Ks, 'K(X,X*)'); _finite(Kss, 'K(X*,X*)')
    Kss, _ = _symmetrize(Kss, fit['tau'], 'K(X*,X*)')
    V = np.linalg.solve(fit['L'], Ks)
    mu = fit['mean'] + Ks.T @ fit['alpha']
    _finite(mu, 'mu*')
    Vf = Kss - V.T @ V
    Vf, _ = _symmetrize(Vf, fit['tau'], 'V_f')
    # 只有对角元是方差；先逐点检查并只裁剪对角小负值
    diag, vmin = _check_variance(np.diag(Vf), fit['tau'], 'V_f diag', fit['clip_log'])
    Vf = Vf.copy()
    np.fill_diagonal(Vf, diag)
    eig_min = float(np.linalg.eigvalsh(Vf).min())
    if eig_min < -fit['tau']:
        raise DataError(f'V_f 最小特征值 {eig_min:.6e} < -tau={-fit["tau"]:.1e}')
    var_f = np.clip(diag, 0.0, None)
    out = {'mu': mu, 'Vf': Vf, 'var_f': var_f, 'Kss': Kss, 'vmin': vmin}
    if add_noise:
        out['var_y'] = var_f + checked_square(fit['sigma_n'], 'sigma_n')
    return out


def lml_terms(fit):
    fit_term = -0.5 * float(fit['r'] @ fit['alpha'])
    logdet = float(np.log(np.diag(fit['L'])).sum())
    const = -0.5 * len(fit['y']) * LOG2PI
    for v in (fit_term, logdet, const):
        if not math.isfinite(v):
            raise DataError('LML 项非有限')
    return {'fit': fit_term, 'logdet': -logdet, 'logdet_raw': logdet,
            'const': const, 'total': fit_term - logdet + const}


def conjugate_update(prior_mean, prior_var, obs_mean_var_pairs):
    """按精度相加做串行更新，返回每步均值/方差。"""
    m = num(prior_mean, 'prior_mean')
    v = num(prior_var, 'prior_var')
    if v <= 0:
        raise DataError('prior variance 必须 > 0')
    steps = [{'mean': m, 'variance': v, 'std': math.sqrt(v), 'precision': 1.0 / v}]
    for i, (y, r) in enumerate(obs_mean_var_pairs, 1):
        y = num(y, f'y{i}')
        r = num(r, f'obs_var{i}')
        if r <= 0:
            raise DataError('观测方差必须 > 0')
        prec = 1.0 / v + 1.0 / r
        v_new = 1.0 / prec
        m_new = v_new * (m / v + y / r)
        m, v = m_new, v_new
        steps.append({'step': i, 'y': y, 'mean': m, 'variance': v,
                      'std': math.sqrt(v), 'precision': prec})
    return steps


def normal_pdf(x, mean, var):
    var = num(var, 'var')
    if var <= 0:
        raise DataError('variance 必须 > 0')
    return math.exp(-0.5 * (x - mean) ** 2 / var) / math.sqrt(2 * math.pi * var)


def coverage_row(name, mu, lo, hi, truth):
    mu = np.asarray(mu, float)
    lo = np.asarray(lo, float)
    hi = np.asarray(hi, float)
    t = np.asarray(truth, float)
    for a, nm in ((mu, 'mu'), (lo, 'lo'), (hi, 'hi'), (t, 'truth')):
        if a.ndim != 1:
            raise DataError(f'coverage {nm} 必须是一维')
        if a.size == 0:
            raise DataError('coverage 输入不能为空')
        if not np.all(np.isfinite(a)):
            raise DataError(f'coverage {nm} 含非有限值')
    if not (len(mu) == len(lo) == len(hi) == len(t)):
        raise DataError('coverage 长度不一致')
    if np.any(lo > hi):
        raise DataError('coverage 下界大于上界')
    covered = (t >= lo) & (t <= hi)
    err = mu - t
    return {'scheme': name, 'n': int(len(t)), 'covered': int(covered.sum()),
            'coverage': float(covered.mean()), 'mean_width': float(np.mean(hi - lo)),
            'mae': float(np.mean(np.abs(err))), 'rmse': float(np.sqrt(np.mean(err ** 2)))}


def gp_samples(mean, Xgrid, K, seed, count=3, tau=1e-10, label=''):
    K, asym = _symmetrize(np.asarray(K, float), tau, f'{label}K')
    vals, vecs = np.linalg.eigh(K)
    vmin = float(vals.min()) if vals.size else 0.0
    if vmin < -tau:
        raise DataError(f'{label} 协方差最小特征值 {vmin:.6e} < -tau')
    neg = vals < 0
    n_neg = int(neg.sum())
    vals = np.where(neg, 0.0, vals)
    A = vecs * np.sqrt(vals)
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((len(mean), count))
    samples = np.asarray(mean, float)[:, None] + A @ z
    if not np.all(np.isfinite(samples)):
        raise DataError('GP 采样出现非有限值')
    return samples, {'min_eig': vmin, 'clipped': n_neg, 'asym': asym}


# ── 输出 ────────────────────────────────────────────────────
def jsonable(obj):
    if isinstance(obj, dict):
        return {k: jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        if not math.isfinite(v):
            raise DataError('拒绝写出非有限数')
        return v
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise DataError('拒绝写出非有限数')
        return obj
    if isinstance(obj, np.ndarray):
        return jsonable(obj.tolist())
    return obj


def write_json(path, obj):
    path = Path(path)
    path.write_text(json.dumps(jsonable(obj), ensure_ascii=False, indent=1, allow_nan=False),
                    encoding='utf-8')


def write_csv(path, rows, fields):
    path = Path(path)
    with path.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, '') for k in fields})


def safe_print(*args, sep=' ', end='\n', file=None):
    """按控制台真实编码输出；不可编码字符替换而不抛 UnicodeEncodeError。

    CSV/SVG/JSON 仍用 UTF-8 原符号；这里只保护终端提示与错误信息。
    """
    import sys
    stream = file if file is not None else sys.stdout
    text = sep.join(str(a) for a in args) + end
    enc = getattr(stream, 'encoding', None) or 'utf-8'
    try:
        stream.write(text)
    except UnicodeEncodeError:
        stream.write(text.encode(enc, 'replace').decode(enc, 'replace'))
    try:
        stream.flush()
    except Exception:
        pass


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _join(path, key):
    return f'{path}.{key}' if path else key


def _req(d, key, path):
    name = _join(path, key)
    if not isinstance(d, dict):
        raise DataError(f'协议 {name} 的父级必须是对象，得到 {type(d).__name__}')
    if key not in d:
        raise DataError(f'协议缺字段 {name}')
    return d[key]


def _pnum(d, key, path, minimum=None, positive=False):
    v = num(_req(d, key, path), f'{path}.{key}')
    if positive and v <= 0:
        raise DataError(f'协议 {path}.{key} 必须 > 0')
    if minimum is not None and v < minimum:
        raise DataError(f'协议 {path}.{key} 必须 >= {minimum}')
    return v


def _pint(d, key, path, minimum=None, positive=False):
    v = _pnum(d, key, path, minimum=minimum, positive=positive)
    if abs(v - round(v)) > 0:
        raise DataError(f'协议 {path}.{key} 必须是整数')
    return int(round(v))


def _obj(d, key, path):
    """必需子对象：不是 dict 时给 DataError，而不是 `in`/下标裸 TypeError。"""
    v = _req(d, key, path)
    if not isinstance(v, dict):
        raise DataError(f'协议 {_join(path, key)} 必须是对象，得到 {type(v).__name__}')
    return v


def _arr(d, key, path, n=None):
    v = _req(d, key, path)
    name = _join(path, key)
    if not isinstance(v, list):
        raise DataError(f'协议 {name} 必须是数组，得到 {type(v).__name__}')
    if n is not None and len(v) != n:
        raise DataError(f'协议 {name} 必须是 {n} 项，得到 {len(v)}')
    return v


def _pin(d, key, path, expected, why=''):
    """冻结主例字段：类型严格 + 值必须等于执行时的真实约定。

    lec14-bo-v1 只对本讲冻结主例负责；实现里写死或加载器另行核对的值，
    协议声明必须与之一致，否则就是“声明 A、执行 B”。
    """
    v = _req(d, key, path)
    name = _join(path, key)
    if isinstance(expected, bool):
        if not isinstance(v, bool):
            raise DataError(f'协议 {name} 必须是布尔值，得到 {type(v).__name__}')
    elif isinstance(expected, str):
        if not isinstance(v, str):
            raise DataError(f'协议 {name} 必须是字符串，得到 {type(v).__name__}')
    else:
        v = num(v, name)
    if v != expected:
        raise DataError(f'协议 {name}={v!r} 与本讲冻结主例 {expected!r} 不一致'
                        + (f'（{why}）' if why else ''))
    return v


def validate_protocol(proto):
    """嵌套结构/类型/冻结版本语义；任何坏协议在运行前给可读 DataError。

    只覆盖 lec14-bo-v1 这一份冻结主例：字段被实现忽略、或加载器另行核死值时，
    这里直接拒绝不兼容声明，避免“协议写 0.01、程序按 1e-12 跑”。
    """
    if not isinstance(proto, dict):
        raise DataError('协议顶层必须是 JSON 对象')
    for k in ('protocol_version', 'gp', 'acquisition', 'budget', 'candidates',
              'initial_designs', 'strategies', 'tuning', 'service', 'oracle', 'pareto'):
        if k not in proto:
            raise DataError(f'协议缺字段 {k}')
    _pin(proto, 'protocol_version', '', 'lec14-bo-v1', '版本决定下面全部固定语义')

    gp = _obj(proto, 'gp', '')
    _pin(gp, 'mean', 'gp', 0.5)
    _pin(gp, 'sigma_f', 'gp', 0.8)
    _pin(gp, 'length_scale', 'gp', 0.2)
    _pin(gp, 'sigma_n', 'gp', 0.08)
    _pin(gp, 'kernel', 'gp', 'rbf', '本讲只实现 RBF')

    acq = _obj(proto, 'acquisition', '')
    _pin(acq, 'kappa', 'acquisition', 2.0)
    _pin(acq, 'ei_xi', 'acquisition', 0.01)
    _pin(acq, 'tie_abs_tol', 'acquisition', 1e-12, '平局容差写死在选择规则里')
    zs = _obj(acq, 'zero_sigma', 'acquisition')
    _pin(zs, 'threshold', 'acquisition.zero_sigma', 1e-12,
         '实现按固定常量 1e-12 走确定性分支，不接受其它阈值')

    budget = _obj(proto, 'budget', '')
    _pin(budget, 'requests_per_strategy', 'budget', 12)
    _pin(budget, 'initial_requests', 'budget', 3)
    _pin(budget, 'adaptive_requests', 'budget', 9)
    _pin(budget, 'unit_cost', 'budget', 1, '候选成本固定 1，请求服务按 1 计费')
    _pin(budget, 'total_budget', 'budget', 12)
    _pin(budget, 'pending_holds_budget', 'budget', True)
    _pin(budget, 'failure_charged', 'budget', True)
    _pin(budget, 'failure_trains', 'budget', False)
    _pin(budget, 'auto_retry', 'budget', False)

    cand = _obj(proto, 'candidates', '')
    _pin(cand, 'n', 'candidates', 41)
    _pin(cand, 'n_feasible', 'candidates', 33)
    feas = _arr(cand, 'feasible_ids', 'candidates')
    want = [f'C{i:03d}' for i in range(4, 37)]
    if feas != want:
        first = next((i for i, (a, b) in enumerate(zip(feas, want)) if a != b), None)
        where = f'首个不符位置 {first}: {feas[first]!r}≠{want[first]!r}' if first is not None else f'长度 {len(feas)}'
        raise DataError(f'协议 candidates.feasible_ids 必须严格等于唯一有序 C004—C036（{where}）')

    init = _arr(proto, 'initial_designs', '', 5)
    frozen_ids = {1: ['C004', 'C020', 'C036'], 2: ['C006', 'C018', 'C032'],
                  3: ['C008', 'C022', 'C034'], 4: ['C010', 'C024', 'C030'],
                  5: ['C011', 'C026', 'C035']}
    for i, d in enumerate(init, 1):
        if not isinstance(d, dict):
            raise DataError(f'协议 initial_designs[{i - 1}] 必须是对象，得到 {type(d).__name__}')
        _pin(d, 'group', 'initial_designs', i)
        ids = _arr(d, 'ids', 'initial_designs', 3)
        for cid in ids:
            validate_candidate_id(cid)
        if ids != frozen_ids[i]:
            raise DataError(f'协议第 {i} 组初始点必须为 {frozen_ids[i]}，得到 {ids}')
        if len(set(ids)) != 3:
            raise DataError(f'协议第 {i} 组初始点必须互不重复')
        if any(cid not in feas for cid in ids):
            raise DataError(f'协议第 {i} 组初始点必须在 feasible_ids 内')
        _pin(d, 'random_seed', 'initial_designs', 20261400 + i)

    _arr(proto, 'strategies', '')
    if proto['strategies'] != ['ucb', 'ei', 'pi', 'random']:
        raise DataError(f'协议 strategies 必须严格为 ucb/ei/pi/random，得到 {proto["strategies"]!r}')

    svc = _obj(proto, 'service', '')
    fails = _arr(svc, 'predeclared_failure_ids', 'service')
    if fails != ['C012']:
        raise DataError(f'协议 service.predeclared_failure_ids 必须严格为 [C012]，得到 {fails!r}')
    fixtures = _arr(svc, 'fixture_ids', 'service', 2)
    if fixtures != ['C012', 'C028']:
        raise DataError(f'协议 service.fixture_ids 必须严格为 [C012, C028]，得到 {fixtures!r}')
    delays = _obj(svc, 'delay_ticks', 'service')
    if delays != {'C028': 2, 'default': 1}:
        raise DataError(f'协议 service.delay_ticks 必须严格为 {{C028: 2, default: 1}}，得到 {delays!r}')
    _pin(svc, 'tick_rule', 'service',
         'request_tick=t 记 pending 并扣费；available_tick=t+delay 才记录标签/失败；'
         '串行等待，下一 request_tick=available_tick+1')

    orc = _obj(proto, 'oracle', '')
    _pin(orc, 'noise_std', 'oracle', 0.08, '加载器按 0.08 复算 y=f+0.08eps')
    _pin(orc, 'noise_seed', 'oracle', 202614, '加载器按该种子逐项核对 eps 序列')
    _pin(orc, 'single_realization', 'oracle', True)

    tun = _obj(proto, 'tuning', '')
    _pin(tun, 'n_rows', 'tuning', 60)
    _pin(tun, 'groups', 'tuning', 20)
    _pin(tun, 'rows_per_group', 'tuning', 3)
    _pin(tun, 'dev_rows', 'tuning', 48)
    _pin(tun, 'test_rows', 'tuning', 12)
    _pin(tun, 'folds', 'tuning', 4)
    _pin(tun, 'fits_cv', 'tuning', 24)
    _pin(tun, 'fits_final_refit', 'tuning', 1)
    _pin(tun, 'fits_total', 'tuning', 25)
    _pin(tun, 'noise_seed', 'tuning', 20261499)
    _pin(tun, 'tie_abs_tol', 'tuning', 1e-12)
    lambdas = _arr(tun, 'lambdas', 'tuning', 6)
    vals = []
    for i, v in enumerate(lambdas):
        vals.append(num(v, f'tuning.lambdas[{i}]'))
    if vals != [0.0, 0.001, 0.01, 0.1, 1.0, 10.0]:
        raise DataError(f'协议 tuning.lambdas 顺序/值不符合冻结主例：{vals}')

    par = _obj(proto, 'pareto', '')
    pts = _arr(par, 'points', 'pareto', 6)
    frozen_pts = [['P1', 500, 2], ['P2', 600, 3], ['P3', 550, 4],
                  ['P4', 650, 5], ['P5', 600, 3], ['P6', 700, 7]]
    if pts != frozen_pts:
        raise DataError(f'协议 pareto.points 必须严格为冻结 6 点 P1—P6，得到 {pts!r}')
    _pin(par, 'tolerance', 'pareto', 0.0)
    _arr(par, 'front_expected', 'pareto', 4)
    if par['front_expected'] != ['P1', 'P2', 'P4', 'P5']:
        raise DataError('协议 pareto.front_expected 必须为 P1/P2/P4/P5（P2、P5 重复向量都保留）')
    return proto


def load_protocol(path):
    path = Path(path)
    try:
        text = path.read_text(encoding='utf-8')
    except FileNotFoundError as exc:
        raise DataError(f'找不到协议文件：{path}') from exc
    except OSError as exc:
        raise OSError(f'读取协议失败：{path}：{exc}') from exc
    try:
        proto = json.loads(text)
    except json.JSONDecodeError as exc:
        raise DataError(f'协议 JSON 解析失败：{path.name} 第 {exc.lineno} 行 {exc.msg}') from exc
    return validate_protocol(proto)


def load_meta(path):
    meta = json.loads(Path(path).read_text(encoding='utf-8'))
    for k in ('task_sha256', 'task_bytes', 'task_path_original'):
        if k not in meta:
            raise DataError(f'meta.json 缺字段 {k}')
    return meta


def read_rows(path):
    with Path(path).open(encoding='utf-8') as f:
        return list(csv.DictReader(f))


def require_new_dir(target, protected):
    """输出必须是全新目录，且不与源码/数据/协议互为祖先或后代。"""
    t = Path(target).resolve()
    if t.exists():
        raise DataError(f'输出目录已存在，拒绝覆盖：{t}')
    for p in protected:
        q = Path(p).resolve()
        if t == q or t in q.parents or q in t.parents:
            raise DataError(f'输出目录与受保护路径相交：{t} vs {q}')
    return t


def _cleanup_stage(path, tries=20):
    """同步盘/杀软可能短暂锁住暂存目录；有界重试后仍失败才放弃。"""
    path = Path(path)
    for _ in range(tries):
        if not path.exists():
            return True
        shutil.rmtree(path, ignore_errors=True)
        if not path.exists():
            return True
        time.sleep(0.2)
    return not path.exists()


def publish_dir(target, builder):
    """先私有暂存，成功后一次原子 rename 发布；失败只清自己的暂存。

    同步盘/杀软会短暂锁住新建目录，rename 可能 WinError 5；只做有界重试，
    不再退化为 copytree——非原子复制既会暴露半成品，也可能删除竞争者的成果。
    有界重试仍失败时清掉自己的暂存并以 OSError 交给入口报 exit 3。
    """
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f'.{target.name}.stage-', dir=str(target.parent)))
    last = None
    try:
        builder(stage)
        if target.exists():
            raise DataError(f'目标已存在（可能被并发发布）：{target}')
        for attempt in range(20):
            try:
                os.rename(stage, target)
                return target
            except FileExistsError as exc:
                raise DataError(f'目标已存在（可能被并发发布）：{target}') from exc
            except OSError as exc:
                last = exc
                if target.exists():
                    raise DataError(f'目标已存在（可能被并发发布）：{target}') from exc
                time.sleep(0.2)
        raise OSError(f'无法原子发布到 {target}（可能有权限/占用）：{last}')
    finally:
        _cleanup_stage(stage)


def require_report_path(target, protected_dirs, protected_files=()):
    """报告路径不得覆盖已有文件，也不得落入源码/数据/成功输出等受保护目录。"""
    t = Path(target).resolve()
    if t.exists():
        raise DataError(f'报告已存在，拒绝覆盖：{t}')
    for p in protected_files:
        if t == Path(p).resolve():
            raise DataError(f'报告路径与受保护文件相同：{t}')
    for d in protected_dirs:
        q = Path(d).resolve()
        if t == q or q in t.parents:
            raise DataError(f'报告路径位于受保护目录内：{t}（{q}）')
    return t


def publish_file(target, text):
    """报告/单文件发布：暂存 + 硬链接，不覆盖已有文件，失败只清自己的暂存。"""
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f'.{target.name}.stage-', dir=str(target.parent)))
    try:
        tmp = stage / 'payload.txt'
        tmp.write_text(text, encoding='utf-8')
        try:
            os.link(tmp, target)
        except FileExistsError as exc:
            raise DataError(f'报告已存在，拒绝覆盖：{target}') from exc
        except OSError as exc:
            raise OSError(f'无法发布报告 {target}：{exc}') from exc
        return target
    finally:
        _cleanup_stage(stage)


# ══════════════════════════════════════════════════════════════
# 第14讲追加：采集函数、选择、Pareto 与状态（不修改上面第13讲数值核）
# ══════════════════════════════════════════════════════════════
SIGMA_ZERO = 1e-12
TIE_TOL = 1e-12
INV_SQRT2 = 1.0 / math.sqrt(2.0)


def normal_cdf(z):
    """标准正态 CDF，负尾用 erfc 避免 1+erf 抵消。"""
    z = num(z, 'z')
    return 0.5 * math.erfc(-z * INV_SQRT2)


def standard_normal_pdf(z):
    z = num(z, 'z')
    return math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)


def _one_d(name, value, n):
    arr = np.asarray(value, dtype=float)
    if arr.ndim != 1:
        raise DataError(f'{name} 必须是一维')
    if arr.size != n:
        raise DataError(f'{name} 长度 {arr.size} 与候选数 {n} 不一致')
    if not np.all(np.isfinite(arr)):
        raise DataError(f'{name} 含非有限值')
    return arr


def _strict_1d(name, value, n, allow_empty=False):
    """逐元素严格数值：bool/字符串/NaN/Inf 一律 DataError，不用 dtype=float 强转。"""
    arr = np.asarray(value, dtype=object)
    if arr.ndim != 1:
        raise DataError(f'{name} 必须是一维')
    if arr.size != n:
        raise DataError(f'{name} 长度 {arr.size} 与候选数 {n} 不一致')
    if arr.size == 0 and not allow_empty:
        raise DataError(f'{name} 不能为空')
    out = np.empty(arr.size, dtype=float)
    for i, v in enumerate(arr):
        out[i] = num(v, f'{name}[{i}]')
    return out


def acquisition_scores(mu, sigma, b, kappa=2.0, xi=0.01, tag=''):
    """返回 UCB/LCB/EI/PI 与中间量 h/Delta，所有分支显式、有限性必查。

    EI/PI 按任务书 plug-in 定义：h=b+xi，Delta=mu-h；
    sigma<=1e-12 走确定性分支（EI=max(Delta,0)、PI=1[Delta>0]、UCB=mu）；
    sigma>1e-12 且 Delta=0 时 PI=Phi(0)=0.5，不能写成 0。
    """
    arr = np.asarray(mu, dtype=object)
    if arr.ndim != 1 or arr.size == 0:
        raise DataError(f'{tag} mu 必须是非空一维')
    n = arr.size
    mu = _strict_1d(f'{tag} mu', mu, n)
    sigma = _strict_1d(f'{tag} sigma', sigma, n)
    if np.any(sigma < 0):
        raise DataError(f'{tag} sigma 不能为负')
    b = num(b, f'{tag} incumbent b')
    kappa = num(kappa, f'{tag} kappa')
    xi = num(xi, f'{tag} xi')
    if kappa < 0:
        raise DataError(f'{tag} kappa 必须 >= 0')
    if xi < 0:
        raise DataError(f'{tag} xi 必须 >= 0')
    h = b + xi
    if not math.isfinite(h):
        raise DataError(f'{tag} h=b+xi 非有限（b={b!r}, xi={xi!r}）')
    with np.errstate(over='ignore', invalid='ignore'):
        delta = mu - h
    if not np.all(np.isfinite(delta)):
        raise DataError(f'{tag} Delta=mu-h 含非有限值（可能溢出）')
    ucb = np.empty(n)
    lcb = np.empty(n)
    ei = np.empty(n)
    pi = np.empty(n)
    zvals = [None] * n
    zero = sigma <= SIGMA_ZERO
    for i in range(n):
        if zero[i]:
            ucb[i] = mu[i]
            lcb[i] = mu[i]
            ei[i] = max(delta[i], 0.0)
            pi[i] = 1.0 if delta[i] > 0.0 else 0.0
        else:
            z = delta[i] / sigma[i]
            if not math.isfinite(z):
                raise DataError(f'{tag} z=Delta/sigma 非有限（第 {i} 项）')
            zvals[i] = float(z)
            with np.errstate(over='ignore', invalid='ignore'):
                ucb[i] = mu[i] + kappa * sigma[i]
                lcb[i] = mu[i] - kappa * sigma[i]
                ei[i] = (delta[i] * normal_cdf(z)
                         + sigma[i] * standard_normal_pdf(z))
            pi[i] = normal_cdf(z)
            if not math.isfinite(ei[i]) or not math.isfinite(pi[i]):
                raise DataError(f'{tag} 第 {i} 个候选采集值非有限')
            if ei[i] < 0.0:
                if ei[i] < -1e-9:
                    raise DataError(f'{tag} EI 出现显著负值 {ei[i]:.3e}')
                ei[i] = 0.0
        if not math.isfinite(ucb[i]) or not math.isfinite(lcb[i]):
            raise DataError(f'{tag} 第 {i} 个候选 UCB/LCB 非有限（可能溢出）')
    for name, arr2 in (('UCB', ucb), ('LCB', lcb), ('EI', ei), ('PI', pi)):
        if not np.all(np.isfinite(arr2)):
            raise DataError(f'{tag} {name} 含非有限值')
    return {'ucb': ucb, 'lcb': lcb, 'ei': ei, 'pi': pi,
            'h': h, 'delta': delta, 'z': zvals, 'zero_sigma': zero}


def select_max(scores, ids, tol=TIE_TOL):
    """最大分数；绝对容差内取字典序最小 ID。返回 (index, best, tied_ids)。"""
    if not isinstance(ids, (list, tuple)) or len(ids) == 0:
        raise DataError('select_max 需要非空 ID 序列')
    for cid in ids:
        if not isinstance(cid, str) or not cid:
            raise DataError(f'select_max ID 非法：{cid!r}')
    if len(set(ids)) != len(ids):
        raise DataError('select_max ID 重复')
    arr = np.asarray(scores, dtype=object)
    if arr.ndim != 1 or arr.size == 0:
        raise DataError('select_max 需要非空一维分数')
    if arr.size != len(ids):
        raise DataError('select_max ID 数与分数不一致')
    vals = _strict_1d('select_max scores', scores, len(ids))
    t = num(tol, 'tol')
    if t < 0:
        raise DataError('select_max tol 必须非负')
    best = float(np.max(vals))
    idx = [i for i, v in enumerate(vals) if best - float(v) <= t]
    tied = sorted(ids[i] for i in idx)
    pick = tied[0]
    return ids.index(pick), best, tied


def validate_candidate_id(cid, pattern_ids=None):
    if not isinstance(cid, str) or len(cid) != 4 or cid[0] != 'C' or not cid[1:].isdigit():
        raise DataError(f'候选 ID 非法：{cid!r}')
    if pattern_ids is not None and cid not in pattern_ids:
        raise DataError(f'候选 ID 不在候选池：{cid}')
    return cid


def dominates(a, b, tol=0.0):
    """a 支配 b：两目标均不差且至少一项严格（max strength, min cost）。"""
    tol = num(tol, 'tol')
    sa, ca = num(a[1], 'strength_a'), num(a[2], 'cost_a')
    sb, cb = num(b[1], 'strength_b'), num(b[2], 'cost_b')
    return (sa >= sb - tol) and (ca <= cb + tol) and ((sa > sb + tol) or (ca < cb - tol))


def pareto_front(points, max_cost=5.0, tol=0.0):
    """先排硬约束再非支配；重复目标向量保留（不同 ID 互不支配）。"""
    if not isinstance(points, (list, tuple)) or not points:
        raise DataError('Pareto 点必须是非空序列')
    max_cost = num(max_cost, 'max_cost')
    t = num(tol, 'tol')
    if t < 0:
        raise DataError('Pareto tol 必须非负')
    seen = set()
    clean = []
    for p in points:
        if not isinstance(p, (list, tuple)) or len(p) < 3:
            raise DataError(f'Pareto 点结构非法：{p!r}')
        pid = p[0]
        if not isinstance(pid, str) or not pid:
            raise DataError(f'Pareto ID 非法：{pid!r}')
        if pid in seen:
            raise DataError(f'Pareto ID 重复：{pid}')
        seen.add(pid)
        s = num(p[1], f'{pid}.strength')
        c = num(p[2], f'{pid}.cost')
        clean.append([pid, s, c])
    feasible = [q for q in clean if q[2] <= max_cost]
    front = []
    for q in feasible:
        if not any(dominates(o, q, t) for o in feasible if o[0] != q[0]):
            front.append(q)
    return front


def simple_regret(pool_y, best_observed):
    pool_y = np.asarray(pool_y, dtype=float)
    if pool_y.size == 0 or not np.all(np.isfinite(pool_y)):
        raise DataError('regret 池必须非空且有限')
    if best_observed is None:
        return None
    best_observed = num(best_observed, 'best_observed')
    return float(np.max(pool_y) - best_observed)


def best_so_far(ys):
    """按请求顺序给出 best-so-far；None 表示尚无 available 标签。"""
    out = []
    cur = None
    for y in ys:
        if y is not None:
            y = num(y, 'y')
            cur = y if cur is None else max(cur, y)
        out.append(cur)
    return out

