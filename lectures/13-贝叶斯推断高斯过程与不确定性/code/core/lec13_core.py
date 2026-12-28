# -*- coding: utf-8 -*-
"""第13讲 GP 教学核心（NumPy/float64，离线 CPU）。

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
    if not isinstance(proto, dict):
        raise DataError('协议顶层必须是 JSON 对象')
    for k in ('protocol_version', 'gp', 'sensitivity', 'numeric', 'data'):
        if k not in proto:
            raise DataError(f'协议缺字段 {k}')
    return proto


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
