# -*- coding: utf-8 -*-
"""第15讲 PINN 教学核心：2—16—1 tanh 网络、手工解析坐标导数/参数梯度、Adam、诊断。

本文件不依赖 torch/autograd；所有导数由链式法则手工推导（见 docstring 内公式），
check.py 另用中心差分独立对照，不把有限差分冒称自动微分。

网络：v(ξ,τ)=c+Σ_j a_j tanh(wx_j ξ + wt_j τ + b_j)，65 个参数，顺序
      theta = [wx(16), wt(16), a(16), b(16), c]。
无量纲热方程：v_τ − Fo v_ξξ = 0，Fo=0.1；R = v_τ − Fo v_ξξ。
"""
from __future__ import annotations

import csv
import json
import math
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

# ── 冻结常量（与 protocol.json 声明逐项核对） ─────────────────
L_M = 0.001
T_END_S = 1.0
T_REF_K = 293.15
DELTA_T_K = 20.0
ALPHA_M2_S = 1e-07
T0_S = 1.0
FO = 0.1
V_SCALE = 20.0
RES_SCALE = 20.0
SEED = 20261515
N_HIDDEN = 16
N_PARAMS = 65
LR = 0.003
BETA1 = 0.9
BETA2 = 0.999
EPS = 1e-08
UPDATES = 5000
LOG_COUNT = 51
ARCH = [2, 16, 1]
SCHEMES = [('residual_only', (1.0, 0.0, 0.0)),
           ('balanced', (1.0, 10.0, 10.0)),
           ('physics_heavy', (100.0, 1.0, 1.0))]
N_TRAIN = {'interior': 144, 'ic': 21, 'bc': 42}
N_DIAG = {'interior': 861, 'ic': 41, 'bc': 42}

# 冻结规则原文（协议必须逐字一致，避免“协议写 A、实际跑 B”）
RULES = {
    'training.interior': 'xi=i/13, tau=j/13, i,j=1..12',
    'training.ic': 'xi=i/20, tau=0, i=0..20',
    'training.bc': 'xi in {0,1}, tau=j/20, j=0..20',
    'diagnostics.interior': 'xi=(i+0.5)/41, tau=(j+0.5)/21, i=0..40, j=0..20',
    'diagnostics.ic': 'xi=i/43, tau=0, i=1..41',
    'diagnostics.bc': 'xi in {0,1}, tau=j/23, j=1..21',
}
LOSS_RULES = {
    'Lf': 'mean(R^2) over 144 interior points',
    'Lic': 'mean((v-sin(pi*xi))^2) over 21 IC points',
    'Lbc': 'mean(v^2) over 42 left+right BC points (pooled mean)',
    'total': 'lf*Lf + lic*Lic + lbc*Lbc',
}
FORMULA = 'v = c + sum_j a_j*tanh(wx_j*xi + wt_j*tau + b_j)'
V_EXACT = 'sin(pi*xi)*exp(-0.1*pi^2*tau)'
PDE_DIMLESS = 'v_tau - 0.1*v_xixi = 0'
LOG_STEPS = '0,100,200,...,5000'
LOG_STATE = "after that step's update; step 0 is the initial state"


class DataError(ValueError):
    pass


def safe_print(*args, sep=' ', end='\n', file=None):
    """GBK 控制台遇到不可编码字符时退回 ASCII 转义，不因打印失败丢主结果。"""
    text = sep.join(str(a) for a in args)
    if file is None:
        file = os.sys.stdout
    try:
        print(text, end=end, file=file)
    except UnicodeEncodeError:
        enc = getattr(file, 'encoding', None) or 'ascii'
        print(text.encode(enc, 'backslashreplace').decode(enc), end=end, file=file)


def sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def jsonable(o):
    """bool 先于 int 判断：Python bool 是 int 子类，否则会被写成 0/1。"""
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (np.floating, float)):
        v = float(o)
        if not math.isfinite(v):
            raise DataError(f'非有限数值不能写入 JSON：{v!r}')
        return v
    if isinstance(o, (np.integer, int)):
        return int(o)
    return o


def write_json(path, obj):
    Path(path).write_text(json.dumps(jsonable(obj), ensure_ascii=False, indent=1),
                          encoding='utf-8')


def write_csv(path, rows, fields):
    with Path(path).open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, '') for k in fields})


def read_csv(path):
    with Path(path).open(encoding='utf-8') as f:
        return list(csv.DictReader(f))


# ── 严格类型/结构校验 ────────────────────────────────────────
def num(v, role, *, positive=False, nonneg=False):
    if isinstance(v, (bool, np.bool_)) or not isinstance(
            v, (int, float, np.integer, np.floating)):
        raise DataError(f'{role} 必须是数值，得到 {type(v).__name__}: {v!r}')
    x = float(v)
    if not math.isfinite(x):
        raise DataError(f'{role} 必须有限，得到 {v!r}')
    if positive and not x > 0:
        raise DataError(f'{role} 必须 > 0，得到 {x!r}')
    if nonneg and x < 0:
        raise DataError(f'{role} 必须 ≥ 0，得到 {x!r}')
    return x


def integer(v, role):
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)):
        raise DataError(f'{role} 必须是整数，得到 {type(v).__name__}: {v!r}')
    return int(v)


def string(v, role):
    if not isinstance(v, str) or not v.strip():
        raise DataError(f'{role} 必须是非空字符串，得到 {type(v).__name__}: {v!r}')
    return v


def boolean(v, role, want=None):
    if not isinstance(v, (bool, np.bool_)):
        raise DataError(f'{role} 必须是 JSON 布尔 true/false，得到 {type(v).__name__}: {v!r}')
    if want is not None and bool(v) is not want:
        raise DataError(f'{role} 必须为 {str(want).lower()}，得到 {v!r}')
    return bool(v)


def _list(v, role, n=None):
    if not isinstance(v, list):
        raise DataError(f'{role} 必须是数组，得到 {type(v).__name__}')
    if n is not None and len(v) != n:
        raise DataError(f'{role} 长度必须是 {n}，得到 {len(v)}')
    return v


def _num_list(v, role, n=None, *, nonneg=False):
    _list(v, role, n)
    return [num(x, f'{role}[{i}]', nonneg=nonneg) for i, x in enumerate(v)]


def _int_list(v, role, n=None):
    _list(v, role, n)
    return [integer(x, f'{role}[{i}]') for i, x in enumerate(v)]


def _obj(d, key, keys):
    if not isinstance(d, dict):
        raise DataError(f'协议 {key} 必须是对象，得到 {type(d).__name__}')
    missing = [k for k in keys if k not in d]
    extra = [k for k in d if k not in keys]
    if missing:
        raise DataError(f'协议 {key} 缺字段：{missing}')
    if extra:
        raise DataError(f'协议 {key} 含未知字段：{extra}')
    return d


def _pin(name, got, want):
    if got != want:
        raise DataError(f'协议 {name}={got!r} 与本讲冻结主例 {want!r} 不一致')


def _strict_pin(name, got, want):
    """类型与值都要一致：1 == True 在这里不算通过。"""
    if type(got) is not type(want) or got != want:
        raise DataError(f'协议 {name}={got!r} 与本讲冻结主例 {want!r} 不一致（类型也需一致）')


def load_protocol(path):
    try:
        raw = json.loads(Path(path).read_text(encoding='utf-8'))
    except json.JSONDecodeError as exc:
        raise DataError(f'协议不是合法 JSON：{exc}') from None
    except OSError as exc:
        raise DataError(f'协议文件不可读：{exc}') from None
    _obj(raw, 'root', ['version', 'physics', 'dimensionless', 'network', 'training',
                       'diagnostics', 'inverse', 'fixtures', 'sources'])
    _pin('version', raw['version'], 'lec15-heat-v1')

    ph = _obj(raw['physics'], 'physics',
              ['geometry', 'L_m', 't_end_s', 'T_ref_K', 'delta_T_K', 'alpha_m2_s',
               't0_s', 'equation', 'ic', 'bc_left', 'bc_right', 'source_term',
               'convection', 'phase_change', 'alpha_definition', 'corner_compatible'])
    string(ph['geometry'], 'physics.geometry')
    _pin('physics.L_m', num(ph['L_m'], 'physics.L_m', positive=True), L_M)
    _pin('physics.t_end_s', num(ph['t_end_s'], 'physics.t_end_s', positive=True), T_END_S)
    _pin('physics.T_ref_K', num(ph['T_ref_K'], 'physics.T_ref_K', positive=True), T_REF_K)
    _pin('physics.delta_T_K', num(ph['delta_T_K'], 'physics.delta_T_K', positive=True), DELTA_T_K)
    _pin('physics.alpha_m2_s', num(ph['alpha_m2_s'], 'physics.alpha_m2_s', positive=True), ALPHA_M2_S)
    _pin('physics.t0_s', num(ph['t0_s'], 'physics.t0_s', positive=True), T0_S)
    _pin('physics.equation', string(ph['equation'], 'physics.equation'), 'u_t = alpha * u_xx')
    _pin('physics.ic', string(ph['ic'], 'physics.ic'), 'u(x,0) = 20*sin(pi*x/L)')
    _pin('physics.bc_left', string(ph['bc_left'], 'physics.bc_left'), 'u(0,t) = 0')
    _pin('physics.bc_right', string(ph['bc_right'], 'physics.bc_right'), 'u(L,t) = 0')
    _pin('physics.alpha_definition', string(ph['alpha_definition'], 'physics.alpha_definition'),
         'alpha = k/(rho*cp)')
    for k in ('source_term', 'convection', 'phase_change'):
        boolean(ph[k], f'physics.{k}', False)
    boolean(ph['corner_compatible'], 'physics.corner_compatible', True)

    dm = _obj(raw['dimensionless'], 'dimensionless',
              ['Fo', 'v_scale_K', 'residual_scale_K_per_s', 'v_exact', 'pde_dimensionless'])
    _pin('dimensionless.Fo', num(dm['Fo'], 'dimensionless.Fo', positive=True), FO)
    _pin('dimensionless.v_scale_K', num(dm['v_scale_K'], 'dimensionless.v_scale_K', positive=True), V_SCALE)
    _pin('dimensionless.residual_scale_K_per_s',
         num(dm['residual_scale_K_per_s'], 'dimensionless.residual_scale_K_per_s', positive=True),
         RES_SCALE)
    _pin('dimensionless.v_exact', string(dm['v_exact'], 'dimensionless.v_exact'), V_EXACT)
    _pin('dimensionless.pde_dimensionless',
         string(dm['pde_dimensionless'], 'dimensionless.pde_dimensionless'), PDE_DIMLESS)

    nw = _obj(raw['network'], 'network',
              ['architecture', 'activation', 'n_params', 'input_order', 'formula', 'init', 'dtype'])
    _pin('network.architecture', _int_list(nw['architecture'], 'network.architecture', 3), ARCH)
    _pin('network.activation', string(nw['activation'], 'network.activation'), 'tanh')
    _pin('network.n_params', integer(nw['n_params'], 'network.n_params'), N_PARAMS)
    _pin('network.input_order',
         [string(x, 'network.input_order') for x in _list(nw['input_order'], 'network.input_order', 2)],
         ['xi', 'tau'])
    _pin('network.formula', string(nw['formula'], 'network.formula'), FORMULA)
    _pin('network.dtype', string(nw['dtype'], 'network.dtype'), 'float64')
    ini = _obj(nw['init'], 'network.init',
               ['rng', 'seed', 'W_shape', 'W_std', 'a_std', 'b', 'c'])
    _pin('network.init.rng', string(ini['rng'], 'network.init.rng'), 'numpy.random.default_rng')
    _pin('network.init.seed', integer(ini['seed'], 'network.init.seed'), SEED)
    _pin('network.init.W_shape', _int_list(ini['W_shape'], 'network.init.W_shape', 2), [16, 2])
    _pin('network.init.W_std', string(ini['W_std'], 'network.init.W_std'), 'sqrt(2/(2+16))')
    _pin('network.init.a_std', string(ini['a_std'], 'network.init.a_std'), 'sqrt(2/(16+1))')
    _pin('network.init.b', num(ini['b'], 'network.init.b'), 0.0)
    _pin('network.init.c', num(ini['c'], 'network.init.c'), 0.0)

    tr = _obj(raw['training'], 'training',
              ['interior', 'ic', 'bc', 'loss', 'schemes', 'adam', 'log',
               'same_initial_weights_all_schemes'])
    blk = _obj(tr['interior'], 'training.interior', ['rule', 'n'])
    _pin('training.interior.rule', string(blk['rule'], 'training.interior.rule'),
         RULES['training.interior'])
    _pin('training.interior.n', integer(blk['n'], 'training.interior.n'), 144)
    blk = _obj(tr['ic'], 'training.ic', ['rule', 'n'])
    _pin('training.ic.rule', string(blk['rule'], 'training.ic.rule'), RULES['training.ic'])
    _pin('training.ic.n', integer(blk['n'], 'training.ic.n'), 21)
    blk = _obj(tr['bc'], 'training.bc', ['rule', 'per_side', 'n'])
    _pin('training.bc.rule', string(blk['rule'], 'training.bc.rule'), RULES['training.bc'])
    _pin('training.bc.per_side', integer(blk['per_side'], 'training.bc.per_side'), 21)
    _pin('training.bc.n', integer(blk['n'], 'training.bc.n'), 42)

    loss = _obj(tr['loss'], 'training.loss', ['Lf', 'Lic', 'Lbc', 'total'])
    for k, want in LOSS_RULES.items():
        _pin(f'training.loss.{k}', string(loss[k], f'training.loss.{k}'), want)
    schemes = _list(tr['schemes'], 'training.schemes', 3)
    got = []
    for i, s in enumerate(schemes):
        s = _obj(s, f'training.schemes[{i}]', ['name', 'weights'])
        got.append((string(s['name'], f'training.schemes[{i}].name'),
                    tuple(_num_list(s['weights'], f'training.schemes[{i}].weights', 3,
                                    nonneg=True))))
    _pin('training.schemes', got, SCHEMES)

    ad = _obj(tr['adam'], 'training.adam',
              ['lr', 'beta1', 'beta2', 'eps', 'updates', 'batch', 'early_stop',
               'scheduler', 'clip', 'weight_decay'])
    _pin('training.adam.lr', num(ad['lr'], 'training.adam.lr', positive=True), LR)
    _pin('training.adam.beta1', num(ad['beta1'], 'training.adam.beta1'), BETA1)
    _pin('training.adam.beta2', num(ad['beta2'], 'training.adam.beta2'), BETA2)
    _pin('training.adam.eps', num(ad['eps'], 'training.adam.eps', positive=True), EPS)
    _pin('training.adam.updates', integer(ad['updates'], 'training.adam.updates'), UPDATES)
    _pin('training.adam.batch', string(ad['batch'], 'training.adam.batch'), 'full')
    for k in ('early_stop', 'scheduler', 'clip', 'weight_decay'):
        boolean(ad[k], f'training.adam.{k}', False)
    lg = _obj(tr['log'], 'training.log', ['steps', 'count', 'state'])
    _pin('training.log.steps', string(lg['steps'], 'training.log.steps'), LOG_STEPS)
    _pin('training.log.count', integer(lg['count'], 'training.log.count'), LOG_COUNT)
    _pin('training.log.state', string(lg['state'], 'training.log.state'), LOG_STATE)
    boolean(tr['same_initial_weights_all_schemes'],
            'training.same_initial_weights_all_schemes', True)

    dg = _obj(raw['diagnostics'], 'diagnostics', ['interior', 'ic', 'bc', 'note'])
    blk = _obj(dg['interior'], 'diagnostics.interior', ['rule', 'n'])
    _pin('diagnostics.interior.rule', string(blk['rule'], 'diagnostics.interior.rule'),
         RULES['diagnostics.interior'])
    _pin('diagnostics.interior.n', integer(blk['n'], 'diagnostics.interior.n'), 861)
    blk = _obj(dg['ic'], 'diagnostics.ic', ['rule', 'n'])
    _pin('diagnostics.ic.rule', string(blk['rule'], 'diagnostics.ic.rule'), RULES['diagnostics.ic'])
    _pin('diagnostics.ic.n', integer(blk['n'], 'diagnostics.ic.n'), 41)
    blk = _obj(dg['bc'], 'diagnostics.bc', ['rule', 'per_side', 'n'])
    _pin('diagnostics.bc.rule', string(blk['rule'], 'diagnostics.bc.rule'), RULES['diagnostics.bc'])
    _pin('diagnostics.bc.per_side', integer(blk['per_side'], 'diagnostics.bc.per_side'), 21)
    _pin('diagnostics.bc.n', integer(blk['n'], 'diagnostics.bc.n'), 42)
    string(dg['note'], 'diagnostics.note')

    iv = _obj(raw['inverse'], 'inverse', ['x', 't1_s', 't2_s', 'formula'])
    _pin('inverse.x', string(iv['x'], 'inverse.x'), 'L/2')
    _pin('inverse.t1_s', num(iv['t1_s'], 'inverse.t1_s', positive=True), 0.2)
    _pin('inverse.t2_s', num(iv['t2_s'], 'inverse.t2_s', positive=True), 0.8)
    _pin('inverse.formula', string(iv['formula'], 'inverse.formula'),
         'alpha = -L^2*log(u2/u1)/(pi^2*(t2-t1))')

    fx = _obj(raw['fixtures'], 'fixtures', ['zero'])
    z = _obj(fx['zero'], 'fixtures.zero', ['v', 'role'])
    _pin('fixtures.zero.v', num(z['v'], 'fixtures.zero.v'), 0.0)
    string(z['role'], 'fixtures.zero.role')

    src = _obj(raw['sources'], 'sources',
               ['R2', 'Raissi2019', 'KnowMat_local', 'KnowMat_formal', 'MacLeod2020'])
    for k in src:
        string(src[k], f'sources.{k}')
    return raw


# ── 坐标与参数严格契约 ───────────────────────────────────────
def _strict_seq(v, role):
    """Python list/tuple 先逐元素查类型，避免 np.asarray 把 bool 提升成 float 掩盖。"""
    if isinstance(v, (list, tuple)):
        for i, x in enumerate(v):
            if isinstance(x, (bool, np.bool_)) or not isinstance(
                    x, (int, float, np.integer, np.floating)):
                raise DataError(f'{role}[{i}] 必须是数值，得到 {type(x).__name__}: {x!r}')
    return v


def _coords(xi, tau, role='坐标'):
    out = []
    for name, v in (('xi', xi), ('tau', tau)):
        _strict_seq(v, f'{role}.{name}')
        a = np.asarray(v)
        if a.dtype.kind not in 'iuf':
            raise DataError(f'{role}.{name} 必须是实数数组，得到 dtype={a.dtype}: {v!r}')
        if a.ndim > 1:
            raise DataError(f'{role}.{name} 必须是一维或标量，得到 ndim={a.ndim}（不静默展平）')
        a = np.atleast_1d(a.astype(float, copy=False))
        if a.size == 0:
            raise DataError(f'{role}.{name} 不能为空')
        if not np.all(np.isfinite(a)):
            raise DataError(f'{role}.{name} 含 NaN/Inf')
        out.append(a)
    if out[0].size != out[1].size:
        raise DataError(f'{role} xi/tau 长度必须相同（不做广播）：{out[0].size} vs {out[1].size}')
    return out[0], out[1]


def init_weights(seed=SEED):
    seed = integer(seed, 'seed')
    rng = np.random.default_rng(seed)
    W = rng.normal(0.0, math.sqrt(2 / (2 + N_HIDDEN)), size=(N_HIDDEN, 2))
    a = rng.normal(0.0, math.sqrt(2 / (N_HIDDEN + 1)), size=N_HIDDEN)
    b = np.zeros(N_HIDDEN)
    c = 0.0
    theta = np.concatenate([W[:, 0].copy(), W[:, 1].copy(), a, b, np.array([c])])
    if theta.size != N_PARAMS:
        raise DataError(f'初值参数个数应为 {N_PARAMS}，得到 {theta.size}')
    return theta


def unpack(theta):
    _strict_seq(theta, '参数向量')
    raw = np.asarray(theta)
    if raw.dtype.kind not in 'iuf':
        raise DataError(f'参数向量必须是实数数组，得到 dtype={raw.dtype}（不接受字符串/bool）')
    theta = raw.astype(float, copy=False)
    if theta.shape != (N_PARAMS,):
        raise DataError(f'参数向量长度必须是 {N_PARAMS}，得到 {theta.shape}')
    if not np.all(np.isfinite(theta)):
        raise DataError('参数向量含 NaN/Inf')
    return (theta[0:16].copy(), theta[16:32].copy(), theta[32:48].copy(),
            theta[48:64].copy(), float(theta[64]))


def forward(theta, xi, tau):
    """返回 v, q, p1, p2, p3, z；z=wx ξ+wt τ+b。"""
    wx, wt, a, b, c = unpack(theta)
    xi, tau = _coords(xi, tau)
    z = np.outer(wx, xi) + np.outer(wt, tau) + b[:, None]
    if not np.all(np.isfinite(z)):
        raise DataError('网络中间量 z 非有限（坐标或参数溢出）')
    q = np.tanh(z)
    p1 = 1.0 - q * q
    p2 = -2.0 * q * p1
    p3 = -2.0 + 8.0 * q * q - 6.0 * q ** 4
    v = c + a @ q
    if not np.all(np.isfinite(v)):
        raise DataError('网络输出 v 非有限')
    return v, q, p1, p2, p3, z


def derivs(theta, xi, tau, fo=FO):
    """v, v_tau, v_xixi, R（均无量纲）。"""
    fo = num(fo, 'fo', positive=True)
    v, q, p1, p2, p3, z = forward(theta, xi, tau)
    wx, wt, a, b, c = unpack(theta)
    v_tau = a @ (p1 * wt[:, None])
    v_xixi = a @ (p2 * (wx ** 2)[:, None])
    R = v_tau - fo * v_xixi
    for name, arr in (('v_tau', v_tau), ('v_xixi', v_xixi), ('R', R)):
        if not np.all(np.isfinite(arr)):
            raise DataError(f'导数 {name} 非有限（溢出）')
    return v, v_tau, v_xixi, R


def _weights(w):
    if not isinstance(w, (tuple, list)) or len(w) != 3:
        raise DataError(f'权重必须是长度 3 的序列，得到 {w!r}')
    return tuple(num(x, f'权重[{i}]', nonneg=True) for i, x in enumerate(w))


def _points(pts):
    if not isinstance(pts, dict):
        raise DataError(f'训练点必须是字典，得到 {type(pts).__name__}')
    for key in ('interior', 'ic', 'bc'):
        if key not in pts:
            raise DataError(f'训练点缺 {key}')
        pair = pts[key]
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise DataError(f'训练点 {key} 必须是 (xi, tau) 二元组')
        _coords(pair[0], pair[1], role=f'训练点 {key}')
    return pts


def loss_and_grad(theta, pts, weights):
    """总损失与 65 维解析梯度；pts 含训练点，weights=(λf,λic,λbc)。"""
    lf, lic, lbc = _weights(weights)
    _points(pts)
    wx, wt, a, b, c = unpack(theta)
    xi_i, tau_i = pts['interior']
    v_i, q_i, p1_i, p2_i, p3_i, z_i = forward(theta, xi_i, tau_i)
    v_tau = a @ (p1_i * wt[:, None])
    v_xixi = a @ (p2_i * (wx ** 2)[:, None])
    R = v_tau - FO * v_xixi
    if not np.all(np.isfinite(R)):
        raise DataError('内部点残差 R 非有限（溢出）')

    g_wx = np.zeros(N_HIDDEN)
    g_wt = np.zeros(N_HIDDEN)
    g_a = np.zeros(N_HIDDEN)
    g_b = np.zeros(N_HIDDEN)
    g_c = 0.0
    Lf = float(np.mean(R ** 2))
    if lf != 0.0:
        coef = 2.0 * lf / R.size
        gprime = p2_i * wt[:, None] - FO * p3_i * (wx ** 2)[:, None]  # ∂R/∂z
        g_wx += coef * ((R[None, :] * a[:, None]) *
                        (gprime * xi_i[None, :] - 2.0 * FO * p2_i * wx[:, None])).sum(axis=1)
        g_wt += coef * ((R[None, :] * a[:, None]) *
                        (gprime * tau_i[None, :] + p1_i)).sum(axis=1)
        g_a += coef * (R * (p1_i * wt[:, None] - FO * p2_i * (wx ** 2)[:, None])).sum(axis=1)
        g_b += coef * ((R[None, :] * a[:, None]) * gprime).sum(axis=1)
        # ∂R/∂c = 0

    xi_c, tau_c = pts['ic']
    v_c, q_c, p1_c, p2_c, p3_c, z_c = forward(theta, xi_c, tau_c)
    target = np.sin(np.pi * xi_c)
    err = v_c - target
    Lic = float(np.mean(err ** 2))
    if lic != 0.0:
        coef = 2.0 * lic / err.size
        w = coef * err
        g_c += w.sum()
        g_a += (w[None, :] * q_c).sum(axis=1)
        g_b += (w[None, :] * (a[:, None] * p1_c)).sum(axis=1)
        g_wx += (w[None, :] * (a[:, None] * p1_c * xi_c[None, :])).sum(axis=1)

    xi_b, tau_b = pts['bc']
    v_b, q_b, p1_b, p2_b, p3_b, z_b = forward(theta, xi_b, tau_b)
    Lbc = float(np.mean(v_b ** 2))
    if lbc != 0.0:
        coef = 2.0 * lbc / v_b.size
        w = coef * v_b
        g_c += w.sum()
        g_a += (w[None, :] * q_b).sum(axis=1)
        g_b += (w[None, :] * (a[:, None] * p1_b)).sum(axis=1)
        g_wx += (w[None, :] * (a[:, None] * p1_b * xi_b[None, :])).sum(axis=1)
        g_wt += (w[None, :] * (a[:, None] * p1_b * tau_b[None, :])).sum(axis=1)

    total = lf * Lf + lic * Lic + lbc * Lbc
    grad = np.concatenate([g_wx, g_wt, g_a, g_b, np.array([g_c])])
    if not (math.isfinite(total) and np.all(np.isfinite(grad))):
        raise DataError('损失或梯度出现非有限值（溢出）')
    return total, grad, {'Lf': Lf, 'Lic': Lic, 'Lbc': Lbc}


def adam_train(theta0, pts, weights, updates=UPDATES, lr=LR, log_every=100):
    """全批量 Adam，恰 updates 次；日志含 step0 与每 log_every 及末步。"""
    updates = integer(updates, 'updates')
    if updates <= 0:
        raise DataError('updates 必须 > 0')
    lr = num(lr, 'lr', positive=True)
    log_every = integer(log_every, 'log_every')
    if log_every <= 0:
        raise DataError('log_every 必须 > 0')
    _weights(weights)
    theta = np.array(theta0, dtype=float, copy=True)
    m = np.zeros_like(theta)
    v = np.zeros_like(theta)
    b1, b2, eps = BETA1, BETA2, EPS
    hist = []

    def record(step, total, grad, parts, t0):
        hist.append({'step': step, 'total': total, 'Lf': parts['Lf'],
                     'Lic': parts['Lic'], 'Lbc': parts['Lbc'],
                     'grad_norm': float(np.linalg.norm(grad)),
                     'wall_s': time.perf_counter() - t0})

    t0 = time.perf_counter()
    total, grad, parts = loss_and_grad(theta, pts, weights)
    record(0, total, grad, parts, t0)
    for step in range(1, updates + 1):
        total, grad, parts = loss_and_grad(theta, pts, weights)
        m = b1 * m + (1 - b1) * grad
        v = b2 * v + (1 - b2) * (grad * grad)
        mhat = m / (1 - b1 ** step)
        vhat = v / (1 - b2 ** step)
        theta = theta - lr * mhat / (np.sqrt(vhat) + eps)
        if step % log_every == 0 or step == updates:
            tot2, g2, p2 = loss_and_grad(theta, pts, weights)
            record(step, tot2, g2, p2, t0)
    return theta, hist


# ── 诊断 ─────────────────────────────────────────────────────
def reference_v(xi, tau):
    xi, tau = _coords(xi, tau, role='参考解坐标')
    return np.sin(np.pi * xi) * np.exp(-FO * np.pi ** 2 * tau)


def diagnose(theta, pts, l_m=L_M, t0_s=T0_S):
    """用给定诊断点集算全部行；输出 ID 优先沿用输入点表 ID。"""
    l_m = num(l_m, 'l_m', positive=True)
    t0_s = num(t0_s, 't0_s', positive=True)
    _points(pts)
    ids = pts.get('ids')
    if ids is not None:
        if not isinstance(ids, dict) or set(ids) != {'interior', 'ic', 'bc'}:
            raise DataError('诊断点 ids 必须是 {interior, ic, bc}')
        for key in ('interior', 'ic', 'bc'):
            _list(list(ids[key]), f'ids.{key}', len(pts[key][0]))
    xi, tau = pts['interior']
    v, v_tau, v_xixi, R = derivs(theta, xi, tau)
    ref = reference_v(xi, tau)
    u = V_SCALE * v
    ref_u = V_SCALE * ref
    err = u - ref_u
    rows = []
    for k in range(xi.size):
        rows.append({
            'id': ids['interior'][k] if ids else f'D{k + 1:04d}',
            'xi': xi[k], 'tau': tau[k],
            'x_m': xi[k] * l_m, 't_s': tau[k] * t0_s,
            'v': v[k], 'u_K': u[k], 'T_K': T_REF_K + u[k],
            'v_tau': v_tau[k], 'v_xixi': v_xixi[k], 'R': R[k],
            'r_K_per_s': RES_SCALE * R[k],
            'reference_u_K': ref_u[k], 'error_K': err[k],
        })
    pde_rms = float(np.sqrt(np.mean((RES_SCALE * R) ** 2)))
    pde_max = float(np.max(np.abs(RES_SCALE * R)))
    ref_rmse = float(np.sqrt(np.mean(err ** 2)))
    ref_max = float(np.max(np.abs(err)))
    rel_l2 = float(np.sqrt(np.sum(err ** 2) / np.sum(ref_u ** 2)))
    dimless_rms = float(np.sqrt(np.mean(R ** 2)))
    dimless_max = float(np.max(np.abs(R)))

    xi_ic, tau_ic = pts['ic']
    v_ic, _, _, _, _, _ = forward(theta, xi_ic, tau_ic)
    target = np.sin(np.pi * xi_ic)
    err_ic = V_SCALE * (v_ic - target)
    ic_rows = [{'id': ids['ic'][k] if ids else f'IC{k + 1:03d}',
                'xi': xi_ic[k], 'tau': 0.0,
                'x_m': xi_ic[k] * l_m, 't_s': 0.0, 'v': v_ic[k],
                'u_K': V_SCALE * v_ic[k], 'T_K': T_REF_K + V_SCALE * v_ic[k],
                'target_v': target[k], 'error_v': v_ic[k] - target[k],
                'error_K': err_ic[k]} for k in range(xi_ic.size)]

    xi_b, tau_b = pts['bc']
    side = pts.get('bc_side')
    if side is None:
        raise DataError('诊断点缺 bc_side，无法给 side 身份')
    if len(side) != xi_b.size:
        raise DataError(f'bc_side 长度 {len(side)} 与 BC 点数 {xi_b.size} 不一致')
    for k in range(xi_b.size):
        s, x = side[k], float(xi_b[k])
        if s == 'left' and x != 0.0:
            raise DataError(f'BC 第 {k + 1} 行 side=left 但 xi={x}')
        if s == 'right' and x != 1.0:
            raise DataError(f'BC 第 {k + 1} 行 side=right 但 xi={x}')
        if s not in ('left', 'right'):
            raise DataError(f'BC 第 {k + 1} 行 side={s!r} 非法')
    v_b, _, _, _, _, _ = forward(theta, xi_b, tau_b)
    bc_rows = [{'id': ids['bc'][k] if ids else f'BC{k + 1:03d}',
                'side': side[k], 'xi': xi_b[k], 'tau': tau_b[k],
                'x_m': xi_b[k] * l_m, 't_s': tau_b[k] * t0_s, 'v': v_b[k],
                'u_K': V_SCALE * v_b[k], 'target_v': 0.0,
                'error_K': V_SCALE * v_b[k]} for k in range(xi_b.size)]
    left = np.array([r['error_K'] for r in bc_rows if r['side'] == 'left'])
    right = np.array([r['error_K'] for r in bc_rows if r['side'] == 'right'])
    err_b = V_SCALE * v_b
    metrics = {
        'interior_pde_rms_K_per_s': pde_rms,
        'interior_pde_maxabs_K_per_s': pde_max,
        'interior_pde_rms_dimensionless': dimless_rms,
        'interior_pde_maxabs_dimensionless': dimless_max,
        'interior_ref_rmse_K': ref_rmse,
        'interior_ref_maxabs_K': ref_max,
        'interior_relative_L2': rel_l2,
        'ic_rmse_K': float(np.sqrt(np.mean(err_ic ** 2))),
        'ic_maxabs_K': float(np.max(np.abs(err_ic))),
        'bc_left_rmse_K': float(np.sqrt(np.mean(left ** 2))),
        'bc_left_maxabs_K': float(np.max(np.abs(left))),
        'bc_right_rmse_K': float(np.sqrt(np.mean(right ** 2))),
        'bc_right_maxabs_K': float(np.max(np.abs(right))),
        'bc_all_rmse_K': float(np.sqrt(np.mean(err_b ** 2))),
        'bc_all_maxabs_K': float(np.max(np.abs(err_b))),
        'n_interior': int(xi.size), 'n_ic': int(xi_ic.size), 'n_bc': int(xi_b.size),
    }
    return {'interior': rows, 'ic': ic_rows, 'bc': bc_rows, 'metrics': metrics}


def inverse_alpha(u1, u2, t1, t2, l_m=L_M):
    """两点解析反演；只接受衰减（u2<u1），否则与无源模型不相容。"""
    l_m = num(l_m, 'L_m', positive=True)
    u1 = num(u1, 'u1', positive=True)
    u2 = num(u2, 'u2', positive=True)
    t1 = num(t1, 't1', positive=True)
    t2 = num(t2, 't2', positive=True)
    if not t2 > t1:
        raise DataError('反演要求 t2 > t1')
    if u2 > u1:
        raise DataError(
            f'u2={u2!r} > u1={u1!r}：升温比与无源衰减模型不相容，会得到负 alpha，拒绝发布物性负值')
    if u2 == u1:
        raise DataError('u2 == u1：零衰减无法确定 alpha（log(1)=0）')
    alpha = -l_m ** 2 * math.log(u2 / u1) / (math.pi ** 2 * (t2 - t1))
    if not (math.isfinite(alpha) and alpha > 0):
        raise DataError(f'反演得到非正/非有限 alpha：{alpha!r}')
    return alpha


# ── 输出保护 ─────────────────────────────────────────────────
def require_new_dir(target, protected):
    t = Path(target).resolve()
    if t.exists():
        raise DataError(f'输出目录已存在，拒绝覆盖：{t}')
    for p in protected:
        q = Path(p).resolve()
        if t == q or t in q.parents or q in t.parents:
            raise DataError(f'输出目录与受保护路径相交：{t} vs {q}')
    return t


def require_new_file(target, protected):
    """报告类单文件：不存在、不落在受保护树内、父目录不是文件。"""
    t = Path(target).resolve()
    if t.exists():
        raise DataError(f'目标文件已存在，拒绝覆盖：{t}')
    if t.parent.exists() and not t.parent.is_dir():
        raise DataError(f'报告父路径不是目录：{t.parent}')
    for p in protected:
        q = Path(p).resolve()
        if t == q or q in t.parents:
            raise DataError(f'报告路径位于受保护目录内：{t} vs {q}')
    return t


def _cleanup_stage(path, tries=20):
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
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f'.{target.name}.stage-', dir=str(target.parent)))
    last = None
    try:
        builder(stage)
        for _ in range(20):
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


def _entry(p):
    p = Path(p)
    try:
        rel = p.resolve().relative_to(Path(__file__).resolve().parent.parent)
        rel = rel.as_posix()
    except ValueError:
        rel = None
    return {'path': str(p.resolve()), 'rel': rel,
            'bytes': p.stat().st_size, 'sha256': sha256(p)}


def run_context(script, argv, inputs, code, outputs, extra=None, base=None,
                started_at=None):
    """记录可复制的单行命令、结构化 argv、输入/代码/输出身份与真实起止时间。"""
    script = Path(script).resolve()
    cmd = [os.sys.executable, str(script)] + [str(a) for a in argv]
    base = Path(base) if base is not None else Path(outputs[0]).parent
    outs = []
    for q in outputs:
        q = Path(q)
        outs.append({'path': q.resolve().relative_to(Path(base).resolve()).as_posix(),
                     'bytes': q.stat().st_size, 'sha256': sha256(q)})
    ctx = {
        'command': subprocess.list2cmdline(cmd),
        'argv': cmd,
        'cwd': str(Path.cwd()),
        'python': os.sys.version.split()[0],
        'numpy': np.__version__,
        'started': started_at or time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        'finished_at': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        'elapsed_s': None,
        'inputs': [_entry(p) for p in inputs],
        'code': [_entry(p) for p in code],
        'outputs': outs,
    }
    if extra:
        ctx.update(extra)
    return ctx
