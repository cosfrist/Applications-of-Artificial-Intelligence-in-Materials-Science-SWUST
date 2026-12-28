# -*- coding: utf-8 -*-
"""第 12 讲核心：信息论/VAE 小例、QKV 与 mask、教学合成受控迁移、生成评价卡。

全部数值 float64；网络与数据全部教学合成、无量纲，不使用任何真实材料标签。
本模块只用 NumPy，不依赖 torch / 网络 / 外部权重。
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / 'data'


class DataError(ValueError):
    """可预期的输入/协议错误：入口映射为 exit 2。"""


# ────────────────────────────────────────────────────────────────
# A 信息论与 VAE
# ────────────────────────────────────────────────────────────────
def _prob_vector(v, name):
    if not isinstance(v, (list, tuple)) or len(v) < 2:
        raise DataError(f'{name} 必须是长度 ≥2 的数组')
    out = []
    for i, x in enumerate(v):
        if isinstance(x, bool) or not isinstance(x, (int, float)):
            raise DataError(f'{name}[{i}] 必须是数值')
        f = float(x)
        if not math.isfinite(f):
            raise DataError(f'{name}[{i}] 必须是有限数')
        if f < 0:
            raise DataError(f'{name}[{i}] 不能为负（概率）')
        out.append(f)
    s = sum(out)
    if abs(s - 1.0) > 1e-12:
        raise DataError(f'{name} 未归一：和={s!r}')
    return out


def entropy(p):
    p = _prob_vector(p, 'p')
    h = 0.0
    for x in p:
        if x > 0.0:
            h -= x * math.log2(x)
    return h


def cross_entropy(p, q):
    p = _prob_vector(p, 'p')
    q = _prob_vector(q, 'q')
    if len(p) != len(q):
        raise DataError('p 与 q 的支撑长度不同')
    ce = 0.0
    for pi, qi in zip(p, q):
        if pi == 0.0:
            continue
        if qi == 0.0:
            # 数学合法扩展值：p_i>0、q_i=0 时 CE=+∞；不静默平滑，也不叫非法概率。
            return math.inf
        ce -= pi * math.log2(qi)
    return ce


def kl(p, q):
    p = _prob_vector(p, 'p')
    q = _prob_vector(q, 'q')
    if len(p) != len(q):
        raise DataError('p 与 q 的支撑长度不同')
    v = 0.0
    for pi, qi in zip(p, q):
        if pi == 0.0:
            continue
        if qi == 0.0:
            # 数学合法扩展值：KL=+∞；正式 JSON 由入口写成字符串 "+inf" 并标 status。
            return math.inf
        v += pi * math.log2(pi / qi)
    return v


def info_demo():
    p = [0.5, 0.5]
    q = [0.75, 0.25]
    H = entropy(p)
    CE = cross_entropy(p, q)
    K = kl(p, q)
    Kr = kl(q, p)
    # 合法 0 概率：p 的第二项为 0，不贡献
    p0 = [1.0, 0.0]
    q0 = [0.9, 0.1]
    # 支持集冲突：p 为正处 q=0，CE/KL 按定义取 +∞（合法扩展值，不是数值故障）。
    # 真实调用函数并断言，避免只写死一个字符串而不核实现；
    # 正式 JSON 由入口把 inf 写成字符串 "+inf" + status，绝不写非标准 Infinity/NaN。
    conflict_p, conflict_q = [0.5, 0.5], [1.0, 0.0]
    ce_inf = cross_entropy(conflict_p, conflict_q)
    kl_inf = kl(conflict_p, conflict_q)
    if not (math.isinf(ce_inf) and math.isinf(kl_inf)):
        raise DataError('支持集冲突演示与实现不一致：CE/KL 应为 +∞')
    return {
        'p': p, 'q': q,
        'H_bit': H, 'CE_bit': CE, 'KL_pq_bit': K, 'KL_qp_bit': Kr,
        'H_plus_KL': H + K,
        'identity_gap': (H + K) - CE,
        'asymmetry_gap': K - Kr,
        'zero_case': {'p': p0, 'q': q0, 'H_bit': entropy(p0),
                      'CE_bit': cross_entropy(p0, q0), 'KL_bit': kl(p0, q0)},
        'support_conflict': {
            'p': conflict_p, 'q': conflict_q,
            'CE_bit': '+inf' if math.isinf(ce_inf) else ce_inf,
            'KL_bit': '+inf' if math.isinf(kl_inf) else kl_inf,
            'status': 'math_infinite',
            'note': 'p_i>0 且 q_i=0：按定义 CE=KL=+∞；不静默加 ε，不把 q 误称非法概率',
        },
        'units': {'entropy': 'bit (log2)', 'note': 'p_i=0 项按 0log0=0 不贡献'},
    }


def vae_demo():
    x = [1, 0]
    decode = [0.8, 0.3]
    nll = 0.0
    terms = []
    for xi, pi in zip(x, decode):
        if xi == 1:
            if pi <= 0 or pi > 1:
                raise DataError('Bernoulli 概率必须在 (0,1]')
            nll -= math.log(pi)
            terms.append(-math.log(pi))
        else:
            if pi < 0 or pi >= 1:
                raise DataError('Bernoulli 概率必须在 [0,1)')
            nll -= math.log(1.0 - pi)
            terms.append(-math.log(1.0 - pi))
    mu, var = 1.0, 0.25
    if var <= 0:
        raise DataError('潜变量方差必须为正')
    klv = 0.5 * (mu * mu + var - 1.0 - math.log(var))
    recon_mean = nll / len(x)
    return {
        'x': x, 'decode_prob': decode, 'nll_terms': terms,
        'recon_nll_sum': nll, 'recon_nll_mean': recon_mean,
        'latent': {'mu': mu, 'var': var, 'prior_mu': 0.0, 'prior_var': 1.0},
        'kl_sum': klv, 'kl_per_dim_mean': klv,
        'total_sum': nll + klv,
        'negative_elbo_single_mc_nat': nll + klv,
        'batch_size': 1,
        'batch_mean_negative_elbo_nat': nll + klv,
        'feature_mean_nll_plus_kl_weighted_variant': recon_mean + klv,
        'beta': 1.0,
        'conventions': {'recon': 'feature-sum（本页）', 'latent': 'dim-sum',
                        'batch': 'batch=1；batch-mean 与 feature-sum 总值相同',
                        'weighted_variant': 'feature-mean NLL + KL 改变两项相对权重，不是 batch-mean',
                        'note': '该给定 z 只是期望的一个 MC 教学样本；单位为 nat'}, 
    }


# ────────────────────────────────────────────────────────────────
# B 注意力：QKV、softmax、mask、温度
# ────────────────────────────────────────────────────────────────
MAX_LEN = 128
MAX_DIM = 64


def _matrix(v, name, rows=None, cols=None):
    if not isinstance(v, list) or not v:
        raise DataError(f'{name} 必须是非空二维数组')
    if len(v) > MAX_LEN:
        raise DataError(f'{name} 行数 {len(v)} 超过上限 {MAX_LEN}')
    out = []
    width = None
    for i, row in enumerate(v):
        if not isinstance(row, list) or not row:
            raise DataError(f'{name}[{i}] 必须是非空数组')
        if len(row) > MAX_DIM:
            raise DataError(f'{name}[{i}] 列数 {len(row)} 超过上限 {MAX_DIM}')
        if width is None:
            width = len(row)
        elif len(row) != width:
            raise DataError(f'{name} 各行长度不一致')
        vals = []
        for j, x in enumerate(row):
            if isinstance(x, bool) or not isinstance(x, (int, float)):
                raise DataError(f'{name}[{i}][{j}] 必须是数值')
            f = float(x)
            if not math.isfinite(f):
                raise DataError(f'{name}[{i}][{j}] 必须是有限数')
            vals.append(f)
        out.append(vals)
    if rows is not None and len(out) != rows:
        raise DataError(f'{name} 行数应为 {rows}，收到 {len(out)}')
    if cols is not None and width != cols:
        raise DataError(f'{name} 列数应为 {cols}，收到 {width}')
    return np.array(out, dtype=np.float64)


def _strict_mask(mask, shape, name='mask'):
    if mask is None:
        return np.ones(shape, dtype=bool)
    if not isinstance(mask, (list, tuple, np.ndarray)):
        raise DataError(f'{name} 必须是布尔二维数组')
    arr = np.asarray(mask)
    if arr.dtype != bool:
        raise DataError(f'{name} 必须是布尔值（不接受 0/1、字符串或其它类型）')
    if arr.shape != shape:
        raise DataError(f'{name} 形状 {arr.shape} 与分数矩阵 {shape} 不一致')
    return arr


def softmax_rows(S, allowed=None):
    """按每行对 key 轴做数值稳定 softmax；mask 必须严格 bool；全屏蔽行明确失败。"""
    S = np.asarray(S, dtype=np.float64)
    if S.ndim != 2:
        raise DataError('分数矩阵必须是二维')
    if not np.all(np.isfinite(S)):
        raise DataError('分数矩阵含非有限值')
    allowed = _strict_mask(allowed, S.shape)
    A = np.zeros_like(S)
    for i in range(S.shape[0]):
        idx = np.where(allowed[i])[0]
        if idx.size == 0:
            raise DataError(f'第 {i} 行全部被 mask：无可用 key，不能定义 softmax')
        row = S[i, idx]
        m = row.max()
        e = np.exp(row - m)
        z = e.sum()
        if not math.isfinite(float(z)) or z <= 0:
            raise DataError('softmax 归一化因子非有限或非正')
        A[i, idx] = e / z
    if not np.all(np.isfinite(A)):
        raise DataError('注意力权重含非有限值')
    return A


def attention_forward(X, WQ, WK, WV, mask=None, temperature=1.0):
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
        raise DataError('temperature 必须是数值（不接受布尔或字符串）')
    temperature = float(temperature)
    if not math.isfinite(temperature) or temperature <= 0:
        raise DataError('temperature 必须是有限正数')
    X = _matrix(X, 'X')
    n, d = X.shape
    WQ = _matrix(WQ, 'WQ', d)
    WK = _matrix(WK, 'WK', d)
    WV = _matrix(WV, 'WV', d)
    if WV.shape[1] < 1:
        raise DataError('WV 至少要有 1 列')
    with np.errstate(over='ignore', invalid='ignore'):
        Q = X @ WQ
        K = X @ WK
        V = X @ WV
    for name, a in (('Q', Q), ('K', K), ('V', V)):
        if not np.all(np.isfinite(a)):
            raise DataError(f'{name} 投影含非有限值')
    dk = Q.shape[1]
    if K.shape[1] != dk:
        raise DataError('Q 与 K 的维度不一致')
    if K.shape[0] != n or V.shape[0] != n:
        raise DataError('K/V 行数必须等于 query 数')
    with np.errstate(over='ignore', invalid='ignore'):
        S = (Q @ K.T) / math.sqrt(dk) / temperature
    if not np.all(np.isfinite(S)):
        raise DataError('分数矩阵含非有限值')
    A = softmax_rows(S, mask)
    with np.errstate(over='ignore', invalid='ignore'):
        O = A @ V
    if not np.all(np.isfinite(O)):
        raise DataError('注意力输出含非有限值')
    return {'X': X, 'Q': Q, 'K': K, 'V': V, 'S': S, 'A': A, 'O': O,
            'dk': dk, 'dv': V.shape[1], 'n': n, 'temperature': temperature}


def _to_list(a):
    return [[float(x) for x in row] for row in np.asarray(a)]


def _vec_to_list(a):
    return [float(x) for x in np.asarray(a).ravel()]


def default_attention_spec():
    return {
        'name': 'lec12-attention-v1',
        'X': [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
        'WQ': [[1.0, 0.0], [0.0, 1.0]],
        'WK': [[1.0, 0.0], [0.0, 1.0]],
        'WV': [[1.0, 2.0], [0.0, 1.0]],
        'mask': [[True, True, False]] * 3,
        'causal': [[j <= i for j in range(3)] for i in range(3)],
        'temperature': 2.0,
        'stability_scores': [1000.0, 1001.0],
        'perm': [2, 0, 1],
    }


def _perm_maps(perm):
    """perm_new_to_old: 新第 i 行取旧第 perm[i] 行；old_to_new 为其逆。"""
    n = len(perm)
    old_to_new = [0] * n
    for new_i, old_i in enumerate(perm):
        old_to_new[old_i] = new_i
    return list(perm), old_to_new


def attention_demo(spec=None):
    spec = spec or default_attention_spec()
    X = spec['X']
    WQ, WK, WV = spec['WQ'], spec['WK'], spec['WV']
    allowed = spec['mask']
    causal_mask = spec['causal']
    n = len(X)
    if len(allowed) != n or any(len(r) != n for r in allowed):
        raise DataError('mask 必须是 n×n')
    for r in allowed:
        for x in r:
            if not isinstance(x, bool):
                raise DataError('mask 元素必须是布尔值（不接受 0/1 数字）')
    if len(causal_mask) != n or any(len(r) != n for r in causal_mask):
        raise DataError('causal mask 必须是 n×n')
    for r in causal_mask:
        for x in r:
            if not isinstance(x, bool):
                raise DataError('causal mask 元素必须是布尔值（不接受 0/1 数字）')
    temp = spec['temperature']
    if isinstance(temp, bool) or not isinstance(temp, (int, float)):
        raise DataError('temperature 必须是数值（不接受布尔或字符串）')
    temp = float(temp)
    if not math.isfinite(temp) or temp <= 0:
        raise DataError('temperature 必须是有限正数')
    scores = spec['stability_scores']
    if not isinstance(scores, list) or len(scores) < 2:
        raise DataError('stability_scores 必须是长度 ≥2 的数组')
    for i, x in enumerate(scores):
        if isinstance(x, bool) or not isinstance(x, (int, float)):
            raise DataError(f'stability_scores[{i}] 必须是数值')
        if not math.isfinite(float(x)):
            raise DataError(f'stability_scores[{i}] 必须是有限数')

    base = attention_forward(X, WQ, WK, WV)
    masked = attention_forward(X, WQ, WK, WV, mask=allowed)
    causal = attention_forward(X, WQ, WK, WV, mask=causal_mask)
    warm = attention_forward(X, WQ, WK, WV, temperature=temp)
    stable = softmax_rows(np.array([scores], dtype=np.float64))
    raw_perm = spec.get('perm')
    if not isinstance(raw_perm, list) or len(raw_perm) != n:
        raise DataError('perm 必须是长度 n 的整数数组')
    if any(isinstance(x, bool) or not isinstance(x, int) for x in raw_perm):
        raise DataError('perm 元素必须是整数，不接受布尔/浮点/字符串')
    perm = list(raw_perm)
    if sorted(perm) != list(range(n)):
        raise DataError('perm 必须是 0..n-1 的排列')
    perm_new_to_old, perm_old_to_new = _perm_maps(perm)
    Xp = [X[i] for i in perm]
    maskp = [[allowed[perm[i]][perm[j]] for j in range(n)] for i in range(n)]
    permuted = attention_forward(Xp, WQ, WK, WV, mask=maskp)
    equiv = np.allclose(permuted['O'], masked['O'][perm], atol=1e-12, rtol=0)
    # 图级读出：沿 token 轴（axis=0）求和/平均，得到 dv 维向量；逐分量核不变性。
    read_sum = masked['O'].sum(axis=0)
    read_mean = masked['O'].mean(axis=0)
    perm_sum = permuted['O'].sum(axis=0)
    perm_mean = permuted['O'].mean(axis=0)
    sum_inv = np.allclose(read_sum, perm_sum, atol=1e-12, rtol=0)
    mean_inv = np.allclose(read_mean, perm_mean, atol=1e-12, rtol=0)
    causal_perm = attention_forward(Xp, WQ, WK, WV, mask=causal_mask)
    causal_broken = not np.allclose(causal_perm['O'], causal['O'][perm], atol=1e-12, rtol=0)
    return {
        'spec': {'name': spec.get('name', 'custom'),
                 'X': X, 'WQ': WQ, 'WK': WK, 'WV': WV,
                 'dk': len(WQ[0]), 'dv': len(WV[0]), 'nq': n, 'nk': n,
                 'temperature': 1.0},
        'base': {'Q': _to_list(base['Q']), 'K': _to_list(base['K']), 'V': _to_list(base['V']),
                 'S': _to_list(base['S']), 'A': _to_list(base['A']), 'O': _to_list(base['O'])},
        'masked': {'allowed': allowed, 'S': _to_list(masked['S']), 'A': _to_list(masked['A']),
                   'O': _to_list(masked['O'])},
        'causal': {'allowed': causal_mask, 'A': _to_list(causal['A']), 'O': _to_list(causal['O'])},
        'temperature': {'T': temp, 'A': _to_list(warm['A']),
                        'row_sums': [float(x) for x in warm['A'].sum(axis=1)]},
        'stable': {'scores': [float(x) for x in scores],
                   'probs': [float(x) for x in stable[0]]},
        'readout': {'axis': 'token axis=0 -> dv 维向量',
                    'sum': _vec_to_list(read_sum), 'mean': _vec_to_list(read_mean),
                    'sum_invariant': bool(sum_inv), 'mean_invariant': bool(mean_inv),
                    'perm_sum': _vec_to_list(perm_sum), 'perm_mean': _vec_to_list(perm_mean)},
        'perm': {'perm_new_to_old': perm_new_to_old, 'perm_old_to_new': perm_old_to_new,
                 'O_base': _to_list(base['O']), 'O_masked': _to_list(masked['O']),
                 'O_perm_rows': _to_list(permuted['O']), 'equivariant': bool(equiv),
                 'sum_invariant': bool(sum_inv), 'mean_invariant': bool(mean_inv),
                 'causal_breaks': bool(causal_broken)},
    }


# ────────────────────────────────────────────────────────────────
# C 教学合成受控迁移
# ────────────────────────────────────────────────────────────────
N_SRC, N_TGT = 160, 60
N_TR, N_VAL, N_TE = 24, 12, 24
SEED_DATA, SEED_INIT = 20261227, 202612
SRC_STEPS, TGT_STEPS = 800, 300
ETA = 0.03
RIDGE_LAM = 0.01
SCHEMES = ['mean', 'ridge', 'scratch', 'freeze_A', 'finetune_A', 'freeze_B', 'finetune_B']
NEURAL = ['scratch', 'freeze_A', 'finetune_A', 'freeze_B', 'finetune_B']


def default_transfer_spec():
    return {
        'name': 'lec12-transfer-v1', 'dimensionless': True,
        'data_file': 'transfer_data.csv',
        'seeds': {'data': SEED_DATA, 'init': SEED_INIT},
        'n': {'source': N_SRC, 'target': N_TGT, 'target_train': N_TR,
              'target_val': N_VAL, 'target_test': N_TE},
        'formulas': {'srcA': 'sin(2*x1)+0.5*x2', 'srcB': 'sin(3*x2)-0.5*x1',
                     'target': '0.8*sin(2*x1)+0.3*x2+0.2+0.03*cos(7*x1+3*x2)'},
        'nn': {'arch': '2-6-1 tanh', 'params': 25, 'init_std': 0.3,
               'src_steps': SRC_STEPS, 'tgt_steps': TGT_STEPS, 'eta': ETA,
               'loss': 'sum(res^2)/(2n)'},
        'ridge': {'lambda': RIDGE_LAM, 'intercept_penalized': False},
        'schemes': SCHEMES,
        'selection': 'val MAE, earliest step on exact tie',
        'delta_eps': 1e-12,
    }


FORMULAS = {'srcA': 'sin(2*x1)+0.5*x2', 'srcB': 'sin(3*x2)-0.5*x1',
            'target': '0.8*sin(2*x1)+0.3*x2+0.2+0.03*cos(7*x1+3*x2)'}


DATA_COLUMNS = ['id', 'orig_row', 'split', 'x1', 'x2', 'y_srcA', 'y_srcB', 'y_target',
                'formula_srcA', 'formula_srcB', 'formula_target', 'canonical_identity']


def _data_num(txt, what, row_no):
    if txt is None or str(txt).strip() == '':
        raise DataError(f'transfer_data.csv 第 {row_no} 行 {what} 为空')
    try:
        v = float(txt)
    except ValueError as exc:
        raise DataError(f'transfer_data.csv 第 {row_no} 行 {what} 不是数值：{txt!r}') from exc
    if not math.isfinite(v):
        raise DataError(f'transfer_data.csv 第 {row_no} 行 {what} 非有限')
    return v


def load_transfer_data(spec, path=None):
    """读取冻结 CSV；核心不再现场生成数据。校验行号/ID/公式/划分/身份后返回数组。"""
    if spec['formulas'] != FORMULAS:
        raise DataError('transfer_spec 的公式与代码实现不一致：禁止只改 spec 不改实现')
    n_src = int(spec['n']['source'])
    n_tgt = int(spec['n']['target'])
    n_tr = int(spec['n']['target_train'])
    n_val = int(spec['n']['target_val'])
    n_te = int(spec['n']['target_test'])
    if n_tr + n_val + n_te != n_tgt:
        raise DataError('目标划分与总数不一致')
    p = Path(path) if path is not None else DATA / str(spec.get('data_file', 'transfer_data.csv'))
    if not p.is_file():
        raise DataError(f'缺少冻结数据文件：{p.name}')
    try:
        raw = p.read_bytes()
    except OSError as exc:
        raise DataError(f'读取冻结数据失败：{p.name}') from exc
    digest = hashlib.sha256(raw).hexdigest()
    text = raw.decode('utf-8')
    reader = csv.DictReader(text.splitlines())
    if reader.fieldnames != DATA_COLUMNS:
        raise DataError(f'CSV 列名不符：{reader.fieldnames!r}')
    rows = list(reader)
    if len(rows) != n_src + n_tgt:
        raise DataError(f'CSV 行数应为 {n_src + n_tgt}，收到 {len(rows)}')

    Xs, ysA, ysB = [], [], []
    Xt, yt = [], []
    src_ids, tgt_ids, canon_s, canon_t = [], [], [], []
    split_rows = {'source': [], 'target_train': [], 'target_val': [], 'target_test': []}
    for k, r in enumerate(rows):
        rno = k + 2
        sid = (r['id'] or '').strip()
        split = (r['split'] or '').strip()
        if split not in split_rows:
            raise DataError(f'CSV 第 {rno} 行 split 非法：{split!r}')
        try:
            orig = int(r['orig_row'])
        except (TypeError, ValueError) as exc:
            raise DataError(f'CSV 第 {rno} 行 orig_row 不是整数') from exc
        x1 = _data_num(r['x1'], 'x1', rno)
        x2 = _data_num(r['x2'], 'x2', rno)
        canon = f'{x1.hex()}|{x2.hex()}'
        if (r['canonical_identity'] or '').strip() != canon:
            raise DataError(f'CSV 第 {rno} 行 canonical_identity 与数值不符')
        if split == 'source':
            if len(tgt_ids) or Xt:
                raise DataError('CSV 源行必须全部排在目标行之前')
            if sid != f'S{orig:03d}' or not (0 <= orig < n_src):
                raise DataError(f'CSV 第 {rno} 行源 ID/行号不连续：{sid}/{orig}')
            ya = _data_num(r['y_srcA'], 'y_srcA', rno)
            yb = _data_num(r['y_srcB'], 'y_srcB', rno)
            if (r['y_target'] or '').strip() != '':
                raise DataError(f'CSV 第 {rno} 行源记录不应有 y_target')
            if (r['formula_srcA'] or '').strip() != FORMULAS['srcA'] or \
                    (r['formula_srcB'] or '').strip() != FORMULAS['srcB']:
                raise DataError(f'CSV 第 {rno} 行源公式与协议不符')
            if abs(ya - (math.sin(2.0 * x1) + 0.5 * x2)) > 1e-12:
                raise DataError(f'CSV 第 {rno} 行 y_srcA 与公式不符')
            if abs(yb - (math.sin(3.0 * x2) - 0.5 * x1)) > 1e-12:
                raise DataError(f'CSV 第 {rno} 行 y_srcB 与公式不符')
            Xs.append([x1, x2]); ysA.append(ya); ysB.append(yb)
            src_ids.append(sid); canon_s.append(canon); split_rows['source'].append(orig)
        else:
            if len(Xs) != n_src:
                raise DataError('CSV 目标行之前必须恰好有全部源行')
            if sid != f'T{orig:03d}' or not (0 <= orig < n_tgt):
                raise DataError(f'CSV 第 {rno} 行目标 ID/行号不连续：{sid}/{orig}')
            if (r['y_srcA'] or '').strip() != '' or (r['y_srcB'] or '').strip() != '':
                raise DataError(f'CSV 第 {rno} 行目标记录不应有源标签')
            if (r['formula_target'] or '').strip() != FORMULAS['target']:
                raise DataError(f'CSV 第 {rno} 行目标公式与协议不符')
            yy = _data_num(r['y_target'], 'y_target', rno)
            want = (0.8 * math.sin(2.0 * x1) + 0.3 * x2 + 0.2
                    + 0.03 * math.cos(7.0 * x1 + 3.0 * x2))
            if abs(yy - want) > 1e-12:
                raise DataError(f'CSV 第 {rno} 行 y_target 与公式不符')
            Xt.append([x1, x2]); yt.append(yy)
            tgt_ids.append(sid); canon_t.append(canon); split_rows[split].append(orig)
    if len(Xs) != n_src or len(Xt) != n_tgt:
        raise DataError(f'CSV 源/目标行数应为 {n_src}/{n_tgt}')
    if split_rows['target_train'] != list(range(0, n_tr)) or \
            split_rows['target_val'] != list(range(n_tr, n_tr + n_val)) or \
            split_rows['target_test'] != list(range(n_tr + n_val, n_tgt)):
        raise DataError('CSV 目标划分必须为连续 train/val/test，不得重排')
    if len(set(src_ids)) != n_src or len(set(tgt_ids)) != n_tgt:
        raise DataError('CSV ID 出现重复')
    if len(set(canon_s)) != n_src or len(set(canon_t)) != n_tgt:
        raise DataError('CSV canonical 身份出现重复')
    if set(src_ids) & set(tgt_ids) or set(canon_s) & set(canon_t):
        raise DataError('源/目标 ID 或 canonical 身份重叠')
    if set(split_rows['target_train']) & set(split_rows['target_val']) or \
            set(split_rows['target_train']) & set(split_rows['target_test']) or \
            set(split_rows['target_val']) & set(split_rows['target_test']):
        raise DataError('目标 train/val/test 行号重叠')
    return {
        'Xs': np.array(Xs, dtype=np.float64), 'ysA': np.array(ysA, dtype=np.float64),
        'ysB': np.array(ysB, dtype=np.float64), 'Xt': np.array(Xt, dtype=np.float64),
        'yt': np.array(yt, dtype=np.float64),
        'meta': {
            'file': p.name, 'sha256': digest, 'rows': len(rows),
            'source_rows': n_src, 'target_rows': n_tgt,
            'splits': {'source': n_src, 'target_train': n_tr, 'target_val': n_val,
                       'target_test': n_te},
            'source_ids': [src_ids[0], src_ids[-1]],
            'target_ids': [tgt_ids[0], tgt_ids[-1]],
            'id_unique': True, 'canonical_unique': True,
            'id_overlap': [], 'canonical_overlap': [],
            'target_split_disjoint': True,
            'canonical_definition': '2 个输入 float.hex 的有序对（教学数值身份）',
            'binding': 'run 只读本 CSV，不调用 make_data；逐行校验公式/行号/划分/身份',
        },
    }


def make_init(spec):
    std = float(spec['nn']['init_std'])
    rng = np.random.default_rng(int(spec['seeds']['init']))
    W1 = rng.normal(0.0, std, (2, 6))
    W2 = rng.normal(0.0, std, (6, 1))
    return {'W1': W1, 'b1': np.zeros(6), 'W2': W2, 'b2': np.zeros(1)}


def _clone(p):
    return {k: v.copy() for k, v in p.items()}


def forward(p, X):
    Z = X @ p['W1'] + p['b1']
    H = np.tanh(Z)
    P = (H @ p['W2'] + p['b2']).ravel()
    return P, H, Z


def loss_grad(p, X, y):
    n = X.shape[0]
    P, H, Z = forward(p, X)
    R = P - y
    loss = float(np.sum(R * R) / (2.0 * n))
    dP = (R / n)[:, None]
    gW2 = H.T @ dP
    gb2 = dP.sum(axis=0)
    dH = dP @ p['W2'].T
    dZ = dH * (1.0 - H * H)
    gW1 = X.T @ dZ
    gb1 = dZ.sum(axis=0)
    return loss, {'W1': gW1, 'b1': gb1, 'W2': gW2, 'b2': gb2}


def mae(p, X, y):
    P, _, _ = forward(p, X)
    return float(np.mean(np.abs(P - y)))


def rmse(p, X, y):
    P, _, _ = forward(p, X)
    return float(np.sqrt(np.mean((P - y) ** 2)))


def train_source(p0, X, y, steps, eta):
    """源预训练：每步 0..steps 都记录 loss（不抽样），并返回墙钟。"""
    p = _clone(p0)
    hist = []
    t0 = time.perf_counter()
    for step in range(steps + 1):
        loss, g = loss_grad(p, X, y)
        hist.append({'step': step, 'loss': loss})
        if step == steps:
            break
        for k in p:
            p[k] = p[k] - eta * g[k]
    seconds = time.perf_counter() - t0
    return p, hist, seconds


def train_target(p_start, Xtr, ytr, Xval, yval, mode, steps, eta):
    """mode: scratch | freeze | finetune。freeze 只更新 W2/b2，编码器梯度只诊断。
    返回 best 快照（val 选型）与 last（末步），两者分开；总优化步数始终 steps。"""
    p = _clone(p_start)
    frozen = ['W1', 'b1'] if mode == 'freeze' else []
    frozen_ref = {k: p[k].copy() for k in frozen}
    rows = []
    best_val = float('inf')
    best_snap = None
    for step in range(steps + 1):
        loss, g = loss_grad(p, Xtr, ytr)
        tr_mae = mae(p, Xtr, ytr)
        va_mae = mae(p, Xval, yval)
        enc_norm = float(math.sqrt(np.sum(g['W1'] ** 2) + np.sum(g['b1'] ** 2)))
        head_norm = float(math.sqrt(np.sum(g['W2'] ** 2) + np.sum(g['b2'] ** 2)))
        maxdelta = 0.0
        for k in frozen:
            maxdelta = max(maxdelta, float(np.max(np.abs(p[k] - frozen_ref[k]))))
        rows.append({'step': step, 'loss': loss, 'train_mae': tr_mae, 'val_mae': va_mae,
                     'grad_encoder_norm': enc_norm, 'grad_head_norm': head_norm,
                     'frozen_maxdelta': maxdelta})
        if best_snap is None or va_mae < best_val:
            best_val = va_mae
            best_snap = _clone(p)
        if step == steps:
            break
        for k in p:
            if k in frozen:
                continue
            p[k] = p[k] - eta * g[k]
    best = min(rows, key=lambda r: (r['val_mae'], r['step']))
    frozen_check = {}
    for k in frozen:
        frozen_check[f'{k}_maxdelta'] = float(np.max(np.abs(p[k] - frozen_ref[k])))
    for k in ('W2', 'b2'):
        frozen_check[f'{k}_maxdelta_from_start'] = float(np.max(np.abs(p[k] - _clone(p_start)[k])))
    return {'final': p, 'best': best_snap, 'rows': rows, 'best_step': best['step'],
            'best_val_mae': best['val_mae'], 'mode': mode,
            'trainable': 7 if mode == 'freeze' else 25,
            'grad_steps': steps, 'frozen': frozen, 'frozen_check': frozen_check}


def grad_check(p, X, y, eps=1e-6):
    """25 参数全梯度中心差分小诊断；只核给定小批量与给定参数点。"""
    base = _clone(p)
    loss, g = loss_grad(base, X, y)
    max_err = 0.0
    worst = None
    n = 0
    for k in ('W1', 'b1', 'W2', 'b2'):
        flat = base[k]
        for idx in np.ndindex(flat.shape):
            orig = float(flat[idx])
            flat[idx] = orig + eps
            lp, _ = loss_grad(base, X, y)
            flat[idx] = orig - eps
            lm, _ = loss_grad(base, X, y)
            flat[idx] = orig
            num = (lp - lm) / (2.0 * eps)
            err = abs(num - float(g[k][idx]))
            if err > max_err:
                max_err = err
                worst = {'param': k, 'index': list(idx), 'analytic': float(g[k][idx]),
                         'numeric': float(num)}
            n += 1
    return {'max_abs_err': max_err, 'n_params': n, 'eps': eps,
            'batch': int(X.shape[0]), 'worst': worst,
            'note': '给定参数点、给定小批量的中心差分；不是全数据/全训练过程证明'}


def ridge_fit(X, y, lam):
    n = X.shape[0]
    A = np.hstack([X, np.ones((n, 1))])
    G = A.T @ A / n
    reg = np.diag([lam, lam, 0.0])
    b = np.linalg.solve(G + reg, A.T @ y / n)
    return b


def ridge_pred(b, X):
    return np.hstack([X, np.ones((X.shape[0], 1))]) @ b


def _int_field(obj, key, lo, hi, where):
    value = obj.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or not lo <= value <= hi:
        raise DataError(f'{where}.{key} 必须是 [{lo},{hi}] 内整数，不接受布尔/浮点/字符串')
    return value


def _float_field(obj, key, lo, hi, where, strict_lo=False):
    value = obj.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DataError(f'{where}.{key} 必须是数值，不接受布尔/字符串')
    value = float(value)
    lower_ok = value > lo if strict_lo else value >= lo
    if not math.isfinite(value) or not lower_ok or value > hi:
        op = '>' if strict_lo else '>='
        raise DataError(f'{where}.{key} 必须为有限数且 {op}{lo}、≤{hi}')
    return value


def validate_transfer_spec(spec):
    """训练前完整预检；冻结数据身份不变，自定义步数仅支持 0—2000 的轻量边界。"""
    if not isinstance(spec, dict):
        raise DataError('transfer_spec 顶层必须是对象')
    for key in ('n', 'nn', 'ridge', 'seeds'):
        if not isinstance(spec.get(key), dict):
            raise DataError(f'transfer_spec.{key} 必须是对象')
    expected_n = default_transfer_spec()['n']
    if spec['n'] != expected_n:
        raise DataError('冻结 CSV 仅支持 source=160、target=60、train/val/test=24/12/24')
    _int_field(spec['seeds'], 'data', 0, 2**63 - 1, 'seeds')
    _int_field(spec['seeds'], 'init', 0, 2**63 - 1, 'seeds')
    _int_field(spec['nn'], 'src_steps', 0, 2000, 'nn')
    _int_field(spec['nn'], 'tgt_steps', 0, 2000, 'nn')
    _float_field(spec['nn'], 'eta', 0.0, 1.0, 'nn', strict_lo=True)
    _float_field(spec['nn'], 'init_std', 0.0, 10.0, 'nn', strict_lo=True)
    _float_field(spec['ridge'], 'lambda', 0.0, 1000.0, 'ridge')
    _float_field(spec, 'delta_eps', 0.0, 1.0, 'transfer_spec', strict_lo=True)
    if spec['nn'].get('arch') != '2-6-1 tanh' or spec['nn'].get('params') != 25:
        raise DataError('本实现仅支持 2-6-1 tanh、25 参数')
    if spec['nn'].get('loss') != 'sum(res^2)/(2n)':
        raise DataError('loss 与代码实现不一致')
    if spec.get('dimensionless') is not True:
        raise DataError('dimensionless 必须为 true')
    if spec.get('selection') != 'val MAE, earliest step on exact tie':
        raise DataError('selection 与冻结选型规则不一致')
    if spec.get('schemes') != SCHEMES:
        raise DataError('scheme 列表与实现不一致')
    if spec.get('formulas') != FORMULAS:
        raise DataError('transfer_spec 的公式与代码实现不一致：禁止只改 spec 不改实现')
    if spec['ridge'].get('intercept_penalized') is not False:
        raise DataError('ridge 截距必须不罚')


def transfer_demo(spec=None):
    spec = spec or default_transfer_spec()
    validate_transfer_spec(spec)
    eps = float(spec['delta_eps'])
    n_src = spec['n']['source']
    n_tgt = spec['n']['target']
    n_tr = spec['n']['target_train']
    n_val = spec['n']['target_val']
    n_te = spec['n']['target_test']
    src_steps = spec['nn']['src_steps']
    tgt_steps = spec['nn']['tgt_steps']
    eta = float(spec['nn']['eta'])
    lam = float(spec['ridge']['lambda'])

    d = load_transfer_data(spec)
    Xs, Xt = d['Xs'], d['Xt']
    ysA, ysB, yt = d['ysA'], d['ysB'], d['yt']
    p0 = make_init(spec)
    tr = slice(0, n_tr)
    va = slice(n_tr, n_tr + n_val)
    te = slice(n_tr + n_val, n_tgt)
    Xtr, ytr = Xt[tr], yt[tr]
    Xval, yval = Xt[va], yt[va]
    Xte, yte = Xt[te], yt[te]

    pA, histA, secA = train_source(p0, Xs, ysA, src_steps, eta)
    pB, histB, secB = train_source(p0, Xs, ysB, src_steps, eta)
    src_seconds = secA + secB

    results = {}
    curves = {}
    costs = {}

    t = time.perf_counter()
    mu = float(ytr.mean())
    results['mean'] = {'pred_val': np.full(n_val, mu), 'pred_te': np.full(n_te, mu),
                       'params': 1, 'trainable': 1, 'best_step': None, 'grad_steps': 0,
                       'fit': '闭式：目标 train 均值'}
    costs['mean'] = time.perf_counter() - t

    t = time.perf_counter()
    b = ridge_fit(Xtr, ytr, lam)
    results['ridge'] = {'pred_val': ridge_pred(b, Xval), 'pred_te': ridge_pred(b, Xte),
                        'params': 3, 'trainable': 3, 'best_step': None, 'grad_steps': 0,
                        'fit': '闭式：含截距，w 罚 0.01', 'coef': [float(x) for x in b]}
    costs['ridge'] = time.perf_counter() - t

    for name in NEURAL:
        t = time.perf_counter()
        if name == 'scratch':
            start = {k: v.copy() for k, v in p0.items()}
            mode = 'scratch'
        else:
            mode, src = name.split('_')
            sp = pA if src == 'A' else pB
            start = {'W1': sp['W1'].copy(), 'b1': sp['b1'].copy(),
                     'W2': p0['W2'].copy(), 'b2': p0['b2'].copy()}
        out = train_target(start, Xtr, ytr, Xval, yval, mode, tgt_steps, eta)
        best = out['best'] if out['best'] is not None else out['final']
        results[name] = {'pred_val': forward(best, Xval)[0], 'pred_te': forward(best, Xte)[0],
                         'params': 25, 'trainable': out['trainable'],
                         'best_step': out['best_step'], 'best_val_mae': out['best_val_mae'],
                         'grad_steps': out['grad_steps'], 'fit': '目标 24 train 全批量 GD',
                         'best': best, 'last': out['final'], 'start': start, 'mode': mode,
                         'frozen_check': out['frozen_check']}
        curves[name] = out['rows']
        costs[name] = time.perf_counter() - t

    val_mae = {k: float(np.mean(np.abs(v['pred_val'] - yval))) for k, v in results.items()}
    order = {k: i for i, k in enumerate(SCHEMES)}
    best_scheme = min(SCHEMES, key=lambda k: (val_mae[k], order[k]))

    preds = []
    for k in SCHEMES:
        pairs = [('val', [f'T{i:03d}' for i in range(n_tr, n_tr + n_val)], yval,
                  results[k]['pred_val']),
                 ('test', [f'T{i:03d}' for i in range(n_tr + n_val, n_tgt)], yte,
                  results[k]['pred_te'])]
        for split, ids, yy, pp in pairs:
            for sid, a, b_ in zip(ids, yy, pp):
                preds.append({'scheme': k, 'split': split, 'id': sid,
                              'target': float(a), 'pred': float(b_)})

    metrics = {}
    for k in SCHEMES:
        metrics[k] = {
            'val': {'n': n_val, 'mae': float(np.mean(np.abs(results[k]['pred_val'] - yval))),
                    'rmse': float(np.sqrt(np.mean((results[k]['pred_val'] - yval) ** 2)))},
            'test': {'n': n_te, 'mae': float(np.mean(np.abs(results[k]['pred_te'] - yte))),
                     'rmse': float(np.sqrt(np.mean((results[k]['pred_te'] - yte) ** 2)))},
            'params': results[k]['params'], 'trainable': results[k]['trainable'],
            'selected_step': results[k]['best_step'],
            'grad_steps': results[k]['grad_steps'],
            'fit': results[k]['fit'],
        }
        if 'coef' in results[k]:
            metrics[k]['coef'] = results[k]['coef']
        if k in NEURAL:
            metrics[k]['final_step_val_mae'] = float(curves[k][-1]['val_mae'])
            metrics[k]['frozen_check'] = results[k]['frozen_check']

    deltas = {}
    for k in ('freeze_A', 'finetune_A', 'freeze_B', 'finetune_B'):
        v = metrics[k]['val']['mae'] - metrics['scratch']['val']['mae']
        deltas[k] = v
        metrics[k]['delta_val_vs_scratch'] = v
        metrics[k]['verdict'] = ('改善' if v < -eps else ('劣化' if v > eps else '近似相同'))
        metrics[k]['delta_val_vs_ridge'] = metrics[k]['val']['mae'] - metrics['ridge']['val']['mae']

    curves_out = []
    for k in NEURAL:
        for r in curves[k]:
            curves_out.append({'scheme': k, 'step': r['step'], 'loss': r['loss'],
                               'train_mae': r['train_mae'], 'val_mae': r['val_mae'],
                               'grad_encoder_norm': r['grad_encoder_norm'],
                               'grad_head_norm': r['grad_head_norm'],
                               'frozen_maxdelta': r['frozen_maxdelta']})

    def arr(p):
        out = {}
        for k, v in p.items():
            a = np.asarray(v)
            out[k] = [[float(x) for x in row] for row in a] if a.ndim == 2 else [float(x) for x in a]
        return out

    gc = grad_check(results['finetune_A']['start'], Xtr[:3], ytr[:3])
    gc['scheme'] = 'finetune_A_start'

    target_updates = {k: int(metrics[k]['grad_steps'] * metrics[k]['trainable'])
                      for k in NEURAL}
    target_updates['mean'] = 1
    target_updates['ridge'] = 3
    return {
        'protocol': spec,
        'data_binding': d['meta'],
        'metrics': metrics,
        'main_scheme': best_scheme,
        'deltas': deltas,
        'identity': {
            'source_ids': d['meta']['source_ids'],
            'target_ids': d['meta']['target_ids'],
            'id_overlap': d['meta']['id_overlap'],
            'canonical_overlap': d['meta']['canonical_overlap'],
            'canonical_definition': d['meta']['canonical_definition'],
            'source_ab_share_inputs': True,
            'target_val_test_used_in_source': False,
            'source_rows': n_src, 'target_rows': n_tgt,
            'target_split_sizes': {'train': n_tr, 'val': n_val, 'test': n_te},
            'id_unique': True, 'canonical_unique': True, 'target_split_disjoint': True,
        },
        'costs': {
            'source_A_seconds': secA,
            'source_B_seconds': secB,
            'source_total_seconds': src_seconds,
            'per_scheme_seconds': {k: float(v) for k, v in costs.items()},
            'source_steps_each': src_steps, 'target_steps': tgt_steps,
            'source_samples_per_step': n_src, 'target_samples_per_step': n_tr,
            'source_param_updates_each': src_steps * 25,
            'source_param_updates_total': 2 * src_steps * 25,
            'target_param_updates': target_updates,
            'source_reuse': ('四个迁移方案各自复用一次对应源的 800 步预训练；'
                             'A/B 源成本各记一次，不把复用记为零成本，也不重复累加'),
            'note': '同目标步数只是受控更新预算，不等 FLOP/墙钟/全生命周期成本',
        },
        'grad_check': gc,
        'source_final': {'A': arr(pA), 'B': arr(pB)},
        'initial': arr(p0),
        'target_start': {k: arr(results[k]['start']) for k in NEURAL},
        'selected': {k: arr(results[k]['best']) for k in NEURAL},
        'last': {k: arr(results[k]['last']) for k in NEURAL},
        'selected_scheme': best_scheme,
        'source_curves': {'A': histA, 'B': histB},
        'predictions': preds,
        'curves': curves_out,
        'first_target_rows': {
            'T000': {'x': [float(x) for x in Xt[0]], 'y': float(yt[0])},
            'T024': {'x': [float(x) for x in Xt[n_tr]], 'y': float(yval[0])},
        },
    }


# ────────────────────────────────────────────────────────────────
# D 生成评价卡
# ────────────────────────────────────────────────────────────────
CANDIDATES = [
    {'id': 'g1', 'label': 'A', 'valid': True},
    {'id': 'g2', 'label': 'A', 'valid': True},
    {'id': 'g3', 'label': 'B', 'valid': True},
    {'id': 'g4', 'label': 'C', 'valid': True},
    {'id': 'g5', 'label': 'D', 'valid': True},
    {'id': 'g6', 'label': 'E', 'valid': True},
    {'id': 'g7', 'label': None, 'valid': False},
    {'id': 'g8', 'label': None, 'valid': False},
]
REFERENCE = ['A', 'B', 'Z']
UNIVERSE = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H']
PROXY = {'C': 0.2, 'D': 0.7, 'E': 0.4}
THRESHOLD = 0.5


def default_generation_spec():
    return {
        'name': 'lec12-generation-eval-v1',
        'candidates': [dict(c) for c in CANDIDATES],
        'reference_train': list(REFERENCE),
        'label_universe': list(UNIVERSE),
        'proxy_scores': dict(PROXY),
        'proxy_threshold': THRESHOLD,
        'unevaluated': {'stability': '未评估', 'synthesizability': '未评估',
                        'experiment': '未评估'},
    }


def generation_demo(spec=None):
    spec = spec or default_generation_spec()
    if not isinstance(spec, dict):
        raise DataError('generation_spec 顶层必须是对象')
    cands = spec.get('candidates')
    if not isinstance(cands, list) or not cands:
        raise DataError('candidates 必须是非空数组')
    if len(cands) > 10000:
        raise DataError('candidates 超过教学上限 10000')
    seen = set()
    for i, c in enumerate(cands):
        if not isinstance(c, dict) or 'id' not in c or 'valid' not in c:
            raise DataError(f'candidates[{i}] 缺 id/valid')
        if not isinstance(c['id'], str) or not c['id']:
            raise DataError(f'candidates[{i}].id 必须是非空字符串')
        if c['id'] in seen:
            raise DataError(f'候选 id 重复：{c["id"]}')
        seen.add(c['id'])
        if not isinstance(c['valid'], bool):
            raise DataError(f'{c["id"]} 的 valid 必须是布尔值')
        if c['valid']:
            if not isinstance(c.get('label'), str) or not c['label']:
                raise DataError(f'{c["id"]} 有效但缺 canonical 标签')
        elif c.get('label') not in (None, ''):
            raise DataError(f'{c["id"]} 无效却带标签')
    ref = spec.get('reference_train')
    universe = spec.get('label_universe')
    for name, values in (('reference_train', ref), ('label_universe', universe)):
        if not isinstance(values, list) or any(not isinstance(x, str) or not x for x in values):
            raise DataError(f'{name} 必须是字符串数组')
        if len(set(values)) != len(values):
            raise DataError(f'{name} 出现重复')
    proxy = spec.get('proxy_scores')
    if not isinstance(proxy, dict):
        raise DataError('proxy_scores 必须是对象')
    for key, value in proxy.items():
        if not isinstance(key, str) or not key:
            raise DataError('proxy_scores 的键必须是非空字符串')
        _float_field(proxy, key, -1e100, 1e100, 'proxy_scores')
    thr = _float_field(spec, 'proxy_threshold', -1e100, 1e100, 'generation_spec')
    valid = [c for c in cands if c['valid']]
    if not valid:
        raise DataError('至少需要 1 条教学 valid=true；零有效时去重/新颖比例未定义，本入口明确拒绝')
    labels = [c['label'] for c in valid]
    uniq = sorted(set(labels))
    novel = [x for x in uniq if x not in ref]
    covered = [x for x in uniq if x in universe]
    scored = [x for x in novel if x in proxy]
    passed = [x for x in scored if float(proxy[x]) < thr]

    def ratio(num, den, undefined_status):
        return {'num': num, 'den': den,
                'value': (num / den) if den else None,
                'status': 'defined' if den else undefined_status}

    validity = ratio(len(valid), len(cands), 'undefined/no_candidates')
    unique_valid = ratio(len(uniq), len(valid), 'undefined/no_valid')
    unique_valid['labels'] = uniq
    novelty = ratio(len(novel), len(uniq), 'undefined/no_unique')
    novelty.update(labels=novel, definition='唯一教学有效标记候选相对参考训练集的补集')
    coverage = ratio(len(covered), len(universe), 'undefined/empty_universe')
    coverage.update(labels=covered, reference_set='spec.label_universe 给定的教学标签全集')
    proxy_out = ratio(len(passed), len(scored), 'undefined/no_scored')
    proxy_out.update(scores=proxy, threshold=thr, scored=scored, passed=passed,
                     unit='无量纲教学分数，不是能量/稳定性/合成概率')
    return {
        'spec_name': spec.get('name', 'custom'),
        'candidates': cands,
        'reference_train': ref,
        'label_universe': universe,
        'validity': validity,
        'unique_valid': unique_valid,
        'novelty': novelty,
        'coverage': coverage,
        'proxy': proxy_out,
        'unevaluated': spec['unevaluated'],
        'note': 'valid 只是预先给定的教学布尔标记，不是真实化学语法/结构解析；覆盖不是高维分布完整覆盖；新颖不等于可合成。',
    }


def run_all(attn_spec=None, transfer_spec=None, gen_spec=None):
    return {
        'info_vae': {'info': info_demo(), 'vae': vae_demo()},
        'attention': attention_demo(attn_spec),
        'transfer': transfer_demo(transfer_spec),
        'generation': generation_demo(gen_spec),
    }


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


if __name__ == '__main__':
    r = run_all()
    print(json.dumps({'H': r['info_vae']['info']['H_bit'], 'CE': r['info_vae']['info']['CE_bit'],
                      'KL': r['info_vae']['info']['KL_pq_bit'],
                      'vae_total': r['info_vae']['vae']['total_sum'],
                      'main': r['transfer']['main_scheme'],
                      'gen_valid': r['generation']['validity']['value']}, ensure_ascii=False, indent=1))
