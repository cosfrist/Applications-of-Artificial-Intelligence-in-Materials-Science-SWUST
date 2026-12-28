# -*- coding: utf-8 -*-
"""第 11 讲核心教学计算（纯 NumPy + 标准库，CPU 离线）。

四组冻结协议 + 通用图入口：
  A 单样本 MLP 前向/反向、完整 9 参数计算图反向累积（正确 sub/neg）、一次更新
  B 1-8-1 tanh 小训练曲线（合成数据，非材料性能）
  C 一维周期图：几何生成边、显式节点/坐标/边索引张量、消息/聚合/更新/读出、
    双射重编号（显式原/新边索引）、严格参数校验与边界拒绝
  D 5x5 输入的两通道互相关、尺寸/参数计数、池化、教学 IoU

原始输出保留 Python float 全精度；显示格式化在 PPT/讲义层做。
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent / 'data'
SPEC_PATH = DATA / 'gnn_spec.json'

# ---------------------------------------------------------------- A 单样本 MLP

X = np.array([[1.0, 2.0]])
W1 = np.array([[0.1, 0.2], [0.3, 0.4]])
B1 = np.array([0.1, -0.1])
W2 = np.array([[0.5], [-0.25]])
B2 = np.array([0.1])
Y = 1.0


def mlp_forward(W1_, B1_, W2_, B2_, X_=X):
    Z = X_ @ W1_ + B1_
    H = np.maximum(Z, 0.0)
    pred = (H @ W2_ + B2_)[0, 0]
    return Z, H, float(pred)


def mlp_loss(pred, y=Y):
    return 0.5 * (pred - y) ** 2


def mlp_backward(W1_, B1_, W2_, B2_, X_=X, y=Y):
    Z, H, pred = mlp_forward(W1_, B1_, W2_, B2_, X_)
    resid = pred - y
    dW2 = H.T * resid
    db2 = np.array([resid])
    dZ = resid * W2_.T * (Z > 0)
    dW1 = X_.T @ dZ
    db1 = dZ[0]
    dX = dZ @ W1_.T
    return {'Z': Z, 'H': H, 'pred': pred, 'resid': resid, 'loss': mlp_loss(pred, y),
            'dW1': dW1, 'db1': db1, 'dW2': dW2, 'db2': db2, 'dZ': dZ, 'dX': dX}


def _flat_params(W1_, B1_, W2_, B2_):
    return np.concatenate([W1_.ravel(), B1_.ravel(), W2_.ravel(), B2_.ravel()])


def _unflat(v):
    return v[0:4].reshape(2, 2), v[4:6], v[6:8].reshape(2, 1), np.array([v[8]])


def _loss_of(v):
    W1_, B1_, W2_, B2_ = _unflat(v)
    _, _, pred = mlp_forward(W1_, B1_, W2_, B2_)
    return mlp_loss(pred)


def finite_diff(eps=1e-5):
    base = _flat_params(W1, B1, W2, B2)
    numeric = np.zeros_like(base)
    for i in range(base.size):
        plus = base.copy(); plus[i] += eps
        minus = base.copy(); minus[i] -= eps
        numeric[i] = (_loss_of(plus) - _loss_of(minus)) / (2 * eps)
    b = mlp_backward(W1, B1, W2, B2)
    analytic = _flat_params(b['dW1'], b['db1'], b['dW2'], b['db2'])
    return {'eps': eps, 'analytic': analytic.tolist(), 'numeric': numeric.tolist(),
            'abs_err': np.abs(analytic - numeric).tolist(),
            'max_abs_err': float(np.max(np.abs(analytic - numeric)))}


def mlp_update(eta=0.1):
    b = mlp_backward(W1, B1, W2, B2)
    W1n = W1 - eta * b['dW1']; B1n = B1 - eta * b['db1']
    W2n = W2 - eta * b['dW2']; B2n = B2 - eta * b['db2']
    _, _, pred2 = mlp_forward(W1n, B1n, W2n, B2n)
    return {'eta': eta, 'pred_before': b['pred'], 'loss_before': b['loss'],
            'pred_after': pred2, 'loss_after': mlp_loss(pred2),
            'W1': W1n.tolist(), 'b1': B1n.tolist(), 'W2': W2n.tolist(), 'b2': B2n.tolist()}


# ------------------------------------------------------- 完整 9 参数计算图 + 反传

class Node:
    __slots__ = ('v', 'g', 'parents', 'op')

    def __init__(self, v, parents=(), op=''):
        self.v = float(v)
        self.g = 0.0
        self.parents = parents
        self.op = op


def _topo(root):
    seen, order = set(), []

    def visit(n):
        if id(n) in seen:
            return
        seen.add(id(n))
        for p in n.parents:
            visit(p)
        order.append(n)

    visit(root)
    return order


def backward(root):
    for n in _topo(root):
        n.g = 0.0
    root.g = 1.0
    for n in reversed(_topo(root)):
        if not n.parents:
            continue
        if n.op == 'add':
            a, b = n.parents
            a.g += n.g; b.g += n.g
        elif n.op == 'sub':
            a, b = n.parents
            a.g += n.g; b.g -= n.g
        elif n.op == 'mul':
            a, b = n.parents
            a.g += n.g * b.v; b.g += n.g * a.v
        elif n.op == 'relu':
            a, = n.parents
            a.g += n.g * (1.0 if n.v > 0 else 0.0)


def _add(a, b):
    return Node(a.v + b.v, (a, b), 'add')


def _sub(a, b):
    return Node(a.v - b.v, (a, b), 'sub')


def _mul(a, b):
    return Node(a.v * b.v, (a, b), 'mul')


def _relu(a):
    return Node(max(a.v, 0.0), (a,), 'relu')


def autodiff_demo():
    """完整 9 参数 A 网络的标量计算图；另含共享节点 u=x*x+x。"""
    x1 = Node(1.0); x2 = Node(2.0)
    w11 = Node(0.1); w12 = Node(0.2); w21 = Node(0.3); w22 = Node(0.4)
    b11 = Node(0.1); b12 = Node(-0.1)
    v1 = Node(0.5); v2 = Node(-0.25); b2 = Node(0.1); y = Node(1.0)

    z1 = _add(_add(_mul(x1, w11), _mul(x2, w21)), b11)
    z2 = _add(_add(_mul(x1, w12), _mul(x2, w22)), b12)
    h1 = _relu(z1); h2 = _relu(z2)
    pred = _add(_add(_mul(h1, v1), _mul(h2, v2)), b2)
    d = _sub(pred, y)
    sq = _mul(d, d)
    c05 = Node(0.5)
    loss = _mul(c05, sq)
    backward(loss)

    # 共享节点例
    xs = Node(2.0)
    a = _mul(xs, xs)
    u = _add(a, xs)
    backward(u)

    return {
        'graph': {'loss': loss.v, 'pred': pred.v, 'resid': d.v,
                  'dW1': [[w11.g, w12.g], [w21.g, w22.g]],
                  'db1': [b11.g, b12.g], 'dW2': [[v1.g], [v2.g]], 'db2': b2.g,
                  'dy': y.g, 'dZ': [z1.g, z2.g]},
        'shared': {'u': u.v, 'du_dx': xs.g},
        'nodes': len(_topo(loss)),
        'note': '纯 Python 标量图（add/sub/mul/ReLU），不是 torch/框架 autograd',
    }


# --------------------------------------------------------------- B 小训练曲线

def train_curve(steps=400, eta=0.03, seed=202611):
    xtr = np.array([-1.0, -0.6, -0.2, 0.2, 0.6, 1.0])
    xva = np.array([-0.8, -0.4, 0.0, 0.4, 0.8])

    def f(x):
        return np.sin(3 * x) + 0.1 * np.cos(7 * x)

    ytr, yva = f(xtr), f(xva)
    rng = np.random.default_rng(seed)
    W1_ = rng.normal(0, 0.3, size=(1, 8))
    W2_ = rng.normal(0, 0.3, size=(8, 1))
    b1_ = np.zeros((1, 8)); b2_ = np.zeros((1, 1))

    def fwd(x):
        z = x.reshape(-1, 1) @ W1_ + b1_
        h = np.tanh(z)
        return z, h, h @ W2_ + b2_

    def loss(p, y):
        e = p.ravel() - y
        return float(np.sum(e * e) / (2 * len(y)))

    rows = []
    z, h, p = fwd(xtr); _, _, pv = fwd(xva)
    rows.append({'epoch': 0, 'train': loss(p, ytr), 'val': loss(pv, yva)})
    for ep in range(1, steps + 1):
        z, h, p = fwd(xtr)
        e = p.ravel() - ytr
        g = (e / len(ytr)).reshape(-1, 1)
        gW2 = h.T @ g
        gb2 = g.sum(axis=0, keepdims=True)
        gh = g @ W2_.T
        gz = gh * (1 - h ** 2)
        gW1 = xtr.reshape(-1, 1).T @ gz
        gb1 = gz.sum(axis=0, keepdims=True)
        W1_ -= eta * gW1; b1_ -= eta * gb1; W2_ -= eta * gW2; b2_ -= eta * gb2
        z, h, p = fwd(xtr); _, _, pv = fwd(xva)
        rows.append({'epoch': ep, 'train': loss(p, ytr), 'val': loss(pv, yva)})
    best = min(rows, key=lambda r: (r['val'], r['epoch']))
    return {
        'rows': rows,
        'best_epoch': best['epoch'], 'best_val': best['val'],
        'final_train': rows[-1]['train'], 'final_val': rows[-1]['val'],
        'n_params': int(W1_.size + b1_.size + W2_.size + b2_.size),
        'seed': seed, 'eta': eta, 'steps': steps,
        'train_x': xtr.tolist(), 'val_x': xva.tolist(),
    }


# --------------------------------------------------- C 通用图入口（显式输入）

class GraphError(ValueError):
    pass


MAX_N, MAX_E = 2000, 200000
MAX_CANDIDATES = 2000000
MAX_SHIFT = 200000
MAX_CUTOFF = 100.0
MAX_LATTICE = 1.0e6
MIN_LATTICE = 1.0e-6
MAX_SPEC_BYTES = 4 * 1024 * 1024
PARAM_KEYS = ('Wm', 'Ws', 'u', 'b', 'readout', 'offset')
DEFAULT_PARAMS = {'Wm': [[1.0, 0.5], [-0.5, 1.0]], 'u': [0.1, -0.2],
                  'Ws': [[1.0, 0.0], [0.0, 1.0]], 'b': [0.2, 0.1],
                  'readout': [0.3, -0.2], 'offset': 0.05}
UNIT_OK = {'angstrom': 'angstrom', 'ångström': 'angstrom', 'ang': 'angstrom',
           'å': 'angstrom', 'a': 'angstrom'}


def _num(v, what):
    """严格数值：拒绝 bool / 字符串；超大整数转 float 溢出也拒绝。"""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise GraphError(f'{what} 必须是数值（不接受布尔或字符串，收到 {v!r}）')
    try:
        f = float(v)
    except OverflowError as exc:
        raise GraphError(f'{what} 超出双精度范围（收到超大整数 {v!r}）') from exc
    if not math.isfinite(f):
        raise GraphError(f'{what} 必须是有限数（收到 {v!r}）')
    return f


def _vec(v, n, what):
    if not isinstance(v, list) or len(v) != n:
        raise GraphError(f'{what} 必须是长度 {n} 的数组')
    return [_num(x, f'{what}[{i}]') for i, x in enumerate(v)]


def _matrix(v, n, m, what):
    if not isinstance(v, list) or len(v) != n:
        raise GraphError(f'{what} 必须是 {n}×{m} 数组')
    return [_vec(row, m, f'{what}[{i}]') for i, row in enumerate(v)]


def _unit(raw):
    """继承第 5 讲契约：只接受 Å 的别名；nm 不静默换算。"""
    if not isinstance(raw, str):
        raise GraphError(f'unit 必须是字符串（如 angstrom），收到 {raw!r}')
    key = raw.strip().lower()
    if key in UNIT_OK:
        return 'angstrom'
    if key in ('nm', 'nanometer'):
        raise GraphError("unit='nm' 不被静默接受：本核心按 Å 计算并按 Å 输出；"
                         '请先把晶格与截断数值乘 10 换成 Å')
    raise GraphError(f'未知单位 {raw!r}：只支持 angstrom / Å / A（不换算其它单位）')


def validate_params(params):
    if not isinstance(params, dict):
        raise GraphError('params 必须是对象')
    for k in PARAM_KEYS:
        if k not in params:
            raise GraphError(f'params 缺 {k}')
    Wm = _matrix(params['Wm'], 2, 2, 'params.Wm')
    Ws = _matrix(params['Ws'], 2, 2, 'params.Ws')
    u = _vec(params['u'], 2, 'params.u')
    b = _vec(params['b'], 2, 'params.b')
    readout = _vec(params['readout'], 2, 'params.readout')
    offset = _num(params['offset'], 'params.offset')
    return {'Wm': Wm, 'Ws': Ws, 'u': u, 'b': b, 'readout': readout, 'offset': offset}


def validate_nodes(nodes, need_h=True):
    if not isinstance(nodes, list) or not nodes:
        raise GraphError('节点集不能为空')
    if len(nodes) > MAX_N:
        raise GraphError(f'节点数 {len(nodes)} 超过教学上限 {MAX_N}')
    ids = []
    for idx, n in enumerate(nodes):
        if not isinstance(n, dict):
            raise GraphError(f'nodes[{idx}] 必须是对象')
        if 'id' not in n:
            raise GraphError(f'nodes[{idx}] 缺 id')
        nid = n['id']
        if not isinstance(nid, str) or not nid.strip():
            raise GraphError(f'nodes[{idx}].id 必须是非空字符串')
        if nid in ids:
            raise GraphError(f'节点 id 重复：{nid!r}')
        ids.append(nid)
        if 'frac' not in n:
            raise GraphError(f'节点 {nid} 缺 frac 坐标')
        frac = _num(n['frac'], f'节点 {nid} 的 frac')
        if not (0.0 <= frac < 1.0):
            raise GraphError(f'节点 {nid} 的 frac 必须落在 [0,1)，收到 {frac!r}')
        if need_h:
            if 'h' not in n:
                raise GraphError(f'节点 {nid} 缺 h 特征')
            _vec(n['h'], 2, f'节点 {nid} 的 h')
    return ids


def _range_checks(a, cutoff):
    if not (MIN_LATTICE <= a <= MAX_LATTICE):
        raise GraphError(f'lattice={a} 超出 [{MIN_LATTICE}, {MAX_LATTICE}] Å')
    if not (0.0 < cutoff <= MAX_CUTOFF):
        raise GraphError(f'cutoff={cutoff} 超出 (0, {MAX_CUTOFF}] Å')


def _candidate_checks(n, a, cutoff):
    """枚举前先按 节点对 × 像 估算；超限直接拒绝，不先跑巨大循环。"""
    nmax = int(math.ceil(cutoff / a)) + 1
    if nmax > MAX_SHIFT:
        raise GraphError(f'像范围 |n|≤{nmax} 超过上限 {MAX_SHIFT}')
    checks = n * n * (2 * nmax + 1)
    if checks > MAX_CANDIDATES:
        raise GraphError(f'枚举规模 {n}×{n}×{2 * nmax + 1}≈{checks} 超过教学上限 '
                         f'{MAX_CANDIDATES}；请缩小截断或节点数')
    return nmax


def validate_spec(spec):
    if not isinstance(spec, dict):
        raise GraphError('spec 必须是对象')
    nodes = spec.get('nodes'); edges = spec.get('edges'); params = spec.get('params')
    ids = validate_nodes(nodes)
    lattice = spec.get('lattice')
    if lattice is not None:
        lattice = _num(lattice, 'lattice')
        if not (MIN_LATTICE <= lattice <= MAX_LATTICE):
            raise GraphError('lattice 超出教学范围')
    cutoff = spec.get('cutoff')
    if cutoff is not None:
        cutoff = _num(cutoff, 'cutoff')
        if not (0.0 < cutoff <= MAX_CUTOFF):
            raise GraphError('cutoff 超出教学范围')
    if not isinstance(edges, list):
        raise GraphError('edges 必须是数组')
    if len(edges) > MAX_E:
        raise GraphError('边数超过教学上限')
    seen = set()
    for e in edges:
        if not isinstance(e, dict):
            raise GraphError('边必须是对象')
        for k in ('center', 'neighbor', 'shift', 'distance'):
            if k not in e:
                raise GraphError(f'边缺字段 {k}')
        if e['center'] not in ids or e['neighbor'] not in ids:
            raise GraphError('边的端点不在节点集')
        if not isinstance(e['shift'], int) or isinstance(e['shift'], bool):
            raise GraphError('shift 必须是整数')
        d = _num(e['distance'], 'distance')
        if d <= 0:
            raise GraphError('distance 必须是有限正数')
        if e['center'] == e['neighbor'] and e['shift'] == 0:
            raise GraphError('零像自身自环非法')
        key = (e['center'], e['neighbor'], e['shift'])
        if key in seen:
            raise GraphError('完全重复的三元组')
        seen.add(key)
    validate_params(params)
    return spec


def build_edges(nodes, lattice, cutoff):
    """由一维周期几何真实枚举边：0 < |x_j + n·a − x_i| < cutoff，排除 i=j,n=0。"""
    validate_nodes(nodes, need_h=False)
    a = _num(lattice, 'lattice')
    cutoff = _num(cutoff, 'cutoff')
    _range_checks(a, cutoff)
    nmax = _candidate_checks(len(nodes), a, cutoff)
    xs = [_num(n['frac'], 'frac') * a for n in nodes]
    edges = []
    for i, ni in enumerate(nodes):
        for j, nj in enumerate(nodes):
            for n in range(-nmax, nmax + 1):
                if i == j and n == 0:
                    continue
                d = abs(xs[j] + n * a - xs[i])
                if 0.0 < d < cutoff:
                    edges.append({'center': ni['id'], 'neighbor': nj['id'],
                                  'shift': int(n), 'distance': d})
                    if len(edges) > MAX_E:
                        raise GraphError('边数超过教学上限')
    return edges


def load_spec_file(path=SPEC_PATH):
    """读取显式图/模型 JSON：先完整校验，再按几何生成边（不手写边表）。"""
    p = Path(path)
    try:
        size = p.stat().st_size
    except FileNotFoundError as exc:
        raise GraphError(f'图输入文件不存在：{p.name}') from exc
    except OSError as exc:
        raise GraphError(f'图输入路径不可读：{p.name}') from exc
    if not p.is_file():
        raise GraphError(f'图输入不是文件：{p.name}')
    if size > MAX_SPEC_BYTES:
        raise GraphError(f'图输入文件 {size} B 超过上限 {MAX_SPEC_BYTES} B')
    try:
        raw = json.loads(p.read_text(encoding='utf-8'))
    except IsADirectoryError as exc:
        raise GraphError(f'图输入不是文件：{p.name}') from exc
    except UnicodeDecodeError as exc:
        raise GraphError('图输入不是 UTF-8 文本') from exc
    except json.JSONDecodeError as exc:
        raise GraphError(f'图输入 JSON 解析失败：{exc.msg}') from exc
    except OSError as exc:
        raise GraphError(f'图输入读取失败：{p.name}') from exc
    if not isinstance(raw, dict):
        raise GraphError('图输入顶层必须是对象')
    dim = raw.get('dim', 1)
    if isinstance(dim, bool) or not isinstance(dim, int) or dim != 1:
        raise GraphError(f'dim 只接受整数 1（布尔不算），收到 {dim!r}')
    unit = _unit(raw.get('unit', 'angstrom'))
    a = _num(raw.get('lattice'), 'lattice')
    cutoff = _num(raw.get('cutoff'), 'cutoff')
    _range_checks(a, cutoff)
    nodes = raw.get('nodes')
    validate_nodes(nodes)
    validate_params(raw.get('params'))
    _candidate_checks(len(nodes), a, cutoff)
    spec = {'nodes': nodes, 'edges': build_edges(nodes, a, cutoff), 'params': raw.get('params'),
            'lattice': a, 'cutoff': cutoff, 'unit': unit, 'dim': 1,
            'name': str(raw.get('name') or p.stem)}
    validate_spec(spec)
    return spec


def default_spec():
    return load_spec_file(SPEC_PATH)


def graph_tensors(spec):
    """把显式图转成数值张量：特征、坐标、整数边端点、shift、距离。"""
    validate_spec(spec)
    ids = [n['id'] for n in spec['nodes']]
    index = {k: i for i, k in enumerate(ids)}
    a = spec.get('lattice')
    feats = [[_num(x, 'h') for x in n['h']] for n in spec['nodes']]
    fracs = [_num(n['frac'], 'frac') for n in spec['nodes']]
    coords = [f * a for f in fracs] if a is not None else list(fracs)
    edge_index, shift, dist = [], [], []
    for e in spec['edges']:
        i, j = index[e['center']], index[e['neighbor']]
        if not (isinstance(i, int) and isinstance(j, int) and 0 <= i < len(ids) and 0 <= j < len(ids)):
            raise GraphError('边端点索引越界')
        edge_index.append([i, j])
        shift.append(int(e['shift']))
        dist.append(_num(e['distance'], 'distance'))
    return {'ids': ids, 'features': feats, 'frac': fracs, 'coords': coords,
            'edge_index': edge_index, 'shift': shift, 'distance': dist,
            'lattice': a}


def forward_tensors(tensors, params):
    """显式张量前向：m=h_j Wm+d·u；s_i=Σ入边；h1=ReLU(h_i Ws+s_i+b)；sum/mean/标量。"""
    P = validate_params(params)
    H = np.array(tensors['features'], dtype=float)
    edge_index = tensors['edge_index']
    shift = tensors['shift']
    dist = tensors['distance']
    n = len(tensors['ids'])
    Wm = np.array(P['Wm'], dtype=float); u = np.array(P['u'], dtype=float)
    Ws = np.array(P['Ws'], dtype=float); b = np.array(P['b'], dtype=float)
    rd = np.array(P['readout'], dtype=float)
    s = np.zeros((n, 2))
    msgs = []
    for k, (i, j) in enumerate(edge_index):
        if not (isinstance(i, int) and isinstance(j, int) and 0 <= i < n and 0 <= j < n):
            raise GraphError('边端点索引越界')
        m = H[j] @ Wm + float(dist[k]) * u
        if not np.all(np.isfinite(m)):
            raise GraphError('消息出现非有限值')
        msgs.append({'center': tensors['ids'][i], 'neighbor': tensors['ids'][j],
                     'center_index': i, 'neighbor_index': j, 'shift': shift[k],
                     'distance': dist[k], 'm': m.tolist()})
        s[i] = s[i] + m
    V = H @ Ws + s + b
    if not np.all(np.isfinite(V)):
        raise GraphError('更新出现非有限值')
    H1 = np.maximum(V, 0.0)
    gsum = H1.sum(axis=0)
    scalar = float(gsum @ rd + P['offset'])
    if not math.isfinite(scalar):
        raise GraphError('读出出现非有限值')
    return {'order': list(tensors['ids']),
            'messages': msgs,
            's': {k: s[i].tolist() for i, k in enumerate(tensors['ids'])},
            'h1': {k: H1[i].tolist() for i, k in enumerate(tensors['ids'])},
            'sum': gsum.tolist(), 'mean': (gsum / n).tolist(), 'scalar': scalar,
            'n_edges': len(edge_index),
            'edge_index': edge_index, 'shift': list(shift), 'distance': list(dist)}


def graph_forward(spec):
    t = graph_tensors(spec)
    out = forward_tensors(t, spec['params'])
    out['features'] = t['features']
    out['coords'] = t['coords']
    out['frac'] = t['frac']
    return out


def permute_spec(spec, perm):
    """旧行→新行双射 perm：重排特征/坐标，显式重算整数边索引；shift 语义不变。"""
    validate_spec(spec)
    n = len(spec['nodes'])
    if not isinstance(perm, list) or len(perm) != n:
        raise GraphError('perm 长度必须等于节点数')
    if not all(isinstance(x, int) and not isinstance(x, bool) for x in perm):
        raise GraphError('perm 必须全为整数')
    if sorted(perm) != list(range(n)):
        raise GraphError('perm 必须是双射')
    tensors = graph_tensors(spec)
    ids = tensors['ids']
    inverse = [0] * n
    for old, new in enumerate(perm):
        inverse[new] = old
    new_ids = [ids[inverse[r]] for r in range(n)]
    new_nodes = []
    for r in range(n):
        old = inverse[r]
        src = spec['nodes'][old]
        new_nodes.append({'id': new_ids[r], 'frac': src['frac'], 'h': list(src['h'])})
    old_edge_index = tensors['edge_index']
    new_edge_index = [[perm[i], perm[j]] for i, j in old_edge_index]
    new_edges = []
    for k, e in enumerate(spec['edges']):
        i, j = new_edge_index[k]
        new_edges.append({'center': new_ids[i], 'neighbor': new_ids[j],
                          'shift': e['shift'], 'distance': e['distance']})
    new_spec = {'nodes': new_nodes, 'edges': new_edges, 'params': spec['params'],
                'lattice': spec.get('lattice'), 'cutoff': spec.get('cutoff'),
                'unit': spec.get('unit', 'angstrom'), 'name': spec.get('name', '')}
    validate_spec(new_spec)
    info = {'perm_old_to_new': list(perm), 'inverse_new_to_old': inverse,
            'old_ids': ids, 'new_ids': new_ids,
            'old_edge_index': old_edge_index, 'new_edge_index': new_edge_index,
            'shift': tensors['shift'], 'distance': tensors['distance'],
            'features_old': tensors['features'],
            'features_new': [tensors['features'][inverse[r]] for r in range(n)],
            'coords_old': tensors['coords'],
            'coords_new': [tensors['coords'][inverse[r]] for r in range(n)],
            'edge_order_note': '边顺序不变，逐行仅端点索引按 p 变换；ID 与索引是两回事'}
    return new_spec, info


def gnn_demo():
    base_spec = default_spec()
    base = graph_forward(base_spec)
    tensors = graph_tensors(base_spec)
    a = tensors['lattice']
    geom = []
    for k, e in enumerate(base_spec['edges']):
        i, j = tensors['edge_index'][k]
        pred = tensors['coords'][j] + e['shift'] * a - tensors['coords'][i]
        geom.append({'edge': k, 'center_index': i, 'neighbor_index': j,
                     'shift': e['shift'], 'distance': e['distance'],
                     'abs_shifted_delta': abs(pred),
                     'consistent': abs(abs(pred) - e['distance']) <= 1e-12})
    ren_spec, index_map = permute_spec(base_spec, [1, 0])
    ren = graph_forward(ren_spec)
    h1_base = {k: np.array(v) for k, v in base['h1'].items()}
    h1_ren = {k: np.array(v) for k, v in ren['h1'].items()}
    equiv = {k: bool(np.allclose(h1_base[k], h1_ren[k])) for k in h1_base}

    def flat_read(order, h1):
        vec = []
        for k in order:
            vec.extend(h1[k])
        return float(np.array(vec) @ np.array([1, 2, 3, 4]))
    bad_ab = flat_read(base['order'], base['h1'])
    bad_ba = flat_read(ren['order'], ren['h1'])
    # 同一模型入口跑有效空边与单孤立节点
    empty_spec = {'nodes': [{'id': 'A', 'frac': 0.0, 'h': [1.0, 0.0]},
                            {'id': 'B', 'frac': 0.5, 'h': [0.0, 2.0]}],
                  'edges': [], 'params': DEFAULT_PARAMS}
    empty = graph_forward(empty_spec)
    iso_spec = {'nodes': [{'id': 'A', 'frac': 0.0, 'h': [1.0, 0.0]}], 'edges': [],
                'params': DEFAULT_PARAMS}
    iso = graph_forward(iso_spec)
    # 非法输入：逐类真实调用并记录拒绝（含参数类型/有限/形状/溢出，即使 E=0）
    def spec_with(**kw):
        d = {'nodes': [{'id': 'A', 'frac': 0.0, 'h': [1, 0]}], 'edges': [],
             'params': dict(DEFAULT_PARAMS)}
        d.update(kw)
        return d

    def params_with(**kw):
        p = dict(DEFAULT_PARAMS)
        p.update(kw)
        return spec_with(params=p)

    cases = [
        ('empty_nodes', {'nodes': [], 'edges': [], 'params': DEFAULT_PARAMS}),
        ('dup_id', {'nodes': [{'id': 'A', 'frac': 0.0, 'h': [1, 0]},
                              {'id': 'A', 'frac': 0.5, 'h': [0, 2]}],
                    'edges': [], 'params': DEFAULT_PARAMS}),
        ('unknown_endpoint', {'nodes': [{'id': 'A', 'frac': 0.0, 'h': [1, 0]}],
                              'edges': [{'center': 'A', 'neighbor': 'Z', 'shift': 0, 'distance': 1.0}],
                              'params': DEFAULT_PARAMS}),
        ('bad_shift', {'nodes': [{'id': 'A', 'frac': 0.0, 'h': [1, 0]}],
                       'edges': [{'center': 'A', 'neighbor': 'A', 'shift': 0.5, 'distance': 1.0}],
                       'params': DEFAULT_PARAMS}),
        ('self_loop_zero', {'nodes': [{'id': 'A', 'frac': 0.0, 'h': [1, 0]}],
                            'edges': [{'center': 'A', 'neighbor': 'A', 'shift': 0, 'distance': 1.0}],
                            'params': DEFAULT_PARAMS}),
        ('dup_triple', {'nodes': [{'id': 'A', 'frac': 0.0, 'h': [1, 0]},
                                  {'id': 'B', 'frac': 0.5, 'h': [0, 2]}],
                        'edges': [{'center': 'A', 'neighbor': 'B', 'shift': 0, 'distance': 1.0},
                                  {'center': 'A', 'neighbor': 'B', 'shift': 0, 'distance': 1.0}],
                        'params': DEFAULT_PARAMS}),
        ('nan_feature', {'nodes': [{'id': 'A', 'frac': 0.0, 'h': [float('nan'), 0]}], 'edges': [],
                         'params': DEFAULT_PARAMS}),
        ('bad_shape', {'nodes': [{'id': 'A', 'frac': 0.0, 'h': [1, 0, 0]}], 'edges': [],
                       'params': DEFAULT_PARAMS}),
        ('nan_Wm_empty_edges', params_with(Wm=[[float('nan'), 0.5], [-0.5, 1.0]])),
        ('bool_u', params_with(u=[True, False])),
        ('str_b', params_with(b=['0.2', '0.1'])),
        ('huge_int_Ws', params_with(Ws=[[10 ** 400, 0], [0, 1]])),
        ('nan_offset', params_with(offset=float('inf'))),
        ('bad_Wm_shape', params_with(Wm=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])),
        ('str_readout', params_with(readout=['0.3', -0.2])),
        ('missing_offset', spec_with(params={k: v for k, v in DEFAULT_PARAMS.items() if k != 'offset'})),
    ]
    invalid = []
    for name, spec in cases:
        try:
            graph_forward(spec)
        except GraphError as exc:
            invalid.append({'case': name, 'rejected': True, 'reason': str(exc)})
        else:
            invalid.append({'case': name, 'rejected': False, 'reason': '意外通过'})
    bad_perms = []
    for name, p in [('not_bijection', [0, 0]), ('wrong_len', [0]), ('bool', [True, False])]:
        try:
            permute_spec(base_spec, p)
        except GraphError as exc:
            bad_perms.append({'case': name, 'rejected': True, 'reason': str(exc)})
        else:
            bad_perms.append({'case': name, 'rejected': False, 'reason': '意外通过'})
    return {
        'base': base, 'renumber': ren, 'index_map': index_map,
        'equiv': equiv, 'sum_same': base['sum'] == ren['sum'],
        'mean_same': base['mean'] == ren['mean'], 'scalar_same': base['scalar'] == ren['scalar'],
        'flat_read': {'AB': bad_ab, 'BA': bad_ba, 'diff': abs(bad_ab - bad_ba)},
        'empty_edges': {'sum': empty['sum'], 'h1': empty['h1']},
        'isolated': {'sum': iso['sum'], 'h1': iso['h1']},
        'invalid_cases': invalid + bad_perms,
        'n_invalid_rejected': sum(1 for x in invalid + bad_perms if x['rejected']),
        'n_edges': len(base_spec['edges']),
        'n_undirected_periodic': 2,
        'spec_file': {'name': SPEC_PATH.name, 'sha256': hashlib.sha256(SPEC_PATH.read_bytes()).hexdigest(),
                      'path': 'code_v5/core/data/gnn_spec.json'},
        'geometry': {'lattice': a, 'cutoff': base_spec['cutoff'], 'unit': base_spec.get('unit'),
                     'checks': geom, 'all_consistent': all(g['consistent'] for g in geom)},
        'index_tensors': {'old': {'edge_index': index_map['old_edge_index'],
                                   'shift': index_map['shift'],
                                   'distance': index_map['distance']},
                          'new': {'edge_index': index_map['new_edge_index'],
                                  'shift': index_map['shift'],
                                  'distance': index_map['distance']},
                          'perm_old_to_new': index_map['perm_old_to_new'],
                          'inverse_new_to_old': index_map['inverse_new_to_old'],
                          'features_old': index_map['features_old'],
                          'features_new': index_map['features_new'],
                          'coords_old': index_map['coords_old'],
                          'coords_new': index_map['coords_new']},
    }


# ------------------------------------------------------------------- D CNN 数值

def conv2d_valid(x, k):
    H, W = x.shape; kh, kw = k.shape
    out = np.zeros((H - kh + 1, W - kw + 1))
    for i in range(out.shape[0]):
        for j in range(out.shape[1]):
            out[i, j] = float(np.sum(x[i:i + kh, j:j + kw] * k))
    return out


def conv_stride(x, k, stride=1):
    H, W = x.shape; kh, kw = k.shape
    out = np.zeros(((H - kh) // stride + 1, (W - kw) // stride + 1))
    for i in range(out.shape[0]):
        for j in range(out.shape[1]):
            out[i, j] = float(np.sum(
                x[i * stride:i * stride + kh, j * stride:j * stride + kw] * k))
    return out


def maxpool(x, size=2, stride=2):
    H, W = x.shape
    out = np.zeros(((H - size) // stride + 1, (W - size) // stride + 1))
    for i in range(out.shape[0]):
        for j in range(out.shape[1]):
            out[i, j] = float(np.max(x[i * stride:i * stride + size, j * stride:j * stride + size]))
    return out


def cnn_demo():
    x = np.arange(1, 26, dtype=float).reshape(5, 5)
    k1 = np.array([[1, 0, -1], [1, 0, -1], [1, 0, -1]], dtype=float)
    k2 = np.zeros((3, 3)); k2[1, 1] = 1.0
    o1 = conv2d_valid(x, k1); o2 = conv2d_valid(x, k2)
    gt = np.array([[1, 1, 0, 0], [1, 1, 0, 0], [0, 0, 1, 1], [0, 0, 1, 1]])
    pr = np.array([[1, 1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 1], [0, 0, 0, 1]])
    inter = int(np.sum((gt == 1) & (pr == 1))); union = int(np.sum((gt == 1) | (pr == 1)))
    return {
        'input': x.astype(int).tolist(), 'k1': k1.astype(int).tolist(),
        'k2': k2.astype(int).tolist(), 'out1': o1.tolist(), 'out2': o2.tolist(),
        'out_stride2_1': conv_stride(x, k1, 2).tolist(),
        'out_stride2_2': conv_stride(x, k2, 2).tolist(),
        'shape_out': list(o1.shape) + [2],
        'params_conv': (3 * 3 * 1 + 1) * 2, 'params_fc': (25 + 1) * 18,
        'pool_out1': maxpool(o1).tolist(), 'pool_out2': maxpool(o2).tolist(),
        'iou': inter / union, 'iou_inter': inter, 'iou_union': union,
        'iou_gt': gt.astype(int).tolist(), 'iou_pred': pr.astype(int).tolist(),
        'formula': 'floor((H + 2p - dilation*(k-1) - 1)/s) + 1',
    }


# --------------------------------------------------------------------- 汇总

def run_core():
    b = mlp_backward(W1, B1, W2, B2)
    ad = autodiff_demo()
    # 自动微分与手推/结构一致性：不一致就抛错，不回填
    checks = {
        'ad_loss_eq': abs(ad['graph']['loss'] - b['loss']) < 1e-12,
        'ad_dW1_eq': bool(np.allclose(ad['graph']['dW1'], b['dW1'], atol=1e-12)),
        'ad_db1_eq': bool(np.allclose(ad['graph']['db1'], b['db1'], atol=1e-12)),
        'ad_dW2_eq': bool(np.allclose(ad['graph']['dW2'], b['dW2'], atol=1e-12)),
        'ad_db2_eq': abs(ad['graph']['db2'] - b['db2'][0]) < 1e-12,
        'ad_dy_eq': abs(ad['graph']['dy'] - (-b['resid'])) < 1e-12,
    }
    if not all(checks.values()):
        raise RuntimeError(f'自动微分与手推不一致：{checks}')
    g = gnn_demo()
    if not g['geometry']['all_consistent'] or g['n_invalid_rejected'] != len(g['invalid_cases']):
        raise RuntimeError('图几何或非法输入拒绝记录不一致')
    return {
        'mlp': {
            'X': X.tolist(), 'W1': W1.tolist(), 'b1': B1.tolist(),
            'W2': W2.tolist(), 'b2': B2.tolist(), 'y': Y,
            'Z': b['Z'].tolist(), 'H': b['H'].tolist(), 'pred': b['pred'],
            'resid': b['resid'], 'loss': b['loss'],
            'dW2': b['dW2'].ravel().tolist(), 'db2': b['db2'].tolist(),
            'dZ': b['dZ'].ravel().tolist(), 'dW1': b['dW1'].tolist(),
            'db1': b['db1'].tolist(), 'dX': b['dX'].ravel().tolist(),
            'n_params': 9,
        },
        'finite_diff': finite_diff(),
        'update': mlp_update(),
        'autodiff': ad,
        'autodiff_checks': checks,
        'train': train_curve(),
        'cnn': cnn_demo(),
        'gnn': g,
    }


if __name__ == '__main__':
    print(json.dumps(run_core()['autodiff'], ensure_ascii=False, indent=1))
