# -*- coding: utf-8 -*-
"""第 11 讲独立复算检查器（不 import 核心，不信任自检）。

用法：
    python code_v5/check_v5.py --run-dir "学生运行/第11讲01"
    python code_v5/check_v5.py --run-dir ... --report "复算/报告.json"

退出码：0 全部通过；1 有检查不通过（报告仍写出）；2 参数/输入错误或报告位置受保护；
3 写报告失败。报告用自己暂存 + 一次原子发布，不覆盖已有文件。
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CHECKS = []
DATA_FILES = ['mlp_example.json', 'autodiff.json', 'cnn_example.json', 'gnn_example.json',
              'train_curve.csv', 'train_summary.json', 'hw3_report.json', 'hw3_align.csv',
              'hw3_missing.csv']


def add(name, ok, detail=''):
    CHECKS.append({'name': name, 'ok': bool(ok), 'detail': str(detail)[:300]})


def close(a, b, tol=1e-9):
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(close(x, y, tol) for x, y in zip(a, b))
    try:
        x, y = float(a), float(b)
    except (TypeError, ValueError):
        return a == b
    if not (math.isfinite(x) and math.isfinite(y)):
        return False
    return abs(x - y) <= tol * max(1.0, abs(x), abs(y))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read_json(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


# ---------------------------------------------------------------- 独立 MLP oracle
def mlp_oracle():
    X = [[1.0, 2.0]]
    W1 = [[0.1, 0.2], [0.3, 0.4]]; b1 = [0.1, -0.1]
    W2 = [[0.5], [-0.25]]; b2 = 0.1
    Z = [[sum(X[0][k] * W1[k][j] for k in range(2)) + b1[j] for j in range(2)]]
    H = [[max(z, 0.0) for z in Z[0]]]
    pred = sum(H[0][j] * W2[j][0] for j in range(2)) + b2
    r = pred - 1.0
    dW2 = [H[0][j] * r for j in range(2)]
    dZ = [r * W2[j][0] * (1.0 if Z[0][j] > 0 else 0.0) for j in range(2)]
    dW1 = [[X[0][i] * dZ[j] for j in range(2)] for i in range(2)]
    dX = [sum(W1[i][j] * dZ[j] for j in range(2)) for i in range(2)]
    eta = 0.1
    W1n = [[W1[i][j] - eta * dW1[i][j] for j in range(2)] for i in range(2)]
    b1n = [b1[j] - eta * dZ[j] for j in range(2)]
    W2n = [[W2[j][0] - eta * dW2[j]] for j in range(2)]
    b2n = b2 - eta * r
    Zn = [sum(X[0][k] * W1n[k][j] for k in range(2)) + b1n[j] for j in range(2)]
    Hn = [max(z, 0.0) for z in Zn]
    pn = sum(Hn[j] * W2n[j][0] for j in range(2)) + b2n
    return {'Z': Z, 'H': H, 'pred': pred, 'resid': r, 'loss': 0.5 * r * r,
            'dW2': dW2, 'db2': [r], 'dZ': dZ, 'dW1': dW1, 'db1': dZ, 'dX': dX,
            'W1': W1n, 'b1': b1n, 'W2': W2n, 'b2': b2n, 'pred2': pn,
            'loss2': 0.5 * (pn - 1.0) ** 2}


def finite_diff_oracle(eps=1e-5):
    W1 = np.array([[0.1, 0.2], [0.3, 0.4]]); b1 = np.array([0.1, -0.1])
    W2 = np.array([[0.5], [-0.25]]); b2 = np.array([0.1])

    def loss(v):
        W1_ = v[0:4].reshape(2, 2); b1_ = v[4:6]; W2_ = v[6:8].reshape(2, 1); b2_ = v[8]
        z = np.array([[1.0, 2.0]]) @ W1_ + b1_
        h = np.maximum(z, 0)
        p = float((h @ W2_)[0, 0] + b2_)
        return 0.5 * (p - 1.0) ** 2

    base = np.concatenate([W1.ravel(), b1, W2.ravel(), b2])
    g = []
    for i in range(9):
        a = base.copy(); a[i] += eps
        b = base.copy(); b[i] -= eps
        g.append((loss(a) - loss(b)) / (2 * eps))
    return g


# ------------------------------------------------------- 独立标量图 + 反传 oracle
def autodiff_oracle():
    x = 2.0
    tape = []
    a = x * x; tape.append(('mul', a, (x, x)))
    u = a + x; tape.append(('add', u, (a, x)))
    grads = {u: 1.0}
    for op, out, ins in reversed(tape):
        go = grads.get(out, 0.0)
        if op == 'mul':
            grads[ins[0]] = grads.get(ins[0], 0.0) + go * ins[1]
            grads[ins[1]] = grads.get(ins[1], 0.0) + go * ins[0]
        else:
            for i in ins:
                grads[i] = grads.get(i, 0.0) + go
    return {'u': u, 'du': grads[x]}


# ---------------------------------------------------------------- 训练曲线 oracle
def train_oracle():
    xtr = np.array([-1.0, -0.6, -0.2, 0.2, 0.6, 1.0])
    xva = np.array([-0.8, -0.4, 0.0, 0.4, 0.8])
    f = lambda x: np.sin(3 * x) + 0.1 * np.cos(7 * x)
    ytr, yva = f(xtr), f(xva)
    rng = np.random.default_rng(202611)
    W1 = rng.normal(0, 0.3, (1, 8)); W2 = rng.normal(0, 0.3, (8, 1))
    b1 = np.zeros((1, 8)); b2 = np.zeros((1, 1))
    rows = []

    def fwd(x):
        h = np.tanh(x.reshape(-1, 1) @ W1 + b1)
        return h, h @ W2 + b2

    def loss(p, y):
        e = p.ravel() - y
        return float(np.sum(e * e) / (2 * len(y)))
    h, p = fwd(xtr); _, pv = fwd(xva)
    rows.append((0, loss(p, ytr), loss(pv, yva)))
    for ep in range(1, 401):
        h, p = fwd(xtr)
        e = p.ravel() - ytr
        g = (e / len(ytr)).reshape(-1, 1)
        gW2 = h.T @ g; gb2 = g.sum(0, keepdims=True)
        gz = (g @ W2.T) * (1 - h ** 2)
        gW1 = xtr.reshape(-1, 1).T @ gz; gb1 = gz.sum(0, keepdims=True)
        W1 -= 0.03 * gW1; b1 -= 0.03 * gb1; W2 -= 0.03 * gW2; b2 -= 0.03 * gb2
        h, p = fwd(xtr); _, pv = fwd(xva)
        rows.append((ep, loss(p, ytr), loss(pv, yva)))
    best = min(rows, key=lambda r: (r[2], r[0]))
    return rows, best


# ---------------------------------------------------------------- CNN oracle
def conv(x, k, s=1):
    H, W = len(x), len(x[0]); kh, kw = len(k), len(k[0])
    oh, ow = (H - kh) // s + 1, (W - kw) // s + 1
    return [[sum(x[i * s + a][j * s + b] * k[a][b] for a in range(kh) for b in range(kw))
             for j in range(ow)] for i in range(oh)]


# ---------------------------------------------------------------- GNN oracle
def gnn_oracle():
    """独立于核心：直接读几何 JSON，重新枚举边并前向。"""
    spec = json.loads((HERE / 'core/data/gnn_spec.json').read_text(encoding='utf-8'))
    a = float(spec['lattice']); cutoff = float(spec['cutoff'])
    nodes = spec['nodes']
    xs = [float(n['frac']) * a for n in nodes]
    nmax = int(math.ceil(cutoff / a)) + 1
    edges = []
    for i, ni in enumerate(nodes):
        for j, nj in enumerate(nodes):
            for n in range(-nmax, nmax + 1):
                if i == j and n == 0:
                    continue
                d = abs(xs[j] + n * a - xs[i])
                if 0.0 < d < cutoff:
                    edges.append((i, j, n, d))
    P = spec['params']
    Wm = P['Wm']; u = P['u']; Ws = P['Ws']; b = P['b']; rd = P['readout']
    off = P['offset']
    H = [[float(x) for x in n['h']] for n in nodes]

    def msg(h, d):
        return [h[0] * Wm[0][0] + h[1] * Wm[1][0] + d * u[0],
                h[0] * Wm[0][1] + h[1] * Wm[1][1] + d * u[1]]
    s = [[0.0, 0.0] for _ in nodes]
    msgs = []
    for i, j, n, d in edges:
        m = msg(H[j], d)
        msgs.append((i, j, n, d, m))
        s[i][0] += m[0]; s[i][1] += m[1]
    h1 = []
    for i in range(len(nodes)):
        v = [H[i][0] * Ws[0][0] + H[i][1] * Ws[1][0] + s[i][0] + b[0],
             H[i][0] * Ws[0][1] + H[i][1] * Ws[1][1] + s[i][1] + b[1]]
        h1.append([max(v[0], 0.0), max(v[1], 0.0)])
    g = [sum(x[0] for x in h1), sum(x[1] for x in h1)]
    return {'edges': edges, 'msgs': msgs, 's': s, 'h1': h1, 'sum': g,
            'mean': [g[0] / len(nodes), g[1] / len(nodes)],
            'scalar': g[0] * rd[0] + g[1] * rd[1] + off,
            'empty_h1': [[max(H[i][0] + b[0], 0), max(H[i][1] + b[1], 0)]
                         for i in range(len(nodes))]}


# ---------------------------------------------------------------- HW3 oracle
def _elements(f):
    import re
    return sorted(set(re.findall(r'([A-Z][a-z]?)', f)))


def hw3_oracle(author_root):
    base = author_root / 'data/benchmark_data/aflow__ael_shear_modulus_vrh'
    def split(name):
        with (base / name).open(encoding='utf-8-sig', newline='') as f:
            return [(r['formula'].strip(), float(r['target'])) for r in csv.DictReader(f)]
    tr, va, te = split('train.csv'), split('val.csv'), split('test.csv')
    multi = [(f, t) for f, t in tr if len(_elements(f)) != 1]
    mu_eff = sum(t for _, t in multi) / len(multi)
    idx = {f: (i, t) for i, (f, t) in enumerate(te)}
    logs = {}
    for name, path in {
        'mat2vec': 'publication_predictions/mat2vec_benchmark__predictions/aflow__ael_shear_modulus_vrh_test_output.csv',
        'onehot': 'publication_predictions/onehot_benchmark__predictions/aflow__ael_shear_modulus_vrh_test_output.csv',
        'rf': 'publication_predictions/rf_benchmark__predictions/aflow__ael_shear_modulus_vrh_test_output.csv',
    }.items():
        with (author_root / path).open(encoding='utf-8-sig', newline='') as f:
            rows = list(csv.DictReader(f))
        logs[name] = {r['formula'].strip(): (float(r['actual']), float(r['predicted'])) for r in rows}
    pairs = []
    for f, (act, pred) in logs['mat2vec'].items():
        row, t = idx[f]
        assert abs(act - t) <= 1e-4 + 1e-6 * abs(t)
        pairs.append({'row': row, 'formula': f, 'target': t, 'pred': pred,
                      'onehot': logs['onehot'][f][1], 'rf': logs['rf'][f][1]})

    def m(key):
        e = sorted(abs(p[key] - p['target']) for p in pairs)
        n = len(e)
        med = e[n // 2] if n % 2 else (e[n // 2 - 1] + e[n // 2]) / 2
        return n, sum(e) / n, math.sqrt(sum(x * x for x in e) / n), med
    e_eff = [abs(mu_eff - p['target']) for p in pairs]
    return {'counts': (len(tr), len(va), len(te), len(multi)),
            'pairs': pairs, 'm': {k: m(k) for k in ('pred', 'onehot', 'rf')},
            'mu_eff': mu_eff,
            'mean_eff': (len(e_eff), sum(e_eff) / len(e_eff),
                         math.sqrt(sum(x * x for x in e_eff) / len(e_eff)))}


def _protected_report(report: Path, run: Path):
    r = report.resolve()
    roots = [HERE, HERE / 'core', HERE / 'core' / 'data', HERE / 'outputs', run]
    for root in roots:
        try:
            r.relative_to(root.resolve())
            return '报告位置在源码/数据/输出树内'
        except ValueError:
            pass
    if r.exists():
        return '报告目标已存在，拒绝覆盖'
    for a in r.parents:
        if a.exists() and not a.is_dir():
            return '报告路径的祖先不是目录'
    return ''


def _write_report(report: Path, obj):
    """独占发布：ok / exists（并发新建，保全目标）/ error。"""
    stage = None
    try:
        parent = report.parent
        parent.mkdir(parents=True, exist_ok=True)
        stage = Path(tempfile.mkdtemp(prefix='.check-report-', dir=str(parent)))
        src = stage / 'r.json'
        src.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding='utf-8')
        try:
            os.link(src, report)
        except FileExistsError:
            return 'exists'
        return 'ok'
    except OSError:
        return 'error'
    finally:
        if stage is not None:
            shutil.rmtree(stage, ignore_errors=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-dir', required=True)
    ap.add_argument('--report', default=None)
    args = ap.parse_args(argv)
    run = Path(args.run_dir).resolve()
    if not run.is_dir():
        print('[check_v5] 输入错误：run-dir 不存在')
        return 2
    report_path = Path(args.report).resolve() if args.report else None
    if report_path:
        why = _protected_report(report_path, run)
        if why:
            print(f'[check_v5] 输入错误：{why}')
            return 2
    try:
        missing = [n for n in DATA_FILES if not (run / n).is_file()]
        for n in DATA_FILES:
            add(f'file.{n}', (run / n).is_file(), n)
        if not (run / 'workflow.json').is_file():
            add('file.workflow.json', False, 'missing')
        if missing or not (run / 'workflow.json').is_file():
            failed = [c for c in CHECKS if not c['ok']]
            for c in failed:
                print(f"  - {c['name']}: {c['detail']}")
            print(f'[check_v5] checks={len(CHECKS)} passed={len(CHECKS) - len(failed)} '
                  f'failures={len(failed)}')
            if report_path:
                code = _write_report(report_path, {'schema': 'lec11-check/1', 'run_dir': run.name,
                                                   'checks_total': len(CHECKS),
                                                   'checks_passed': len(CHECKS) - len(failed),
                                                   'failures': failed, 'all_match': False})
                if code == 'exists':
                    print('[check_v5] 报告目标在检查期间被并发创建，已保全原文件')
                    return 2
                if code == 'error':
                    print('[check_v5] 写报告失败')
                    return 3
            return 1

        mlp = read_json(run / 'mlp_example.json')
        ad = read_json(run / 'autodiff.json')
        cnn = read_json(run / 'cnn_example.json')
        gnn = read_json(run / 'gnn_example.json')
        trs = read_json(run / 'train_summary.json')
        hw = read_json(run / 'hw3_report.json')
        wf = read_json(run / 'workflow.json')

        o = mlp_oracle()
        for k in ('Z', 'H', 'dW2', 'db2', 'dZ', 'dW1', 'db1', 'dX'):
            add(f'mlp.{k}', close(mlp['mlp'][k], o[k], 1e-9))
        for k in ('pred', 'resid', 'loss'):
            add(f'mlp.{k}', close(mlp['mlp'][k], o[k], 1e-12))
        add('mlp.n_params', mlp['mlp']['n_params'] == 9)
        add('mlp.update.pred', close(mlp['update']['pred_after'], o['pred2'], 1e-9))
        add('mlp.update.loss', close(mlp['update']['loss_after'], o['loss2'], 1e-9))
        add('mlp.update.W1', close(mlp['update']['W1'], o['W1'], 1e-12))
        add('mlp.fd_eps', mlp['finite_diff']['eps'] == 1e-5)
        add('mlp.fd.numeric', close(mlp['finite_diff']['numeric'], finite_diff_oracle(), 1e-8))
        add('mlp.fd.maxerr', mlp['finite_diff']['max_abs_err'] < 1e-8)

        ao = autodiff_oracle()
        add('ad.shared.u', close(ad['shared']['u'], ao['u']))
        add('ad.shared.grad', close(ad['shared']['du_dx'], ao['du']))
        add('ad.graph.loss', close(ad['graph']['loss'], o['loss'], 1e-12))
        add('ad.graph.pred', close(ad['graph']['pred'], o['pred'], 1e-12))
        add('ad.graph.dW1', close(ad['graph']['dW1'], o['dW1'], 1e-12))
        add('ad.graph.db1', close(ad['graph']['db1'], o['db1'], 1e-12))
        add('ad.graph.dW2', close(ad['graph']['dW2'], [[x] for x in o['dW2']], 1e-12))
        add('ad.graph.db2', close(ad['graph']['db2'], o['db2'][0], 1e-12))
        add('ad.graph.dy', close(ad['graph']['dy'], -o['resid'], 1e-12))
        add('ad.not_torch', '不是' in ad['note'] and 'torch' in ad['note'])

        rows, best = train_oracle()
        got = list(csv.DictReader((run / 'train_curve.csv').open(encoding='utf-8')))
        add('train.rows', len(got) == 401)
        add('train.n_params', trs['n_params'] == 25)
        add('train.seed', trs['seed'] == 202611 and trs['eta'] == 0.03 and trs['steps'] == 400)
        maxd = max(abs(float(g['train_loss']) - rows[i][1]) +
                   abs(float(g['val_loss']) - rows[i][2]) for i, g in enumerate(got))
        add('train.curve', maxd < 1e-9)
        add('train.best_epoch', trs['best_epoch'] == best[0])
        add('train.best_val', close(trs['best_val'], best[2], 1e-9))

        x = [[float(i * 5 + j + 1) for j in range(5)] for i in range(5)]
        k1 = [[1, 0, -1]] * 3
        k2 = [[0, 0, 0], [0, 1, 0], [0, 0, 0]]
        add('cnn.out1', close(cnn['out1'], conv(x, k1), 1e-12))
        add('cnn.out2', close(cnn['out2'], conv(x, k2), 1e-12))
        add('cnn.stride2', close(cnn['out_stride2_1'], conv(x, k1, 2), 1e-12))
        add('cnn.params', cnn['params_conv'] == 20 and cnn['params_fc'] == 468)
        add('cnn.iou', close(cnn['iou'], 0.75, 1e-12))

        go = gnn_oracle()
        base = gnn['base']
        order = base['order']
        add('gnn.n_edges', base['n_edges'] == len(go['edges']) == 4)
        add('gnn.edge_order', [[m['center_index'], m['neighbor_index']] for m in base['messages']]
            == [[e[0], e[1]] for e in go['edges']])
        add('gnn.messages', close([m['m'] for m in base['messages']],
                                  [m[4] for m in go['msgs']], 1e-12))
        add('gnn.s', close([base['s'][k] for k in order], go['s'], 1e-12))
        add('gnn.h1', close([base['h1'][k] for k in order], go['h1'], 1e-12))
        add('gnn.sum', close(base['sum'], go['sum'], 1e-12))
        add('gnn.mean', close(base['mean'], go['mean'], 1e-12))
        add('gnn.scalar', close(base['scalar'], go['scalar'], 1e-12))
        add('gnn.equiv', all(gnn['equiv'].values()) and gnn['sum_same'] and gnn['scalar_same'])
        add('gnn.index_map', gnn['index_map']['perm_old_to_new'] == [1, 0])
        add('gnn.flat', close(gnn['flat_read']['AB'], 25.4) and close(gnn['flat_read']['BA'], 22.6))
        add('gnn.empty', close(gnn['empty_edges']['h1']['A'], go['empty_h1'][0])
            and close(gnn['empty_edges']['h1']['B'], go['empty_h1'][1])
            and close(gnn['empty_edges']['sum'], [sum(v) for v in zip(go['empty_h1'][0], go['empty_h1'][1])]))
        add('gnn.isolated', close(gnn['isolated']['h1']['A'], go['empty_h1'][0]))
        it = gnn['index_tensors']
        perm = it['perm_old_to_new']
        add('gnn.tensor_old', it['old']['edge_index'] == [[e[0], e[1]] for e in go['edges']])
        add('gnn.tensor_new', it['new']['edge_index'] == [[perm[e[0]], perm[e[1]]] for e in go['edges']])
        add('gnn.tensor_shift', it['old']['shift'] == it['new']['shift'] == [e[2] for e in go['edges']])
        add('gnn.tensor_dist', close(it['old']['distance'], [e[3] for e in go['edges']], 1e-12)
            and close(it['new']['distance'], [e[3] for e in go['edges']], 1e-12))
        inv = it['inverse_new_to_old']
        add('gnn.tensor_features', it['features_new'] == [it['features_old'][inv[r]] for r in range(len(perm))]
            and it['coords_new'] == [it['coords_old'][inv[r]] for r in range(len(perm))])
        add('gnn.geometry', gnn['geometry']['all_consistent']
            and all(g['consistent'] for g in gnn['geometry']['checks']))
        add('gnn.spec_sha', gnn['spec_file']['sha256'] == sha(HERE / 'core/data/gnn_spec.json'))
        want_cases = {'nan_Wm_empty_edges', 'bool_u', 'str_b', 'huge_int_Ws', 'nan_offset'}
        add('gnn.invalid', gnn['n_invalid_rejected'] == len(gnn['invalid_cases']) == 19
            and all(x['rejected'] for x in gnn['invalid_cases'])
            and want_cases <= {x['case'] for x in gnn['invalid_cases']})

        author = HERE / 'core/data/author'
        ho = hw3_oracle(author)
        add('hw3.counts', hw['counts']['train'] == 3428 and hw['counts']['val'] == 732
            and hw['counts']['test'] == 736)
        add('hw3.train_multi', hw['counts']['train_multi'] == 3390
            and hw['counts']['train_unary'] == 38)
        add('hw3.align', hw['coverage']['test_aligned'] == len(ho['pairs']) == 732)
        add('hw3.missing', hw['coverage']['test_missing'] == 4
            and hw['coverage']['val_missing'] == 5)
        add('hw3.missing_list', len(hw['missing_records']['test']) == 4
            and len(hw['missing_records']['val']) == 5)
        lc = hw['log_coverage']
        add('hw3.log_coverage', set(lc) == {'mat2vec_test', 'onehot_test', 'rf_test',
                                            'mat2vec_val', 'onehot_val'}
            and all(v['coverage_match'] and v['log_rows'] == v['expected_rows'] for v in lc.values()))
        add('hw3.test_logs_732', all(lc[n]['log_rows'] == 732
                                     for n in ('mat2vec_test', 'onehot_test', 'rf_test')))
        add('hw3.val_logs_727', all(lc[n]['log_rows'] == 727
                                    for n in ('mat2vec_val', 'onehot_val')))
        add('hw3.missing_reason', all(len(_elements(m['formula'])) == 1
                                      for m in hw['missing_records']['test'] + hw['missing_records']['val']))
        with (run / 'hw3_align.csv').open(encoding='utf-8', newline='') as f:
            align_rows = list(csv.DictReader(f))
        add('hw3.align_csv', len(align_rows) == 732
            and all(r['actual_log'].strip() for r in align_rows)
            and all(abs(float(r['actual_log']) - float(r['target_GPa']))
                    <= 1e-4 + 1e-6 * abs(float(r['target_GPa'])) for r in align_rows))
        add('hw3.unit_gpa', 'GPa' in hw['unit'] and 'AFLOW' in hw['unit'])
        add('hw3.mu_eff', close(hw['mu_eff_train'], ho['mu_eff'], 1e-12))
        for key, hkey in (('mat2vec', 'pred'), ('onehot', 'onehot'), ('rf', 'rf')):
            n, mae, rmse, med = ho['m'][hkey]
            add(f'hw3.{key}.mae', close(hw['metrics'][key]['mae'], mae, 1e-9))
            add(f'hw3.{key}.rmse', close(hw['metrics'][key]['rmse'], rmse, 1e-9))
            add(f'hw3.{key}.median', close(hw['metrics'][key]['median_abs'], med, 1e-9))
        add('hw3.mean_eff', close(hw['metrics']['mean_eff3390_732']['mae'], ho['mean_eff'][1], 1e-9))
        add('hw3.filter_rule', 'drop_unary' in hw['filter_rule']['source'])
        add('hw3.top3', [t['row'] for t in hw['top_errors']] == [16, 274, 514])
        add('hw3.ablation', hw['ablation']['common_n'] == 732
            and close(hw['ablation']['d_mae'], ho['m']['pred'][1] - ho['m']['onehot'][1], 1e-9))
        add('hw3.overlap', all(v == 0 for v in hw['overlap']['overlap'].values()))

        add('wf.schema', wf['schema'] == 'lec11-run/1.1' and wf['lecture'] == 11)
        add('wf.torch', wf['torch_used'] is False and wf['network_used'] is False)
        add('wf.acceptance', wf['acceptance'] == 'pending_independent_review')
        expected = set(DATA_FILES)
        outs = wf.get('outputs')
        names = [o.get('name') for o in outs] if isinstance(outs, list) else []
        add('wf.outputs_set', isinstance(outs, list) and len(names) == len(expected)
            and len(set(names)) == len(names) and set(names) == expected,
            f'{len(names)} vs {len(expected)}')
        add('wf.outputs_path', all(isinstance(n, str) and Path(n).name == n for n in names))
        bad_out = [o['name'] for o in outs if not (run / o['name']).is_file()
                   or (run / o['name']).stat().st_size != o.get('bytes')
                   or sha(run / o['name']) != o.get('sha256')]
        add('wf.outputs_sha', not bad_out, bad_out[:3])
        expected_code = {'code_v5/run_v5.py', 'code_v5/check_v5.py', 'code_v5/graph_entry.py',
                         'code_v5/core/lec11_core.py', 'code_v5/core/hw3_core.py'}
        cpaths = [c.get('path') for c in wf.get('code', [])]
        add('wf.code_set', len(cpaths) == len(set(cpaths)) and set(cpaths) == expected_code)
        add('wf.code_sha', all(sha(HERE.parent / c['path']) == c['sha256']
                               for c in wf.get('code', [])))
        expected_fixed = {'code_v5/core/data/chain_1d.json', 'code_v5/core/data/gnn_spec.json'}
        for q in (HERE / 'core/data/lec5').rglob('*'):
            if q.is_file():
                expected_fixed.add('code_v5/core/data/lec5/' + q.relative_to(HERE / 'core/data/lec5').as_posix())
        expected_author = set()
        for q in (HERE / 'core/data/author').rglob('*'):
            if q.is_file():
                expected_author.add('code_v5/core/data/author/' + q.relative_to(HERE / 'core/data/author').as_posix())
        expected_in = expected_fixed | expected_author
        ipaths = [i.get('path') for i in wf.get('inputs', [])]
        internal_inputs = [i for i in wf.get('inputs', []) if not i.get('external')]
        external_inputs = [i for i in wf.get('inputs', []) if i.get('external')]
        internal_set = set(i['path'] for i in internal_inputs)
        in_ok = (internal_set == expected_in and not external_inputs) or (
            internal_set == expected_fixed and len(external_inputs) == len(expected_author)
            and all(isinstance(i.get('path'), str) and i['path'].startswith('author-root/')
                    for i in external_inputs))
        add('wf.inputs_set', len(ipaths) == len(set(ipaths)) and in_ok,
            f'{len(ipaths)} vs {len(expected_in)}')
        add('wf.inputs_path', all(isinstance(p, str) and '..' not in p and not p.startswith('/')
                                  for p in ipaths))
        add('wf.inputs_sha', all(sha(HERE.parent / i['path']) == i['sha256'] for i in internal_inputs))
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        print(f'[check_v5] 输入或结构错误：{type(exc).__name__}: {exc}')
        return 2

    failed = [c for c in CHECKS if not c['ok']]
    for c in failed:
        print(f"  - {c['name']}: {c['detail']}")
    print(f'[check_v5] checks={len(CHECKS)} passed={len(CHECKS) - len(failed)} failures={len(failed)}')
    if report_path:
        code = _write_report(report_path, {'schema': 'lec11-check/1', 'run_dir': run.name,
                                           'checks_total': len(CHECKS),
                                           'checks_passed': len(CHECKS) - len(failed),
                                           'failures': failed, 'all_match': not failed})
        if code == 'exists':
            print('[check_v5] 报告目标在检查期间被并发创建，已保全原文件')
            return 2
        if code == 'error':
            print('[check_v5] 写报告失败')
            return 3
    return 0 if not failed else 1


if __name__ == '__main__':
    raise SystemExit(main())
