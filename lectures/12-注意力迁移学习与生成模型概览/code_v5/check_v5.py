# -*- coding: utf-8 -*-
"""第 12 讲独立复算：不 import 核心，按输入与运行目录重建全部数值。

用法：
    python code_v5/check_v5.py --run-dir code_v5/outputs
    python code_v5/check_v5.py --run-dir 学生运行/第12讲01 --report 复算/第12讲01.json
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
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / 'core' / 'data'
DATA_FILES = ['info_vae.json', 'attention.json', 'attention_tables.csv',
              'transfer_report.json', 'transfer_curves.csv', 'transfer_predictions.csv',
              'transfer_params.json', 'generation_eval.json', 'run_summary.json']
CODE_FILES = ['code_v5/run_v5.py', 'code_v5/check_v5.py', 'code_v5/attention_entry.py',
              'code_v5/make_data.py', 'code_v5/core/lec12_core.py']
INPUT_FILES = ['code_v5/core/data/attention_spec.json',
               'code_v5/core/data/transfer_spec.json',
               'code_v5/core/data/generation_eval.json',
               'code_v5/core/data/transfer_data.csv']
SCHEMES = ['mean', 'ridge', 'scratch', 'freeze_A', 'finetune_A', 'freeze_B', 'finetune_B']
NEURAL = ['scratch', 'freeze_A', 'finetune_A', 'freeze_B', 'finetune_B']

CHECKS = []


def _say(text):
    text = str(text)
    enc = getattr(sys.stdout, 'encoding', None) or 'utf-8'
    try:
        text.encode(enc)
    except (UnicodeEncodeError, LookupError):
        text = text.encode(enc, 'replace').decode(enc, 'replace')
    print(text)


def add(name, ok, detail=''):
    CHECKS.append({'name': name, 'ok': bool(ok), 'detail': str(detail)[:200]})


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def close(a, b, tol=1e-12):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape:
        return False
    return bool(np.allclose(a, b, atol=tol, rtol=tol))


def workflow_structure_error(wf):
    """在访问任何成员前核验 workflow 类型、必需字段、路径、大小和 SHA。"""
    if not isinstance(wf, dict):
        return 'workflow 顶层必须是对象，不能为 null/数组/标量'
    required = {'schema': str, 'entry_version': str, 'started_at_local': str,
                'finished_at_local': str, 'command': str, 'environment': dict,
                'inputs': list, 'code': list, 'outputs': list, 'counts': dict,
                'failures': list, 'manual_changes': list, 'notes': list}
    for key, typ in required.items():
        if key not in wf:
            return f'workflow 缺必需字段 {key}'
        if not isinstance(wf[key], typ):
            return f'workflow.{key} 类型应为 {typ.__name__}'
    if isinstance(wf.get('exit_code'), bool) or not isinstance(wf.get('exit_code'), int):
        return 'workflow.exit_code 必须是整数'
    if isinstance(wf.get('elapsed_s'), bool) or not isinstance(wf.get('elapsed_s'), (int, float)) \
            or not math.isfinite(wf['elapsed_s']) or wf['elapsed_s'] < 0:
        return 'workflow.elapsed_s 必须是非负有限数'
    for key, allowed in (('outputs', set(DATA_FILES)), ('code', set(CODE_FILES)),
                         ('inputs', set(INPUT_FILES))):
        seen = set()
        for i, row in enumerate(wf[key]):
            if not isinstance(row, dict):
                return f'workflow.{key}[{i}] 必须是对象'
            if not isinstance(row.get('path'), str) or row['path'] not in allowed:
                return f'workflow.{key}[{i}].path 非法或越界'
            if row['path'] in seen:
                return f'workflow.{key} 路径重复：{row["path"]}'
            seen.add(row['path'])
            if isinstance(row.get('bytes'), bool) or not isinstance(row.get('bytes'), int) \
                    or row['bytes'] < 0:
                return f'workflow.{key}[{i}].bytes 必须是非负整数'
            digest = row.get('sha256')
            if not isinstance(digest, str) or len(digest) != 64 \
                    or any(c not in '0123456789abcdef' for c in digest):
                return f'workflow.{key}[{i}].sha256 必须是64位小写十六进制'
        if seen != allowed:
            return f'workflow.{key} 文件集合不完整或含多余项'
    return None


# ── 独立实现：softmax / 注意力 ────────────────────────────────────
def sm(S, allowed=None):
    S = np.asarray(S, float)
    if allowed is None:
        allowed = np.ones(S.shape, bool)
    allowed = np.asarray(allowed, bool)
    if allowed.shape != S.shape:
        raise ValueError('mask shape')
    out = np.zeros_like(S)
    for i in range(S.shape[0]):
        idx = np.where(allowed[i])[0]
        if idx.size == 0:
            raise ValueError('row fully masked')
        v = S[i, idx]
        e = np.exp(v - v.max())
        out[i, idx] = e / e.sum()
    return out


def attention(X, WQ, WK, WV, mask=None, T=1.0):
    X = np.asarray(X, float)
    Q = X @ np.asarray(WQ, float)
    K = X @ np.asarray(WK, float)
    V = X @ np.asarray(WV, float)
    dk = Q.shape[1]
    S = Q @ K.T / math.sqrt(dk) / float(T)
    A = sm(S, mask)
    return Q, K, V, S, A, A @ V


# ── 独立实现：迁移 ───────────────────────────────────────────────
def fwd(p, X):
    H = np.tanh(X @ p['W1'] + p['b1'])
    return (H @ p['W2'] + p['b2']).ravel(), H


def grad(p, X, y):
    n = X.shape[0]
    P, H = fwd(p, X)
    R = P - y
    loss = float((R * R).sum() / (2 * n))
    g = {}
    g['W2'] = H.T @ (R / n)[:, None]
    g['b2'] = (R / n)[:, None].sum(0)
    dZ = ((R / n)[:, None] @ p['W2'].T) * (1 - H * H)
    g['W1'] = X.T @ dZ
    g['b1'] = dZ.sum(0)
    return loss, g


def mae(p, X, y):
    return float(np.abs(fwd(p, X)[0] - y).mean())


def rmse(p, X, y):
    return float(np.sqrt(((fwd(p, X)[0] - y) ** 2).mean()))


def train(p, X, y, steps, eta, mode='all'):
    p = {k: v.copy() for k, v in p.items()}
    frozen = ['W1', 'b1'] if mode == 'freeze' else []
    for _ in range(steps):
        _, g = grad(p, X, y)
        for k in p:
            if k in frozen:
                continue
            p[k] = p[k] - eta * g[k]
    return p


def train_history(p, X, y, steps, eta):
    """独立逐 step 重算源 loss；返回末参数与 step0—steps 完整历史。"""
    p = {k: v.copy() for k, v in p.items()}
    hist = []
    for step in range(steps + 1):
        pred, _ = fwd(p, X)
        hist.append({'step': step, 'loss': float(np.mean((pred - y) ** 2) / 2)})
        if step == steps:
            break
        _, g = grad(p, X, y)
        for k in p:
            p[k] = p[k] - eta * g[k]
    return p, hist


def load_data(tspec):
    path = DATA / str(tspec.get('data_file', 'transfer_data.csv'))
    raw = path.read_bytes()
    rows = list(csv.DictReader(raw.decode('utf-8').splitlines()))
    src = [r for r in rows if r['split'] == 'source']
    tgt = [r for r in rows if r['split'] != 'source']
    Xs = np.array([[float(r['x1']), float(r['x2'])] for r in src])
    Xt = np.array([[float(r['x1']), float(r['x2'])] for r in tgt])
    ysA = np.array([float(r['y_srcA']) for r in src])
    ysB = np.array([float(r['y_srcB']) for r in src])
    yt = np.array([float(r['y_target']) for r in tgt])
    return {'Xs': Xs, 'Xt': Xt, 'ysA': ysA, 'ysB': ysB, 'yt': yt,
            'sha256': hashlib.sha256(raw).hexdigest(), 'rows': len(rows),
            'splits': {s: sum(1 for r in tgt if r['split'] == s)
                       for s in ('target_train', 'target_val', 'target_test')},
            'ids': [r['id'] for r in rows],
            'canon': [r['canonical_identity'] for r in rows]}


def run_transfer(tspec):
    n_src = tspec['n']['source']
    n_tgt = tspec['n']['target']
    n_tr = tspec['n']['target_train']
    n_val = tspec['n']['target_val']
    n_te = tspec['n']['target_test']
    d = load_data(tspec)
    Xs, Xt = d['Xs'], d['Xt']
    ysA, ysB, yt = d['ysA'], d['ysB'], d['yt']
    rng2 = np.random.default_rng(tspec['seeds']['init'])
    W1 = rng2.normal(0, tspec['nn']['init_std'], (2, 6))
    W2 = rng2.normal(0, tspec['nn']['init_std'], (6, 1))
    p0 = {'W1': W1, 'b1': np.zeros(6), 'W2': W2, 'b2': np.zeros(1)}
    eta = tspec['nn']['eta']
    src_steps = tspec['nn']['src_steps']
    tgt_steps = tspec['nn']['tgt_steps']
    pA, histA = train_history(p0, Xs, ysA, src_steps, eta)
    pB, histB = train_history(p0, Xs, ysB, src_steps, eta)
    Xtr, ytr = Xt[:n_tr], yt[:n_tr]
    Xval, yval = Xt[n_tr:n_tr + n_val], yt[n_tr:n_tr + n_val]
    Xte, yte = Xt[n_tr + n_val:], yt[n_tr + n_val:]
    out = {}
    out['mean'] = {'val': np.full(n_val, ytr.mean()), 'test': np.full(n_te, ytr.mean()),
                   'step': None}
    A = np.hstack([Xtr, np.ones((n_tr, 1))])
    G = A.T @ A / n_tr + np.diag([tspec['ridge']['lambda'], tspec['ridge']['lambda'], 0.0])
    b = np.linalg.solve(G, A.T @ ytr / n_tr)
    out['ridge'] = {'val': np.hstack([Xval, np.ones((n_val, 1))]) @ b,
                    'test': np.hstack([Xte, np.ones((n_te, 1))]) @ b, 'step': None}
    for name in NEURAL:
        if name == 'scratch':
            start, mode = p0, 'all'
        else:
            mode_, src = name.split('_')
            sp = pA if src == 'A' else pB
            start = {'W1': sp['W1'].copy(), 'b1': sp['b1'].copy(), 'W2': p0['W2'].copy(),
                     'b2': p0['b2'].copy()}
            mode = 'freeze' if mode_ == 'freeze' else 'all'
        # 逐 step 记录 val，取最早最小
        p = {k: v.copy() for k, v in start.items()}
        frozen = ['W1', 'b1'] if mode == 'freeze' else []
        vals = [mae(p, Xval, yval)]
        train_vals, losses, enc_norms, head_norms, frozen_deltas = [], [], [], [], []
        steps_params = [{k: v.copy() for k, v in p.items()}]
        for step in range(tgt_steps + 1):
            pred_train, _ = fwd(p, Xtr)
            losses.append(float(np.mean((pred_train - ytr) ** 2) / 2))
            train_vals.append(float(np.mean(np.abs(pred_train - ytr))))
            _, g = grad(p, Xtr, ytr)
            enc_norms.append(float(np.sqrt(sum(np.sum(g[k] ** 2) for k in ('W1', 'b1')))))
            head_norms.append(float(np.sqrt(sum(np.sum(g[k] ** 2) for k in ('W2', 'b2')))))
            frozen_deltas.append(float(max((np.max(np.abs(p[k] - start[k])) for k in frozen), default=0.0)))
            if step == tgt_steps:
                break
            for k in p:
                if k in frozen:
                    continue
                p[k] = p[k] - eta * g[k]
            vals.append(mae(p, Xval, yval))
            steps_params.append({k: v.copy() for k, v in p.items()})
        best = min(range(len(vals)), key=lambda i: (vals[i], i))
        bp = steps_params[best]
        out[name] = {'val': fwd(bp, Xval)[0], 'test': fwd(bp, Xte)[0], 'step': best,
                     'val_curve': vals, 'train_curve': train_vals, 'loss_curve': losses,
                     'grad_encoder_curve': enc_norms, 'grad_head_curve': head_norms,
                     'frozen_curve': frozen_deltas, 'params': bp, 'start': start}
    metrics = {}
    for k in SCHEMES:
        metrics[k] = {'val': {'n': n_val, 'mae': float(np.abs(out[k]['val'] - yval).mean()),
                              'rmse': float(np.sqrt(((out[k]['val'] - yval) ** 2).mean()))},
                      'test': {'n': n_te, 'mae': float(np.abs(out[k]['test'] - yte).mean()),
                               'rmse': float(np.sqrt(((out[k]['test'] - yte) ** 2).mean()))},
                      'step': out[k]['step']}
    return {'Xs': Xs, 'Xt': Xt, 'yt': yt, 'p0': p0, 'pA': pA, 'pB': pB,
            'source_curves': {'A': histA, 'B': histB},
            'out': out, 'metrics': metrics, 'n': (n_tr, n_val, n_te), 'data': d}


# ── 报告发布：独占创建，不覆盖 ───────────────────────────────────
def _jsonable(obj):
    if isinstance(obj, float):
        if math.isnan(obj):
            return 'not-a-number'
        if obj == math.inf:
            return '+inf'
        if obj == -math.inf:
            return '-inf'
        return obj
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    return obj


def _cleanup_report_stage(stage):
    """仅清理本调用自建报告 stage；对同步盘/杀毒软件的短暂锁做有界等待。"""
    if stage is None:
        return
    for attempt in range(20):
        try:
            if not stage.exists():
                return
            shutil.rmtree(stage)
            return
        except OSError:
            if attempt < 19:
                time.sleep(0.25)
    _say(f'[check_v5] 警告：自建报告暂存清理失败，保留现场：{stage.name}')


def write_report(path, obj):
    path = Path(path)
    parent = path.parent
    stage = None  # 仅指向本调用由 mkdtemp 创建的目录；永不清理他人 stage。
    try:
        parent.mkdir(parents=True, exist_ok=True)
        stage = Path(tempfile.mkdtemp(prefix='.check-report-', dir=str(parent)))
        tmp = stage / 'r.json'
        tmp.write_text(json.dumps(_jsonable(obj), ensure_ascii=False, indent=1,
                                  allow_nan=False), encoding='utf-8')
        try:
            os.link(tmp, path)
            return 'ok'
        except FileExistsError:
            return 'exists'
    except OSError:
        return 'error'
    finally:
        _cleanup_report_stage(stage)


def _main(argv=None):
    ap = argparse.ArgumentParser(add_help=True)
    ap.add_argument('--run-dir', required=True)
    ap.add_argument('--report', default=None)
    args = ap.parse_args(argv)
    run = Path(args.run_dir).expanduser().resolve()
    if not run.is_dir():
        _say(f'[check_v5] 运行目录不存在：{run.name}')
        return 2

    if args.report:
        rep = Path(args.report).expanduser().resolve()
        if rep.exists():
            _say('[check_v5] 报告目标已存在，拒绝覆盖')
            return 2
        for root in (run, HERE, DATA):
            try:
                rep.relative_to(root)
            except ValueError:
                continue
            _say(f'[check_v5] 报告不能写进 {root.name}')
            return 2
        for rel in DATA_FILES + ['workflow.json']:
            if rep == run / rel:
                _say('[check_v5] 报告不能覆盖被核文件')
                return 2

    # 1 文件集
    present = sorted(p.name for p in run.iterdir() if p.is_file())
    expected = sorted(DATA_FILES + ['workflow.json'])
    add('files.exact', present == expected, f'{present}')
    add('files.no_subdir', not any(p.is_dir() for p in run.iterdir()))

    try:
        wf = json.loads((run / 'workflow.json').read_text(encoding='utf-8'))
        info = json.loads((run / 'info_vae.json').read_text(encoding='utf-8'))
        attn = json.loads((run / 'attention.json').read_text(encoding='utf-8'))
        rep_t = json.loads((run / 'transfer_report.json').read_text(encoding='utf-8'))
        params = json.loads((run / 'transfer_params.json').read_text(encoding='utf-8'))
        gen = json.loads((run / 'generation_eval.json').read_text(encoding='utf-8'))
        summ = json.loads((run / 'run_summary.json').read_text(encoding='utf-8'))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        add('files.readable', False, exc)
        return _finish(args.report, run)
    add('files.readable', True)
    structure_error = workflow_structure_error(wf)
    add('wf.structure', structure_error is None, structure_error or '字段/成员/路径/bytes/SHA 完整')
    if structure_error is not None:
        return _finish(args.report, run)

    a_spec = json.loads((DATA / 'attention_spec.json').read_text(encoding='utf-8'))
    t_spec = json.loads((DATA / 'transfer_spec.json').read_text(encoding='utf-8'))
    g_spec = json.loads((DATA / 'generation_eval.json').read_text(encoding='utf-8'))

    # 2 信息论与 VAE
    p = np.array([0.5, 0.5])
    q = np.array([0.75, 0.25])
    H = float(-(p * np.log2(p)).sum())
    CE = float(-(p * np.log2(q)).sum())
    KL = float((p * np.log2(p / q)).sum())
    KLr = float((q * np.log2(q / p)).sum())
    I = info['info']
    add('info.H', close(I['H_bit'], H))
    add('info.CE', close(I['CE_bit'], CE))
    add('info.KL', close(I['KL_pq_bit'], KL))
    add('info.KL_rev', close(I['KL_qp_bit'], KLr))
    add('info.identity', close(I['CE_bit'], I['H_bit'] + I['KL_pq_bit']))
    add('info.asymmetry', KL - KLr > 1e-3)
    add('info.zero', close(I['zero_case']['H_bit'], 0.0)
        and close(I['zero_case']['CE_bit'], -math.log2(0.9))
        and close(I['zero_case']['KL_bit'], -math.log2(0.9)))
    sc = I.get('support_conflict', {})
    add('info.support.status', sc.get('status') == 'math_infinite')
    add('info.support.ce', sc.get('CE_bit') == '+inf')
    add('info.support.kl', sc.get('KL_bit') == '+inf')
    std_json = True
    for f in sorted(run.glob('*.json')):
        txt = f.read_text(encoding='utf-8')
        if 'Infinity' in txt or 'NaN' in txt:
            std_json = False
            break
    add('json.standard', std_json)
    nll = -math.log(0.8) - math.log(0.7)
    klv = 0.5 * (1.0 + 0.25 - 1.0 - math.log(0.25))
    V = info['vae']
    add('vae.nll', close(V['recon_nll_sum'], nll))
    add('vae.kl', close(V['kl_sum'], klv))
    add('vae.total', close(V['total_sum'], nll + klv))
    add('vae.batch_mean', V['batch_size'] == 1
        and close(V['batch_mean_negative_elbo_nat'], nll + klv)
        and close(V['negative_elbo_single_mc_nat'], nll + klv))
    add('vae.weighted_variant_named', close(V['feature_mean_nll_plus_kl_weighted_variant'],
                                           (nll / 2) + klv) and 'total_mean' not in V)
    add('vae.beta', close(V['beta'], 1.0))

    # 3 注意力
    X = np.array(a_spec['X'], float)
    WQ = np.array(a_spec['WQ'], float)
    WK = np.array(a_spec['WK'], float)
    WV = np.array(a_spec['WV'], float)
    Q, K, Vv, S, A, O = attention(X, WQ, WK, WV)
    add('attn.Q', close(attn['base']['Q'], Q))
    add('attn.K', close(attn['base']['K'], K))
    add('attn.V', close(attn['base']['V'], Vv))
    add('attn.S', close(attn['base']['S'], S))
    add('attn.A', close(attn['base']['A'], A))
    add('attn.O', close(attn['base']['O'], O))
    add('attn.rowsum', close(np.sum(A, axis=1), np.ones(3)))
    mask = a_spec['mask']
    _, _, _, _, Am, Om = attention(X, WQ, WK, WV, mask=mask)
    add('attn.mask.A', close(attn['masked']['A'], Am))
    add('attn.mask.O', close(attn['masked']['O'], Om))
    add('attn.mask.zero', float(Am[0][2]) == 0.0 and float(Am[1][2]) == 0.0)
    add('attn.mask.rowsum', close(Am.sum(axis=1), np.ones(3)))
    causal = a_spec['causal']
    _, _, _, _, Ac, Oc = attention(X, WQ, WK, WV, mask=causal)
    add('attn.causal', close(attn['causal']['A'], Ac))
    T = float(a_spec['temperature'])
    _, _, _, _, Aw, _ = attention(X, WQ, WK, WV, T=T)
    add('attn.temp', close(attn['temperature']['A'], Aw))
    add('attn.temp.rows', close(attn['temperature']['row_sums'], np.ones(3)))
    sc = a_spec['stability_scores']
    ex = np.exp(np.array(sc) - max(sc))
    add('attn.stable', close(attn['stable']['probs'], ex / ex.sum()))
    perm = a_spec['perm']
    Xp = X[perm]
    mp = np.array(mask, bool)[np.ix_(perm, perm)]
    _, _, _, _, _, Op = attention(Xp, WQ, WK, WV, mask=mp)
    add('attn.perm.equiv', close(Op, Om[perm]))
    add('attn.perm.readout_sum', close(attn['readout']['sum'], Om.sum(axis=0))
        and close(attn['readout']['sum'], Op.sum(axis=0)))
    add('attn.perm.readout_mean', close(attn['readout']['mean'], Om.mean(axis=0))
        and close(attn['readout']['mean'], Op.mean(axis=0)))
    old_to_new = [0] * len(perm)
    for new_i, old_i in enumerate(perm):
        old_to_new[old_i] = new_i
    add('attn.perm.maps', attn['perm']['perm_new_to_old'] == perm
        and attn['perm']['perm_old_to_new'] == old_to_new)
    add('attn.perm.causal_breaks', not close(attention(Xp, WQ, WK, WV, mask=causal)[5], Oc[perm]))
    add('attn.dk', attn['spec']['dk'] == 2 and attn['spec']['dv'] == 2)

    # 4 迁移
    ref = run_transfer(t_spec)
    M = rep_t['metrics']
    for k in SCHEMES:
        add(f'tr.{k}.val.mae', close(M[k]['val']['mae'], ref['metrics'][k]['val']['mae'], 1e-10))
        add(f'tr.{k}.val.rmse', close(M[k]['val']['rmse'], ref['metrics'][k]['val']['rmse'], 1e-10))
        add(f'tr.{k}.test.mae', close(M[k]['test']['mae'], ref['metrics'][k]['test']['mae'], 1e-10))
        add(f'tr.{k}.test.rmse', close(M[k]['test']['rmse'], ref['metrics'][k]['test']['rmse'], 1e-10))
        add(f'tr.{k}.n', M[k]['val']['n'] == 12 and M[k]['test']['n'] == 24)
    for k in NEURAL:
        add(f'tr.{k}.step', M[k]['selected_step'] == ref['out'][k]['step'],
            f"{M[k]['selected_step']} vs {ref['out'][k]['step']}")
        add(f'tr.{k}.params', M[k]['params'] == 25 and M[k]['trainable'] ==
            (7 if k.startswith('freeze') else 25))
    add('tr.mean.params', M['mean']['params'] == 1)
    add('tr.ridge.params', M['ridge']['params'] == 3)
    # 参数块与源/初始一致性
    ini = params['initial']
    for k in ('W1', 'W2'):
        add(f'params.init.{k}', close(ini[k], ref['p0'][k]))
    for k in ('b1', 'b2'):
        add(f'params.init.{k}', bool(np.allclose(np.asarray(ini[k], float), 0.0)))
    add('params.sourceA', close(params['source_final']['A']['W1'], ref['pA']['W1'], 1e-10))
    add('params.sourceB', close(params['source_final']['B']['W1'], ref['pB']['W1'], 1e-10))
    for k in NEURAL:
        sel = params['selected'][k]
        if k == 'scratch':
            add('params.scratch.head_init',
                close(ref['out'][k]['start']['W2'], ref['p0']['W2'])
                and close(ref['out'][k]['start']['b2'], ref['p0']['b2']))
        else:
            mode_, src = k.split('_')
            # W2/b2 必须从共同初始头出发（第 0 步）
            add(f'params.{k}.start_head', close(ref['out'][k]['start']['W2'], ref['p0']['W2'])
                and close(ref['out'][k]['start']['b2'], ref['p0']['b2']))
            add(f'params.{k}.encoder_from_source',
                close(ref['out'][k]['start']['W1'], (ref['pA'] if src == 'A' else ref['pB'])['W1']))
            if mode_ == 'freeze':
                src_p = ref['pA'] if src == 'A' else ref['pB']
                add(f'params.{k}.frozen', close(sel['W1'], src_p['W1'])
                    and close(sel['b1'], src_p['b1']))
    add('tr.delta.freeze_A', close(rep_t['deltas']['freeze_A'],
                                   M['freeze_A']['val']['mae'] - M['scratch']['val']['mae']))
    add('tr.delta.finetune_A', close(rep_t['deltas']['finetune_A'],
                                     M['finetune_A']['val']['mae'] - M['scratch']['val']['mae']))
    add('tr.delta.freeze_B', close(rep_t['deltas']['freeze_B'],
                                   M['freeze_B']['val']['mae'] - M['scratch']['val']['mae']))
    add('tr.verdict', all(M[k]['verdict'] in ('改善', '劣化', '近似相同')
                          for k in ('freeze_A', 'finetune_A', 'freeze_B', 'finetune_B')))
    if 'frozen_maxdelta' in M['freeze_A']:
        add('tr.freeze.maxdelta0', float(M['freeze_A']['frozen_maxdelta']) == 0.0
            and float(M['freeze_B']['frozen_maxdelta']) == 0.0)
    val_maes = {k: M[k]['val']['mae'] for k in SCHEMES}
    best = min(SCHEMES, key=lambda k: (val_maes[k], SCHEMES.index(k)))
    add('tr.main', rep_t['main_scheme'] == best, f"{rep_t['main_scheme']} vs {best}")
    add('tr.test_note', isinstance(rep_t['costs'].get('note'), str))
    # 数据绑定：CSV 真被 run 读取，且与独立解析一致
    db = rep_t.get('data_binding', {})
    add('data.sha', db.get('sha256') == ref['data']['sha256'])
    add('data.rows', db.get('rows') == 220 and db.get('source_rows') == 160
        and db.get('target_rows') == 60)
    add('data.splits', db.get('splits') == {'source': 160, 'target_train': 24,
                                            'target_val': 12, 'target_test': 24})
    add('data.ids', len(set(ref['data']['ids'])) == 220
        and db.get('source_ids') == ['S000', 'S159']
        and db.get('target_ids') == ['T000', 'T059'])
    add('data.canon', len(set(ref['data']['canon'])) == 220)
    add('data.binding', 'CSV' in str(db.get('binding', '')) and db.get('id_unique') is True)
    # 源每步日志与成本
    for source in ('A', 'B'):
        actual = rep_t['source_curves'][source]
        expected = ref['source_curves'][source]
        add(f'source.{source}.identity', len(actual) == 801
            and [r.get('step') for r in actual] == list(range(801))
            and len({r.get('step') for r in actual}) == 801)
        add(f'source.{source}.loss', len(actual) == len(expected)
            and all(close(a.get('loss'), e['loss'], 1e-10) for a, e in zip(actual, expected)))
    add('cost.source_A', rep_t['costs'].get('source_A_seconds', 0) > 0)
    add('cost.source_B', rep_t['costs'].get('source_B_seconds', 0) > 0)
    add('cost.updates', rep_t['costs'].get('source_param_updates_total') == 40000
        and rep_t['costs']['target_param_updates']['freeze_A'] == 2100
        and rep_t['costs']['target_param_updates']['finetune_A'] == 7500)
    # 目标起点 / best / last / 冻结 / 全参数差分
    add('params.target_start', all(k in params.get('target_start', {}) for k in NEURAL))
    add('params.selected_last', all(k in params.get('selected', {}) and k in params.get('last', {})
                                    for k in NEURAL))
    gc = rep_t.get('grad_check', {})
    add('grad.check', gc.get('max_abs_err', 1.0) < 1e-8 and gc.get('n_params') == 25)
    fc = M['freeze_A'].get('frozen_check', {})
    fcB = M['freeze_B'].get('frozen_check', {})
    add('freeze.check', fc.get('W1_maxdelta') == 0.0 and fc.get('b1_maxdelta') == 0.0
        and fc.get('W2_maxdelta_from_start', 0) > 0
        and fcB.get('W1_maxdelta') == 0.0 and fcB.get('b1_maxdelta') == 0.0)
    # 身份隔离
    ids = rep_t['identity']
    add('tr.id.no_overlap', ids['id_overlap'] == [] and ids['canonical_overlap'] == [])
    add('tr.id.sources', ids['source_ids'] == ['S000', 'S159'])
    add('tr.id.targets', ids['target_ids'] == ['T000', 'T059'])
    # 预测 CSV：先核列与 (scheme,split,id) 精确全集，再核值；重绑 SHA 不能掩盖重复/漏行。
    with (run / 'transfer_predictions.csv').open(encoding='utf-8', newline='') as f:
        reader = csv.DictReader(f)
        pred_fields = reader.fieldnames
        rows = list(reader)
    add('pred.columns', pred_fields == ['scheme', 'split', 'id', 'target', 'pred'])
    expected_pred = {(k, split, f'T{i:03d}') for k in SCHEMES
                     for split, indices in (('val', range(24, 36)), ('test', range(36, 60)))
                     for i in indices}
    actual_pred = [(r.get('scheme'), r.get('split'), r.get('id')) for r in rows]
    add('pred.n', len(rows) == 7 * 36)
    add('pred.identity', len(actual_pred) == len(set(actual_pred)) == len(expected_pred)
        and set(actual_pred) == expected_pred)
    ok = True
    try:
        for r in rows:
            k, split, sid = r['scheme'], r['split'], r['id']
            if (k, split, sid) not in expected_pred:
                ok = False
                break
            i = int(sid[1:])
            idx = i - 24 if split == 'val' else i - 36
            if not 0 <= idx < (12 if split == 'val' else 24):
                ok = False
                break
            want = (ref['out'][k]['val'] if split == 'val' else ref['out'][k]['test'])[idx]
            if not close(float(r['pred']), want, 1e-10):
                ok = False
                break
    except (ValueError, KeyError, IndexError, TypeError):
        ok = False
    add('pred.values', ok)
    try:
        tg_ok = all((r.get('scheme'), r.get('split'), r.get('id')) in expected_pred
                    and close(float(r['target']), ref['yt'][int(r['id'][1:])], 1e-12)
                    for r in rows)
    except (ValueError, KeyError, IndexError, TypeError):
        tg_ok = False
    add('pred.targets', tg_ok)
    # 曲线：5 方案 × step0—300 精确唯一全集，并逐列独立重算。
    with (run / 'transfer_curves.csv').open(encoding='utf-8', newline='') as f:
        reader = csv.DictReader(f)
        curve_fields = reader.fieldnames
        crows = list(reader)
    add('curves.columns', curve_fields == ['scheme', 'step', 'loss', 'train_mae', 'val_mae',
                                          'grad_encoder_norm', 'grad_head_norm', 'frozen_maxdelta'])
    expected_curve = {(k, s) for k in NEURAL for s in range(301)}
    okc = True
    actual_curve = []
    try:
        for r in crows:
            k = r['scheme']
            if k not in NEURAL or not r['step'].isdigit():
                okc = False
                break
            s = int(r['step'])
            actual_curve.append((k, s))
            if (k, s) not in expected_curve:
                okc = False
                break
            for field, series in (('loss', 'loss_curve'), ('train_mae', 'train_curve'),
                                  ('val_mae', 'val_curve'), ('grad_encoder_norm', 'grad_encoder_curve'),
                                  ('grad_head_norm', 'grad_head_curve'),
                                  ('frozen_maxdelta', 'frozen_curve')):
                if not close(float(r[field]), ref['out'][k][series][s], 1e-10):
                    okc = False
                    break
            if not okc:
                break
    except (ValueError, KeyError, IndexError, TypeError):
        okc = False
    add('curves.n', len(crows) == 5 * 301)
    add('curves.identity', len(actual_curve) == len(crows)
        and len(set(actual_curve)) == len(expected_curve) and set(actual_curve) == expected_curve)
    add('curves.values', okc)
    add('curves.frozen0', all(float(r['frozen_maxdelta']) == 0.0 for r in crows
                             if r['scheme'].startswith('freeze')))
    add('curves.encoder_grad_positive', all(float(r['grad_encoder_norm']) >= 0 for r in crows))
    # 成本
    add('cost.source_steps', rep_t['costs']['source_steps_each'] == 800
        and rep_t['costs']['target_steps'] == 300)
    add('cost.samples', rep_t['costs']['source_samples_per_step'] == 160
        and rep_t['costs']['target_samples_per_step'] == 24)
    add('cost.positive', rep_t['costs']['source_A_seconds'] > 0
        and rep_t['costs']['source_B_seconds'] > 0
        and all(v >= 0 for v in rep_t['costs']['per_scheme_seconds'].values()))

    # 5 生成评价
    G = gen
    cands = g_spec['candidates']
    valid = [c for c in cands if c['valid']]
    labels = sorted({c['label'] for c in valid})
    novel = sorted(set(labels) - set(g_spec['reference_train']))
    covered = sorted(set(labels) & set(g_spec['label_universe']))
    add('gen.valid', G['validity']['num'] == len(valid) and G['validity']['den'] == len(cands))
    add('gen.unique', G['unique_valid']['num'] == len(labels)
        and G['unique_valid']['den'] == len(valid))
    add('gen.novel', G['novelty']['num'] == len(novel) and G['novelty']['labels'] == novel)
    add('gen.coverage', G['coverage']['num'] == len(covered)
        and G['coverage']['den'] == len(g_spec['label_universe']))
    passed = [x for x in novel if g_spec['proxy_scores'][x] < g_spec['proxy_threshold']]
    add('gen.proxy', G['proxy']['num'] == len(passed) and G['proxy']['passed'] == passed)
    add('gen.unevaluated', all(v == '未评估' for v in G['unevaluated'].values()))
    add('gen.validity_value', close(G['validity']['value'], len(valid) / len(cands)))

    # 6 workflow
    add('wf.schema', wf.get('schema') == 'lec12-workflow/2')
    add('wf.exit', wf.get('exit_code') == 0)
    add('wf.outputs_exact', sorted(o['path'] for o in wf['outputs']) == sorted(DATA_FILES))
    add('wf.outputs_sha', all(sha(run / o['path']) == o['sha256'] for o in wf['outputs']))
    add('wf.outputs_bytes', all((run / o['path']).stat().st_size == o['bytes']
                                for o in wf['outputs']))
    add('wf.code_exact', sorted(c['path'] for c in wf['code']) == sorted(CODE_FILES))
    add('wf.code_sha', all(sha(HERE.parent / c['path']) == c['sha256'] for c in wf['code']))
    add('wf.inputs_exact', sorted(i['path'] for i in wf['inputs']) == sorted(INPUT_FILES))
    add('wf.inputs_sha', all(sha(HERE.parent / i['path']) == i['sha256'] for i in wf['inputs']))
    add('wf.counts', wf['counts'] == {'outputs': 9, 'code': 5, 'inputs': 4})
    add('wf.no_failures', wf.get('failures') == [])
    add('wf.env', bool(wf['environment'].get('numpy')) and bool(wf['environment'].get('python')))
    add('wf.elapsed', wf.get('elapsed_s', 0) > 0)
    add('wf.no_self_success', 'success' not in json.dumps(wf)[:200].lower())
    add('sum.headline', close(summ['headline']['H_bit'], H)
        and close(summ['headline']['KL_pq_bit'], KL)
        and summ['headline']['main_scheme'] == best)

    # 7 表格 CSV：66 个 (matrix,row,col) 坐标必须唯一且精确完整。
    with (run / 'attention_tables.csv').open(encoding='utf-8', newline='') as f:
        reader = csv.DictReader(f)
        table_fields = reader.fieldnames
        trows = list(reader)
    add('tables.columns', table_fields == ['matrix', 'row', 'col', 'value'])
    matrices = {'Q': Q, 'K': K, 'V': Vv, 'S': S, 'A': A, 'O': O,
                'A_mask': Am, 'O_mask': Om, 'A_causal': Ac}
    expected_cells = {(name, i, j) for name, mx in matrices.items()
                      for i in range(mx.shape[0]) for j in range(mx.shape[1])}
    actual_cells, okv = [], True
    try:
        for r in trows:
            name = r['matrix']
            if name not in matrices or not r['row'].isdigit() or not r['col'].isdigit():
                okv = False
                break
            i, j = int(r['row']), int(r['col'])
            actual_cells.append((name, i, j))
            if (name, i, j) not in expected_cells or not close(float(r['value']), matrices[name][i, j], 1e-12):
                okv = False
                break
    except (ValueError, KeyError, IndexError, TypeError):
        okv = False
    add('tables.n', len(trows) == 66)
    add('tables.identity', len(actual_cells) == len(trows)
        and len(set(actual_cells)) == len(expected_cells) and set(actual_cells) == expected_cells)
    add('tables.values', okv)

    return _finish(args.report, run)


def _finish(report, run):
    failed = [c for c in CHECKS if not c['ok']]
    if report:
        code = write_report(report, {
            'schema': 'lec12-check/1', 'run_dir': run.name,
            'checks_total': len(CHECKS), 'checks_passed': len(CHECKS) - len(failed),
            'failures': failed, 'all_match': not failed})
        if code == 'exists':
            _say('[check_v5] 报告目标被并发创建，已保全原文件')
            return 2
        if code == 'error':
            _say('[check_v5] 写报告失败')
            return 3
    if failed:
        _say(f'[check_v5] {len(CHECKS) - len(failed)}/{len(CHECKS)} 通过；失败 {len(failed)} 项')
        for c in failed[:12]:
            _say(f'  - {c["name"]} {c["detail"]}')
        return 1
    _say(f'[check_v5] {len(CHECKS)}/{len(CHECKS)} 全部通过')
    return 0


def main(argv=None):
    """所有损坏输入都以可读失败退出；不得向学生泄露 traceback。"""
    try:
        return _main(argv)
    except (KeyError, TypeError, IndexError, ValueError, AttributeError,
            ZeroDivisionError, csv.Error) as exc:
        _say(f'[check_v5] 运行目录结构或内容非法：{type(exc).__name__}: {exc}')
        return 1
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        _say(f'[check_v5] 文件读取或解析失败：{type(exc).__name__}: {exc}')
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
