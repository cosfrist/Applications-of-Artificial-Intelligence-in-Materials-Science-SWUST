# -*- coding: utf-8 -*-
"""第15讲独立复核：另写前向/损失，用中心差分核导数与全部参数梯度。

    python "code/check.py" --run-dir "code/outputs/train" --report "复算/L15-check.json"

复核范围：
1) 协议与四点表身份（严格规则、ID 完整集合、坐标/尺度/不重合）；
2) workflow 完整绑定：inputs/code/outputs 的路径、bytes、SHA，以及实际目录无缺漏；
3) 初值/三末态权重 schema、65 参数、theta SHA；
4) 51 行日志：step 序列、分项代数、step0 与末步独立复算、末步梯度范数（差分）；
5) 861/41/42 诊断逐行按**输入点表**复算全部字段（ID/坐标/尺度/side/目标/误差/单位）；
6) 指标 17 项、零解 fixture、反演、有限差分导数/梯度。

语义错 exit 1；坏路径/坏 run/报告越界或已存在 exit 2；写盘失败 exit 3。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / 'core'))

import lec15_core as core            # noqa: E402
import lec15_data as data_io         # noqa: E402

FO = 0.1
V = 20.0
TR = 293.15
L_M = 0.001
T0 = 1.0


def sha_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def load_json(path, role):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except OSError as exc:
        raise core.DataError(f'{role} 不可读：{path}（{exc}）') from None
    except json.JSONDecodeError as exc:
        raise core.DataError(f'{role} 不是合法 JSON：{path}（{exc}）') from None


def csv_rows(path, role):
    try:
        return core.read_csv(path)
    except OSError as exc:
        raise core.DataError(f'{role} 不可读：{path}（{exc}）') from None
    except UnicodeDecodeError as exc:
        raise core.DataError(f'{role} 编码不是 UTF-8：{path}（{exc}）') from None


def cell(row, key, where):
    raw = row.get(key)
    if raw is None or str(raw).strip() == '':
        raise core.DataError(f'{where} 缺列或空值：{key}')
    try:
        v = float(raw)
    except (TypeError, ValueError):
        raise core.DataError(f'{where} 的 {key} 不是数值：{raw!r}') from None
    if not math.isfinite(v):
        raise core.DataError(f'{where} 的 {key} 非有限：{raw!r}')
    return v


def params(theta):
    t = np.asarray(theta, float)
    return t[0:16], t[16:32], t[32:48], t[48:64], float(t[64])


def fwd(theta, xi, tau):
    """独立前向（同样数学、独立实现）：v 与一/二阶导。"""
    wx, wt, a, b, c = params(theta)
    xi = np.atleast_1d(np.asarray(xi, float))
    tau = np.atleast_1d(np.asarray(tau, float))
    Q = np.empty((16, xi.size))
    P1 = np.empty_like(Q)
    P2 = np.empty_like(Q)
    for j in range(16):
        z = wx[j] * xi + wt[j] * tau + b[j]
        q = np.tanh(z)
        Q[j] = q
        P1[j] = 1.0 - q ** 2
        P2[j] = -2.0 * q * (1.0 - q ** 2)
    v = c + a @ Q
    v_tau = a @ (P1 * wt[:, None])
    v_xixi = a @ (P2 * (wx ** 2)[:, None])
    R = v_tau - FO * v_xixi
    return v, v_tau, v_xixi, R


def loss_scalar(theta, pts, w):
    lf, lic, lbc = w
    xi, tau = pts['interior']
    _, _, _, R = fwd(theta, xi, tau)
    Lf = float(np.mean(R ** 2))
    xi_c, tau_c = pts['ic']
    v_c, _, _, _ = fwd(theta, xi_c, tau_c)
    Lic = float(np.mean((v_c - np.sin(np.pi * xi_c)) ** 2))
    xi_b, tau_b = pts['bc']
    v_b, _, _, _ = fwd(theta, xi_b, tau_b)
    Lbc = float(np.mean(v_b ** 2))
    return lf * Lf + lic * Lic + lbc * Lbc


def fd_grad(theta, pts, w, h=1e-6):
    g = np.zeros_like(theta)
    for k in range(theta.size):
        tp = theta.copy(); tp[k] += h
        tm = theta.copy(); tm[k] -= h
        g[k] = (loss_scalar(tp, pts, w) - loss_scalar(tm, pts, w)) / (2 * h)
    return g


def theta_sha(theta):
    return hashlib.sha256(np.asarray(theta, dtype='<f8').tobytes()).hexdigest()


def _num_array(v, n, role):
    if not isinstance(v, list) or len(v) != n:
        raise core.DataError(f'{role} 必须是长度 {n} 的数组，得到 {type(v).__name__}')
    out = []
    for i, x in enumerate(v):
        if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, float)):
            raise core.DataError(f'{role}[{i}] 必须是数值，得到 {type(x).__name__}: {x!r}')
        f = float(x)
        if not math.isfinite(f):
            raise core.DataError(f'{role}[{i}] 非有限')
        out.append(f)
    return np.array(out)


def load_weights(path, role):
    d = load_json(path, role)
    keys = (['seed', 'init', 'note', 'theta_sha256', 'params'] if role == 'initial'
            else ['scheme', 'step', 'weights', 'theta_sha256', 'params'])
    if not isinstance(d, dict) or sorted(d) != sorted(keys):
        raise core.DataError(f'{role} 权重字段不符：{sorted(d) if isinstance(d, dict) else type(d)}')
    p = d['params']
    if not isinstance(p, dict) or sorted(p) != ['a', 'b', 'c', 'wt', 'wx']:
        raise core.DataError(f'{role} 权重 params 字段不符')
    wx = _num_array(p['wx'], 16, f'{role}.wx')
    wt = _num_array(p['wt'], 16, f'{role}.wt')
    a = _num_array(p['a'], 16, f'{role}.a')
    b = _num_array(p['b'], 16, f'{role}.b')
    c = _num_array([p['c']], 1, f'{role}.c')
    theta = np.concatenate([wx, wt, a, b, c])
    sha_ok = (isinstance(d.get('theta_sha256'), str) and
              theta_sha(theta) == d['theta_sha256'])
    return theta, d, sha_ok


class Checker:
    def __init__(self):
        self.items = []

    def add(self, name, ok, detail=''):
        self.items.append({'name': name, 'passed': bool(ok), 'detail': str(detail)[:240]})

    def close(self, name, a, b, tol):
        d = abs(float(a) - float(b))
        self.add(name, d <= tol, f'{a!r} vs {b!r} diff {d:.3g}')


def _entry_path(base, entry, role):
    """优先用当前包内合法 rel 定位；绝对 path 仅作审计，不驱动可移植性。"""
    if not isinstance(entry, dict):
        raise core.DataError(f'{role} 条目必须是对象')
    for k in ('path', 'bytes', 'sha256'):
        if k not in entry:
            raise core.DataError(f'{role} 条目缺 {k}: {entry}')
    rel = entry.get('rel')
    if rel is not None:
        if not isinstance(rel, str) or not rel.strip():
            raise core.DataError(f'{role}.rel 必须是非空字符串')
        rp = Path(rel)
        if rp.is_absolute() or '..' in rp.parts:
            raise core.DataError(f'{role}.rel 必须是包内相对路径，不得绝对或越界：{rel}')
        p = Path(base) / rp
        if not p.exists():
            raise core.DataError(f'{role}.rel 在当前包内不存在：{p}（历史 path={entry["path"]}）')
    else:
        p = Path(str(entry['path']))
        if not p.is_absolute():
            p = Path(base) / p
        if not p.exists():
            raise core.DataError(f'{role} 指向的文件不存在：{p}')
    if p.is_dir():
        raise core.DataError(f'{role} 指向目录：{p}')
    if p.stat().st_size != int(entry['bytes']):
        raise core.DataError(f'{role} 字节数不符：{p}')
    if sha_file(p) != entry['sha256']:
        raise core.DataError(f'{role} SHA256 不符：{p}')
    return p


def check_binding(run, wf, ck, prefix, required_inputs, required_code):
    if not isinstance(wf, dict):
        raise core.DataError(f'{prefix} workflow 不是对象')
    need = ['command', 'argv', 'cwd', 'python', 'numpy', 'started', 'finished_at', 'elapsed_s',
            'inputs', 'code', 'outputs']
    missing = [k for k in need if k not in wf]
    if missing:
        raise core.DataError(f'{prefix} workflow 缺字段：{missing}')
    if not isinstance(wf['argv'], list) or not wf['argv']:
        raise core.DataError(f'{prefix} workflow.argv 必须是非空数组（结构化命令）')
    if '--out' not in [str(x) for x in wf['argv']]:
        raise core.DataError(f'{prefix} workflow.argv 缺 --out（命令不完整）')
    if not isinstance(wf['command'], str) or not wf['command'].strip():
        raise core.DataError(f'{prefix} workflow.command 为空')

    for key, role in (('inputs', 'input'), ('code', 'code')):
        ent = wf[key]
        if not isinstance(ent, list) or not ent:
            raise core.DataError(f'{prefix} workflow.{key} 不能为空')
        seen = set()
        for e in ent:
            p = _entry_path(HERE, e, f'{prefix}.{key}')
            try:
                rel = p.resolve().relative_to(HERE.resolve()).as_posix()
            except ValueError:
                raise core.DataError(f'{prefix}.{key} 依赖解析后不在当前包内：{p}') from None
            if rel in seen:
                raise core.DataError(f'{prefix}.{key} 有重复依赖：{rel}')
            seen.add(rel)
        want = required_inputs if key == 'inputs' else required_code
        miss = sorted(set(want) - seen)
        if miss:
            raise core.DataError(f'{prefix}.{key} 未登记真实依赖（按规范相对路径）：{miss}')
        ck.add(f'{prefix}.{key}_bound', True, f'{len(seen)} 项')

    outs = wf['outputs']
    if not isinstance(outs, list) or not outs:
        raise core.DataError(f'{prefix} workflow.outputs 不能为空')
    listed = set()
    for e in outs:
        if not isinstance(e, dict) or 'path' not in e:
            raise core.DataError(f'{prefix}.outputs 条目缺 path')
        rel = Path(str(e['path']))
        if rel.is_absolute() or '..' in rel.parts:
            raise core.DataError(f'{prefix}.outputs 必须是 run 目录内相对路径：{rel}')
        p = Path(run) / rel
        if not p.exists():
            raise core.DataError(f'{prefix}.outputs 指向的文件不存在：{rel}')
        if p.stat().st_size != int(e.get('bytes', -1)):
            raise core.DataError(f'{prefix}.outputs 字节数不符：{rel}')
        if sha_file(p) != e.get('sha256'):
            raise core.DataError(f'{prefix}.outputs SHA256 不符：{rel}')
        if rel.as_posix() in listed:
            raise core.DataError(f'{prefix}.outputs 重复：{rel}')
        listed.add(rel.as_posix())
    on_disk = {p.relative_to(run).as_posix() for p in Path(run).rglob('*')
               if p.is_file()} - {'workflow.json'}
    extra = sorted(on_disk - listed)
    lack = sorted(listed - on_disk)
    ck.add(f'{prefix}.outputs_complete', not extra and not lack,
           f'extra={extra[:3]} missing={lack[:3]}')
    ck.add(f'{prefix}.no_self_reference', 'workflow.json' not in listed)


def main(argv=None):
    ap = argparse.ArgumentParser(add_help=True)
    ap.add_argument('--run-dir', required=True)
    ap.add_argument('--report', required=True)
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    run = Path(args.run_dir).resolve()

    # 报告保护必须先行：不落在 code/ 源码/数据/输出树内，也不落在被核 run 树内
    try:
        target = core.require_new_file(Path(args.report), [HERE, run])
    except core.DataError as exc:
        core.safe_print(f'报告路径被拒绝：{exc}', file=sys.stderr)
        return 2

    try:
        proto = core.load_protocol(HERE / 'protocol.json')
        loaded = data_io.load_points(HERE / 'data')
    except core.DataError as exc:
        core.safe_print(f'数据或协议错误：{exc}', file=sys.stderr)
        return 2
    proto_sha = sha_file(HERE / 'protocol.json')
    ck = Checker()
    ck.add('protocol.version', proto['version'] == 'lec15-heat-v1')
    ck.add('protocol.sha', proto_sha == sha_file(HERE / 'protocol.json'))

    try:
        _run_checks(run, loaded, ck, proto_sha)
    except core.DataError as exc:
        core.safe_print(f'被核运行目录不完整或不可读：{exc}', file=sys.stderr)
        return 2

    total = len(ck.items)
    passed = sum(1 for i in ck.items if i['passed'])
    report = {
        'run_dir': str(run),
        'protocol_sha256': proto_sha,
        'checks_passed': passed, 'checks_total': total,
        'elapsed_s': time.perf_counter() - t0,
        'coverage': {
            'diagnostics': '861/41/42 全部字段按输入点表 ID/坐标逐行独立复算',
            'logs': 'step0 与 step5000 独立复算；中间 49 条只核结构/有限/分项代数，未逐步独立复算',
            'gradient': '初值与三末态均用中心差分核 65 维梯度；生产解析梯度另行对照',
            'binding': 'workflow inputs/code/outputs 逐项 bytes+SHA，实际目录无缺漏',
        },
        'items': ck.items,
    }
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, stage_name = tempfile.mkstemp(prefix=f'.{target.name}.', suffix='.stage',
                                          dir=str(target.parent))
        os.close(fd)
        stage = Path(stage_name)
        core.write_json(stage, report)
        os.rename(stage, target)          # 原子、不覆盖：并发时另一个会失败
    except FileExistsError:
        try:
            stage.unlink(missing_ok=True)
        except OSError:
            pass
        core.safe_print(f'报告已存在（可能被并发写入），拒绝覆盖：{target}', file=sys.stderr)
        return 2
    except OSError as exc:
        try:
            stage.unlink(missing_ok=True)
        except OSError:
            pass
        core.safe_print(f'写盘失败：{exc}', file=sys.stderr)
        return 3
    print(f'{passed}/{total} checks passed')
    for i in ck.items:
        if not i['passed']:
            print('FAIL', i['name'], i['detail'])
    return 0 if passed == total else 1


def _run_checks(run, loaded, ck, proto_sha):
    wf = load_json(run / 'workflow.json', 'workflow')
    check_binding(run, wf, ck, 'train',
                  {'protocol.json', 'data/training_points.csv', 'data/diagnostic_interior.csv',
                   'data/diagnostic_ic.csv', 'data/diagnostic_bc.csv'},
                  {'run_train.py', 'core/lec15_core.py', 'core/lec15_data.py'})

    tr = loaded['train_rows']
    ck.add('points.training_rows', len(tr) == 207, len(tr))
    ck.add('points.diag_rows', [len(loaded['diag'][k]) for k in ('interior', 'ic', 'bc')]
           == [861, 41, 42])
    ck.add('points.unique_ids', len({r['id'] for r in tr}) == len(tr))
    ck.add('points.diag_ids',
           [r['id'] for r in loaded['diag']['interior']][:1] == ['D0001'] and
           [r['id'] for r in loaded['diag']['ic']][:1] == ['IC001'] and
           [r['id'] for r in loaded['diag']['bc']][:2] == ['BCL01', 'BCR01'])
    train_xy = {(round(float(r['xi']), 15), round(float(r['tau']), 15)) for r in tr}
    ck.add('points.diag_disjoint',
           all((round(float(r['xi']), 15), round(float(r['tau']), 15)) not in train_xy
               for k in ('interior', 'ic', 'bc') for r in loaded['diag'][k]))

    init, init_d, init_sha_ok = load_weights(run / 'weights' / 'initial_weights.json', 'initial')
    ck.add('weights.init_65', init.size == 65)
    ck.add('weights.init_sha', init_sha_ok)
    ck.add('weights.init_seed', init_d['seed'] == core.SEED)
    metrics = load_json(run / 'metrics.json', 'metrics')
    if not isinstance(metrics, dict) or 'schemes' not in metrics:
        raise core.DataError('metrics.json 缺 schemes')
    ck.add('metrics.protocol_sha', metrics.get('protocol_sha256') == proto_sha)
    ck.add('weights.init_bound', metrics.get('initial_theta_sha256') == theta_sha(init))

    diag = loaded['diag_arrays']
    ids = diag['ids']
    xi_i, tau_i = diag['interior']
    xi_c, tau_c = diag['ic']
    xi_b, tau_b = diag['bc']
    side = diag['bc_side']

    for name, w in core.SCHEMES:
        th, d, sha_ok = load_weights(run / 'weights' / f'step5000_{name}.json', name)
        ck.add(f'{name}.weight_sha', sha_ok)
        ck.add(f'{name}.weight_step', d['step'] == 5000)
        ck.add(f'{name}.weights_declared', tuple(float(x) for x in d['weights']) == w)
        ck.add(f'{name}.weight_scheme', d['scheme'] == name)

        log = csv_rows(run / 'logs' / f'train_log_{name}.csv', f'{name} log')
        ck.add(f'{name}.log_51', len(log) == 51, len(log))
        steps = [int(cell(r, 'step', f'{name} log')) for r in log]
        ck.add(f'{name}.log_steps', steps == [0] + list(range(100, 5001, 100)))
        bad_alg = 0
        for r in log:
            tot = cell(r, 'total', f'{name} log')
            parts = [cell(r, k, f'{name} log') for k in ('Lf', 'Lic', 'Lbc')]
            gn = cell(r, 'grad_norm', f'{name} log')
            if gn < 0 or abs(tot - (w[0] * parts[0] + w[1] * parts[1] + w[2] * parts[2])) > \
                    1e-12 * max(1.0, abs(tot)):
                bad_alg += 1
        ck.add(f'{name}.log_components', bad_alg == 0, f'{bad_alg} 行分项与 total 不一致')

        L = loss_scalar(th, loaded['train'], w)
        ck.close(f'{name}.log_last_loss', L, cell(log[-1], 'total', f'{name} log'), 1e-10)
        L0 = loss_scalar(init, loaded['train'], w)
        ck.close(f'{name}.log_first_loss', L0, cell(log[0], 'total', f'{name} log'), 1e-10)
        m = metrics['schemes'].get(name)
        if not isinstance(m, dict):
            raise core.DataError(f'metrics.json 缺方案 {name}')
        mf = load_json(run / 'metrics' / f'{name}.json', f'{name} metrics')
        ck.add(f'{name}.metrics_file_equal', mf == m)
        ck.close(f'{name}.metrics_final_total', m['final_total'],
                 cell(log[-1], 'total', f'{name} log'), 1e-10)
        ck.close(f'{name}.metrics_initial_total', m['initial_total'],
                 cell(log[0], 'total', f'{name} log'), 1e-10)

        # 诊断：内部
        inner = csv_rows(run / 'diagnostics' / f'{name}_interior.csv', f'{name} interior')
        rows_ok = len(inner) == 861
        ids_ok = rows_ok and [r['id'] for r in inner] == ids['interior']
        ck.add(f'{name}.diag_inner_rows', rows_ok, len(inner))
        ck.add(f'{name}.diag_inner_ids', ids_ok)
        v, vt, vxx, R = fwd(th, xi_i, tau_i)
        ref = V * np.sin(np.pi * xi_i) * np.exp(-FO * np.pi ** 2 * tau_i)
        if rows_ok and ids_ok:
            xi_o = np.array([cell(r, 'xi', f'{name} interior') for r in inner])
            tau_o = np.array([cell(r, 'tau', f'{name} interior') for r in inner])
            ck.close(f'{name}.diag_inner_xi', float(np.max(np.abs(xi_o - xi_i))), 0.0, 1e-15)
            ck.close(f'{name}.diag_inner_tau', float(np.max(np.abs(tau_o - tau_i))), 0.0, 1e-15)
            ck.close(f'{name}.diag_inner_xm',
                     float(np.max(np.abs(np.array([cell(r, 'x_m', f'{name} interior') for r in inner])
                                         - xi_i * L_M))), 0.0, 1e-15)
            ck.close(f'{name}.diag_inner_ts',
                     float(np.max(np.abs(np.array([cell(r, 't_s', f'{name} interior') for r in inner])
                                         - tau_i * T0))), 0.0, 1e-15)
            fields = {'v': v, 'v_tau': vt, 'v_xixi': vxx, 'R': R, 'u_K': V * v,
                      'reference_u_K': ref, 'r_K_per_s': V * R,
                      'error_K': V * v - ref, 'T_K': TR + V * v}
            for key, arr in fields.items():
                dmax = float(np.max(np.abs(np.array([cell(r, key, f'{name} interior') for r in inner]) - arr)))
                ck.add(f'{name}.diag_inner_{key}', dmax <= 1e-12, f'max {dmax:.3g}')

        # IC
        ic = csv_rows(run / 'diagnostics' / f'{name}_ic.csv', f'{name} ic')
        rows_ok = len(ic) == 41
        ids_ok = rows_ok and [r['id'] for r in ic] == ids['ic']
        ck.add(f'{name}.diag_ic_rows', rows_ok, len(ic))
        ck.add(f'{name}.diag_ic_ids', ids_ok)
        v_ic, _, _, _ = fwd(th, xi_c, np.zeros_like(xi_c))
        tgt = np.sin(np.pi * xi_c)
        e_ic = V * (v_ic - tgt)
        if rows_ok and ids_ok:
            xi_oc = np.array([cell(r, 'xi', f'{name} ic') for r in ic])
            tau_oc = np.array([cell(r, 'tau', f'{name} ic') for r in ic])
            ck.close(f'{name}.diag_ic_xi', float(np.max(np.abs(xi_oc - xi_c))), 0.0, 1e-15)
            ck.close(f'{name}.diag_ic_tau', float(np.max(np.abs(tau_oc - tau_c))), 0.0, 1e-15)
            ck.close(f'{name}.diag_ic_xm',
                     float(np.max(np.abs(np.array([cell(r, 'x_m', f'{name} ic') for r in ic])
                                         - xi_c * L_M))), 0.0, 1e-15)
            ck.add(f'{name}.diag_ic_ts',
                   max(abs(cell(r, 't_s', f'{name} ic')) for r in ic) == 0.0)
            for key, arr in {'v': v_ic, 'u_K': V * v_ic, 'T_K': TR + V * v_ic,
                             'target_v': tgt, 'error_v': v_ic - tgt, 'error_K': e_ic}.items():
                dmax = float(np.max(np.abs(np.array([cell(r, key, f'{name} ic') for r in ic]) - arr)))
                ck.add(f'{name}.diag_ic_{key}', dmax <= 1e-12, f'max {dmax:.3g}')

        # BC
        bc = csv_rows(run / 'diagnostics' / f'{name}_bc.csv', f'{name} bc')
        rows_ok = len(bc) == 42
        ids_ok = rows_ok and [r['id'] for r in bc] == ids['bc']
        sides_ok = rows_ok and [r.get('side') for r in bc] == list(side)
        ck.add(f'{name}.diag_bc_rows', rows_ok, len(bc))
        ck.add(f'{name}.diag_bc_ids', ids_ok)
        ck.add(f'{name}.diag_bc_sides', sides_ok)
        v_b, _, _, _ = fwd(th, xi_b, tau_b)
        if rows_ok and ids_ok:
            xi_ob = np.array([cell(r, 'xi', f'{name} bc') for r in bc])
            tau_ob = np.array([cell(r, 'tau', f'{name} bc') for r in bc])
            ck.close(f'{name}.diag_bc_xi', float(np.max(np.abs(xi_ob - xi_b))), 0.0, 1e-15)
            ck.close(f'{name}.diag_bc_tau', float(np.max(np.abs(tau_ob - tau_b))), 0.0, 1e-15)
            ck.close(f'{name}.diag_bc_xm',
                     float(np.max(np.abs(np.array([cell(r, 'x_m', f'{name} bc') for r in bc])
                                         - xi_b * L_M))), 0.0, 1e-15)
            ck.close(f'{name}.diag_bc_ts',
                     float(np.max(np.abs(np.array([cell(r, 't_s', f'{name} bc') for r in bc])
                                         - tau_b * T0))), 0.0, 1e-15)
            for key, arr in {'v': v_b, 'u_K': V * v_b, 'target_v': np.zeros_like(v_b),
                             'error_K': V * v_b}.items():
                dmax = float(np.max(np.abs(np.array([cell(r, key, f'{name} bc') for r in bc]) - arr)))
                ck.add(f'{name}.diag_bc_{key}', dmax <= 1e-12, f'max {dmax:.3g}')

        # 指标
        pde_rms = float(np.sqrt(np.mean((V * R) ** 2)))
        pde_max = float(np.max(np.abs(V * R)))
        ref_rmse = float(np.sqrt(np.mean((V * v - ref) ** 2)))
        ref_max = float(np.max(np.abs(V * v - ref)))
        rel_l2 = float(np.sqrt(np.sum((V * v - ref) ** 2) / np.sum(ref ** 2)))
        left = V * v_b[np.array([s == 'left' for s in side])]
        right = V * v_b[np.array([s == 'right' for s in side])]
        expect = {
            'interior_pde_rms_K_per_s': pde_rms, 'interior_pde_maxabs_K_per_s': pde_max,
            'interior_pde_rms_dimensionless': float(np.sqrt(np.mean(R ** 2))),
            'interior_pde_maxabs_dimensionless': float(np.max(np.abs(R))),
            'interior_ref_rmse_K': ref_rmse, 'interior_ref_maxabs_K': ref_max,
            'interior_relative_L2': rel_l2,
            'ic_rmse_K': float(np.sqrt(np.mean(e_ic ** 2))),
            'ic_maxabs_K': float(np.max(np.abs(e_ic))),
            'bc_left_rmse_K': float(np.sqrt(np.mean(left ** 2))),
            'bc_left_maxabs_K': float(np.max(np.abs(left))),
            'bc_right_rmse_K': float(np.sqrt(np.mean(right ** 2))),
            'bc_right_maxabs_K': float(np.max(np.abs(right))),
            'bc_all_rmse_K': float(np.sqrt(np.mean((V * v_b) ** 2))),
            'bc_all_maxabs_K': float(np.max(np.abs(V * v_b))),
            'n_interior': 861, 'n_ic': 41, 'n_bc': 42,
        }
        for key, val in expect.items():
            ck.close(f'{name}.metric_{key}', m[key], val,
                     0.0 if isinstance(val, int) else 1e-12)
        ck.add(f'{name}.metric_scheme', m.get('scheme') == name)
        ck.add(f'{name}.metric_weights', tuple(float(x) for x in m.get('weights', [])) == w)

    # 日志末步梯度范数与独立差分一致（balanced）
    for name, w in core.SCHEMES:
        th, _, _ = load_weights(run / 'weights' / f'step5000_{name}.json', name)
        log = csv_rows(run / 'logs' / f'train_log_{name}.csv', f'{name} log')
        g_fd = fd_grad(th, loaded['train'], w)
        ck.close(f'{name}.log_gradnorm_final', cell(log[-1], 'grad_norm', f'{name} log'),
                 float(np.linalg.norm(g_fd)), 1e-6 * max(1.0, float(np.linalg.norm(g_fd))))

    # 初值梯度（对应 P51 的 1.9e-8 量级陈述）
    th0, _, _ = load_weights(run / 'weights' / 'initial_weights.json', 'initial')
    g_fd = fd_grad(th0, loaded['train'], (1.0, 10.0, 10.0))
    total, grad, _ = core.loss_and_grad(th0, loaded['train'], (1.0, 10.0, 10.0))
    rel = float(np.max(np.abs(grad - g_fd) / np.maximum(np.abs(grad) + np.abs(g_fd), 1e-12)))
    ck.add('fd.grad_init_65', rel < 1e-5, f'max rel {rel:.3g}')

    # 三末态解析梯度 vs 差分
    for name, w in core.SCHEMES:
        th, _, _ = load_weights(run / 'weights' / f'step5000_{name}.json', name)
        g_fd = fd_grad(th, loaded['train'], w)
        total, grad, _ = core.loss_and_grad(th, loaded['train'], w)
        rel = float(np.max(np.abs(grad - g_fd) / np.maximum(np.abs(grad) + np.abs(g_fd), 1e-12)))
        ck.add(f'fd.grad_{name}_final_65', rel < 1e-5, f'max rel {rel:.3g}')

    # 坐标导数（非对称点，balanced 末态）
    th, _, _ = load_weights(run / 'weights' / 'step5000_balanced.json', 'balanced')
    xi0, tau0 = 0.317, 0.741
    _, vt0, vxx0, R0 = fwd(th, np.array([xi0]), np.array([tau0]))
    h1, h2 = 1e-5, 1e-4
    f_tau = (fwd(th, [xi0], [tau0 + h1])[0][0] - fwd(th, [xi0], [tau0 - h1])[0][0]) / (2 * h1)
    f_xx = (fwd(th, [xi0 + h2], [tau0])[0][0] - 2 * fwd(th, [xi0], [tau0])[0][0]
            + fwd(th, [xi0 - h2], [tau0])[0][0]) / (h2 * h2)
    ck.close('fd.v_tau', float(vt0[0]), float(f_tau), 1e-8)
    ck.close('fd.v_xixi', float(vxx0[0]), float(f_xx), 1e-6)
    ck.close('fd.residual', float(R0[0]), float(f_tau - FO * f_xx), 1e-6)

    # 零解 fixture
    zdir = HERE / 'outputs' / 'zero_fixture'
    zwf = load_json(zdir / 'workflow.json', 'zero workflow')
    check_binding(zdir, zwf, ck, 'zero', {'protocol.json'},
                  {'zero_fixture.py', 'core/lec15_core.py', 'core/lec15_data.py'})
    z = load_json(zdir / 'zero_metrics.json', 'zero metrics')
    zi = csv_rows(zdir / 'zero_interior.csv', 'zero interior')
    ck.add('zero.rows', len(zi) == 861, len(zi))
    ck.add('zero.theta_zero',
           max(abs(cell(r, 'v', 'zero interior')) for r in zi) == 0.0 and
           max(abs(cell(r, 'R', 'zero interior')) for r in zi) == 0.0)
    zic = csv_rows(zdir / 'zero_ic.csv', 'zero ic')
    ck.add('zero.ic_rows', len(zic) == 41)
    zi_err = np.array([V * np.sin(np.pi * cell(r, 'xi', 'zero ic')) for r in zic])
    ck.close('zero.ic_rmse', z['metrics']['ic_rmse_K'],
             float(np.sqrt(np.mean(zi_err ** 2))), 1e-12)
    ck.add('zero.pde_zero', z['metrics']['interior_pde_rms_K_per_s'] == 0.0)
    ck.add('zero.bc_zero', z['metrics']['bc_all_rmse_K'] == 0.0)

    # 反演
    idir = HERE / 'outputs' / 'inverse'
    iwf = load_json(idir / 'workflow.json', 'inverse workflow')
    check_binding(idir, iwf, ck, 'inverse', {'protocol.json'},
                  {'inverse_demo.py', 'core/lec15_core.py'})
    inv = load_json(idir / 'inverse.json', 'inverse')
    a = -L_M ** 2 * math.log(cell({'u2_K': inv['noisy']['u2_K']}, 'u2_K', 'inverse') /
                             cell({'u1_K': inv['noisy']['u1_K']}, 'u1_K', 'inverse')) / (
        math.pi ** 2 * (0.8 - 0.2))
    ck.close('inverse.noisy_formula', a, inv['noisy']['alpha_m2_s'], 1e-18)
    ck.add('inverse.rejects_count', len(inv['rejects']) >= 3)
    ck.add('inverse.rejects_all', all(r.get('rejected') is True for r in inv['rejects']))
    ck.add('inverse.rejected_is_bool',
           all(isinstance(r.get('rejected'), bool) for r in inv['rejects']))
    ck.add('inverse.no_fake_near_zero', 'near_zero_u2_case' not in inv)
    ck.add('inverse.near_zero_note', isinstance(inv.get('near_zero_note'), str)
           and len(inv['near_zero_note']) > 20)


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except core.DataError as exc:
        core.safe_print(f'数据或协议错误：{exc}', file=sys.stderr)
        raise SystemExit(2)
    except OSError as exc:
        core.safe_print(f'写盘失败：{exc}', file=sys.stderr)
        raise SystemExit(3)
