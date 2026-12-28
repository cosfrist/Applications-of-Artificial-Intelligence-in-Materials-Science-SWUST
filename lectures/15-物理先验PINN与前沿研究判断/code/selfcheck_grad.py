# -*- coding: utf-8 -*-
"""训练前自检：解析坐标导数与 65 维参数梯度 vs 中心差分（不训练）。"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / 'core'))

import lec15_core as core            # noqa: E402
import lec15_data as data_io         # noqa: E402

PROTECTED = [HERE]


def v_at(theta, xi, tau):
    v, *_ = core.forward(theta, np.array([xi]), np.array([tau]))
    return float(v[0])


def main(argv=None):
    ap = argparse.ArgumentParser(add_help=True)
    ap.add_argument('--out', required=True, help='全新输出目录')
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    started = time.strftime('%Y-%m-%dT%H:%M:%S%z')
    proto = core.load_protocol(HERE / 'protocol.json')
    pts = data_io.load_points(HERE / 'data')
    theta0 = core.init_weights()
    rng = np.random.default_rng(777)
    theta = theta0 + rng.normal(0, 0.15, theta0.size)   # 非对称扰动，防列互换
    res = {'when': started, 'finished_at': None,
           'state': 'theta0 + default_rng(777).normal(0,0.15,65)（扰动点，不是未扰动初值）',
           'checks': []}

    # 1 坐标导数：非对称点
    xi, tau = 0.317, 0.741
    v, v_tau, v_xixi, R = core.derivs(theta, np.array([xi]), np.array([tau]))
    # 一阶差分 h=1e-5；二阶差分截断/舍入折中取 h=1e-4（h 太小会被 1e-16 舍入放大）
    h1, h2 = 1e-5, 1e-4
    fd_tau = (v_at(theta, xi, tau + h1) - v_at(theta, xi, tau - h1)) / (2 * h1)
    fd_xixi = (v_at(theta, xi + h2, tau) - 2 * v_at(theta, xi, tau)
               + v_at(theta, xi - h2, tau)) / (h2 * h2)
    res['checks'].append({'name': 'v_tau', 'analytic': float(v_tau[0]),
                          'fd': fd_tau, 'abs_err': abs(float(v_tau[0]) - fd_tau)})
    res['checks'].append({'name': 'v_xixi', 'analytic': float(v_xixi[0]),
                          'fd': fd_xixi, 'abs_err': abs(float(v_xixi[0]) - fd_xixi)})
    # 残差由解析分量组合，另用差分直接核 R
    fd_R = fd_tau - core.FO * fd_xixi
    res['checks'].append({'name': 'R', 'analytic': float(R[0]), 'fd': fd_R,
                          'abs_err': abs(float(R[0]) - fd_R)})

    # 2 全部 65 参数梯度：对每个方案的中心差分
    for name, w in core.SCHEMES:
        total, grad, parts = core.loss_and_grad(theta, pts['train'], w)
        fd = np.zeros_like(theta)
        hh = 1e-6
        for k in range(theta.size):
            tp = theta.copy(); tp[k] += hh
            tm = theta.copy(); tm[k] -= hh
            lp, _, _ = core.loss_and_grad(tp, pts['train'], w)
            lm, _, _ = core.loss_and_grad(tm, pts['train'], w)
            fd[k] = (lp - lm) / (2 * hh)
        abs_err = np.abs(grad - fd)
        denom = np.maximum(np.abs(grad) + np.abs(fd), 1e-12)
        rel = float(np.max(abs_err / denom))
        res['checks'].append({'name': f'grad_{name}', 'n': int(theta.size),
                              'max_abs_err': float(abs_err.max()),
                              'max_rel_err': rel,
                              'grad_norm': float(np.linalg.norm(grad))})

    ok = True
    for c in res['checks']:
        if c['name'].startswith('grad_'):
            ok = ok and c['max_rel_err'] < 1e-5
        elif c['name'] == 'v_tau':
            ok = ok and c['abs_err'] < 1e-8
        else:
            rel = c['abs_err'] / max(abs(c['analytic']), 1e-12)
            c['rel_err'] = rel
            ok = ok and rel < 1e-6
    res['ALL_OK'] = ok
    res['elapsed_s'] = time.perf_counter() - t0
    res['finished_at'] = time.strftime('%Y-%m-%dT%H:%M:%S%z')
    try:
        target = core.require_new_dir(Path(args.out), PROTECTED)
    except core.DataError as exc:
        core.safe_print(f'输出路径被拒绝：{exc}', file=sys.stderr)
        return 2
    try:
        core.publish_dir(target, lambda stage: core.write_json(
            Path(stage) / 'selfcheck_grad.json', res))
    except core.DataError as exc:
        core.safe_print(f'数据或输出错误：{exc}', file=sys.stderr)
        return 2
    except OSError as exc:
        core.safe_print(f'写盘失败：{exc}', file=sys.stderr)
        return 3
    for c in res['checks']:
        print(c)
    print('ALL_OK', ok, 'elapsed', round(res['elapsed_s'], 2))
    return 0 if ok else 1


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except core.DataError as exc:
        core.safe_print(f'数据或协议错误：{exc}', file=sys.stderr)
        raise SystemExit(2)
    except OSError as exc:
        core.safe_print(f'写盘失败：{exc}', file=sys.stderr)
        raise SystemExit(3)
