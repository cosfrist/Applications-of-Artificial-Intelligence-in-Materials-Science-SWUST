# -*- coding: utf-8 -*-
"""第15讲真实训练：三权重方案各 5000 次全批量 Adam，共享同一初值。

    python "code/run_train.py" --out "运行/L15-训练"

输出（全新目录，暂存后原子发布）：
- weights/initial_weights.json、weights/step5000_<scheme>.json
- logs/train_log_<scheme>.csv（51 行：step 0,100,...,5000）
- diagnostics/<scheme>_interior.csv（861）、_ic.csv（41）、_bc.csv（42）
- metrics.json、workflow.json

不早停、不选最优 epoch；每方案末步权重即 step5000，训练失败也照实保存。
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / 'core'))

import lec15_core as core            # noqa: E402
import lec15_data as data_io         # noqa: E402

PROTECTED = [HERE]                    # 整个 code/ 源码/数据/既有输出树


def theta_to_json(theta):
    wx, wt, a, b, c = core.unpack(theta)
    return {'wx': wx.tolist(), 'wt': wt.tolist(), 'a': a.tolist(),
            'b': b.tolist(), 'c': c}


def theta_sha(theta):
    import hashlib
    return hashlib.sha256(np.asarray(theta, dtype='<f8').tobytes()).hexdigest()



def main(argv=None):
    ap = argparse.ArgumentParser(add_help=True)
    ap.add_argument('--out', required=True, help='全新输出目录')
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    started_iso = time.strftime('%Y-%m-%dT%H:%M:%S%z')
    proto = core.load_protocol(HERE / 'protocol.json')
    loaded = data_io.load_points(HERE / 'data')
    pts = loaded['train']            # 144/21/42 训练点
    pts_diag = loaded['diag_arrays']  # 861/41/42 独立诊断点（与训练点不重合）

    try:
        target = core.require_new_dir(Path(args.out), PROTECTED)
    except core.DataError as exc:
        core.safe_print(f'输出路径被拒绝：{exc}', file=sys.stderr)
        return 2

    theta0 = core.init_weights()
    init_sha = theta_sha(theta0)
    all_metrics = {}
    logs = {}

    def build(stage):
        stage = Path(stage)
        (stage / 'weights').mkdir()
        (stage / 'logs').mkdir()
        (stage / 'diagnostics').mkdir()
        core.write_json(stage / 'weights' / 'initial_weights.json', {
            'seed': core.SEED,
            'init': 'W=rng.normal(0,sqrt(2/18),(16,2)); a=rng.normal(0,sqrt(2/17),16); b=0; c=0',
            'note': '三方案从该初值字节复制，不按结果重抽',
            'theta_sha256': init_sha,
            'params': theta_to_json(theta0),
        })
        for name, weights in core.SCHEMES:
            th0 = theta0.copy()               # 字节级同一初值
            if theta_sha(th0) != init_sha:
                raise core.DataError('三方案初值不共享同一字节，拒绝训练')
            st = time.perf_counter()
            theta, hist = core.adam_train(th0, pts, weights)
            elapsed = time.perf_counter() - st
            core.write_csv(stage / 'logs' / f'train_log_{name}.csv', hist,
                           ['step', 'total', 'Lf', 'Lic', 'Lbc', 'grad_norm', 'wall_s'])
            logs[name] = hist
            core.write_json(stage / 'weights' / f'step5000_{name}.json', {
                'scheme': name, 'step': core.UPDATES, 'weights': list(weights),
                'theta_sha256': theta_sha(theta),
                'params': theta_to_json(theta),
            })
            d = core.diagnose(theta, pts_diag)
            core.write_csv(stage / 'diagnostics' / f'{name}_interior.csv', d['interior'],
                           ['id', 'xi', 'tau', 'x_m', 't_s', 'v', 'u_K', 'T_K',
                            'v_tau', 'v_xixi', 'R', 'r_K_per_s',
                            'reference_u_K', 'error_K'])
            core.write_csv(stage / 'diagnostics' / f'{name}_ic.csv', d['ic'],
                           ['id', 'xi', 'tau', 'x_m', 't_s', 'v', 'u_K', 'T_K',
                            'target_v', 'error_v', 'error_K'])
            core.write_csv(stage / 'diagnostics' / f'{name}_bc.csv', d['bc'],
                           ['id', 'side', 'xi', 'tau', 'x_m', 't_s', 'v', 'u_K',
                            'target_v', 'error_K'])
            m = dict(d['metrics'])
            m.update({'scheme': name, 'weights': list(weights),
                      'updates': core.UPDATES, 'wall_s': elapsed,
                      'final_total': hist[-1]['total'],
                      'final_Lf': hist[-1]['Lf'], 'final_Lic': hist[-1]['Lic'],
                      'final_Lbc': hist[-1]['Lbc'],
                      'initial_total': hist[0]['total'],
                      'theta_sha256': theta_sha(theta)})
            all_metrics[name] = m
        (stage / 'metrics').mkdir()
        for name, m in all_metrics.items():
            core.write_json(stage / 'metrics' / f'{name}.json', m)
        core.write_json(stage / 'metrics.json', {
            'protocol_sha256': core.sha256(HERE / 'protocol.json'),
            'initial_theta_sha256': init_sha,
            'schemes': all_metrics,
            'note': 'total loss 依权重而变，跨方案不可直接比较；比较只用同一诊断集指标',
        })
        outs = [p for p in stage.rglob('*') if p.is_file()]
        wf = core.run_context(Path(__file__), sys.argv[1:],
                              [HERE / 'protocol.json'] + sorted((HERE / 'data').glob('*.csv')),
                              [Path(__file__), HERE / 'core' / 'lec15_core.py',
                               HERE / 'core' / 'lec15_data.py'],
                              outs,
                              {'elapsed_s': time.perf_counter() - t0,
                               'protected': [str(p) for p in PROTECTED],
                               'note': '三方案各 5000 次全批量 Adam；无早停/调度/裁剪/weight decay'},
                              base=stage, started_at=started_iso)
        core.write_json(stage / 'workflow.json', wf)

    try:
        core.publish_dir(target, build)
    except core.DataError as exc:
        core.safe_print(f'数据或输出错误：{exc}', file=sys.stderr)
        return 2
    except OSError as exc:
        core.safe_print(f'写盘失败：{exc}', file=sys.stderr)
        return 3

    for name, _ in core.SCHEMES:
        m = all_metrics[name]
        print(f'{name}: total {m["initial_total"]:.6g} -> {m["final_total"]:.6g}; '
              f'PDE rms {m["interior_pde_rms_K_per_s"]:.6g} K/s; '
              f'ref rmse {m["interior_ref_rmse_K"]:.6g} K; '
              f'IC {m["ic_rmse_K"]:.6g} K; BC {m["bc_all_rmse_K"]:.6g} K')
    print(f'published {target}')
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except core.DataError as exc:
        core.safe_print(f'数据或协议错误：{exc}', file=sys.stderr)
        raise SystemExit(2)
    except OSError as exc:
        core.safe_print(f'写盘失败：{exc}', file=sys.stderr)
        raise SystemExit(3)
