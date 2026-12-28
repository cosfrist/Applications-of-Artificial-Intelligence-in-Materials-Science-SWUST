# -*- coding: utf-8 -*-
"""用已保存权重做独立诊断（不训练，普通 CPU）。

    python "code/diagnose.py" --weights "code/outputs/train/weights/step5000_balanced.json" --out "运行/L15-诊断"

输出：diagnostics_interior.csv（861）、_ic.csv（41）、_bc.csv（42）、metrics.json、workflow.json。
输出行 ID 沿用输入诊断点表（D0001…/IC001…/BCL01…/BCR21…），便于与冻结网格逐行对照。
"""
from __future__ import annotations

import argparse
import hashlib
import json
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


def theta_sha(theta):
    return hashlib.sha256(np.asarray(theta, dtype='<f8').tobytes()).hexdigest()


def load_theta(path):
    """严格读权重：schema、长度、有限值、theta SHA 重算。"""
    try:
        d = json.loads(Path(path).read_text(encoding='utf-8'))
    except OSError as exc:
        raise core.DataError(f'权重文件不可读：{path}（{exc}）') from None
    except json.JSONDecodeError as exc:
        raise core.DataError(f'权重文件不是合法 JSON：{path}（{exc}）') from None
    if not isinstance(d, dict):
        raise core.DataError('权重文件顶层必须是对象')
    if 'params' not in d:
        raise core.DataError('权重文件缺 params')
    p = d['params']
    if not isinstance(p, dict) or sorted(p) != ['a', 'b', 'c', 'wt', 'wx']:
        raise core.DataError('权重 params 必须且只能是 wx/wt/a/b/c')

    def arr(v, n, role):
        if not isinstance(v, list) or len(v) != n:
            raise core.DataError(f'{role} 必须是长度 {n} 的数组')
        out = []
        for i, x in enumerate(v):
            if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, float)):
                raise core.DataError(f'{role}[{i}] 必须是数值，得到 {type(x).__name__}')
            f = float(x)
            if not np.isfinite(f):
                raise core.DataError(f'{role}[{i}] 非有限')
            out.append(f)
        return np.array(out)

    theta = np.concatenate([arr(p['wx'], 16, 'wx'), arr(p['wt'], 16, 'wt'),
                            arr(p['a'], 16, 'a'), arr(p['b'], 16, 'b'),
                            arr([p['c']], 1, 'c')])
    sha = theta_sha(theta)
    declared = d.get('theta_sha256')
    if not isinstance(declared, str) or declared != sha:
        raise core.DataError('权重 theta_sha256 与参数重算不一致（文件被改过或声明缺失）')
    return theta, sha, d


def main(argv=None):
    ap = argparse.ArgumentParser(add_help=True)
    ap.add_argument('--weights', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--protocol', default=str(HERE / 'protocol.json'),
                    help='默认本讲冻结协议；可指向副本以核协议校验')
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    started_iso = time.strftime('%Y-%m-%dT%H:%M:%S%z')
    core.load_protocol(args.protocol)
    theta, sha, _ = load_theta(args.weights)
    pts = data_io.load_points(HERE / 'data')['diag_arrays']
    try:
        target = core.require_new_dir(Path(args.out), PROTECTED)
    except core.DataError as exc:
        core.safe_print(f'输出路径被拒绝：{exc}', file=sys.stderr)
        return 2
    d = core.diagnose(theta, pts)

    def build(stage):
        stage = Path(stage)
        core.write_csv(stage / 'diagnostics_interior.csv', d['interior'],
                       ['id', 'xi', 'tau', 'x_m', 't_s', 'v', 'u_K', 'T_K',
                        'v_tau', 'v_xixi', 'R', 'r_K_per_s', 'reference_u_K', 'error_K'])
        core.write_csv(stage / 'diagnostics_ic.csv', d['ic'],
                       ['id', 'xi', 'tau', 'x_m', 't_s', 'v', 'u_K', 'T_K',
                        'target_v', 'error_v', 'error_K'])
        core.write_csv(stage / 'diagnostics_bc.csv', d['bc'],
                       ['id', 'side', 'xi', 'tau', 'x_m', 't_s', 'v', 'u_K',
                        'target_v', 'error_K'])
        core.write_json(stage / 'metrics.json', {
            'weights_file': str(Path(args.weights).resolve()),
            'weights_bytes': Path(args.weights).stat().st_size,
            'weights_sha256': core.sha256(args.weights),
            'theta_sha256': sha,
            'metrics': d['metrics'],
        })
        outs = sorted(p for p in stage.iterdir() if p.is_file())
        core.write_json(stage / 'workflow.json', core.run_context(
            Path(__file__), sys.argv[1:],
            [Path(args.protocol), Path(args.weights)] +
            sorted((HERE / 'data').glob('*.csv')),
            [Path(__file__), HERE / 'core' / 'lec15_core.py',
             HERE / 'core' / 'lec15_data.py'],
            outs, {'elapsed_s': time.perf_counter() - t0,
                   'note': '推理诊断；未训练、未改权重'}, base=stage, started_at=started_iso))

    try:
        core.publish_dir(target, build)
    except core.DataError as exc:
        core.safe_print(f'数据或输出错误：{exc}', file=sys.stderr)
        return 2
    except OSError as exc:
        core.safe_print(f'写盘失败：{exc}', file=sys.stderr)
        return 3
    m = d['metrics']
    print(f'PDE rms {m["interior_pde_rms_K_per_s"]:.6g} K/s; ref rmse '
          f'{m["interior_ref_rmse_K"]:.6g} K; IC {m["ic_rmse_K"]:.6g} K; '
          f'BC {m["bc_all_rmse_K"]:.6g} K')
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
