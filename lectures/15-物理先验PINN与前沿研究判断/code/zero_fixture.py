# -*- coding: utf-8 -*-
"""零解 failure fixture：v≡0 的解析函数，PDE/BC 为 0，IC 失败。

    python "code/zero_fixture.py" --out "运行/L15-零解"

明确是失败测试函数，不是任何一次训练的输出；用于说明“PDE 残差小”不等于解正确。
"""
from __future__ import annotations

import argparse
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


def main(argv=None):
    ap = argparse.ArgumentParser(add_help=True)
    ap.add_argument('--out', required=True, help='全新输出目录')
    ap.add_argument('--protocol', default=str(HERE / 'protocol.json'))
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    started_iso = time.strftime('%Y-%m-%dT%H:%M:%S%z')
    core.load_protocol(args.protocol)
    theta = np.zeros(core.N_PARAMS)          # v ≡ 0
    pts = data_io.load_points(HERE / 'data')['diag_arrays']
    d = core.diagnose(theta, pts)
    try:
        target = core.require_new_dir(Path(args.out), PROTECTED)
    except core.DataError as exc:
        core.safe_print(f'输出路径被拒绝：{exc}', file=sys.stderr)
        return 2

    def build(stage):
        stage = Path(stage)
        core.write_csv(stage / 'zero_interior.csv', d['interior'],
                       ['id', 'xi', 'tau', 'x_m', 't_s', 'v', 'u_K', 'T_K',
                        'v_tau', 'v_xixi', 'R', 'r_K_per_s', 'reference_u_K', 'error_K'])
        core.write_csv(stage / 'zero_ic.csv', d['ic'],
                       ['id', 'xi', 'tau', 'x_m', 't_s', 'v', 'u_K', 'T_K',
                        'target_v', 'error_v', 'error_K'])
        core.write_csv(stage / 'zero_bc.csv', d['bc'],
                       ['id', 'side', 'xi', 'tau', 'x_m', 't_s', 'v', 'u_K',
                        'target_v', 'error_K'])
        core.write_json(stage / 'zero_metrics.json', {
            'role': 'analytical failure test function v=0; NOT a training result',
            'theta': 'all zeros (65)',
            'metrics': d['metrics'],
            'note': 'PDE 与 BC 恰为 0，但 IC 误差为 20*sin(pi*xi)，不能据此称模型学会了解',
        })
        outs = sorted(p for p in stage.iterdir() if p.is_file())
        core.write_json(stage / 'workflow.json', core.run_context(
            Path(__file__), sys.argv[1:],
            [Path(args.protocol)] + sorted((HERE / 'data').glob('*.csv')),
            [Path(__file__), HERE / 'core' / 'lec15_core.py',
             HERE / 'core' / 'lec15_data.py'],
            outs, {'elapsed_s': time.perf_counter() - t0,
                   'note': '解析失败函数；未训练、未改协议'}, base=stage, started_at=started_iso))
    try:
        core.publish_dir(target, build)
    except core.DataError as exc:
        core.safe_print(f'数据或输出错误：{exc}', file=sys.stderr)
        return 2
    except OSError as exc:
        core.safe_print(f'写盘失败：{exc}', file=sys.stderr)
        return 3
    m = d['metrics']
    print(f'zero fixture: PDE {m["interior_pde_rms_K_per_s"]:.3g} K/s; '
          f'BC {m["bc_all_rmse_K"]:.6g} K; IC {m["ic_rmse_K"]:.6g} K; '
          f'ref {m["interior_ref_rmse_K"]:.6g} K')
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
