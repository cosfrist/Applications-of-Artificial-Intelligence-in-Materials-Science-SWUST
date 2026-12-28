# -*- coding: utf-8 -*-
"""反演小例：x=L/2 两个时点温差比，解析假设合成。

    python "code/inverse_demo.py" --out "运行/L15-反演"

alpha = -L^2 log(u2/u1) / (pi^2 (t2-t1))
含固定噪声示例与非正/升温比/时间倒置的可读拒绝；不是独立实验发现。
“近零”只作风险说明，不再伪造 t=.98 的近零算例（该时点 u≈7.6 K，远离零）。
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / 'core'))

import lec15_core as core            # noqa: E402

PROTECTED = [HERE]


def u_exact(t):
    return 20.0 * math.exp(-core.FO * math.pi ** 2 * t)


def main(argv=None):
    ap = argparse.ArgumentParser(add_help=True)
    ap.add_argument('--out', required=True, help='全新输出目录')
    ap.add_argument('--protocol', default=str(HERE / 'protocol.json'))
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    started_iso = time.strftime('%Y-%m-%dT%H:%M:%S%z')
    core.load_protocol(args.protocol)
    t1, t2 = 0.2, 0.8
    u1, u2 = u_exact(t1), u_exact(t2)
    alpha = core.inverse_alpha(u1, u2, t1, t2)
    rng = np.random.default_rng(20261515)
    noise = rng.normal(0.0, 0.02, 2)
    a_noisy = core.inverse_alpha(u1 + noise[0], u2 + noise[1], t1, t2)
    rows = [
        {'case': 'exact', 'u1_K': u1, 'u2_K': u2, 'alpha_m2_s': alpha,
         'rel_error': alpha / core.ALPHA_M2_S - 1, 'note': '解析合成值，非实测'},
        {'case': 'noise_0.02K', 'u1_K': u1 + noise[0], 'u2_K': u2 + noise[1],
         'alpha_m2_s': a_noisy, 'rel_error': a_noisy / core.ALPHA_M2_S - 1,
         'note': '固定 seed 加 0.02 K 噪声，仅示敏感度'},
    ]
    reject = []
    for name, args2 in (('u2_zero', (u1, 0.0, t1, t2)),
                        ('u2_negative', (u1, -1.0, t1, t2)),
                        ('t_reverse', (u1, u2, t2, t1)),
                        ('u2_greater_than_u1', (u2, u1, t1, t2)),
                        ('u2_equal_u1', (u1, u1, t1, t2))):
        try:
            core.inverse_alpha(*args2)
            reject.append({'case': name, 'rejected': False})
        except core.DataError as exc:
            reject.append({'case': name, 'rejected': True, 'message': str(exc)})

    target = core.require_new_dir(Path(args.out), PROTECTED)

    def build(stage):
        stage = Path(stage)
        core.write_csv(stage / 'inverse_cases.csv', rows,
                       ['case', 'u1_K', 'u2_K', 'alpha_m2_s', 'rel_error', 'note'])
        core.write_json(stage / 'inverse.json', {
            'assumption': 'x=L/2, single sine mode, exact alpha, two noiseless times',
            'formula': '-L^2*log(u2/u1)/(pi^2*(t2-t1))',
            't1_s': t1, 't2_s': t2, 'L_m': core.L_M,
            'alpha_true_m2_s': core.ALPHA_M2_S, 'alpha_est_m2_s': alpha,
            'rel_error': alpha / core.ALPHA_M2_S - 1,
            'noisy': rows[1],
            'near_zero_note': ('t=0.98 s 时 u≈7.60 K，已明显低于 20 K 初值，但并非“接近零”；'
                               '当 u2/u1→1（衰减很小）或 u2→0（信噪比极低）时 log(u2/u1) 对噪声极敏感，'
                               '反演不可辨识。本讲不伪造该时间域的点作为近零算例。'),
            'rejects': reject,
            'boundary': '低 loss/单点反演不保证唯一物性；未知边界、噪声与模型失配会破坏可辨识性',
        })
        outs = sorted(p for p in stage.iterdir() if p.is_file())
        core.write_json(stage / 'workflow.json', core.run_context(
            Path(__file__), sys.argv[1:], [Path(args.protocol)],
            [Path(__file__), HERE / 'core' / 'lec15_core.py'],
            outs, {'elapsed_s': time.perf_counter() - t0,
                   'note': '两点解析反演；不训练、不拟合真实材料'}, base=stage, started_at=started_iso))
    try:
        core.publish_dir(target, build)
    except core.DataError as exc:
        core.safe_print(f'数据或输出错误：{exc}', file=sys.stderr)
        return 2
    except OSError as exc:
        core.safe_print(f'写盘失败：{exc}', file=sys.stderr)
        return 3
    print(f'alpha {alpha:.6g} m2/s (true {core.ALPHA_M2_S:.6g}); noisy {a_noisy:.6g}')
    print('rejects', [r['case'] for r in reject if r['rejected']])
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
