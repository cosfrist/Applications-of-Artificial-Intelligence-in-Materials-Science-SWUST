# -*- coding: utf-8 -*-
"""学生入口：加入预定新观测 O06，输出前后曲线/图/摘要与 workflow。

    python update.py --out "运行/L13-02"

真正可交付的独立操作：读严格校验的 training/new 数据，固定核/超参，生成 SVG 与 CSV。
"""
from __future__ import annotations

import argparse
import datetime
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'core'))
import lec13_core as core  # noqa: E402
import lec13_data as data_io  # noqa: E402
import plot_svg  # noqa: E402
from entry_workflow import make_workflow  # noqa: E402

PROTO = HERE / 'protocol.json'
META = HERE / 'meta.json'
DATA = HERE / 'data'


def main(argv=None):
    ap = argparse.ArgumentParser(add_help=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--protocol', default=str(PROTO))
    ap.add_argument('--data', default=str(DATA))
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    started = datetime.datetime.now().astimezone().isoformat()
    proto_path = Path(args.protocol).resolve()
    try:
        p = core.load_protocol(proto_path)
        gp = p['gp']
        z = float(p['numeric']['z95'])
    except core.DataError as exc:
        core.safe_print(f'协议错误：{exc}', file=sys.stderr)
        return 2
    except OSError as exc:
        core.safe_print(f'读取协议失败：{exc}', file=sys.stderr)
        return 3
    try:
        d = data_io.load_all(Path(args.data), p)
        X, y, Xn, yn = d['X'], d['y'], d['Xn'], d['yn']
        Xg, fg, yg = d['Xg'], d['fg'], d['yg']
        X6 = np.vstack([X, Xn]); y6 = np.concatenate([y, [yn]])
        f0 = core.fit_gp(X, y, mean=gp['mean'], sigma_f=gp['sigma_f'],
                         length_scale=gp['length_scale'], sigma_n=gp['sigma_n'])
        f1 = core.fit_gp(X6, y6, mean=gp['mean'], sigma_f=gp['sigma_f'],
                         length_scale=gp['length_scale'], sigma_n=gp['sigma_n'])
        p0 = core.predict(f0, Xg); p1 = core.predict(f1, Xg)
        at0 = core.predict(f0, Xn); at1 = core.predict(f1, Xn)
        dv = p0['var_f'] - p1['var_f']
        if dv.min() < -1e-12:
            raise core.DataError(f'固定超参下出现方差不增违例：{dv.min():.3e}')
        rows = []
        for j in range(len(Xg)):
            sf, sy = math.sqrt(max(p1['var_f'][j], 0)), math.sqrt(max(p1['var_y'][j], 0))
            rows.append({'id': f'D{j:03d}', 'x': repr(float(Xg[j, 0])),
                         'mu_before': repr(float(p0['mu'][j])), 'mu_after': repr(float(p1['mu'][j])),
                         'var_before': repr(float(p0['var_f'][j])), 'var_after': repr(float(p1['var_f'][j])),
                         'lo_f': repr(float(p1['mu'][j] - z * sf)), 'hi_f': repr(float(p1['mu'][j] + z * sf)),
                         'lo_y': repr(float(p1['mu'][j] - z * sy)), 'hi_y': repr(float(p1['mu'][j] + z * sy))})
        cov = {}
        for key, band, truth in (('latent', np.sqrt(np.clip(p1['var_f'], 0, None)), fg),
                                 ('future_y', np.sqrt(np.clip(p1['var_y'], 0, None)), yg)):
            lo, hi = p1['mu'] - z * band, p1['mu'] + z * band
            cov[key] = core.coverage_row('after_update', p1['mu'], lo, hi, truth)
        summary = {
            'protocol_version': p['protocol_version'],
            'new_observation': {'id': d['new_rows'][0]['id'], 'x': float(Xn[0, 0]), 'y': yn},
            'variance_before_at_new': float(at0['var_f'][0]),
            'variance_after_at_new': float(at1['var_f'][0]),
            'variance_drop_at_new': float(at0['var_f'][0] - at1['var_f'][0]),
            'mu_before_at_new': float(at0['mu'][0]), 'mu_after_at_new': float(at1['mu'][0]),
            'max_variance_increase_on_grid': float(max(0.0, -float(dv.min()))),
            'all_grid_variances_nonincrease': True,
            'min_drop_on_grid': float(dv.min()),
            'coverage_after': cov,
            'jitter_updated': f1['jitter'],
            'jitter_attempts': f1['jitter_attempts'],
            'n_grid': int(len(Xg)),
            'note': '固定核/超参加入一个观测；重调超参后不保证逐点方差都不增'
        }
        target = core.require_new_dir(Path(args.out), [HERE, Path(args.data), proto_path, META])

        def build(stage):
            stage = Path(stage)
            core.write_csv(stage / 'gp_updated.csv', rows,
                           ['id', 'x', 'mu_before', 'mu_after', 'var_before', 'var_after',
                            'lo_f', 'hi_f', 'lo_y', 'hi_y'])
            core.write_json(stage / 'update_summary.json', summary)
            series = [
                {'name': '加入前 95% 潜带', 'band': [(float(Xg[j, 0]), float(p0['mu'][j] - z * math.sqrt(max(p0['var_f'][j], 0))),
                                                   float(p0['mu'][j] + z * math.sqrt(max(p0['var_f'][j], 0))))
                                                  for j in range(len(Xg))],
                 'color': '#6B7889', 'opacity': 0.10},
                {'name': '加入后 95% 潜带', 'band': [(float(Xg[j, 0]), float(p1['mu'][j] - z * math.sqrt(max(p1['var_f'][j], 0))),
                                                   float(p1['mu'][j] + z * math.sqrt(max(p1['var_f'][j], 0))))
                                                  for j in range(len(Xg))],
                 'color': '#1E4FA8', 'opacity': 0.16},
                {'name': '加入前均值', 'points': [(float(Xg[j, 0]), float(p0['mu'][j])) for j in range(len(Xg))],
                 'color': '#6B7889', 'width': 1.8, 'dash': '6 4'},
                {'name': '加入后均值', 'points': [(float(Xg[j, 0]), float(p1['mu'][j])) for j in range(len(Xg))],
                 'color': '#0E3F8C', 'width': 2.6},
                {'name': '训练观测', 'points': [(float(x), float(v)) for x, v in zip(X6[:, 0], y6)],
                 'color': '#B3261E', 'width': 0, 'marker': True},
            ]
            plot_svg.svg_plot(stage / 'update_plot.svg', series,
                              'x（无量纲工艺坐标）', '性能代理 y / f',
                              '加入 O06 前后：均值与 95% 潜带（灰=前，蓝=后；不是未来观测带）', height=430)
            wf = make_workflow('update.py', HERE, proto_path, META, Path(args.data), stage,
                               started, time.perf_counter() - t0,
                               ' '.join([Path(sys.executable).name, str(sys.argv[0]), '--out', str(args.out)]),
                               [])
            core.write_json(stage / 'workflow.json', wf)

        core.publish_dir(target, build)
    except core.DataError as exc:
        core.safe_print(f'数据或输出错误：{exc}', file=sys.stderr)
        return 2
    except OSError as exc:
        core.safe_print(f'写盘失败：{exc}', file=sys.stderr)
        return 3
    core.safe_print(f'published {target}')
    core.safe_print(f'var at O06: before={summary["variance_before_at_new"]!r} after={summary["variance_after_at_new"]!r}')
    core.safe_print(f'all grid variances nonincrease={summary["all_grid_variances_nonincrease"]}')
    core.safe_print(f'coverage latent={cov["latent"]["covered"]}/{cov["latent"]["n"]} '
          f'future_y={cov["future_y"]["covered"]}/{cov["future_y"]["n"]}')
    core.safe_print('plot: update_plot.svg')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
