# -*- coding: utf-8 -*-
"""学生入口：固定 6 点上的核与噪声敏感性，输出表/逐点曲线/SVG/workflow。

    python sensitivity.py --out "运行/L13-03"
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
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
FIELDS = ['scheme', 'kernel', 'length_scale', 'sigma_n', 'covered_f', 'coverage_f',
          'width_f', 'mae_f', 'rmse_f', 'covered_y', 'coverage_y', 'width_y', 'mae_y', 'rmse_y',
          'lml', 'unique_scheme', 'reuse_of', 'note']


def console_label(kernel, ls, sn):
    """终端标签只用 ASCII（ell/sigma_n/matern32），避免 GBK 控制台编码崩溃。

    CSV/SVG/JSON 里的科学符号仍保留 UTF-8 原字符。
    """
    name = 'RBF' if kernel == 'rbf' else 'Matern3/2'
    return f'{name} ell={ls:g} sigma_n={sn:g}'


def canonical_sha(obj):
    text = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(add_help=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--protocol', default=str(PROTO))
    ap.add_argument('--data', default=str(DATA))
    ap.add_argument('--kernel', choices=['rbf', 'matern32'],
                    help='可选：只跑一个预定核（必须与 --length-scale/--sigma-n 同时给出）')
    ap.add_argument('--length-scale', type=float, help='可选：预定 ℓ（0.08/0.2/0.6 或 Matérn 0.2）')
    ap.add_argument('--sigma-n', type=float, help='可选：预定 σ_n（0.02/0.08/0.2）')
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    started = datetime.datetime.now().astimezone().isoformat()
    proto_path = Path(args.protocol).resolve()
    try:
        p = core.load_protocol(proto_path)
        gp = p['gp']
        z = core.num(p['numeric']['z95'], 'z95')
    except core.DataError as exc:
        core.safe_print(f'协议错误：{exc}', file=sys.stderr)
        return 2
    except OSError as exc:
        core.safe_print(f'读取协议失败：{exc}', file=sys.stderr)
        return 3
    try:
        allowed_ls = [core.num(v, 'sensitivity.kernel.rbf_length_scales')
                      for v in p['sensitivity']['kernel']['rbf_length_scales']]
        allowed_sn = [core.num(v, 'sensitivity.noise.sigma_n')
                      for v in p['sensitivity']['noise']['sigma_n']]
        matern_ls = core.num(p['sensitivity']['kernel']['matern32_length_scale'],
                             'sensitivity.kernel.matern32_length_scale')
    except (KeyError, TypeError) as exc:
        core.safe_print(f'协议结构错误：{type(exc).__name__}: {exc}', file=sys.stderr)
        return 2
    selection = [v is not None for v in (args.kernel, args.length_scale, args.sigma_n)]
    if any(selection) and not all(selection):
        core.safe_print('选择模式错误：--kernel/--length-scale/--sigma-n 必须同时给出', file=sys.stderr)
        return 2
    single = all(selection)
    try:
        d = data_io.load_all(Path(args.data), p)
        X6 = np.vstack([d['X'], d['Xn']]); y6 = np.concatenate([d['y'], [d['yn']]])
        Xg, fg, yg = d['Xg'], d['fg'], d['yg']
        schemes = []
        if single:
            ls = core.num(args.length_scale, '--length-scale')
            sn = core.num(args.sigma_n, '--sigma-n')
            if args.kernel == 'rbf':
                if not any(abs(ls - v) < 1e-15 for v in allowed_ls):
                    raise core.DataError(f'--length-scale 只允许预定值 {allowed_ls}，得到 {ls!r}')
            elif abs(ls - matern_ls) > 1e-15:
                raise core.DataError(f'Matérn3/2 的 --length-scale 只允许 {matern_ls}，得到 {ls!r}')
            if not any(abs(sn - v) < 1e-15 for v in allowed_sn):
                raise core.DataError(f'--sigma-n 只允许预定值 {allowed_sn}，得到 {sn!r}')
            name = (f'RBF ℓ={ls:g}' if args.kernel == 'rbf' else f'Matérn3/2 ℓ={ls:g}')
            schemes.append({'scheme': name, 'kernel': args.kernel, 'length_scale': ls,
                            'sigma_n': sn, 'console': console_label(args.kernel, ls, sn)})
        else:
            for ls in allowed_ls:
                schemes.append({'scheme': f'RBF ℓ={ls:g}', 'kernel': 'rbf',
                                'length_scale': ls, 'sigma_n': core.num(gp['sigma_n'], 'sigma_n'),
                                'console': console_label('rbf', ls, gp['sigma_n'])})
            schemes.append({'scheme': f'Matérn3/2 ℓ={matern_ls:g}', 'kernel': 'matern32',
                            'length_scale': matern_ls,
                            'sigma_n': core.num(gp['sigma_n'], 'sigma_n'),
                            'console': console_label('matern32', matern_ls, gp['sigma_n'])})
            for sn in allowed_sn:
                schemes.append({'scheme': f'σ_n={sn:g}', 'kernel': 'rbf',
                                'length_scale': core.num(gp['length_scale'], 'length_scale'),
                                'sigma_n': sn,
                                'console': console_label('rbf', gp['length_scale'], sn)})
        rows, curves = [], []
        for sc in schemes:
            same = (sc['kernel'] == 'rbf' and abs(sc['length_scale'] - gp['length_scale']) < 1e-15
                    and abs(sc['sigma_n'] - gp['sigma_n']) < 1e-15)
            anchor = same and sc['scheme'].startswith('RBF') and not single
            reuse = same and not anchor and not single
            f = core.fit_gp(X6, y6, mean=gp['mean'], sigma_f=gp['sigma_f'],
                            length_scale=sc['length_scale'], sigma_n=sc['sigma_n'], kernel=sc['kernel'])
            pr = core.predict(f, Xg)
            rec = {k: sc[k] for k in ('scheme', 'kernel', 'length_scale', 'sigma_n', 'console')}
            for key, band, truth in (('f', np.sqrt(np.clip(pr['var_f'], 0, None)), fg),
                                     ('y', np.sqrt(np.clip(pr['var_y'], 0, None)), yg)):
                lo, hi = pr['mu'] - z * band, pr['mu'] + z * band
                c = core.coverage_row(sc['scheme'], pr['mu'], lo, hi, truth)
                rec[f'covered_{key}'] = c['covered']
                rec[f'coverage_{key}'] = c['coverage']
                rec[f'width_{key}'] = c['mean_width']
                rec[f'mae_{key}'] = c['mae']
                rec[f'rmse_{key}'] = c['rmse']
            rec['lml'] = f['lml']
            if single:
                rec['unique_scheme'] = 'selection'
                rec['reuse_of'] = ''
                rec['note'] = '对照选择：不改冻结 protocol 与主结果'
            else:
                rec['unique_scheme'] = 'main_updated' if (anchor or reuse) else sc['scheme']
                rec['reuse_of'] = (f'RBF ℓ={gp["length_scale"]:g}' if reuse else '')
                rec['note'] = ('与主更新同参数（基准）' if anchor else
                               (f'与 RBF ℓ={gp["length_scale"]:g} 同参数，复用同一方案' if reuse
                                else '独立参数组合'))
            rows.append(rec)
            for j in range(len(Xg)):
                curves.append({'scheme': sc['scheme'], 'x': repr(float(Xg[j, 0])),
                               'mu': repr(float(pr['mu'][j])),
                               'lo_f': repr(float(pr['mu'][j] - z * math.sqrt(max(pr['var_f'][j], 0)))),
                               'hi_f': repr(float(pr['mu'][j] + z * math.sqrt(max(pr['var_f'][j], 0))))})
        config = {'mode': 'selection' if single else 'full',
                  'kernel': args.kernel if single else [s['kernel'] for s in schemes],
                  'length_scale': args.length_scale if single else [s['length_scale'] for s in schemes],
                  'sigma_n': args.sigma_n if single else [s['sigma_n'] for s in schemes],
                  'protocol_sha256': core.sha256(proto_path),
                  'note': ('对照选择，不改冻结 protocol/主结果；默认全量表仍是完整表'
                           if single else '默认全量表，按冻结 protocol 全部预定方案运行')}
        config_sha = canonical_sha(config)
        summary = {'mode': config['mode'], 'n_schemes': len(rows),
                   'n_unique': len({r['unique_scheme'] for r in rows}),
                   'n_reuse_rows': sum(1 for r in rows if r['reuse_of']),
                   'config': config, 'config_sha256': config_sha,
                   'note': ('单方案对照（不改冻结主结果）：' + config['note'] if single else
                            '敏感性表 7 行 = 6 个唯一参数组合（含主更新基准）+ 1 个与 RBF ℓ=0.2 同参数的复用行；'
                            '覆盖比例只作诊断，不用于选择'),
                   'schemes': [{k: r[k] for k in ('scheme', 'kernel', 'length_scale', 'sigma_n',
                                                  'covered_f', 'covered_y', 'lml', 'unique_scheme',
                                                  'reuse_of')} for r in rows]}
        target = core.require_new_dir(Path(args.out), [HERE, Path(args.data), proto_path, META])

        def build(stage):
            stage = Path(stage)
            core.write_csv(stage / 'sensitivity.csv', rows, FIELDS)
            core.write_csv(stage / 'sensitivity_curves.csv', curves,
                           ['scheme', 'x', 'mu', 'lo_f', 'hi_f'])
            core.write_json(stage / 'sensitivity_summary.json', summary)
            core.write_json(stage / 'config.json', {**config, 'config_sha256': config_sha})
            colors = ['#6B7889', '#0E3F8C', '#B26A00', '#2E7D32']
            if single:
                sc = schemes[0]
                sel = [c for c in curves if c['scheme'] == sc['scheme']]
                pts = [(float(c['x']), float(c['mu'])) for c in sel]
                band = [(float(c['x']), float(c['lo_f']), float(c['hi_f'])) for c in sel]
                series = [{'name': sc['scheme'] + ' 95% 潜带', 'band': band,
                           'color': '#0E3F8C', 'opacity': 0.09},
                          {'name': sc['scheme'], 'points': pts, 'color': '#0E3F8C', 'width': 2.2}]
                plot_svg.svg_plot(stage / 'sensitivity_selection.svg', series,
                                  'x（无量纲工艺坐标）', 'f(x*) 与 95% 潜带',
                                  '对照选择（只跑一个预定方案；不改冻结主结果）', height=430)
            else:
                kernel_schemes = [s for s in schemes if s['kernel'] == 'matern32' or
                                  (s['kernel'] == 'rbf' and s['scheme'].startswith('RBF'))]
                series = []
                for k, sc in enumerate(kernel_schemes):
                    sel = [c for c in curves if c['scheme'] == sc['scheme']]
                    pts = [(float(c['x']), float(c['mu'])) for c in sel]
                    band = [(float(c['x']), float(c['lo_f']), float(c['hi_f'])) for c in sel]
                    col = colors[k % len(colors)]
                    series.append({'name': sc['scheme'] + ' 95% 潜带', 'band': band,
                                   'color': col, 'opacity': 0.09})
                    series.append({'name': sc['scheme'], 'points': pts, 'color': col,
                                   'width': 2.2, 'dash': ('6 4' if sc['kernel'] == 'matern32' else None)})
                plot_svg.svg_plot(stage / 'sensitivity_kernel.svg', series,
                                  'x（无量纲工艺坐标）', 'f(x*) 与 95% 潜带',
                                  '核敏感性（同 6 点、固定 σ_n；浅色带=95% 潜带）', height=430)
                noise_schemes = [s for s in schemes if s['scheme'].startswith('σ_n=')]
                series = []
                for k, sc in enumerate(noise_schemes):
                    sel = [c for c in curves if c['scheme'] == sc['scheme']]
                    pts = [(float(c['x']), float(c['mu'])) for c in sel]
                    band = [(float(c['x']), float(c['lo_f']), float(c['hi_f'])) for c in sel]
                    col = colors[k % len(colors)]
                    series.append({'name': sc['scheme'] + ' 95% 潜带', 'band': band,
                                   'color': col, 'opacity': 0.10})
                    series.append({'name': sc['scheme'], 'points': pts, 'color': col, 'width': 2.2})
                plot_svg.svg_plot(stage / 'sensitivity_noise.svg', series,
                                  'x（无量纲工艺坐标）', 'f(x*) 与 95% 潜带',
                                  '噪声敏感性（同 6 点、RBF ℓ=0.2；浅色带=95% 潜带，不是未来观测带）',
                                  height=430)
            cmd = ' '.join([Path(sys.executable).name, str(sys.argv[0]), '--out', str(args.out)]
                           + (['--kernel', args.kernel, '--length-scale', repr(args.length_scale),
                               '--sigma-n', repr(args.sigma_n)] if single else []))
            wf = make_workflow('sensitivity.py', HERE, proto_path, META, Path(args.data), stage,
                               started, time.perf_counter() - t0, cmd, [],
                               {'mode': config['mode'], 'config': config,
                                'config_sha256': config_sha,
                                'comparison': ('单方案对照，不改冻结 protocol/主结果' if single
                                               else '默认全量表')})
            core.write_json(stage / 'workflow.json', wf)

        core.publish_dir(target, build)
    except core.DataError as exc:
        core.safe_print(f'数据或输出错误：{exc}', file=sys.stderr)
        return 2
    except OSError as exc:
        core.safe_print(f'写盘失败：{exc}', file=sys.stderr)
        return 3
    core.safe_print(f'published {target}; mode={config["mode"]}; {len(rows)} scheme(s), '
                    f'{summary["n_unique"]} unique, {summary["n_reuse_rows"]} reuse; '
                    f'config_sha={config_sha[:16]}')
    for r in rows:
        core.safe_print(f'{r["console"]}: f={r["covered_f"]}/101 y={r["covered_y"]}/101 '
                        f'lml={r["lml"]:.6f}'
                        + (' [reuse main_updated]' if r['reuse_of'] else ''))
    if single:
        core.safe_print('plot: sensitivity_selection.svg (comparison only)')
    else:
        core.safe_print('plots: sensitivity_kernel.svg, sensitivity_noise.svg')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
