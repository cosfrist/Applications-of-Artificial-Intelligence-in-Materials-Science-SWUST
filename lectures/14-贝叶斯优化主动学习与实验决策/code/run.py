# -*- coding: utf-8 -*-
"""第14讲主入口：五组 × 四策略同预算串行回放（默认全量）。"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import platform
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'core'))

import lec14_core as core          # noqa: E402
import lec14_data as data_io       # noqa: E402
import lec14_bo as bo              # noqa: E402
import plot_svg                    # noqa: E402

PROTO = HERE / 'protocol.json'
DATA = HERE / 'data'
META = HERE / 'meta.json'

REC_FIELDS = ['repeat', 'group', 'strategy', 'phase', 'request_index', 'query_id',
              'decision_tick', 'request_tick', 'available_tick', 'status',
              'label_y', 'selected_score', 'score_name', 'n_train_before',
              'available_ids_before', 'b', 'h', 'kappa', 'xi', 'posterior_mu',
              'posterior_sigma', 'cost', 'cumulative_cost', 'remaining_budget',
              'stop_reason', 'delay_ticks', 'best_observed_y']
EV_FIELDS = ['repeat', 'group', 'strategy', 'request_index', 'event', 'event_tick',
             'query_id', 'status', 'cumulative_cost', 'remaining_budget',
             'label_y', 'reason']
CURVE_FIELDS = ['group', 'strategy', 'step', 'charged', 'best_y']
SCORE_FIELDS = ['group', 'strategy', 'request_index', 'decision_index',
                'candidate_id', 'mu', 'sigma', 'ucb', 'ei', 'pi']


def sha(p):
    return core.sha256(Path(p))


def dump(obj):
    return json.dumps(core.jsonable(obj), ensure_ascii=False, indent=1, allow_nan=False)


def acquisition_table(proto):
    acq = proto['acquisition']
    cases = [('A', 0.6, 0.1), ('B', 0.45, 0.3), ('C', 0.55, 0.0),
             ('D', 0.51, 0.0), ('E', 0.40, 0.0)]
    b, xi, kappa = 0.5, acq['ei_xi'], acq['kappa']
    rows = []
    for cid, mu, sig in cases:
        sc = core.acquisition_scores([mu], [sig], b, kappa, xi, tag=cid)
        rows.append({'case': cid, 'mu': mu, 'sigma': sig, 'b': b, 'xi': xi,
                     'h': sc['h'], 'delta': float(sc['delta'][0]),
                     'z': (None if bool(sc['zero_sigma'][0]) else float(sc['z'][0])),
                     'ucb': float(sc['ucb'][0]),
                     'ei': float(sc['ei'][0]), 'pi': float(sc['pi'][0]),
                     'branch': 'zero_sigma' if sig <= acq['zero_sigma']['threshold'] else 'normal'})
    ids = [r['case'] for r in rows]
    winners = {}
    for key in ('ucb', 'ei', 'pi'):
        pos, best, tied = core.select_max([r[key] for r in rows], ids, acq['tie_abs_tol'])
        winners[key] = ids[pos]
    for r in rows:
        for key in ('ucb', 'ei', 'pi'):
            r[f'next_{key}'] = winners[key]
    # 边界例：全负 mu（仍可选最大）；平局；极小 sigma；不可行最高分不在池内
    neg = core.acquisition_scores([-0.9, -0.2, -0.5], [0.2, 0.05, 0.1], -1.0, kappa, xi, 'neg')
    tie = core.acquisition_scores([0.7, 0.7, 0.3], [0.1, 0.1, 0.2], 0.5, kappa, xi, 'tie')
    tiny = core.acquisition_scores([0.6, 0.4], [1e-13, 0.0], 0.5, kappa, xi, 'tiny')
    return rows, {'negative_mu': {'ucb': neg['ucb'].tolist(), 'ei': neg['ei'].tolist(),
                                  'pi': neg['pi'].tolist(),
                                  'argmax_ucb': ['n0', 'n1', 'n2'][int(np.argmax(neg['ucb']))]},
                  'tie': {'ucb': tie['ucb'].tolist(), 'ei': tie['ei'].tolist(),
                          'pi': tie['pi'].tolist(),
                          'tie_tol': acq['tie_abs_tol']},
                  'tiny_sigma': {'threshold': acq['zero_sigma']['threshold'],
                                 'sigma': [1e-13, 0.0], 'ei': tiny['ei'].tolist(),
                                 'pi': tiny['pi'].tolist(), 'ucb': tiny['ucb'].tolist()}}


def pareto_table(proto):
    pts = [list(p) for p in proto['pareto']['points']]
    front = core.pareto_front(pts, max_cost=5.0, tol=proto['pareto']['tolerance'])
    front_ids = {p[0] for p in front}
    rows = []
    for p in pts:
        rows.append({'id': p[0], 'strength_MPa': p[1], 'cost_unit': p[2],
                     'hard_feasible': int(p[2] <= 5.0),
                     'on_front': int(p[0] in front_ids),
                     'dominated_by': '|'.join(sorted(
                         q[0] for q in pts if q[2] <= 5.0 and core.dominates(q, p)))})
    return rows, [p[0] for p in front]


def teaching_state(p, d):
    """组1 三个初始点之后的全池后验/采集值（教学图与 P18/P19/P24 同源）。"""
    gp = p['gp']
    cand = d['candidates']
    by_id = {o['id']: o for o in d['oracle']}
    init_ids = next(x['ids'] for x in p['initial_designs'] if x['group'] == 1)
    X = [[by_id[i]['x']] for i in init_ids]
    y = [by_id[i]['y'] for i in init_ids]
    fit = core.fit_gp(X, y, mean=gp['mean'], sigma_f=gp['sigma_f'],
                      length_scale=gp['length_scale'], sigma_n=gp['sigma_n'])
    pred = core.predict(fit, [[c['x']] for c in cand])
    mu = np.asarray(pred['mu'], float)
    sig = np.sqrt(np.asarray(pred['var_f'], float))
    b = max(float(mu[[c['id'] for c in cand].index(i)]) for i in init_ids)
    sc = core.acquisition_scores(mu, sig, b, p['acquisition']['kappa'],
                                 p['acquisition']['ei_xi'], 'teaching')
    rows = []
    for i, c in enumerate(cand):
        rows.append({'candidate_id': c['id'], 'x': c['x'], 'T': c['T'],
                     'mu': float(mu[i]), 'sigma': float(sig[i]),
                     'ucb': float(sc['ucb'][i]), 'lcb': float(sc['lcb'][i]),
                     'ei': float(sc['ei'][i]), 'pi': float(sc['pi'][i]),
                     'z': (None if bool(sc['zero_sigma'][i]) else float(sc['z'][i])),
                     'b': b, 'h': float(sc['h'])})
    return rows, b, float(sc['h'])


def svg_outputs(stage, proto, data, summary, records):
    gp = proto['gp']
    cand = data['candidates']
    cand_ids = [c['id'] for c in cand]
    # 1) 组1 四策略 best-so-far 曲线
    series = []
    colors = {'ucb': '#0E3F8C', 'ei': '#B26A00', 'pi': '#2E7D32', 'random': '#6B7889'}
    for st in ('ucb', 'ei', 'pi', 'random'):
        pts = []
        curve = [c for c in summary['curves'] if c['group'] == 1 and c['strategy'] == st]
        for c in curve:
            if c['best_y'] is not None:
                pts.append((c['charged'], c['best_y']))
        series.append({'name': st.upper() if st != 'random' else 'random',
                       'points': pts, 'color': colors[st], 'width': 2.4,
                       'marker': True, 'marker_size': 5})
    plot_svg.svg_plot(stage / 'best_group1.svg', series, '累计已收费请求（整数）',
                      'best-so-far y（无量纲）',
                      '组1 同预算回放：BO 三采集与随机（失败照收费）', height=360,
                      x_range=(0, 12), x_ticks=[0, 2, 4, 6, 8, 10, 12],
                      x_fmt='{:.0f}', y_fmt='{:.2f}',
                      footnote='第 0 次请求前没有观测，不画伪 best；横轴按已收费请求计数。')
    # 2) 五组均值曲线
    series = []
    for st in ('ucb', 'ei', 'pi', 'random'):
        pts = []
        for step in range(1, 13):
            vals = [c['best_y'] for c in summary['curves']
                    if c['strategy'] == st and c['step'] == step and c['best_y'] is not None]
            if vals:
                pts.append((step, float(np.mean(vals))))
        series.append({'name': f'{st} 五组均值', 'points': pts, 'color': colors[st],
                       'width': 2.4, 'marker': True, 'marker_size': 5})
    plot_svg.svg_plot(stage / 'best_mean5.svg', series, '累计已收费请求（整数）',
                      '五组均值 best-so-far y',
                      '五组同预算均值曲线（分母 5，非独立材料样本）', height=360,
                      x_range=(0, 12), x_ticks=[0, 2, 4, 6, 8, 10, 12],
                      x_fmt='{:.0f}', y_fmt='{:.2f}',
                      footnote='只画 step≥1 的实测均值；第 0 次无观测。分母是 5 组，不是独立材料样本。')
    # 3) 组1 初始 3 点后的 UCB/EI/PI 曲线与 mu 带
    state, b, h = teaching_state(proto, data)
    mu = np.array([r['mu'] for r in state])
    sig = np.array([r['sigma'] for r in state])
    band = [(cand[i]['x'], float(mu[i] - 2 * sig[i]), float(mu[i] + 2 * sig[i]))
            for i in range(len(cand))]
    series = [{'name': 'μ±2σ 潜带', 'band': band, 'color': '#0E3F8C', 'opacity': 0.10},
              {'name': 'mu', 'points': [(cand[i]['x'], float(mu[i])) for i in range(len(cand))],
               'color': '#0E3F8C', 'width': 2.2},
              {'name': 'UCB (kappa=2)', 'points': [(cand[i]['x'], state[i]['ucb']) for i in range(len(cand))],
               'color': '#B26A00', 'width': 2.0, 'dash': '6 4'},
              {'name': 'EI (xi=.01)', 'points': [(cand[i]['x'], state[i]['ei']) for i in range(len(cand))],
               'color': '#2E7D32', 'width': 2.0, 'dash': '2 3'}]
    plot_svg.svg_plot(stage / 'acquisition_curves.svg', series, 'x（无量纲工艺坐标）',
                      'μ / 采集值', '组1 初始 3 点后的后验与采集曲线（b 为已测点最大后验均值）',
                      height=380, band_legend=[('μ±2σ 潜带', '#0E3F8C', 0.10)],
                      x_range=(0, 1), x_ticks=[0, 0.2, 0.4, 0.6, 0.8, 1.0],
                      x_fmt='{:.1f}', y_ticks=[-0.5, 0, 0.5, 1.0, 1.5],
                      y_fmt='{:.1f}',
                      footnote='浅色带 = 潜函数后验 μ±2σ（本讲固定乘 2），'
                               '不是 future-y 预测带，也不是 UCB/EI/PI 的取值范围。')
    # 4) Pareto
    pts = [(q[1], q[2], q[0]) for q in proto['pareto']['points']]
    front = core.pareto_front([list(q) for q in proto['pareto']['points']], 5.0)
    fids = {q[0] for q in front}
    series = [
        {'name': '可行前沿', 'points': [(q[0], q[1]) for q in pts if q[1] <= 5 and q[2] in fids],
         'color': '#2E7D32', 'width': 0, 'marker': True, 'marker_size': 9},
        {'name': '可行非前沿', 'points': [(q[0], q[1]) for q in pts if q[1] <= 5 and q[2] not in fids],
         'color': '#6B7889', 'width': 0, 'marker': True, 'marker_size': 8},
        {'name': '硬约束外 P6', 'points': [(q[0], q[1]) for q in pts if q[1] > 5],
         'color': '#B3261E', 'width': 0, 'marker': True, 'marker_size': 8}]
    plot_svg.svg_plot(stage / 'pareto.svg', series, '教学强度 / MPa',
                      '教学成本 / 单位', '双目标教学小例：先排 cost≤5，再非支配', height=360,
                      x_ticks=[500, 550, 600, 650, 700], x_fmt='{:.0f}',
                      y_ticks=[2, 3, 4, 5, 7], y_fmt='{:.0f}',
                      labels=[(500, 2, 'P1', '#2E7D32'), (600, 3, 'P2/P5', '#2E7D32'),
                              (550, 4, 'P3', '#6B7889'), (650, 5, 'P4', '#2E7D32'),
                              (700, 7, 'P6', '#B3261E')],
                      footnote='P2 与 P5 目标向量相同，两个 ID 都保留并合标；P6 超出 cost≤5 只作约束示例。')


def main(argv=None):
    ap = argparse.ArgumentParser(add_help=True)
    ap.add_argument('--out', required=True, help='全新输出目录')
    ap.add_argument('--protocol', default=str(PROTO))
    ap.add_argument('--data', default=str(DATA))
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    started = datetime.datetime.now().astimezone().isoformat()
    proto_path = Path(args.protocol).resolve()
    p = core.load_protocol(proto_path)
    d = data_io.load_all(Path(args.data), p)
    cand, oracle, init = d['candidates'], d['oracle'], d['initial']
    records, events, curves, scores, summaries = [], [], [], [], []
    for design in p['initial_designs']:
        g = design['group']
        ids = design['ids']
        for strategy in p['strategies']:
            res = bo.run_campaign(g, strategy, ids, design['random_seed'],
                                  cand, oracle, p)
            records += res['records']
            events += res['events']
            curves += [{'group': g, 'strategy': strategy, **c} for c in res['curve']]
            summaries.append(res['summary'])
            for r in res['records']:
                for k, detail in enumerate(r.get('eligible_detail', [])):
                    cid, mu, sig, ucb, ei, pi = detail
                    scores.append({'group': g, 'strategy': strategy,
                                   'request_index': r['request_index'],
                                   'decision_index': k, 'candidate_id': cid,
                                   'mu': mu, 'sigma': sig, 'ucb': ucb,
                                   'ei': ei, 'pi': pi})
    fixture = bo.fixture_campaign(cand, oracle, p)
    acq_rows, acq_bounds = acquisition_table(p)
    pareto_rows, front_ids = pareto_table(p)

    # 五组统计：mean/sd(ddof1)/median/min/max
    stats = []
    for st in p['strategies']:
        vals = [s for s in summaries if s['strategy'] == st]
        for key in ('best_observed_y', 'response_simple_regret', 'success', 'failed', 'cost'):
            arr = [float(v[key]) for v in vals if v[key] is not None]
            stats.append({'strategy': st, 'metric': key, 'n': len(arr),
                          'mean': float(np.mean(arr)) if arr else None,
                          'sd': float(np.std(arr, ddof=1)) if len(arr) > 1 else None,
                          'median': float(np.median(arr)) if arr else None,
                          'min': float(np.min(arr)) if arr else None,
                          'max': float(np.max(arr)) if arr else None})
    summary = {'protocol_version': p['protocol_version'],
               'protocol_sha256': sha(proto_path),
               'y_pool_max': max(float(o['y']) for o in oracle
                                 if o['feasible'] and o['id'] != 'C012'),
               'groups': summaries, 'curves': curves,
               'stats': stats,
               'fixture': fixture,
               'acquisition_boundaries': acq_bounds,
               'pareto_front': front_ids,
               'note': '固定带噪档案响应的 best-so-far；不是已知真实物理最优，不作显著性宣称'}
    target = core.require_new_dir(Path(args.out), [HERE, Path(args.data), proto_path, META])

    def build(stage):
        stage = Path(stage)
        core.write_csv(stage / 'campaigns.csv', records, REC_FIELDS)
        core.write_csv(stage / 'events.csv', events, EV_FIELDS)
        core.write_csv(stage / 'best_curves.csv', curves, CURVE_FIELDS)
        core.write_csv(stage / 'eligible_scores.csv', scores, SCORE_FIELDS)
        core.write_csv(stage / 'fixture.csv', fixture,
                       ['phase', 'query_id', 'request_tick', 'available_tick',
                        'delay_ticks', 'status', 'label_y', 'reason',
                        'trained_while_pending', 'charged'])
        core.write_csv(stage / 'acquisition_cases.csv', acq_rows,
                       ['case', 'mu', 'sigma', 'b', 'xi', 'h', 'delta', 'z',
                        'ucb', 'ei', 'pi', 'branch', 'next_ucb', 'next_ei',
                        'next_pi'])
        core.write_csv(stage / 'pareto.csv', pareto_rows,
                       ['id', 'strength_MPa', 'cost_unit', 'hard_feasible',
                        'on_front', 'dominated_by'])
        core.write_csv(stage / 'stats.csv', stats,
                       ['strategy', 'metric', 'n', 'mean', 'sd', 'median', 'min', 'max'])
        core.write_json(stage / 'summary.json', summary)
        rep = core.read_rows(DATA / 'repeat_fixture.csv')
        same = [r for r in rep if int(r['same_condition']) == 1]
        vals = [float(r['y']) for r in same]
        core.write_json(stage / 'repeat_fixture_summary.json',
                        {'rows': rep, 'same_condition_n': len(same),
                         'same_candidate': sorted({r['candidate_id'] for r in same}),
                         'same_x_T': sorted({(r['x'], r['T']) for r in same}),
                         'mean': float(np.mean(vals)), 'sd_ddof1': float(np.std(vals, ddof=1)),
                         'unit': '无量纲代理', 'cost_each': 1,
                         'note': '独立教学重复 fixture；不重抽主 oracle，不免费，不把异条件均值当真重复'})
        state, b0, h0 = teaching_state(p, d)
        core.write_csv(stage / 'teaching_state.csv', state,
                       ['candidate_id', 'x', 'T', 'mu', 'sigma', 'ucb', 'lcb',
                        'ei', 'pi', 'b', 'h'])
        svg_outputs(stage, p, d, summary, records)
        wf = {'command': ' '.join([Path(sys.executable).name, str(sys.argv[0]), '--out', str(args.out)]),
              'cwd': str(HERE), 'started': started,
              'elapsed_s': time.perf_counter() - t0,
              'python': platform.python_version(), 'numpy': np.__version__,
              'protocol': {'path': str(proto_path), 'sha256': sha(proto_path)},
              'meta': {'path': str(META), 'sha256': sha(META)} if META.exists() else None,
              'inputs': [{'path': str(Path(args.data) / n),
                          'sha256': sha(Path(args.data) / n)}
                         for n in ('candidates.csv', 'oracle.csv',
                                   'initial_designs.csv', 'pareto_points.csv',
                                   'repeat_fixture.csv')],
              'code': [{'path': str(HERE / rel), 'sha256': sha(HERE / rel)}
                       for rel in ('run.py', 'protocol.json', 'make_data.py',
                                   'core/lec14_core.py', 'core/lec14_data.py',
                                   'core/lec14_bo.py', 'core/plot_svg.py')],
              'outputs': [{'name': q.name, 'bytes': q.stat().st_size, 'sha256': sha(q)}
                          for q in sorted(stage.iterdir()) if q.is_file()],
              'failures': [], 'manual_changes': []}
        core.write_json(stage / 'workflow.json', wf)

    core.publish_dir(target, build)
    print(f'published {target}; campaigns={len(summaries)} '
          f'requests={len(records)} eligible_rows={len(scores)}')
    for st in p['strategies']:
        vals = [s for s in summaries if s['strategy'] == st]
        print(f'{st}: best mean={np.mean([v["best_observed_y"] for v in vals]):.4f} '
              f'regret mean={np.mean([v["response_simple_regret"] for v in vals]):.4f} '
              f'success mean={np.mean([v["success"] for v in vals]):.2f}')
    print('fixture:', [(f['query_id'], f['status'], f['delay_ticks']) for f in fixture])
    print('pareto front:', front_ids)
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
