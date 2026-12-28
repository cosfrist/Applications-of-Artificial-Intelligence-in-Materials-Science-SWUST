# -*- coding: utf-8 -*-
"""课堂最小入口：组1 四策略（各12请求），输出可直接交 check.py 的 replay 模式。

输出含 campaigns/events/best_curves/eligible_scores/stats/summary/
acquisition_cases/pareto/teaching_state/fixture/repeat_fixture_summary/workflow，
与全量同字段、同口径；summary.mode='replay'，checker 据此只核组1语义。
"""
from __future__ import annotations

import argparse
import datetime
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'core'))

import lec14_core as core      # noqa: E402
import lec14_data as data_io   # noqa: E402
import lec14_bo as bo          # noqa: E402
import run as R                # noqa: E402

PROTO = HERE / 'protocol.json'
DATA = HERE / 'data'
META = HERE / 'meta.json'


def main(argv=None):
    ap = argparse.ArgumentParser(add_help=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--protocol', default=str(PROTO))
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    started = datetime.datetime.now().astimezone().isoformat()
    p = core.load_protocol(Path(args.protocol))
    d = data_io.load_all(DATA, p)
    design = next(x for x in p['initial_designs'] if x['group'] == 1)
    recs, evs, curves, scores, sums = [], [], [], [], []
    for st in p['strategies']:
        res = bo.run_campaign(1, st, design['ids'], design['random_seed'],
                              d['candidates'], d['oracle'], p)
        recs += res['records']; evs += res['events']; sums.append(res['summary'])
        curves += [{'group': 1, 'strategy': st, **c} for c in res['curve']]
        for r in res['records']:
            for k, detail in enumerate(r.get('eligible_detail', [])):
                cid, mu, sig, ucb, ei, pi = detail
                scores.append({'group': 1, 'strategy': st,
                               'request_index': r['request_index'],
                               'decision_index': k, 'candidate_id': cid,
                               'mu': mu, 'sigma': sig, 'ucb': ucb, 'ei': ei, 'pi': pi})
    fixture = bo.fixture_campaign(d['candidates'], d['oracle'], p)
    acq_rows, acq_bounds = R.acquisition_table(p)
    pareto_rows, front_ids = R.pareto_table(p)
    state, b0, h0 = R.teaching_state(p, d)
    stats = []
    for st in p['strategies']:
        vals = [s for s in sums if s['strategy'] == st]
        for key in ('best_observed_y', 'response_simple_regret', 'success', 'failed', 'cost'):
            arr = [float(v[key]) for v in vals if v[key] is not None]
            stats.append({'strategy': st, 'metric': key, 'n': len(arr),
                          'mean': float(np.mean(arr)) if arr else None,
                          'sd': float(np.std(arr, ddof=1)) if len(arr) > 1 else None,
                          'median': float(np.median(arr)) if arr else None,
                          'min': float(np.min(arr)) if arr else None,
                          'max': float(np.max(arr)) if arr else None})
    ypool = max(float(o['y']) for o in d['oracle']
                if o['feasible'] and o['id'] != 'C012')
    summary = {'mode': 'replay', 'group': 1, 'protocol_version': p['protocol_version'],
               'protocol_sha256': core.sha256(Path(args.protocol)), 'y_pool_max': ypool,
               'groups': sums, 'curves': curves, 'stats': stats, 'fixture': fixture,
               'acquisition_boundaries': acq_bounds, 'pareto_front': front_ids,
               'note': '组1 课堂回放；标签按查询揭示，失败照收费；不是全量五组'}
    target = core.require_new_dir(Path(args.out), [HERE, DATA, Path(args.protocol).resolve(), META])

    def build(stage):
        stage = Path(stage)
        core.write_csv(stage / 'campaigns.csv', recs, R.REC_FIELDS)
        core.write_csv(stage / 'events.csv', evs, R.EV_FIELDS)
        core.write_csv(stage / 'best_curves.csv', curves, R.CURVE_FIELDS)
        core.write_csv(stage / 'eligible_scores.csv', scores, R.SCORE_FIELDS)
        core.write_csv(stage / 'stats.csv', stats,
                       ['strategy', 'metric', 'n', 'mean', 'sd', 'median', 'min', 'max'])
        core.write_csv(stage / 'fixture.csv', fixture,
                       ['phase', 'query_id', 'request_tick', 'available_tick',
                        'delay_ticks', 'status', 'label_y', 'reason',
                        'trained_while_pending', 'charged'])
        core.write_csv(stage / 'acquisition_cases.csv', acq_rows,
                       ['case', 'mu', 'sigma', 'b', 'xi', 'h', 'delta', 'z',
                        'ucb', 'ei', 'pi', 'branch', 'next_ucb', 'next_ei', 'next_pi'])
        core.write_csv(stage / 'pareto.csv', pareto_rows,
                       ['id', 'strength_MPa', 'cost_unit', 'hard_feasible',
                        'on_front', 'dominated_by'])
        core.write_csv(stage / 'teaching_state.csv', state,
                       ['candidate_id', 'x', 'T', 'mu', 'sigma', 'ucb', 'lcb', 'ei', 'pi', 'b', 'h'])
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
        core.write_json(stage / 'summary.json', summary)
        wf = {'command': ' '.join([Path(sys.executable).name, str(sys.argv[0]),
                                   '--out', str(args.out)]),
              'cwd': str(HERE), 'started': started,
              'elapsed_s': time.perf_counter() - t0,
              'python': sys.version.split()[0], 'numpy': np.__version__,
              'protocol': {'path': str(Path(args.protocol).resolve()),
                           'sha256': core.sha256(Path(args.protocol).resolve())},
              'meta': {'path': str(META), 'sha256': core.sha256(META)},
              'inputs': [{'path': str(DATA / n), 'sha256': core.sha256(DATA / n)}
                         for n in ('candidates.csv', 'oracle.csv', 'initial_designs.csv',
                                   'repeat_fixture.csv')],
              'code': [{'path': str(HERE / rel), 'sha256': core.sha256(HERE / rel)}
                       for rel in ('replay.py', 'run.py', 'core/lec14_core.py',
                                   'core/lec14_data.py', 'core/lec14_bo.py')],
              'outputs': [{'name': q.name, 'bytes': q.stat().st_size,
                           'sha256': core.sha256(q)}
                          for q in sorted(stage.iterdir()) if q.is_file()],
              'failures': [], 'manual_changes': []}
        core.write_json(stage / 'workflow.json', wf)

    core.publish_dir(target, build)
    print(f'published {target}; replay group1 4 strategies x 12 requests')
    for s in sums:
        print(f'{s["strategy"]}: best={s["best_observed_y"]:.6f} '
              f'regret={s["response_simple_regret"]:.6f} '
              f'success={s["success"]} failed={s["failed"]}')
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
