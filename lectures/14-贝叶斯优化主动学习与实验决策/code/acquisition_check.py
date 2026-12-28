# -*- coding: utf-8 -*-
"""三采集正常/边界数值检查：UCB、EI、PI 与下一 ID。

正常例不是真实 GP 候选；EI 另用独立数值积分核对，不只靠作者公式自证。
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

import lec14_core as core     # noqa: E402

PROTO = HERE / 'protocol.json'
META = HERE / 'meta.json'


def ei_integral(mu, sigma, h, lo_sd=12.0, n=200001):
    """独立数值积分：E[max(u-h,0)]，u~N(mu,sigma^2)。"""
    if sigma <= 0:
        return max(mu - h, 0.0)
    a, b = mu - lo_sd * sigma, mu + lo_sd * sigma
    u = np.linspace(a, b, n)
    pdf = np.exp(-0.5 * ((u - mu) / sigma) ** 2) / (math.sqrt(2 * math.pi) * sigma)
    val = np.maximum(u - h, 0.0) * pdf
    return float(np.trapezoid(val, u))


def main(argv=None):
    ap = argparse.ArgumentParser(add_help=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--protocol', default=str(PROTO))
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    started = datetime.datetime.now().astimezone().isoformat()
    p = core.load_protocol(Path(args.protocol))
    acq = p['acquisition']
    b, xi, kappa = 0.5, acq['ei_xi'], acq['kappa']
    cases = [('A', 0.6, 0.1), ('B', 0.45, 0.3), ('C', 0.55, 0.0),
             ('D', 0.51, 0.0), ('E', 0.40, 0.0)]
    rows = []
    for cid, mu, sig in cases:
        sc = core.acquisition_scores([mu], [sig], b, kappa, xi, tag=cid)
        integ = ei_integral(mu, sig, sc['h'])
        rows.append({'case': cid, 'mu': mu, 'sigma': sig, 'b': b, 'xi': xi,
                     'kappa': kappa, 'h': sc['h'], 'delta': float(sc['delta'][0]),
                     'z': (None if bool(sc['zero_sigma'][0]) else float(sc['z'][0])),
                     'ucb': float(sc['ucb'][0]),
                     'ei': float(sc['ei'][0]), 'pi': float(sc['pi'][0]),
                     'ei_integral': integ,
                     'ei_abs_err': abs(float(sc['ei'][0]) - integ),
                     'branch': 'zero_sigma' if sig <= acq['zero_sigma']['threshold'] else 'normal'})
    ids = [r['case'] for r in rows]
    winners = {}
    for key in ('ucb', 'ei', 'pi'):
        pos, best, tied = core.select_max([r[key] for r in rows], ids, acq['tie_abs_tol'])
        winners[key] = ids[pos]
    for r in rows:
        for key in ('ucb', 'ei', 'pi'):
            r[f'next_{key}'] = winners[key]

    checks = []

    def add(name, ok, detail=''):
        checks.append({'name': name, 'passed': bool(ok), 'detail': detail})

    for r in rows:
        if r['branch'] == 'normal':
            add(f'ei.integral_{r["case"]}', r['ei_abs_err'] < 1e-6,
                f'formula={r["ei"]:.12f} integral={r["ei_integral"]:.12f}')
    d = next(r for r in rows if r['case'] == 'D')
    add('zero.D_ei', d['ei'] == 0.0, f'{d["ei"]!r}')
    add('zero.D_pi', d['pi'] == 0.0, f'{d["pi"]!r}')
    c = next(r for r in rows if r['case'] == 'C')
    add('zero.C_pi', c['pi'] == 1.0, f'{c["pi"]!r}')
    add('zero.C_ei', abs(c['ei'] - 0.04) < 1e-15, f'{c["ei"]!r}')

    # 极小 sigma 同确定性分支
    tiny = core.acquisition_scores([0.6, 0.4], [1e-13, 0.0], 0.5, kappa, xi, 'tiny')
    add('tiny.sigma_branch', tiny['ei'][0] == tiny['delta'][0] and tiny['pi'][0] == 1.0,
        f'ei={tiny["ei"][0]!r} delta={tiny["delta"][0]!r} pi={tiny["pi"][0]!r}')
    add('tiny.ucb_mu', tiny['ucb'][0] == 0.6 and tiny['ucb'][1] == 0.4,
        f'{tiny["ucb"].tolist()}')

    # 全负 mu：仍选最大（不因负值拒绝）
    neg = core.acquisition_scores([-0.9, -0.2, -0.5], [0.2, 0.05, 0.1], -1.0, kappa, xi, 'neg')
    pos, best, tied = core.select_max(neg['ucb'], ['n0', 'n1', 'n2'])
    add('negative.argmax', pos == 1 and best == float(np.max(neg['ucb'])),
        f'pick=n{pos} best={best!r}')

    # 平局：1e-12 内取最小 ID
    tie = np.array([0.7, 0.7 + 5e-13, 0.3])
    pos, best, tied = core.select_max(tie, ['C010', 'C002', 'C030'])
    add('tie.smallest_id', tied[0] == 'C002' and pos == 1,
        f'tied={tied}')

    # 不可行最高分不得进入 eligible
    cand = [{'id': 'C000', 'feasible': False, 'unit_cost': 1},
            {'id': 'C001', 'feasible': True, 'unit_cost': 1}]
    import lec14_bo as bo
    ids_ok = bo.eligible_ids(cand, set(), 5.0)
    add('infeasible.excluded', ids_ok == ['C001'], f'{ids_ok}')
    add('empty.pool_stop', bo.eligible_ids(cand, {'C001'}, 5.0) == [], 'no eligible -> stop_reason')
    add('budget.excluded', bo.eligible_ids(cand, set(), 0.5) == [], 'cost > remaining -> stop')

    # 非法输入明确拒绝
    def raises(fn):
        try:
            fn()
        except core.DataError:
            return True
        return False
    add('reject.nan', raises(lambda: core.acquisition_scores([float('nan')], [0.1], 0.5)))
    add('reject.neg_sigma', raises(lambda: core.acquisition_scores([0.5], [-0.1], 0.5)))
    add('reject.length', raises(lambda: core.acquisition_scores([0.5, 0.4], [0.1], 0.5)))
    add('reject.empty', raises(lambda: core.acquisition_scores([], [], 0.5)))
    add('reject.bool_mu', raises(lambda: core.acquisition_scores([True], [0.1], 0.5)))
    add('reject.str_mu', raises(lambda: core.acquisition_scores(['0.6'], [0.1], 0.5)))
    add('reject.bool_sigma', raises(lambda: core.acquisition_scores([0.6], [True], 0.5)))
    add('reject.str_sigma', raises(lambda: core.acquisition_scores([0.6], ['0.1'], 0.5)))
    add('reject.h_overflow',
        raises(lambda: core.acquisition_scores([0.6], [0.1], 1e308, xi=1e308)))
    add('reject.select_tol_negative',
        raises(lambda: core.select_max([1.0, 2.0], ['C001', 'C002'], tol=-1)))
    add('reject.select_duplicate_id',
        raises(lambda: core.select_max([1.0, 2.0], ['C001', 'C001'])))
    add('reject.pareto_duplicate_id',
        raises(lambda: core.pareto_front([['P1', 1, 1], ['P1', 2, 2]])))
    add('reject.pareto_tol_negative',
        raises(lambda: core.pareto_front([['P1', 1, 1], ['P2', 2, 2]], tol=-1)))
    add('reject.select_length_mismatch',
        raises(lambda: core.select_max([1.0, 2.0], ['C001'])))
    add('reject.select_nonfinite_score',
        raises(lambda: core.select_max([1.0, float('nan')], ['C001', 'C002'])))
    add('reject.pareto_short_point',
        raises(lambda: core.pareto_front([['P1', 1]])))
    add('reject.pareto_nonfinite',
        raises(lambda: core.pareto_front([['P1', 1, float('inf')]])))
    add('reject.delta_overflow',
        raises(lambda: core.acquisition_scores([-1e308], [0.0], 1e308)))
    add('reject.ucb_overflow',
        raises(lambda: core.acquisition_scores([1e308], [1e308], 0.5)))
    add('reject.b_nonfinite',
        raises(lambda: core.acquisition_scores([0.6], [0.1], float('nan'))))
    # Pareto 主例：重复目标向量 P2/P5 两个 ID 都必须保留
    _front = core.pareto_front([['P1', 500, 2], ['P2', 600, 3], ['P3', 550, 4],
                                ['P4', 650, 5], ['P5', 600, 3], ['P6', 700, 7]])
    add('pareto.duplicate_vector_kept', [q[0] for q in _front] == ['P1', 'P2', 'P4', 'P5'],
        f'{[q[0] for q in _front]}')
    # 连续分支 Delta=0：PI=0.5，不是 0；EI=sigma*phi(0)
    mid = core.acquisition_scores([0.51], [0.1], 0.5, 2.0, 0.01, 'mid')
    add('continuous.delta0_pi', abs(float(mid['pi'][0]) - 0.5) < 1e-15,
        f'pi={float(mid["pi"][0])!r}')
    add('continuous.delta0_ei', abs(float(mid['ei'][0]) - 0.1 / math.sqrt(2 * math.pi)) < 1e-15,
        f'ei={float(mid["ei"][0])!r}')
    # 继承核三参数 normal_pdf 语义未被覆盖
    add('inherit.normal_pdf_3args',
        abs(core.normal_pdf(0.0, 0.0, 1.0) - 1.0 / math.sqrt(2 * math.pi)) < 1e-15)

    summary = {'cases': rows,
               'checks': checks,
               'passed': sum(1 for c in checks if c['passed']),
               'total': len(checks),
               'note': '教学手算例，不是真实 GP 候选；EI 以独立积分核对'}
    target = core.require_new_dir(Path(args.out), [HERE, Path(args.protocol).resolve(), META])

    def build(stage):
        core.write_csv(stage / 'acquisition_cases.csv', rows,
                       ['case', 'mu', 'sigma', 'b', 'xi', 'kappa', 'h', 'delta',
                        'z', 'ucb', 'ei', 'pi', 'ei_integral', 'ei_abs_err',
                        'branch', 'next_ucb', 'next_ei', 'next_pi'])
        core.write_json(stage / 'acquisition_checks.json', summary)
        wf = {'command': ' '.join([Path(sys.executable).name, str(sys.argv[0]),
                                   '--out', str(args.out)]),
              'cwd': str(HERE), 'started': started,
              'elapsed_s': time.perf_counter() - t0,
              'protocol': {'path': str(Path(args.protocol).resolve()),
                           'sha256': core.sha256(Path(args.protocol).resolve())},
              'code': [{'path': str(HERE / 'acquisition_check.py'),
                        'sha256': core.sha256(HERE / 'acquisition_check.py')},
                       {'path': str(HERE / 'core' / 'lec14_core.py'),
                        'sha256': core.sha256(HERE / 'core' / 'lec14_core.py')}],
              'outputs': [{'name': q.name, 'bytes': q.stat().st_size,
                           'sha256': core.sha256(q)}
                          for q in sorted(stage.iterdir()) if q.is_file()],
              'failures': [], 'manual_changes': []}
        core.write_json(stage / 'workflow.json', wf)

    core.publish_dir(target, build)
    print(f'published {target}; {summary["passed"]}/{summary["total"]} checks')
    for r in rows:
        print(f'{r["case"]}: ucb={r["ucb"]:.6f} ei={r["ei"]:.6f} pi={r["pi"]:.6f} '
              f'next ucb={r["next_ucb"]} ei={r["next_ei"]} pi={r["next_pi"]}')
    return 0 if summary['passed'] == summary['total'] else 1


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except core.DataError as exc:
        core.safe_print(f'数据或协议错误：{exc}', file=sys.stderr)
        raise SystemExit(2)
    except OSError as exc:
        core.safe_print(f'写盘失败：{exc}', file=sys.stderr)
        raise SystemExit(3)
