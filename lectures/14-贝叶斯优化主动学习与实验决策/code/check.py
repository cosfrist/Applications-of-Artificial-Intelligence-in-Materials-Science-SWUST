# -*- coding: utf-8 -*-
"""第14讲独立复算：GP 标量/2×2、三采集、回放时序/预算/失败、Pareto、
调参隔离/成本/一次 test、回填合法与错误、输出 schema 与 workflow 绑定。"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'core'))

sys.path.insert(0, str(HERE))
import lec14_core as core      # noqa: E402
import lec14_data as data_io   # noqa: E402

PROTO = HERE / 'protocol.json'
DATA = HERE / 'data'
META = HERE / 'meta.json'
ITEMS = []


def add(name, ok, detail=''):
    ITEMS.append({'name': name, 'passed': bool(ok), 'detail': detail})


def rows_of(path):
    return core.read_rows(path)


def fnum(r, k):
    return float(r[k])


def close(a, b, tol=1e-10):
    return abs(float(a) - float(b)) <= tol * max(1.0, abs(float(b)))


def direct_gp(X, y, Xs, mean=0.5, sf=0.8, ls=0.2, sn=0.08):
    """独立实现：直接 solve，不使用 core.fit_gp/predict。"""
    X = np.asarray(X, float); y = np.asarray(y, float); Xs = np.asarray(Xs, float)
    d2 = (X[:, None, :] - X[None, :, :]) ** 2
    K = sf ** 2 * np.exp(-d2.sum(axis=2) / (2 * ls ** 2))
    C = K + sn ** 2 * np.eye(len(X))
    a = np.linalg.solve(C, y - mean)
    ds = (X[:, None, :] - Xs[None, :, :]) ** 2
    Ks = sf ** 2 * np.exp(-ds.sum(axis=2) / (2 * ls ** 2))
    dss = (Xs[:, None, :] - Xs[None, :, :]) ** 2
    Kss = sf ** 2 * np.exp(-dss.sum(axis=2) / (2 * ls ** 2))
    mu = mean + Ks.T @ a
    V = Kss - Ks.T @ np.linalg.solve(C, Ks)
    return mu, np.maximum(np.diag(V), 0.0)


def phi(z):
    return 0.5 * math.erfc(-z / math.sqrt(2))


def pdf(z):
    return math.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)


def ei_formula(mu, sig, h):
    if sig <= 1e-12:
        return max(mu - h, 0.0)
    z = (mu - h) / sig
    return (mu - h) * phi(z) + sig * pdf(z)


def pi_formula(mu, sig, h):
    if sig <= 1e-12:
        return 1.0 if (mu - h) > 0 else 0.0
    return phi((mu - h) / sig)


def resolve_stepwise_trials(final_dir):
    """分步 final 目录 → 上游 trial 目录；先核 workflow 登记的指纹，再返回。

    P42 课堂命令只给 `--tuning-dir 运行/L14-T2`：T2 只有 final 产物，trial/folds/selection
    在 T1。这里按 T2 workflow 的 inputs 记录定位 T1 并逐文件核 SHA，避免“找不到 trials.csv”
    直接抛 OSError；记录缺失/被改则给可读 DataError。
    """
    final_dir = Path(final_dir)
    wf_path = final_dir / 'workflow.json'
    if not wf_path.exists():
        raise core.DataError(f'{final_dir} 既没有 trials.csv，也不是分步 final（缺 workflow.json）；'
                             '分步请把 --tuning-dir 指向 --evaluate-final 的输出目录')
    wf = json.loads(wf_path.read_text(encoding='utf-8'))
    if not isinstance(wf.get('inputs'), list):
        raise core.DataError(f'{final_dir}/workflow.json 缺 inputs 记录，无法定位上游 trial 目录')
    cwd = Path(wf.get('cwd') or '.')
    want = ('trials.csv', 'folds.csv', 'selection.json', 'selection_seal.json')
    found = {}
    for item in wf['inputs']:
        if not isinstance(item, dict) or 'path' not in item or 'sha256' not in item:
            raise core.DataError(f'{final_dir}/workflow.json 的 inputs 项结构不完整')
        q = Path(item['path'])
        if q.name not in want:
            continue
        bases = [q] if q.is_absolute() else [cwd / q, final_dir / q, Path.cwd() / q]
        hit = None
        for cand in bases:
            cand = cand.resolve()
            if cand.exists() and core.sha256(cand) == item['sha256']:
                hit = cand
                break
        if hit is None:
            raise core.DataError(f'分步 final 记录的上游 {q.name} 不存在或指纹不符：{q}')
        found[q.name] = hit
    missing = [n for n in want if n not in found]
    if missing:
        raise core.DataError(f'分步 final 的 workflow 未登记上游文件 {missing}，无法核对选择')
    dirs = {q.parent for q in found.values()}
    if len(dirs) != 1:
        raise core.DataError('分步 final 登记的上游文件不在同一目录，拒绝拼接')
    return dirs.pop()


def main(argv=None):
    ap = argparse.ArgumentParser(add_help=True)
    ap.add_argument('--run-dir', required=True)
    ap.add_argument('--report', required=True)
    ap.add_argument('--protocol', default=str(PROTO))
    ap.add_argument('--tuning-dir', default='')
    ap.add_argument('--tuning-final-dir', default='')
    ap.add_argument('--acq-dir', default='')
    ap.add_argument('--manual-legal', default='')
    ap.add_argument('--manual-bad', default='')
    ap.add_argument('--manual-mixed', default='')
    args = ap.parse_args(argv)
    run = Path(args.run_dir).resolve()
    proto_path = Path(args.protocol).resolve()
    protected = [HERE, DATA, run] + [Path(x) for x in
                                    (args.tuning_dir, args.tuning_final_dir,
                                     args.acq_dir, args.manual_legal,
                                     args.manual_bad, args.manual_mixed) if x]
    report_path = core.require_report_path(Path(args.report), protected,
                                           [proto_path, META])
    p = core.load_protocol(proto_path)
    cand = data_io.load_candidates(DATA / 'candidates.csv')
    oracle = data_io.load_oracle(DATA / 'oracle.csv', cand)
    cand_ids = [c['id'] for c in cand]
    by_id = {c['id']: c for c in cand}
    ymap = {o['id']: o['y'] for o in oracle}
    feas_ids = [c['id'] for c in cand if c['feasible']]
    summary_path = run / 'summary.json'
    if not summary_path.exists():
        raise core.DataError('缺少 summary.json')
    _summ_preview = json.loads(summary_path.read_text(encoding='utf-8'))
    replay = _summ_preview.get('mode') == 'replay'
    exp_campaigns = 4 if replay else 20
    exp_requests = 48 if replay else 240
    exp_events = 96 if replay else 480
    exp_curves = 52 if replay else 260

    # 0 数据身份
    add('data.candidates_41', len(cand) == 41, str(len(cand)))
    add('data.feasible_33', len(feas_ids) == 33 and feas_ids[0] == 'C004' and feas_ids[-1] == 'C036')
    add('data.oracle_identity', all(close(o['y'], o['f'] + 0.08 * o['eps'], 1e-12) for o in oracle))

    # 1 campaigns/events
    recs = rows_of(run / 'campaigns.csv')
    evs = rows_of(run / 'events.csv')
    add('campaigns.rows', len(recs) == exp_requests, str(len(recs)))
    add('events.rows', len(evs) == exp_events, str(len(evs)))
    groups = {}
    for r in recs:
        groups.setdefault((int(r['group']), r['strategy']), []).append(r)
    add('campaigns.count', len(groups) == exp_campaigns, str(len(groups)))
    for key, rs in groups.items():
        g, st = key
        rs.sort(key=lambda r: int(r['request_index']))
        ids = [r['query_id'] for r in rs]
        ok = len(rs) == 12 and len(set(ids)) == 12
        add(f'campaign.{g}.{st}.requests', ok, f'n={len(rs)} dup={len(ids) - len(set(ids))}')
        add(f'campaign.{g}.{st}.initial',
            ids[:3] == next(d['ids'] for d in p['initial_designs'] if d['group'] == g),
            str(ids[:3]))
        add(f'campaign.{g}.{st}.cost',
            all(fnum(r, 'cost') == 1 for r in rs) and
            abs(fnum(rs[-1], 'cumulative_cost') - 12) < 1e-12,
            rs[-1]['cumulative_cost'])
        add(f'campaign.{g}.{st}.feasible', all(by_id[i]['feasible'] for i in ids))
        bad_time = [r['request_index'] for r in rs
                    if int(r['available_tick']) <= int(r['request_tick'])]
        add(f'campaign.{g}.{st}.ticks', not bad_time, str(bad_time))
        serial = all(int(rs[k]['request_tick']) == int(rs[k - 1]['available_tick']) + 1
                     for k in range(1, len(rs)))
        add(f'campaign.{g}.{st}.serial', serial)
        add(f'campaign.{g}.{st}.delay',
            all(int(r['delay_ticks']) == (2 if r['query_id'] == 'C028' else 1) for r in rs))
        fails = [r for r in rs if r['status'] == 'failed']
        add(f'campaign.{g}.{st}.c012_failed',
            all(r['query_id'] == 'C012' and r['label_y'] == '' for r in fails),
            f'{[(r["query_id"], r["label_y"]) for r in fails]}')
        add(f'campaign.{g}.{st}.label_only_available',
            all((r['label_y'] != '') == (r['status'] == 'available') for r in rs))
        # 训练前样本数
        seen = 0
        ok_train = True
        for r in rs:
            if int(r['n_train_before']) != seen:
                ok_train = False
            if r['phase'] == 'adaptive':
                avail = set(r['available_ids_before'].split('|')) if r['available_ids_before'] else set()
                if len(avail) != seen:
                    ok_train = False
            if r['status'] == 'available':
                seen += 1
        add(f'campaign.{g}.{st}.pending_not_trained', ok_train, f'successes={seen}')
        # 1 次失败最多
        add(f'campaign.{g}.{st}.failure_count', len(fails) <= 1, str(len(fails)))
        add(f'campaign.{g}.{st}.repeat', all(int(r['repeat']) == g for r in rs))
        best_run, ok_best = None, True
        for r in rs:
            if r['status'] == 'available':
                y = fnum(r, 'label_y')
                best_run = y if best_run is None else max(best_run, y)
            got = r['best_observed_y']
            if (got == '') != (best_run is None) or (got != '' and abs(float(got) - best_run) > 1e-12):
                ok_best = False
        add(f'campaign.{g}.{st}.best_row', ok_best)
    add('campaign.c012_if_queried_failed',
        all(all(r['status'] == 'failed' for r in rs if r['query_id'] == 'C012')
            for rs in groups.values()))

    # 2 events 结构
    eg = {}
    for e in evs:
        eg.setdefault((int(e['group']), e['strategy'], int(e['request_index'])), []).append(e)
    add('events.pairs', all(len(v) == 2 for v in eg.values()), str(len(eg)))
    add('events.requested_first',
        all(v[0]['event'] == 'requested' and v[0]['status'] == 'pending' for v in eg.values()))
    add('events.completion',
        all(v[1]['event'] in ('available', 'failed') for v in eg.values()))
    add('events.pending_tick',
        all(int(v[0]['event_tick']) < int(v[1]['event_tick']) for v in eg.values()))

    # 3 best curve / regret / summary
    curves = rows_of(run / 'best_curves.csv')
    add('curves.rows', len(curves) == exp_curves, str(len(curves)))
    summ = json.loads((run / 'summary.json').read_text(encoding='utf-8'))
    ypool = max(ymap[i] for i in feas_ids if i != 'C012')
    add('summary.ypool', close(summ['y_pool_max'], ypool, 1e-12), f'{summ["y_pool_max"]}')
    s_by = {(s['group'], s['strategy']): s for s in summ['groups']}
    ok_curve = True
    for key, rs in groups.items():
        rs.sort(key=lambda r: int(r['request_index']))
        best = None
        expected = [None]
        for r in rs:
            if r['status'] == 'available':
                best = fnum(r, 'label_y') if best is None else max(best, fnum(r, 'label_y'))
            expected.append(best)
        got = [None if c['best_y'] == '' else float(c['best_y'])
               for c in sorted([c for c in curves if int(c['group']) == key[0]
                                and c['strategy'] == key[1]], key=lambda c: int(c['step']))]
        if len(got) != 13 or any(
                (a is None) != (b is None) or (a is not None and abs(a - b) > 1e-12)
                for a, b in zip(got, expected)):
            ok_curve = False
        s = s_by[key]
        if not close(s['best_observed_y'], best, 1e-12):
            ok_curve = False
        if not close(s['response_simple_regret'], ypool - best, 1e-12):
            ok_curve = False
    add('curves.recompute', ok_curve)
    add('summary.regret_all',
        all(close(s['response_simple_regret'], ypool - s['best_observed_y'], 1e-12)
            for s in summ['groups']))
    # stats 复算
    ok_stats = True
    for st in p['strategies']:
        for metric in ('best_observed_y', 'response_simple_regret', 'success', 'failed', 'cost'):
            arr = [s[metric] for s in summ['groups'] if s['strategy'] == st]
            item = next(x for x in summ['stats'] if x['strategy'] == st and x['metric'] == metric)
            if not close(item['mean'], float(np.mean(arr)), 1e-12):
                ok_stats = False
            if len(arr) > 1 and not close(item['sd'], float(np.std(arr, ddof=1)), 1e-12):
                ok_stats = False
    add('stats.recompute', ok_stats)

    # 4 acquisition cases 独立核
    acq = rows_of(run / 'acquisition_cases.csv')
    add('acq.cases', len(acq) == 5 and [r['case'] for r in acq] == list('ABCDE'))
    ok_acq = True
    for r in acq:
        mu, sig = fnum(r, 'mu'), fnum(r, 'sigma')
        h = fnum(r, 'b') + fnum(r, 'xi')
        if abs(h - fnum(r, 'h')) > 1e-15:
            ok_acq = False
        if abs(ei_formula(mu, sig, h) - fnum(r, 'ei')) > 1e-12:
            ok_acq = False
        if abs(pi_formula(mu, sig, h) - fnum(r, 'pi')) > 1e-12:
            ok_acq = False
        if abs(mu + 2 * sig - fnum(r, 'ucb')) > 1e-12:
            ok_acq = False
    add('acq.formula_recompute', ok_acq)
    add('acq.next_ids', all(r['next_ucb'] == 'B' and r['next_ei'] == 'A' and r['next_pi'] == 'C'
                            for r in acq))
    d = next(r for r in acq if r['case'] == 'D')
    add('acq.D_strict', fnum(d, 'ei') == 0 and fnum(d, 'pi') == 0)
    add('acq.A_value', abs(fnum(next(r for r in acq if r['case'] == 'A'), 'ei') - 0.1000431) < 1e-6)

    # 5 eligible 全分数与选择
    scores = rows_of(run / 'eligible_scores.csv')
    add('eligible.rows', len(scores) > (800 if replay else 3000), str(len(scores)))
    score_by = {}
    for s in scores:
        score_by.setdefault((int(s['group']), s['strategy'], int(s['request_index'])), []).append(s)
    ok_sel = True
    ok_pool = True
    for key, rs in groups.items():
        rs.sort(key=lambda r: int(r['request_index']))
        requested = set()
        for r in rs:
            if r['phase'] == 'adaptive':
                eligible = sorted([i for i in feas_ids if i not in requested])
                rows = score_by.get((key[0], key[1], int(r['request_index'])), [])
                if sorted(x['candidate_id'] for x in rows) != eligible:
                    ok_pool = False
                if key[1] != 'random':
                    keyn = key[1]
                    vals = [float(x[keyn]) for x in rows]
                    best = max(vals)
                    ids_tied = sorted(x['candidate_id'] for x, v in zip(rows, vals)
                                      if best - v <= 1e-12)
                    if ids_tied[0] != r['query_id']:
                        ok_sel = False
            requested.add(r['query_id'])
    add('eligible.pool_exact', ok_pool)
    add('eligible.argmax_tie', ok_sel)

    # 单决策独立复算（组1 UCB 第5个请求）
    rs = sorted(groups[(1, 'ucb')], key=lambda r: int(r['request_index']))
    target = rs[4]
    prior = [r for r in rs[:4] if r['status'] == 'available']
    Xp = [[by_id[r['query_id']]['x']] for r in prior]
    yp = [fnum(r, 'label_y') for r in prior]
    mu, vf = direct_gp(Xp, yp, [[by_id[i]['x']] for i in cand_ids])
    sig = np.sqrt(vf)
    h = max(mu[[cand_ids.index(r['query_id']) for r in prior]]) + p['acquisition']['ei_xi']
    sc = score_by[(1, 'ucb', int(target['request_index']))]
    idx = {x['candidate_id']: x for x in sc}
    ok_direct = True
    for cid in [x['candidate_id'] for x in sc]:
        k = cand_ids.index(cid)
        if abs(mu[k] - float(idx[cid]['mu'])) > 1e-9:
            ok_direct = False
        if abs(sig[k] - float(idx[cid]['sigma'])) > 1e-9:
            ok_direct = False
        if abs(mu[k] + 2 * sig[k] - float(idx[cid]['ucb'])) > 1e-9:
            ok_direct = False
        if abs(ei_formula(mu[k], sig[k], h) - float(idx[cid]['ei'])) > 1e-9:
            ok_direct = False
    add('eligible.direct_recompute', ok_direct)
    # 全部决策全部 eligible 分数的独立复算（不调用生产 GP/采集实现）
    ok_all, max_err = True, 0.0
    for key, rs in groups.items():
        rs = sorted(rs, key=lambda r: int(r['request_index']))
        succ = []
        for r in rs:
            if r['phase'] == 'adaptive':
                rows = score_by.get((key[0], key[1], int(r['request_index'])), [])
                Xp = [[by_id[cid]['x']] for cid, _ in succ]
                yp = [yy for _, yy in succ]
                mu, vf = direct_gp(Xp, yp, [[by_id[i]['x']] for i in cand_ids])
                sig = np.sqrt(vf)
                b = max(mu[cand_ids.index(cid)] for cid, _ in succ)
                h = b + p['acquisition']['ei_xi']
                if abs(b - float(r['b'])) > 1e-9:
                    ok_all = False
                for x in rows:
                    k = cand_ids.index(x['candidate_id'])
                    errs = [abs(mu[k] - float(x['mu'])), abs(sig[k] - float(x['sigma'])),
                            abs(mu[k] + 2 * sig[k] - float(x['ucb'])),
                            abs(ei_formula(mu[k], sig[k], h) - float(x['ei'])),
                            abs(pi_formula(mu[k], sig[k], h) - float(x['pi']))]
                    max_err = max(max_err, max(errs))
                    if max(errs) > 1e-8:
                        ok_all = False
            if r['status'] == 'available':
                succ.append((r['query_id'], fnum(r, 'label_y')))
    add('eligible.all_scores_recompute', ok_all, f'max_abs_err={max_err:.3e}')

    # 6 Pareto
    prows = rows_of(run / 'pareto.csv')
    pts = [[r['id'], fnum(r, 'strength_MPa'), fnum(r, 'cost_unit')] for r in prows]
    feas = [q for q in pts if q[2] <= 5]
    front = {q[0] for q in feas
             if not any((o[1] >= q[1] and o[2] <= q[2] and (o[1] > q[1] or o[2] < q[2]))
                        for o in feas if o[0] != q[0])}
    add('pareto.front', front == {'P1', 'P2', 'P4', 'P5'}, str(sorted(front)))
    add('pareto.p6', next(r for r in prows if r['id'] == 'P6')['hard_feasible'] == '0')
    add('pareto.p3_dominated', 'P2' in next(r for r in prows if r['id'] == 'P3')['dominated_by']
        and 'P5' in next(r for r in prows if r['id'] == 'P3')['dominated_by'])
    add('pareto.duplicates', all(r['on_front'] == '1' for r in prows if r['id'] in ('P2', 'P5')))

    # 7 GP 标量与 2×2
    f1 = core.fit_gp([[0.3]], [0.7], mean=0.5, sigma_f=0.8, length_scale=0.2, sigma_n=0.08)
    C1 = 0.8 ** 2 + 0.08 ** 2
    add('gp.scalar_mu', close(f1['mean'] + 0.8 ** 2 / C1 * (0.7 - 0.5), 0.5 + 0.64 / 0.6464 * 0.2, 1e-12))
    pr1 = core.predict(f1, [[0.3]], add_noise=True)
    add('gp.scalar_var', close(pr1['var_f'][0], 0.64 - 0.64 ** 2 / C1, 1e-12)
        and close(pr1['var_y'][0], pr1['var_f'][0] + 0.0064, 1e-12))
    X2 = [[0.1], [0.5]]; y2 = [0.2, 0.6]
    fit2 = core.fit_gp(X2, y2)
    pr2 = core.predict(fit2, [[0.3]], add_noise=False)
    mu2, vf2 = direct_gp(X2, y2, [[0.3]])
    add('gp.two_by_two', close(pr2['mu'][0], mu2[0], 1e-12) and close(pr2['var_f'][0], vf2[0], 1e-10),
        f'{pr2["mu"][0]:.12f}/{mu2[0]:.12f}')

    # 8 fixture
    fx = rows_of(run / 'fixture.csv')
    add('fixture.two', len(fx) == 2 and [r['query_id'] for r in fx] == ['C012', 'C028'])
    add('fixture.c012', fx[0]['status'] == 'failed' and fx[0]['label_y'] == ''
        and fx[0]['delay_ticks'] == '1')
    add('fixture.c028_delay', fx[1]['status'] == 'available'
        and fx[1]['delay_ticks'] == '2' and fx[1]['trained_while_pending'] == 'False')
    add('fixture.cost', abs(float(fx[-1]['charged']) - 2) < 1e-12
        and [float(r['charged']) for r in fx] == [1.0, 2.0])

    # 8b 重复测量 fixture
    rp = run / 'repeat_fixture_summary.json'
    if rp.exists():
        rj = json.loads(rp.read_text(encoding='utf-8'))
        same = [r for r in rj['rows'] if int(r['same_condition']) == 1]
        vals = [float(r['y']) for r in same]
        add('repeat.same_condition', len(same) == 3
            and len({r['candidate_id'] for r in same}) == 1
            and len({(r['x'], r['T']) for r in same}) == 1)
        add('repeat.mean_sd', close(rj['mean'], float(np.mean(vals)), 1e-12)
            and close(rj['sd_ddof1'], float(np.std(vals, ddof=1)), 1e-12))
        add('repeat.cost', all(int(r['cost']) == 1 for r in rj['rows']))
        add('repeat.not_pooled', any(int(r['same_condition']) == 0 for r in rj['rows']))

    # 9 workflow
    wf = json.loads((run / 'workflow.json').read_text(encoding='utf-8'))
    add('workflow.code', all(core.sha256(Path(c['path'])) == c['sha256'] for c in wf['code']))
    add('workflow.outputs', all(core.sha256(run / o['name']) == o['sha256'] for o in wf['outputs']))
    add('workflow.inputs', all(core.sha256(Path(i['path'])) == i['sha256'] for i in wf['inputs']))
    add('workflow.protocol', core.sha256(proto_path) == wf['protocol']['sha256'])
    add('workflow.meta', core.sha256(META) == wf['meta']['sha256'])

    # 9b 采集入口证据
    if args.acq_dir:
        aj = json.loads((Path(args.acq_dir) / 'acquisition_checks.json').read_text(encoding='utf-8'))
        add('acq.entry_all', aj['passed'] == aj['total'] and aj['total'] >= 25,
            f'{aj["passed"]}/{aj["total"]}')
        names = {c['name']: c['passed'] for c in aj['checks']}
        add('acq.entry_delta0_pi', names.get('continuous.delta0_pi') is True)
        add('acq.entry_strict_types',
            all(names.get(k) is True for k in ('reject.bool_mu', 'reject.str_mu',
                                               'reject.bool_sigma', 'reject.str_sigma')))
        add('acq.entry_inherit_pdf', names.get('inherit.normal_pdf_3args') is True)

    # 10 tuning（全链 T0，或分步 T1/T2；两条路线都要能自查）
    if args.tuning_dir:
        tdir = Path(args.tuning_dir)
        if args.tuning_final_dir:
            td, fd = tdir, Path(args.tuning_final_dir)
        elif (tdir / 'trials.csv').exists():
            td = fd = tdir
        else:
            td, fd = resolve_stepwise_trials(tdir), tdir
        tr = rows_of(td / 'trials.csv')
        fo = rows_of(td / 'folds.csv')
        sel = json.loads((td / 'selection.json').read_text(encoding='utf-8'))
        # 两份结果关系：分步 final 的冻结选择必须就是上游 selection.json
        ft_path = fd / 'final_test.json'
        if ft_path.exists():
            ft_head = json.loads(ft_path.read_text(encoding='utf-8'))
            seal_head = ft_head.get('selection_seal') or {}
            if 'lambda' not in seal_head:
                raise core.DataError(f'{fd}/final_test.json 缺 selection_seal，无法核对分步关系')
            if core.num(seal_head['lambda'], 'final.seal.lambda') != core.num(sel['lambda'], 'selection.lambda'):
                raise core.DataError('分步 final 的冻结 lambda 与上游 selection.json 不一致')
        elif fd != td:
            raise core.DataError(f'{fd} 缺 final_test.json：分步 final 目录不完整')
        add('tuning.trials', len(tr) == 6 and [float(x['lambda']) for x in tr] == p['tuning']['lambdas'])
        add('tuning.folds', len(fo) == 24, str(len(fo)))
        add('tuning.fold_sizes', all(x['n_train'] == '36' and x['n_val'] == '12' for x in fo))
        add('tuning.cost', sum(int(x['cost']) for x in fo) == 24)
        best = min(float(x['objective']) for x in tr)
        tied = [x for x in tr if float(x['objective']) - best <= 1e-12]
        add('tuning.selection', float(sel['lambda']) == float(tied[0]['lambda'])
            and close(sel['objective'], best, 1e-12))
        add('tuning.fits_total', sel['fits_total'] == 25 and sel['fits_cv'] == 24)
        # 折内 scaler 独立复算：trial0 fold0
        dev = data_io.load_tuning(DATA / 'tuning_dev.csv', 48, 0)
        val_ids = fo[0]['val_ids'].split('|')
        train_ids = set(fo[0]['train_ids'].split('|'))
        train = [r for r in dev if r['id'] in train_ids]
        X = np.array([[r['x'], r['x'] ** 2] for r in train])
        add('tuning.scaler_ddof0',
            close(fo[0]['scaler_mean_x'], float(X[:, 0].mean()), 1e-12)
            and close(fo[0]['scaler_std_x'], float(X[:, 0].std(ddof=0)), 1e-12)
            and close(fo[0]['y_mean'], float(np.mean([r['y'] for r in train])), 1e-12))
        # 最终 test
        if (fd / 'final_test.json').exists():
            ft = json.loads((fd / 'final_test.json').read_text(encoding='utf-8'))
            preds = rows_of(fd / 'final_test_predictions.csv')
            mse = float(np.mean([(float(x['y_pred']) - float(x['y_true'])) ** 2 for x in preds]))
            add('tuning.final_rows', len(preds) == 12)
            add('tuning.final_mse', close(ft['test_mse'], mse, 1e-12)
                and close(ft['test_rmse'], math.sqrt(mse), 1e-12))
            add('tuning.final_cost', ft['fits_total'] == 25 and ft['cost_final_refit'] == 1)
            # 扰动 test 标签：选择与开发预测不变，只 test 指标变
            import tuning as tune
            dev2 = data_io.load_tuning(DATA / 'tuning_dev.csv', 48, 0)
            test = data_io.load_tuning(DATA / 'tuning_test.csv', 12, 48)
            pert = [dict(r, y=r['y'] + 0.25) for r in test]
            tr_a = tune.run_trials(dev2)
            fin_a = tune.run_final(dev2, test, tr_a['selection'])
            fin_b = tune.run_final(dev2, pert, tr_a['selection'])
            costs = rows_of(fd / 'costs.csv')
            add('tuning.costs_25', len(costs) == 25 and costs[-1]['cumulative'] == '25'
                and sum(1 for c in costs if c['stage'] == 'cv_fold') == 24
                and sum(1 for c in costs if c['stage'] == 'final_refit') == 1)
            ff = json.loads((td / 'failure_fixture.json').read_text(encoding='utf-8'))
            add('tuning.failure_fixture',
                ff['included_in_main_trials'] is False and len(ff['cases']) == 2
                and all(c['status'] == 'failed' and c['eligible_for_selection'] is False
                        for c in ff['cases']))
            pj = json.loads((fd / 'test_perturbation.json').read_text(encoding='utf-8'))
            add('tuning.perturbation_file',
                pj['dev_predictions_unchanged'] is True
                and abs(pj['delta_test_mse']) > 1e-6)
            add('tuning.perturbation_isolated',
                tr_a['selection']['lambda'] == sel['lambda']
                and all(abs(a['y_pred'] - b['y_pred']) < 1e-15
                        for a, b in zip(fin_a['predictions'], fin_b['predictions']))
                and abs(fin_a['test_mse'] - fin_b['test_mse']) > 1e-6)
    if args.manual_mixed:
        mj = json.loads((Path(args.manual_mixed) / 'manual_fill_validation.json').read_text(encoding='utf-8'))
        keep = [v['measurement_id'] for v in mj['valid_rows']]
        exported = rows_of(Path(args.manual_mixed) / 'manual_fill_validated.csv')
        add('manual.mixed_partial', mj['valid'] is False and mj['partial'] is True)
        add('manual.mixed_row_identity', keep == ['M001'] and [r['measurement_id'] for r in exported] == ['M001'],
            f'{keep}/{[r["measurement_id"] for r in exported]}')

    # 11 manual fill
    for tag, path in (('legal', args.manual_legal), ('bad', args.manual_bad)):
        if not path:
            continue
        j = json.loads((Path(path) / 'manual_fill_validation.json').read_text(encoding='utf-8'))
        if tag == 'legal':
            add('manual.legal_valid', j['valid'] is True and j['n_errors'] == 0)
            add('manual.legal_trainable', len(j['trainable_ids']) == 2, str(j['trainable_ids']))
            add('manual.pending_failed_no_y',
                all(r['value'] == '' for r in j['rows'] if r['status'] != 'available'))
        else:
            add('manual.bad_rejected', j['valid'] is False and j['n_errors'] >= 8,
                str(j['n_errors']))
            add('manual.bad_pending', any('pending 不得带 y' in e['message'] for e in j['errors']))
            add('manual.bad_unit', any('单位必须是' in e['message'] for e in j['errors']))

    passed = sum(1 for i in ITEMS if i['passed'])
    report = {'run_dir': str(run), 'mode': 'replay' if replay else 'full',
              'protocol': str(proto_path),
              'protocol_sha256': core.sha256(proto_path),
              'checks_passed': passed, 'checks_total': len(ITEMS), 'items': ITEMS}
    core.publish_file(report_path,
                      json.dumps(core.jsonable(report), ensure_ascii=False, indent=1,
                                 allow_nan=False))
    print(f'{passed}/{len(ITEMS)} checks passed')
    for i in ITEMS:
        if not i['passed']:
            core.safe_print('FAIL', i['name'], i['detail'])
    return 0 if passed == len(ITEMS) else 1


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except core.DataError as exc:
        core.safe_print(f'数据或报告错误：{exc}', file=sys.stderr)
        raise SystemExit(2)
    except (json.JSONDecodeError, KeyError, TypeError, IndexError) as exc:
        core.safe_print(f'文件结构错误：{type(exc).__name__}: {exc}', file=sys.stderr)
        raise SystemExit(2)
    except OSError as exc:
        core.safe_print(f'写盘失败：{exc}', file=sys.stderr)
        raise SystemExit(3)
