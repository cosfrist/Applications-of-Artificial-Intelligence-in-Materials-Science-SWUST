# -*- coding: utf-8 -*-
"""第14讲串行查询服务与策略回放。

信息隔离：策略只拿到 PublicState（公开特征 + 已 available 成功标签），
服务持有 oracle 全表；策略接口函数签名不含 oracle。
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

import lec14_core as core


class Service:
    def __init__(self, candidates, oracle, failure_ids, delay_map, unit_cost=1.0,
                 default_delay=1, total_budget=12.0):
        self.candidates = {c['id']: c for c in candidates}
        self.oracle = {o['id']: o for o in oracle}
        self.failure = set(failure_ids)
        self.delay_map = dict(delay_map)
        self.default_delay = int(default_delay)
        self.unit_cost = float(unit_cost)
        self.total_budget = float(total_budget)
        self.charged = 0.0
        self.requested = set()

    def delay(self, cid):
        return int(self.delay_map.get(cid, self.default_delay))

    def request(self, cid, tick, cumulative_before):
        if cid not in self.candidates:
            raise core.DataError(f'未知候选 {cid}')
        if cid in self.requested:
            raise core.DataError(f'候选 {cid} 已请求，禁止重复查询/免费重试')
        c = self.candidates[cid]
        if not c['feasible']:
            raise core.DataError(f'候选 {cid} 不在已知可行域，不能请求')
        if self.charged + c['unit_cost'] > self.total_budget + 1e-12:
            raise core.DataError('预算不足，不能请求')
        self.requested.add(cid)
        self.charged += c['unit_cost']
        d = self.delay(cid)
        req = int(tick)
        av = req + d
        if cid in self.failure:
            return {'id': cid, 'status': 'failed', 'request_tick': req,
                    'available_tick': av, 'y': None,
                    'reason': '预冻教学服务失败（不产生标签、不自动重试）',
                    'cost': c['unit_cost'], 'delay': d}
        return {'id': cid, 'status': 'available', 'request_tick': req,
                'available_tick': av, 'y': float(self.oracle[cid]['y']),
                'reason': '', 'cost': c['unit_cost'], 'delay': d}


def eligible_ids(candidates, requested, remaining):
    """可行、从未请求、单位成本不超过剩余预算；ID 升序。"""
    out = []
    for c in candidates:
        if c['feasible'] and c['id'] not in requested and c['unit_cost'] <= remaining + 1e-12:
            out.append(c['id'])
    return sorted(out)


def _score_block(mu_all, var_all, success_ids, ids, b_rule, kappa, xi, strategy):
    sig_all = np.sqrt(np.maximum(var_all, 0.0))
    idx = [ids.index(s) for s in success_ids]
    b = float(np.max(mu_all[idx])) if idx else None
    sc = core.acquisition_scores(mu_all, sig_all, b if b is not None else 0.0,
                                 kappa=kappa, xi=xi, tag=strategy)
    return sc, b, sig_all


def run_campaign(group, strategy, design_ids, seed, candidates, oracle, proto):
    """一次完整的 12 请求串行回放；返回 records/events/curve/summary。"""
    cand_ids = [c['id'] for c in candidates]
    cand_by_id = {c['id']: c for c in candidates}
    gp = proto['gp']
    acq = proto['acquisition']
    budget = proto['budget']
    service_cfg = proto['service']
    delay_map = dict(service_cfg['delay_ticks'])
    delay_map.pop('default', None)
    svc = Service(candidates, oracle, service_cfg['predeclared_failure_ids'],
                  delay_map, unit_cost=budget['unit_cost'],
                  total_budget=budget['total_budget'])
    rng = np.random.default_rng(int(seed))
    successes = []            # [(id, y)] 按请求顺序
    requested_order = []
    records, events = [], []
    curve = [{'step': 0, 'charged': 0.0, 'best_y': None}]
    tick = 0
    remaining = float(budget['total_budget'])
    reason = ''
    req_index = 0

    def log_request(cid, phase, decision_tick, score_name='', score=None,
                    mu_sel=None, sig_sel=None, b=None, h=None,
                    n_before=0, avail_before=''):
        nonlocal tick, req_index, remaining
        req_index += 1
        res = svc.request(cid, tick, remaining)
        remaining -= res['cost']
        rec = {
            'repeat': group, 'group': group, 'strategy': strategy, 'phase': phase,
            'request_index': req_index, 'query_id': cid,
            'decision_tick': decision_tick, 'request_tick': res['request_tick'],
            'available_tick': res['available_tick'], 'status': res['status'],
            'label_y': res['y'], 'selected_score': score,
            'score_name': score_name, 'n_train_before': n_before,
            'available_ids_before': avail_before, 'b': b, 'h': h,
            'kappa': acq['kappa'], 'xi': acq['ei_xi'],
            'posterior_mu': mu_sel, 'posterior_sigma': sig_sel,
            'cost': res['cost'], 'cumulative_cost': svc.charged,
            'remaining_budget': remaining, 'stop_reason': '',
            'delay_ticks': res['delay'],
            'best_observed_y': (max(y for _, y in successes) if successes else None),
        }
        records.append(rec)
        events.append({'repeat': group, 'group': group, 'strategy': strategy,
                       'request_index': req_index, 'event': 'requested',
                       'event_tick': res['request_tick'], 'query_id': cid,
                       'status': 'pending', 'cumulative_cost': svc.charged,
                       'remaining_budget': remaining, 'label_y': None,
                       'reason': ''})
        ev = {'repeat': group, 'group': group, 'strategy': strategy,
              'request_index': req_index,
              'event': res['status'] if res['status'] == 'failed' else 'available',
              'event_tick': res['available_tick'], 'query_id': cid,
              'status': res['status'], 'cumulative_cost': svc.charged,
              'remaining_budget': remaining, 'label_y': res['y'],
              'reason': res['reason']}
        events.append(ev)
        if res['status'] == 'available':
            successes.append((cid, res['y']))
        requested_order.append(cid)
        tick = res['available_tick'] + 1
        best = max(y for _, y in successes) if successes else None
        rec['best_observed_y'] = best
        curve.append({'step': req_index, 'charged': svc.charged, 'best_y': best})
        return res

    # 3 个预定初始点：仍走服务、扣费、延迟；不看标签再改设计
    for cid in design_ids:
        if cid not in cand_ids:
            raise core.DataError(f'初始点 {cid} 不在候选池')
        log_request(cid, 'initial', tick, score_name='initial',
                    n_before=len(successes),
                    avail_before='|'.join(sorted(s[0] for s in successes)))

    # 9 次自适应请求
    for step in range(int(budget['adaptive_requests'])):
        remaining = float(budget['total_budget']) - svc.charged
        ids = eligible_ids(candidates, svc.requested, remaining)
        if not successes:
            reason = 'no_training_data'
            break
        if not ids:
            reason = 'empty_eligible_pool'
            break
        if remaining < 1.0 - 1e-12:
            reason = 'budget_insufficient'
            break
        fit = core.fit_gp([[cand_by_id[cid]['x']] for cid, _ in successes],
                          [y for _, y in successes],
                          mean=gp['mean'], sigma_f=gp['sigma_f'],
                          length_scale=gp['length_scale'],
                          sigma_n=gp['sigma_n'], kernel=gp['kernel'])
        pred = core.predict(fit, [[c['x']] for c in candidates])
        mu_all = np.asarray(pred['mu'], float)
        var_all = np.asarray(pred['var_f'], float)
        succ_ids = [s for s, _ in successes]
        sc, b, sig_all = _score_block(mu_all, var_all, succ_ids, cand_ids,
                                      'mu', acq['kappa'], acq['ei_xi'], strategy)
        idx = [cand_ids.index(s) for s in ids]
        if strategy == 'ucb':
            vec = sc['ucb']
        elif strategy == 'ei':
            vec = sc['ei']
        elif strategy == 'pi':
            vec = sc['pi']
        elif strategy == 'random':
            j = int(rng.integers(len(ids)))
            pick_id = ids[j]
            mu_sel = float(mu_all[cand_ids.index(pick_id)])
            sig_sel = float(sig_all[cand_ids.index(pick_id)])
            log_request(pick_id, 'adaptive', tick, score_name='random',
                        score=None, mu_sel=mu_sel, sig_sel=sig_sel, b=b,
                        h=sc['h'], n_before=len(successes),
                        avail_before='|'.join(sorted(succ_ids)))
            # 记录本次所有 eligible 的真实分数，供独立复核
            for s in ids:
                k = cand_ids.index(s)
                records[-1].setdefault('eligible_detail', []).append(
                    (s, float(mu_all[k]), float(sig_all[k]), float(sc['ucb'][k]),
                     float(sc['ei'][k]), float(sc['pi'][k])))
            continue
        else:
            raise core.DataError(f'未知策略 {strategy!r}')
        sub = [float(vec[cand_ids.index(s)]) for s in ids]
        pick_pos, best, tied = core.select_max(sub, ids, acq['tie_abs_tol'])
        pick_id = tied[0]
        k = cand_ids.index(pick_id)
        log_request(pick_id, 'adaptive', tick, score_name=strategy,
                    score=float(vec[k]), mu_sel=float(mu_all[k]),
                    sig_sel=float(sig_all[k]), b=b, h=sc['h'],
                    n_before=len(successes),
                    avail_before='|'.join(sorted(succ_ids)))
        for s in ids:
            kk = cand_ids.index(s)
            records[-1].setdefault('eligible_detail', []).append(
                (s, float(mu_all[kk]), float(sig_all[kk]), float(sc['ucb'][kk]),
                 float(sc['ei'][kk]), float(sc['pi'][kk])))

    if not reason:
        reason = 'request_limit_reached'
    records[-1]['stop_reason'] = reason
    y_pool = [float(o['y']) for o in oracle
              if o['feasible'] and o['id'] != 'C012']
    best = max((y for _, y in successes), default=None)
    summary = {
        'group': group, 'strategy': strategy, 'random_seed': int(seed),
        'initial_ids': list(design_ids), 'requests': len(records),
        'success': sum(1 for r in records if r['status'] == 'available'),
        'failed': sum(1 for r in records if r['status'] == 'failed'),
        'cost': svc.charged,
        'best_observed_y': best,
        'y_pool_max': max(y_pool),
        'response_simple_regret': (max(y_pool) - best) if best is not None else None,
        'stop_reason': reason,
        'requested_ids': requested_order,
    }
    return {'records': records, 'events': events, 'curve': curve,
            'summary': summary}


def fixture_campaign(candidates, oracle, proto):
    """强制 C012 失败 + C028 两 tick 延迟；不并入主公平曲线。"""
    cfg = proto['service']
    dmap = dict(cfg['delay_ticks'])
    dmap.pop('default', None)
    svc = Service(candidates, oracle, cfg['predeclared_failure_ids'], dmap, 1.0,
                  total_budget=proto['budget']['total_budget'])
    out = []
    tick = 0
    for cid in cfg['fixture_ids']:
        res = svc.request(cid, tick, 12.0)
        out.append({'phase': 'fixture', 'query_id': cid, 'request_tick': res['request_tick'],
                    'available_tick': res['available_tick'], 'delay_ticks': res['delay'],
                    'status': res['status'], 'label_y': res['y'],
                    'reason': res['reason'],
                    'trained_while_pending': False,
                    'charged': svc.charged})
        tick = res['available_tick'] + 1
    return out
