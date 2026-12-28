# -*- coding: utf-8 -*-
"""第13讲默认全套运行：共轭、GP 前后、敏感性、覆盖、失配、外推、LML、样本。

用法（在 code/ 目录可直接运行，中文/空格路径已实测）：
    python run.py --out "运行/L13-01"
输出必须是全新目录；先写私有暂存，成功再一次发布，失败只清自己的暂存。
"""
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
import lec13_core as core  # noqa: E402
import lec13_data as data_io  # noqa: E402

PROTO = HERE / 'protocol.json'
META = HERE / 'meta.json'
DATA = HERE / 'data'


def load_data(proto):
    d = data_io.load_all(DATA, proto)
    return {'tr': d['train_rows'], 'new': d['new_rows'], 'grid': d['grid_rows'],
            'X': d['X'], 'y': d['y'], 'Xn': d['Xn'], 'yn': d['yn'],
            'Xg': d['Xg'], 'fg': d['fg'], 'yg': d['yg']}


def grid_rows(Xg, truth_f, truth_y, mu, vf, vy, z):
    rows = []
    for j in range(len(Xg)):
        sf, sy = math.sqrt(max(vf[j], 0.0)), math.sqrt(max(vy[j], 0.0))
        rows.append({'id': f'D{j:03d}', 'x': repr(float(Xg[j, 0])), 'true_f': repr(float(truth_f[j])),
                     'y_new': repr(float(truth_y[j])), 'mu': repr(float(mu[j])),
                     'var_f': repr(float(vf[j])), 'var_y': repr(float(vy[j])),
                     'lo_f': repr(float(mu[j] - z * sf)), 'hi_f': repr(float(mu[j] + z * sf)),
                     'lo_y': repr(float(mu[j] - z * sy)), 'hi_y': repr(float(mu[j] + z * sy))})
    return rows


def scheme_metrics(name, mu, vf, vy, fg, yg, z):
    sf = np.sqrt(np.clip(vf, 0, None))
    sy = np.sqrt(np.clip(vy, 0, None))
    out = {}
    for key, band, truth in (('latent', sf, fg), ('future_y', sy, yg)):
        lo, hi = mu - z * band, mu + z * band
        out[key] = core.coverage_row(name, mu, lo, hi, truth)
    return out


def fit_and_eval(scheme, X, y, Xg, fg, yg, z, kernel='rbf', ls=0.2, sn=0.08, sf=0.8, mean=0.5):
    fit = core.fit_gp(X, y, mean=mean, sigma_f=sf, length_scale=ls, sigma_n=sn, kernel=kernel)
    pr = core.predict(fit, Xg)
    met = scheme_metrics(scheme, pr['mu'], pr['var_f'], pr['var_y'], fg, yg, z)
    return fit, pr, met


def main(argv=None):
    ap = argparse.ArgumentParser(add_help=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--protocol', default=str(PROTO))
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    started = datetime.datetime.now().astimezone().isoformat()
    proto_path = Path(args.protocol).resolve()
    try:
        proto = core.load_protocol(proto_path)
    except core.DataError as exc:
        core.safe_print(f'协议错误：{exc}', file=sys.stderr)
        return 2
    except OSError as exc:
        core.safe_print(f'读取协议失败：{exc}', file=sys.stderr)
        return 3
    if proto.get('protocol_version') != 'lec13-gp-v1':
        core.safe_print(f'协议版本不符：{proto.get("protocol_version")}', file=sys.stderr)
        return 2
    out = Path(args.out)
    protected = [HERE, DATA, proto_path]
    try:
        target = core.require_new_dir(out, protected)
    except core.DataError as exc:
        core.safe_print(f'输出目录不合法：{exc}', file=sys.stderr)
        return 2

    meta = core.load_meta(META)
    p = proto
    try:
        d = load_data(proto)
    except core.DataError as exc:
        core.safe_print(f'数据或协议错误：{exc}', file=sys.stderr)
        return 2
    except (KeyError, TypeError) as exc:
        core.safe_print(f'协议结构错误：{type(exc).__name__}: {exc}', file=sys.stderr)
        return 2
    z = float(p['numeric']['z95'])
    gp = p['gp']
    cj = p['conjugate']
    sig_n = float(gp['sigma_n'])
    try:
        # ── A 共轭 ──
        prior_m = float(cj['theta_prior']['mean'])
        prior_v = float(cj['theta_prior']['variance'])
        obs_sd = float(cj['observation']['std'])
        obs_v = float(cj['observation']['variance'])
        steps = core.conjugate_update(prior_m, prior_v,
                                      [(cj['observations'][0]['value'], obs_v),
                                       (cj['observations'][1]['value'], obs_v)])
        post = steps[-1]
        ci = (post['mean'] - z * post['std'], post['mean'] + z * post['std'])
        pred_v = post['variance'] + obs_v
        pred_sd = math.sqrt(pred_v)
        pred_ci = (post['mean'] - z * pred_sd, post['mean'] + z * pred_sd)
        y1 = float(cj['observations'][0]['value'])
        ev_var = prior_v + obs_v
        evidence = core.normal_pdf(y1, prior_m, ev_var)
        # 归一化离散小表：theta 网格上的先验/似然/后验（只作说明，不新增训练任务）
        grid_n = 21
        tg = np.linspace(0.0, 1.0, grid_n)
        w = float(tg[1] - tg[0])
        pri = np.exp(-0.5 * (tg - prior_m) ** 2 / prior_v) / math.sqrt(2 * math.pi * prior_v)
        lik = np.exp(-0.5 * (y1 - tg) ** 2 / obs_v) / math.sqrt(2 * math.pi * obs_v)
        un = pri * lik
        post_d = un / (un.sum() * w)
        conj = {
            'protocol_version': p['protocol_version'],
            'units': cj['units'],
            'prior': {'mean': prior_m, 'std': math.sqrt(prior_v), 'variance': prior_v},
            'observation': {'std': obs_sd, 'variance': obs_v},
            'steps': [{'step': 0, 'mean': steps[0]['mean'], 'variance': steps[0]['variance'],
                       'std': steps[0]['std'], 'precision': steps[0]['precision']},
                      {'step': 1, **{k: steps[1][k] for k in ('y', 'mean', 'variance', 'std', 'precision')}},
                      {'step': 2, **{k: steps[2][k] for k in ('y', 'mean', 'variance', 'std', 'precision')}}],
            'posterior': {'mean': post['mean'], 'variance': post['variance'], 'std': post['std'],
                          'ci95': list(ci), 'z': z},
            'predictive_y_new': {'mean': post['mean'], 'variance': pred_v, 'std': pred_sd,
                                 'ci95': list(pred_ci)},
            'evidence': {'y1': y1, 'p_y1': evidence, 'density_at': y1,
                         'mean': prior_m, 'variance': ev_var,
                         'note': '密度值不是点概率；归一化由对 theta 的积分保证'},
            'density_curve': {'x': [], 'prior': [], 'post1': [], 'post2': [], 'predictive': []},
            'discrete_table': {'theta': [float(t) for t in tg],
                               'prior': [float(v) for v in pri],
                               'likelihood': [float(v) for v in lik],
                               'posterior': [float(v) for v in post_d],
                               'step': w, 'normalizer': float(un.sum() * w)}
        }

        cx = np.linspace(-0.1, 1.1, 121)
        conj['density_curve'] = {
            'x': [float(v) for v in cx],
            'prior': [core.normal_pdf(v, prior_m, prior_v) for v in cx],
            'post1': [core.normal_pdf(v, steps[1]['mean'], steps[1]['variance']) for v in cx],
            'post2': [core.normal_pdf(v, steps[2]['mean'], steps[2]['variance']) for v in cx],
            'predictive': [core.normal_pdf(v, post['mean'], pred_v) for v in cx]
        }

        # ── B 主 GP：初始 5 点 ──
        fit0 = core.fit_gp(d['X'], d['y'], mean=gp['mean'], sigma_f=gp['sigma_f'],
                           length_scale=gp['length_scale'], sigma_n=sig_n)
        pr0 = core.predict(fit0, d['Xg'])
        rows0 = grid_rows(d['Xg'], d['fg'], d['yg'], pr0['mu'], pr0['var_f'], pr0['var_y'], z)
        met0 = scheme_metrics('main_initial', pr0['mu'], pr0['var_f'], pr0['var_y'],
                              d['fg'], d['yg'], z)
        # 单点预测（训练与新增点）
        p0_train = core.predict(fit0, d['X'])
        p0_new = core.predict(fit0, d['Xn'])
        # ── 更新：加入 O06 ──
        X6 = np.vstack([d['X'], d['Xn']])
        y6 = np.concatenate([d['y'], [d['yn']]])
        fit1 = core.fit_gp(X6, y6, mean=gp['mean'], sigma_f=gp['sigma_f'],
                           length_scale=gp['length_scale'], sigma_n=sig_n)
        pr1 = core.predict(fit1, d['Xg'])
        rows1 = grid_rows(d['Xg'], d['fg'], d['yg'], pr1['mu'], pr1['var_f'], pr1['var_y'], z)
        met1 = scheme_metrics('main_updated', pr1['mu'], pr1['var_f'], pr1['var_y'],
                              d['fg'], d['yg'], z)
        p1_train = core.predict(fit1, X6)
        # 方差不增：V_before - V_after 在网格上 PSD（逐点差非负）
        dv = pr0['var_f'] - pr1['var_f']
        dmin = float(dv.min())
        # ── 敏感性（固定 6 点） ──
        sens = []
        for ls in p['sensitivity']['kernel']['rbf_length_scales']:
            f_, pr_, m_ = fit_and_eval(f'rbf_ls{ls:.2f}', X6, y6, d['Xg'], d['fg'], d['yg'], z, ls=ls)
            sens.append({'scheme': f'RBF ℓ={ls}', 'kernel': 'rbf', 'length_scale': ls,
                         'sigma_n': sig_n, 'metrics': m_, 'lml': f_['lml']})
        f_, pr_, m_ = fit_and_eval('matern32_ls0.20', X6, y6, d['Xg'], d['fg'], d['yg'], z,
                                   kernel='matern32', ls=0.2)
        sens.append({'scheme': 'Matérn3/2 ℓ=0.2', 'kernel': 'matern32', 'length_scale': 0.2,
                     'sigma_n': sig_n, 'metrics': m_, 'lml': f_['lml']})
        for sn in p['sensitivity']['noise']['sigma_n']:
            if abs(sn - sig_n) < 1e-15:
                sens.append({'scheme': f'σ_n={sn}', 'kernel': 'rbf', 'length_scale': 0.2,
                             'sigma_n': sn, 'metrics': met1, 'lml': fit1['lml'], 'shared': True})
                continue
            f_, pr_, m_ = fit_and_eval(f'sigma_n{sn:.2f}', X6, y6, d['Xg'], d['fg'], d['yg'], z, sn=sn)
            sens.append({'scheme': f'σ_n={sn}', 'kernel': 'rbf', 'length_scale': 0.2,
                         'sigma_n': sn, 'metrics': m_, 'lml': f_['lml']})
        # ── LML 三候选（训练集选择） ──
        lml_rows = []
        best = None
        for ls in p['lml']['candidates']:
            f_ = core.fit_gp(X6, y6, mean=0.5, sigma_f=0.8, length_scale=ls, sigma_n=sig_n)
            t = core.lml_terms(f_)
            row = {'length_scale': ls, 'fit': t['fit'], 'logdet': t['logdet'], 'const': t['const'],
                   'total': t['total'], 'selected': False}
            lml_rows.append(row)
            if best is None or t['total'] > best[1] + 0.0:
                best = (ls, t['total'])
        for r in lml_rows:
            r['selected'] = (r['length_scale'] == best[0])
        # ── 失配 ──
        mm = p['mismatch']
        fj = d['fg'] + float(mm['jump']) * (d['Xg'][:, 0] >= float(mm['jump_at']))
        yj = fj + float(mm['true_sigma']) * np.array([float(r['noise_eps']) for r in d['grid']])
        fitm = core.fit_gp(X6, y6 + float(mm['jump']) * (X6[:, 0] >= float(mm['jump_at'])),
                           mean=mm['model']['mean'], sigma_f=mm['model']['sigma_f'],
                           length_scale=mm['model']['length_scale'], sigma_n=mm['model']['sigma_n'])
        prm = core.predict(fitm, d['Xg'])
        metm = scheme_metrics('mismatch_jump', prm['mu'], prm['var_f'], prm['var_y'], fj, yj, z)
        band = (d['Xg'][:, 0] >= float(mm['band_region'][0])) & (d['Xg'][:, 0] <= float(mm['band_region'][1]))
        band_idx = np.nonzero(band)[0]
        # ── 外推 ──
        ex = p['extrapolation']
        xe = np.linspace(float(ex['x_min']), float(ex['x_max']), int(ex['n'])).reshape(-1, 1)
        pre = core.predict(fit1, xe)
        # ── 样本 ──
        sm = p['samples']
        xs = np.linspace(0.0, 1.0, int(sm['grid_n'])).reshape(-1, 1)
        Kp = core.kernel_matrix(xs, xs, gp['sigma_f'], gp['length_scale'], 'rbf')
        Kp, _ = core._symmetrize(Kp, 1e-10 * max(1.0, gp['sigma_f'] ** 2), 'prior K')
        meanv = np.full(len(xs), float(gp['mean']))
        sp, ip = core.gp_samples(meanv, xs, Kp, int(sm['seeds']['prior']), int(sm['count']),
                                 tau=1e-10 * max(1.0, gp['sigma_f'] ** 2), label='prior')
        prs = core.predict(fit1, xs)
        sq, iq = core.gp_samples(prs['mu'], xs, prs['Vf'], int(sm['seeds']['posterior']),
                                 int(sm['count']), tau=1e-10 * max(1.0, gp['sigma_f'] ** 2), label='posterior')
        # ── oracle ──
        orc = p['oracle']
        fo = core.fit_gp([[0.0]], [1.0], mean=0.0, sigma_f=1.0, length_scale=1.0,
                         sigma_n=0.5, kernel='rbf')
        po = core.predict(fo, [[0.0], [1.0]])
    except core.DataError as exc:
        core.safe_print(f'数据或协议错误：{exc}', file=sys.stderr)
        return 2

    def build(dirpath: Path):
        dirpath = Path(dirpath)
        core.write_json(dirpath / 'conjugate.json', conj)
        fields = ['id', 'x', 'true_f', 'y_new', 'mu', 'var_f', 'var_y', 'lo_f', 'hi_f', 'lo_y', 'hi_y']
        core.write_csv(dirpath / 'gp_initial.csv', rows0, fields)
        core.write_csv(dirpath / 'gp_updated.csv', rows1, fields)
        # 敏感性 CSV
        kf = ['scheme', 'kernel', 'length_scale', 'sigma_n', 'covered_f', 'coverage_f',
              'width_f', 'mae_f', 'rmse_f', 'covered_y', 'coverage_y', 'width_y', 'mae_y', 'rmse_y']
        krows = []
        for s in sens:
            krows.append({'scheme': s['scheme'], 'kernel': s['kernel'], 'length_scale': s['length_scale'],
                          'sigma_n': s['sigma_n'],
                          'covered_f': s['metrics']['latent']['covered'], 'coverage_f': s['metrics']['latent']['coverage'],
                          'width_f': s['metrics']['latent']['mean_width'], 'mae_f': s['metrics']['latent']['mae'],
                          'rmse_f': s['metrics']['latent']['rmse'],
                          'covered_y': s['metrics']['future_y']['covered'], 'coverage_y': s['metrics']['future_y']['coverage'],
                          'width_y': s['metrics']['future_y']['mean_width'], 'mae_y': s['metrics']['future_y']['mae'],
                          'rmse_y': s['metrics']['future_y']['rmse']})
        core.write_csv(dirpath / 'kernel_comparison.csv', krows[:4], kf)
        core.write_csv(dirpath / 'noise_comparison.csv', krows[4:], kf)
        # 覆盖 8 × 2
        cov_rows = []
        for label, m in (('main_initial', met0), ('main_updated', met1)):
            for obj in ('latent', 'future_y'):
                r = dict(m[obj]); r['scheme'] = label; r['object'] = obj
                r['unique_scheme'] = label; r['reuse_of'] = ''
                r['note'] = '主方案'
                cov_rows.append(r)
        for sc in sens:
            if sc.get('shared'):
                continue  # σ_n=0.08 与 main_updated 同参数，不重复计入唯一条目
            reuse = (abs(sc['length_scale'] - 0.2) < 1e-15 and sc['kernel'] == 'rbf'
                     and abs(sc['sigma_n'] - sig_n) < 1e-15)
            for obj in ('latent', 'future_y'):
                r = dict(sc['metrics'][obj]); r['scheme'] = sc['scheme']; r['object'] = obj
                r['unique_scheme'] = 'main_updated' if reuse else sc['scheme']
                r['reuse_of'] = 'main_updated' if reuse else ''
                r['note'] = ('与 main_updated 同参数，复用同一方案，不是独立试验'
                             if reuse else '独立参数组合')
                cov_rows.append(r)
        core.write_csv(dirpath / 'coverage.csv', cov_rows,
                       ['scheme', 'object', 'n', 'covered', 'coverage', 'mean_width', 'mae', 'rmse',
                        'unique_scheme', 'reuse_of', 'note'])
        coverage_meta = {'rows': len(cov_rows), 'unique_schemes': 7,
                         'reuse_rows': sum(1 for r in cov_rows if r['reuse_of']),
                         'note': '8 个方案标签 × 2 对象 = 16 行，其中 RBF ℓ=0.2 与 main_updated 同参数复用；'
                                 '不是 16 次独立试验'}
        # LML
        core.write_json(dirpath / 'lml.json', {'rows': lml_rows, 'selected': best[0],
                                               'rule': p['lml']['tie_rule'],
                                               'formula': p['lml']['formula']})
        core.write_csv(dirpath / 'lml.csv', lml_rows,
                       ['length_scale', 'fit', 'logdet', 'const', 'total', 'selected'])
        # 失配
        mrows = []
        for j in range(len(d['Xg'])):
            mrows.append({'id': f'D{j:03d}', 'x': repr(float(d['Xg'][j, 0])),
                          'true_f_jump': repr(float(fj[j])), 'y_new_jump': repr(float(yj[j])),
                          'mu': repr(float(prm['mu'][j])), 'var_f': repr(float(prm['var_f'][j])),
                          'var_y': repr(float(prm['var_y'][j])),
                          'lo_f': repr(float(prm['mu'][j] - z * math.sqrt(max(prm['var_f'][j], 0))) ),
                          'hi_f': repr(float(prm['mu'][j] + z * math.sqrt(max(prm['var_f'][j], 0)))),
                          'in_band_region': bool(band[j])})
        core.write_csv(dirpath / 'mismatch.csv', mrows,
                       ['id', 'x', 'true_f_jump', 'y_new_jump', 'mu', 'var_f', 'var_y', 'lo_f', 'hi_f', 'in_band_region'])
        # 外推
        erows = []
        for j in range(len(xe)):
            erows.append({'x': repr(float(xe[j, 0])), 'mu': repr(float(pre['mu'][j])),
                          'var_f': repr(float(pre['var_f'][j])),
                          'lo_f': repr(float(pre['mu'][j] - z * math.sqrt(max(pre['var_f'][j], 0)))),
                          'hi_f': repr(float(pre['mu'][j] + z * math.sqrt(max(pre['var_f'][j], 0))))})
        core.write_csv(dirpath / 'extrapolation.csv', erows, ['x', 'mu', 'var_f', 'lo_f', 'hi_f'])
        # 样本
        for name, X, S in (('samples_prior.csv', xs, sp), ('samples_posterior.csv', xs, sq)):
            rows = []
            for j in range(len(X)):
                rows.append({'x': repr(float(X[j, 0])), 'mean': repr(float(meanv[j] if name.startswith('samples_prior') else prs['mu'][j])),
                             's1': repr(float(S[j, 0])), 's2': repr(float(S[j, 1])), 's3': repr(float(S[j, 2]))})
            core.write_csv(dirpath / name, rows, ['x', 'mean', 's1', 's2', 's3'])
        # 核函数曲线（协议参数直接定义，供原生图）
        kr = np.linspace(0.0, 1.2, 121)
        krows = []
        for j, r in enumerate(kr):
            krows.append({'r': repr(float(r)),
                          'rbf_008': repr(float(0.64 * math.exp(-r ** 2 / (2 * 0.08 ** 2)))),
                          'rbf_020': repr(float(0.64 * math.exp(-r ** 2 / (2 * 0.2 ** 2)))),
                          'rbf_060': repr(float(0.64 * math.exp(-r ** 2 / (2 * 0.6 ** 2)))),
                          'matern32_020': repr(float(0.64 * (1 + math.sqrt(3) * r / 0.2) * math.exp(-math.sqrt(3) * r / 0.2)))})
        core.write_csv(dirpath / 'kernel_curves.csv', krows,
                       ['r', 'rbf_008', 'rbf_020', 'rbf_060', 'matern32_020'])
        # 敏感性均值曲线（6 个唯一方案）
        srows = []
        for sc in sens:
            if sc.get('shared'):
                continue
            f_ = core.fit_gp(X6, y6, mean=gp['mean'], sigma_f=gp['sigma_f'],
                             length_scale=sc['length_scale'], sigma_n=sc['sigma_n'], kernel=sc['kernel'])
            pr_ = core.predict(f_, d['Xg'])
            for j in range(len(d['Xg'])):
                srows.append({'scheme': sc['scheme'], 'x': repr(float(d['Xg'][j, 0])),
                              'mu': repr(float(pr_['mu'][j])),
                              'lo_f': repr(float(pr_['mu'][j] - z * math.sqrt(max(pr_['var_f'][j], 0)))),
                              'hi_f': repr(float(pr_['mu'][j] + z * math.sqrt(max(pr_['var_f'][j], 0))))})
        core.write_csv(dirpath / 'sensitivity_curves.csv', srows, ['scheme', 'x', 'mu', 'lo_f', 'hi_f'])
        # 摘要
        summary = {
            'protocol_version': p['protocol_version'],
            'conjugate': {'posterior_mean': post['mean'], 'posterior_variance': post['variance'],
                          'posterior_std': post['std'], 'ci95': list(ci),
                          'predictive_variance': pred_v, 'predictive_ci95': list(pred_ci),
                          'evidence_density_y1': evidence},
            'gp': {'jitter_initial': fit0['jitter'], 'jitter_updated': fit1['jitter'],
                   'lml_initial': fit0['lml'], 'lml_updated': fit1['lml'],
                   'lml_terms_updated': core.lml_terms(fit1),
                   'var_initial_at_new': float(p0_new['var_f'][0]),
                   'var_updated_at_new': float(p1_train['var_f'][-1]),
                   'mu_initial_at_new': float(p0_new['mu'][0]),
                   'mu_updated_at_new': float(p1_train['mu'][-1]),
                   'min_var_drop': dmin,
                   'max_var_after_update': float(pr1['var_f'].max()),
                   'tau': fit1['tau'], 'asym_max': max(fit0['asym'], fit1['asym']),
                   'clip_log': fit0['clip_log'] + fit1['clip_log']},
            'coverage': {'main_initial': met0, 'main_updated': met1, 'table_meta': coverage_meta},
            'sensitivity': [{'scheme': s['scheme'], 'kernel': s['kernel'], 'length_scale': s['length_scale'],
                             'sigma_n': s['sigma_n'], 'lml': s['lml'], **s['metrics']} for s in sens],
            'lml_selected': best[0],
            'mismatch': {'metrics': metm, 'band_region': mm['band_region'],
                         'max_var_in_band': float(prm['var_f'][band_idx].max()),
                         'mean_abs_err_in_band': float(np.mean(np.abs(prm['mu'][band_idx] - fj[band_idx]))),
                         'n_band': int(len(band_idx))},
            'extrapolation': {'max_var': float(pre['var_f'].max()), 'mean_at_min': float(pre['mu'][0]),
                              'mean_at_max': float(pre['mu'][-1])},
            'samples': {'prior_eig': ip, 'posterior_eig': iq},
            'oracle': {'at0': {'mu': float(po['mu'][0]), 'var_f': float(po['var_f'][0]),
                               'var_y': float(po['var_y'][0])},
                       'at1': {'mu': float(po['mu'][1]), 'var_f': float(po['var_f'][1]),
                               'var_y': float(po['var_y'][1])}},
            'data': {'X_initial': d['X'][:, 0].tolist(), 'y_initial': d['y'].tolist(),
                     'X_new': d['Xn'][:, 0].tolist(), 'y_new': d['yn']},
            'limits': ['单条确定函数、一次噪声实现、固定101点网格的诊断比例',
                       '逐点边际带，不是联合同时带；不是总体95%保证',
                       '超参固定/经验贝叶斯候选，不是全超参后验积分',
                       '高方差不等于可靠 OOD 识别']
        }
        core.write_json(dirpath / 'summary.json', summary)
        # 工作流
        code_files = ['run.py', 'update.py', 'sensitivity.py', 'check.py', 'make_data.py',
                      'core/lec13_core.py', 'core/lec13_data.py', 'core/plot_svg.py',
                      'core/entry_workflow.py', 'protocol.json', 'meta.json']
        wf = {
            'lecture': 13, 'protocol_version': p['protocol_version'],
            'protocol': {'path': str(proto_path), 'sha256': core.sha256(proto_path)},
            'task': {'path': meta['task_path_original'], 'sha256': meta['task_sha256'],
                     'bytes': meta['task_bytes'], 'packaged': bool(meta.get('task_book_packaged', False)),
                     'meta_path': 'code/meta.json', 'note': '发布前冻结元数据；运行不依赖外部任务书'},
            'meta': {'path': str(META), 'sha256': core.sha256(META)},
            'code': [{'path': str(HERE / c), 'sha256': core.sha256(HERE / c)}
                     for c in code_files if (HERE / c).exists()],
            'data': [{'path': str(DATA / n), 'sha256': core.sha256(DATA / n)}
                     for n in ('training_initial.csv', 'new_observation.csv', 'diagnostic_grid.csv')],
            'outputs': [{'name': f.name, 'bytes': f.stat().st_size, 'sha256': core.sha256(f)}
                        for f in sorted(dirpath.iterdir()) if f.is_file()],
            'environment': {'python': platform.python_version(), 'numpy': np.__version__,
                            'platform': platform.platform(), 'dtype': 'float64'},
            'command': ' '.join([Path(sys.executable).name, str(sys.argv[0]), '--out', str(out)]),
            'cwd': str(Path.cwd()),
            'started_at': started,
            'finished_at': datetime.datetime.now().astimezone().isoformat(),
            'elapsed_seconds': float(time.perf_counter() - t0),
            'failures': [], 'manual_modifications': [],
            'isolation': '私有暂存后一次 rename 发布；目标必须不存在'
        }
        core.write_json(dirpath / 'workflow.json', wf)

    try:
        core.publish_dir(target, build)
    except core.DataError as exc:
        core.safe_print(f'发布失败：{exc}', file=sys.stderr)
        return 2
    except OSError as exc:
        core.safe_print(f'写盘失败：{exc}', file=sys.stderr)
        return 3
    core.safe_print(f'published {target}')
    core.safe_print(f'posterior mean={post["mean"]!r} var={post["variance"]!r}')
    core.safe_print(f'coverage initial f={met0["latent"]["covered"]}/101 y={met0["future_y"]["covered"]}/101')
    core.safe_print(f'coverage updated f={met1["latent"]["covered"]}/101 y={met1["future_y"]["covered"]}/101')
    core.safe_print(f'LML selected ell={best[0]!r}')
    wf = json.loads((target / 'workflow.json').read_text(encoding='utf-8'))
    core.safe_print(f'elapsed={wf["elapsed_seconds"]:.3f}s')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
