# -*- coding: utf-8 -*-
"""第13讲独立复算：不复用作者求解路径，按定义重算并核对输出。

    python check.py --run-dir "运行/L13-01" --report "复算/L13-01.json"

覆盖：共轭两步、证据密度、GP 均值/方差（直接 solve 与 slogdet）、
未来噪声只加一次、加点方差单调与 y 无关、LML 三项、覆盖分母、
oracle 标量与 2×2 行列式、逐点输出身份/schema（表头/ID/x 映射/有限值）、
输入合法性与负例、JSON 有限性、workflow 绑定。
"""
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
import lec13_core as core  # noqa: E402
import lec13_data as data_io  # noqa: E402

PROTO = HERE / 'protocol.json'
DATA = HERE / 'data'
META = HERE / 'meta.json'
ITEMS = []


def add(name, ok, detail=''):
    ITEMS.append({'name': name, 'passed': bool(ok), 'detail': detail})


def grid_schema(tag, path, required, numeric, expected_rows=101):
    """逐点输出身份/schema：必需表头、真实行数、唯一 ID、D000—D100 与 x=j/100、有限值。

    这不是密码学防篡改；重复 ID、错 x 映射必须让报告失败，不能只比行位置/数值。
    行数/维度不符时必须在结构校验处抛 DataError 并停止：不能让后面的 NumPy
    广播/索引异常代替可读的结构失败说明。
    """
    path = Path(path)
    with path.open(encoding='utf-8', newline='') as f:
        rd = csv.DictReader(f)
        fields = list(rd.fieldnames or [])
        rows = list(rd)
    missing = [k for k in required if k not in fields]
    add(f'{tag}.header', not missing,
        f'missing={missing}' if missing else 'required columns present')
    if missing:
        raise core.DataError(f'{tag} 缺必需列：{missing}（文件 {path.name}）')
    add(f'{tag}.rows', len(rows) == expected_rows, f'rows={len(rows)}')
    if len(rows) != expected_rows:
        raise core.DataError(
            f'{tag} 行数不符：实际 {len(rows)} 行，应为 {expected_rows} 行'
            f'（文件 {path.name}）；结构校验失败，停止后续逐点对齐与方差比较')
    ids = [(r.get('id') or '').strip() for r in rows]
    add(f'{tag}.ids_unique', all(ids) and len(set(ids)) == len(ids),
        f'empty={sum(1 for i in ids if not i)} duplicate={len(ids) - len(set(ids))}')
    expected = [f'D{j:03d}' for j in range(101)]
    add(f'{tag}.id_sequence', ids == expected,
        f'first={ids[:2]} last={ids[-2:]}' if ids != expected else 'D000—D100 in order')
    bad_x = []
    for j, r in enumerate(rows):
        try:
            x = float(r['x'])
        except (KeyError, TypeError, ValueError):
            bad_x.append((j, r.get('x')))
            continue
        if abs(x - j / 100.0) > 1e-12:
            bad_x.append((j, x))
    add(f'{tag}.x_mapping', not bad_x,
        f'bad={bad_x[:5]}' if bad_x else 'x=j/100')
    bad_num = []
    for j, r in enumerate(rows):
        for k in numeric:
            try:
                v = float(r[k])
            except (KeyError, TypeError, ValueError):
                bad_num.append((j, k, r.get(k)))
                continue
            if not math.isfinite(v):
                bad_num.append((j, k, v))
    add(f'{tag}.finite', not bad_num,
        f'bad={bad_num[:5]}' if bad_num else f'{len(numeric)} numeric columns finite')


def require_aligned(tag, rows, n, path):
    """逐点文件必须与诊断网格同维，否则后续逐行对齐没有定义。

    结构失败要抛 DataError 并给出文件/行数，不能让 100 维与 101 维相减的
    NumPy 广播异常成为唯一报错。
    """
    if len(rows) != n:
        raise core.DataError(
            f'{tag} 行数 {len(rows)} 与诊断网格 {n} 不一致，无法逐点对齐'
            f'（文件 {Path(path).name}）；结构校验失败，已停止方差/覆盖比较')
    return rows


def close(a, b, tol=1e-10):
    return abs(float(a) - float(b)) <= tol * max(1.0, abs(float(b)))


def rbf(A, B, sf, ls):
    d = A[:, None, :] - B[None, :, :]
    return sf ** 2 * np.exp(-(d ** 2).sum(axis=2) / (2 * ls ** 2))


def fit_direct(X, y, sf=0.8, ls=0.2, sn=0.08, mean=0.5):
    C = rbf(X, X, sf, ls) + sn ** 2 * np.eye(len(X))
    r = y - mean
    alpha = np.linalg.solve(C, r)
    lml = -0.5 * r @ alpha - 0.5 * np.linalg.slogdet(C)[1] - 0.5 * len(y) * math.log(2 * math.pi)
    return C, alpha, lml


def predict_direct(X, y, Xs, sf=0.8, ls=0.2, sn=0.08, mean=0.5):
    C, alpha, _ = fit_direct(X, y, sf, ls, sn, mean)
    Ks = rbf(X, Xs, sf, ls)
    Kss = rbf(Xs, Xs, sf, ls)
    mu = mean + Ks.T @ alpha
    Vf = Kss - Ks.T @ np.linalg.solve(C, Ks)
    return mu, np.diag(Vf)


def main(argv=None):
    ap = argparse.ArgumentParser(add_help=True)
    ap.add_argument('--run-dir', required=True)
    ap.add_argument('--report', required=True)
    ap.add_argument('--protocol', default=str(PROTO))
    ap.add_argument('--update-dir', default='')
    ap.add_argument('--sensitivity-dir', default='')
    args = ap.parse_args(argv)
    run = Path(args.run_dir)
    proto_path = Path(args.protocol).resolve()
    protected_dirs = [HERE, DATA, run]
    if args.update_dir:
        protected_dirs.append(Path(args.update_dir))
    if args.sensitivity_dir:
        protected_dirs.append(Path(args.sensitivity_dir))
    report_path = core.require_report_path(Path(args.report), protected_dirs,
                                           [proto_path, META])
    p = core.load_protocol(proto_path)
    z = float(p['numeric']['z95'])
    gp = p['gp']
    tr = core.read_rows(DATA / 'training_initial.csv')
    nw = core.read_rows(DATA / 'new_observation.csv')
    grid = core.read_rows(DATA / 'diagnostic_grid.csv')
    X = np.array([[float(r['x'])] for r in tr])
    y = np.array([float(r['y']) for r in tr])
    Xn = np.array([[float(r['x'])] for r in nw])
    yn = float(nw[0]['y'])
    X6, y6 = np.vstack([X, Xn]), np.concatenate([y, [yn]])
    Xg = np.array([[float(r['x'])] for r in grid])
    fg = np.array([float(r['true_f']) for r in grid])
    yg = np.array([float(r['y']) for r in grid])

    conj = json.loads((run / 'conjugate.json').read_text(encoding='utf-8'))
    # 逐点输出的身份/schema：重复 ID、错 x 映射不能靠行位置/数值比较混过去
    gfields = ['id', 'x', 'true_f', 'y_new', 'mu', 'var_f', 'var_y',
               'lo_f', 'hi_f', 'lo_y', 'hi_y']
    gnum = ['x', 'true_f', 'y_new', 'mu', 'var_f', 'var_y', 'lo_f', 'hi_f', 'lo_y', 'hi_y']
    grid_schema('output.gp_initial', run / 'gp_initial.csv', gfields, gnum)
    grid_schema('output.gp_updated', run / 'gp_updated.csv', gfields, gnum)
    grid_schema('output.mismatch', run / 'mismatch.csv',
                ['id', 'x', 'true_f_jump', 'y_new_jump', 'mu', 'var_f', 'var_y',
                 'lo_f', 'hi_f', 'in_band_region'],
                ['x', 'true_f_jump', 'y_new_jump', 'mu', 'var_f', 'var_y', 'lo_f', 'hi_f'])
    grid_schema('data.diagnostic_grid', DATA / 'diagnostic_grid.csv',
                ['id', 'role', 'x', 'T_degC', 'y', 'true_f', 'noise_eps'],
                ['x', 'T_degC', 'y', 'true_f', 'noise_eps'])
    # 1—2 共轭两步（独立精度公式）
    m1 = (0.5 / 0.04 + 0.7 / 0.01) / (1 / 0.04 + 1 / 0.01)
    v1 = 1.0 / (25 + 100)
    add('conjugate.step1.mean', close(conj['steps'][1]['mean'], m1, 1e-12))
    add('conjugate.step1.var', close(conj['steps'][1]['variance'], v1, 1e-12))
    m2 = (m1 / v1 + 0.55 / 0.01) / (1 / v1 + 1 / 0.01)
    v2 = 1.0 / (1 / v1 + 1 / 0.01)
    add('conjugate.step2.mean', close(conj['posterior']['mean'], m2, 1e-12))
    add('conjugate.step2.var', close(conj['posterior']['variance'], v2, 1e-12))
    add('conjugate.precision', conj['steps'][2]['precision'] == 225.0)
    # 3—5 区间与预测
    add('conjugate.ci', close(conj['posterior']['ci95'][0], m2 - z * math.sqrt(v2), 1e-12)
        and close(conj['posterior']['ci95'][1], m2 + z * math.sqrt(v2), 1e-12))
    add('conjugate.predictive_var', close(conj['predictive_y_new']['variance'], v2 + 0.01, 1e-12))
    add('conjugate.predictive_ci', close(conj['predictive_y_new']['ci95'][0],
                                         m2 - z * math.sqrt(v2 + 0.01), 1e-12))
    # 6—7 证据密度与非点概率说明
    ev = math.exp(-0.5 * (0.7 - 0.5) ** 2 / 0.05) / math.sqrt(2 * math.pi * 0.05)
    add('conjugate.evidence_density', close(conj['evidence']['p_y1'], ev, 1e-12))
    post_tab = np.array(conj['discrete_table']['posterior'])
    add('conjugate.discrete_normalizer',
        close(post_tab.sum() * conj['discrete_table']['step'], 1.0, 1e-12))
    # 8—12 GP 初值（直接 solve）
    gi = require_aligned('output.gp_initial', core.read_rows(run / 'gp_initial.csv'),
                         len(Xg), run / 'gp_initial.csv')
    add('gp_initial.rows', len(gi) == 101, str(len(gi)))
    mu_d, vf_d = predict_direct(X, y, Xg)
    ok = all(close(float(r['mu']), mu_d[j], 1e-10) for j, r in enumerate(gi))
    add('gp_initial.mean_direct', ok)
    ok = all(close(float(r['var_f']), vf_d[j], 1e-10) for j, r in enumerate(gi))
    add('gp_initial.var_direct', ok)
    add('gp_initial.future_noise_once',
        all(close(float(r['var_y']) - float(r['var_f']), gp['sigma_n'] ** 2, 1e-12) for r in gi))
    add('gp_initial.bands',
        all(close(float(r['lo_f']), float(r['mu']) - z * math.sqrt(float(r['var_f'])), 1e-12)
            and close(float(r['hi_y']), float(r['mu']) + z * math.sqrt(float(r['var_y'])), 1e-12)
            for r in gi))
    # 13—18 GP 更新
    gu = require_aligned('output.gp_updated', core.read_rows(run / 'gp_updated.csv'),
                         len(Xg), run / 'gp_updated.csv')
    add('gp_updated.rows', len(gu) == 101)
    mu_u, vf_u = predict_direct(X6, y6, Xg)
    add('gp_updated.mean_direct', all(close(float(r['mu']), mu_u[j], 1e-10) for j, r in enumerate(gu)))
    add('gp_updated.var_direct', all(close(float(r['var_f']), vf_u[j], 1e-10) for j, r in enumerate(gu)))
    add('gp_updated.future_noise_once',
        all(close(float(r['var_y']) - float(r['var_f']), gp['sigma_n'] ** 2, 1e-12) for r in gu))
    dv = np.array([float(r['var_f']) for r in gi]) - np.array([float(r['var_f']) for r in gu])
    add('gp_update.variance_nonincrease', dv.min() >= -1e-12, f'min={dv.min():.3e}')
    # V_before 与 V_after 各自 PSD，以及真正要证的 V_before−V_after PSD；
    # 旧检查只算 V_after 本身却命名为 psd_drop，本轮拆成三条显式事实。
    Kgg = rbf(Xg, Xg, gp['sigma_f'], gp['length_scale'])
    V_before = Kgg - rbf(Xg, X, gp['sigma_f'], gp['length_scale']) @ np.linalg.solve(
        rbf(X, X, gp['sigma_f'], gp['length_scale']) + gp['sigma_n'] ** 2 * np.eye(5),
        rbf(X, Xg, gp['sigma_f'], gp['length_scale']))
    V_after = Kgg - rbf(Xg, X6, gp['sigma_f'], gp['length_scale']) @ np.linalg.solve(
        rbf(X6, X6, gp['sigma_f'], gp['length_scale']) + gp['sigma_n'] ** 2 * np.eye(6),
        rbf(X6, Xg, gp['sigma_f'], gp['length_scale']))
    add('gp_update.psd_before', np.linalg.eigvalsh(V_before).min() >= -1e-9,
        f'min={np.linalg.eigvalsh(V_before).min():.3e}')
    add('gp_update.psd_after', np.linalg.eigvalsh(V_after).min() >= -1e-9,
        f'min={np.linalg.eigvalsh(V_after).min():.3e}')
    add('gp_update.psd_drop', np.linalg.eigvalsh(V_before - V_after).min() >= -1e-9,
        f'min={np.linalg.eigvalsh(V_before - V_after).min():.3e}')
    mu_y, vf_y = predict_direct(X6, y6 + 0.3, Xg)
    add('gp_update.variance_independent_of_y', np.allclose(vf_y, vf_u, atol=1e-12))
    # 19—21 LML
    lmlp = json.loads((run / 'lml.json').read_text(encoding='utf-8'))
    _, _, tot = fit_direct(X6, y6, 0.8, 0.2, 0.08)
    row = [r for r in lmlp['rows'] if abs(r['length_scale'] - 0.2) < 1e-15][0]
    add('lml.total_matches_slogdet', close(row['total'], tot, 1e-10))
    add('lml.three_candidates', len(lmlp['rows']) == 3)
    best = max(lmlp['rows'], key=lambda r: (r['total'], -p['lml']['candidates'].index(r['length_scale'])))
    add('lml.selection_argmax', abs(best['length_scale'] - lmlp['selected']) < 1e-15,
        f"best={best['length_scale']}")
    # 22—24 覆盖
    cov = core.read_rows(run / 'coverage.csv')
    add('coverage.rows', len(cov) == 16, str(len(cov)))
    add('coverage.denominator', all(int(r['n']) == 101 for r in cov))
    add('coverage.unique_schemes', len({r['unique_scheme'] for r in cov}) == 7)
    add('coverage.reuse_marked', sum(1 for r in cov if r['reuse_of']) == 2,
        'RBF ℓ=0.2 两对象复用 main_updated')
    # 逐行独立重算：从对象与方案重建
    def recount(scheme, obj):
        if scheme == 'main_initial':
            mu, vf = predict_direct(X, y, Xg)
            vv = vf + gp['sigma_n'] ** 2
            truth = fg if obj == 'latent' else yg
            band = np.sqrt(vf if obj == 'latent' else vv)
        elif scheme == 'main_updated':
            mu, vf = mu_u, vf_u
            vv = vf + gp['sigma_n'] ** 2
            truth = fg if obj == 'latent' else yg
            band = np.sqrt(vf if obj == 'latent' else vv)
        else:
            return None
        lo, hi = mu - z * band, mu + z * band
        return int(((truth >= lo) & (truth <= hi)).sum())
    ok = True
    for r in cov:
        if r['scheme'] in ('main_initial', 'main_updated'):
            ok &= int(r['covered']) == recount(r['scheme'], r['object'])
    add('coverage.main_counts', ok)
    # 25—27 敏感性
    kc = core.read_rows(run / 'kernel_comparison.csv')
    nc = core.read_rows(run / 'noise_comparison.csv')
    add('sensitivity.kernel_rows', len(kc) == 4, str(len(kc)))
    add('sensitivity.noise_rows', len(nc) == 3, str(len(nc)))
    add('sensitivity.all_reported', all(int(r['covered_f']) >= 0 for r in kc + nc))
    # 28—30 失配与外推
    mm = core.read_rows(run / 'mismatch.csv')
    add('mismatch.rows', len(mm) == 101)
    add('mismatch.band_region', sum(1 for r in mm if r['in_band_region'] == 'True') == 21)
    ex = core.read_rows(run / 'extrapolation.csv')
    add('extrapolation.rows', len(ex) == 101)
    add('extrapolation.finite', all(math.isfinite(float(r['mu'])) and math.isfinite(float(r['var_f'])) for r in ex))
    # 31—33 样本
    sp = core.read_rows(run / 'samples_prior.csv')
    sq = core.read_rows(run / 'samples_posterior.csv')
    add('samples.rows', len(sp) == 51 and len(sq) == 51)
    xs = np.array([[float(r['x'])] for r in sp])
    Kp = rbf(xs, xs, gp['sigma_f'], gp['length_scale'])
    vals, vecs = np.linalg.eigh(Kp)
    vals = np.where(vals < 0, 0, vals)
    A = vecs * np.sqrt(vals)
    zs = np.random.default_rng(20261301).standard_normal((51, 3))
    S = 0.5 + A @ zs
    add('samples.prior_reproducible',
        np.allclose(S, np.array([[float(r['s1']), float(r['s2']), float(r['s3'])] for r in sp]), atol=1e-12))
    eig_post = np.linalg.eigvalsh(rbf(xs, xs, gp['sigma_f'], gp['length_scale'])
                                  - rbf(xs, X6, gp['sigma_f'], gp['length_scale']) @ np.linalg.solve(
        rbf(X6, X6, gp['sigma_f'], gp['length_scale']) + gp['sigma_n'] ** 2 * np.eye(6),
        rbf(X6, xs, gp['sigma_f'], gp['length_scale'])))
    add('samples.posterior_cov_psd', eig_post.min() >= -1e-9)
    # 34—37 oracle
    mu0, vf0 = predict_direct(np.array([[0.0]]), np.array([1.0]), np.array([[0.0]]), 1.0, 1.0, 0.5, 0.0)
    add('oracle.at0_mean', close(mu0[0], 0.8, 1e-12))
    add('oracle.at0_var', close(vf0[0], 0.2, 1e-12))
    add('oracle.at0_future', close(vf0[0] + 0.25, 0.45, 1e-12))
    # 2×2 行列式
    r = math.exp(-0.5)
    C = np.array([[1.25, r], [r, 1.25]])
    det = 1.25 ** 2 - r ** 2
    Cinv = np.array([[1.25, -r], [-r, 1.25]]) / det
    alpha = Cinv @ np.array([1.0, -1.0])
    mu2 = np.array([1.0, r]) @ alpha
    mu2_expected = (1.25 + r - 1.25 * r - r ** 2) / det
    add('oracle.two_point_det', close(mu2, mu2_expected, 1e-12))
    m2b, v2b = predict_direct(np.array([[0.0], [1.0]]), np.array([1.0, -1.0]),
                              np.array([[0.0]]), 1.0, 1.0, 0.5, 0.0)
    add('oracle.two_point_solve_agrees', close(m2b[0], mu2, 1e-12))
    # 38—45 负例与校验
    def raises(fn):
        try:
            fn()
        except Exception:
            return True
        return False

    def raises_data(fn):
        """只认 DataError：OverflowError/TypeError 等非受控崩溃不算通过。"""
        try:
            fn()
        except core.DataError:
            return True
        except Exception:
            return False
        return False
    add('invalid.zero_noise_duplicate',
        raises(lambda: core.fit_gp([[0.0], [0.0]], [1.0, 2.0], sigma_n=0.0)))
    add('valid.zero_noise_distinct',
        core.fit_gp([[0.0], [0.1]], [1.0, 2.0], sigma_n=0.0)['jitter'] >= 0)
    dup = core.fit_gp([[0.0], [0.0], [0.5]], [1.0, 1.2, 2.0], sigma_n=0.08)
    add('valid.positive_noise_duplicate', dup['C'].shape == (3, 3))
    add('invalid.bool_sigma_f', raises(lambda: core.fit_gp([[0.0]], [1.0], sigma_f=True)))
    add('invalid.string_length_scale', raises(lambda: core.fit_gp([[0.0]], [1.0], length_scale='0.2')))
    add('invalid.nan', raises(lambda: core.fit_gp([[float('nan')]], [1.0])))
    add('invalid.dim', raises(lambda: core.fit_gp([0.0, 1.0], [1.0, 2.0])))
    add('invalid.y_length', raises(lambda: core.fit_gp([[0.0], [1.0]], [1.0])))
    add('invalid.kernel', raises(lambda: core.fit_gp([[0.0]], [1.0], kernel='poly')))
    add('invalid.duplicate_id', raises(lambda: core.check_ids(['A', 'A'], 2)))
    add('invalid.role', raises(lambda: core.check_ids(['A'], 1, ['test_split'])))
    add('invalid.zero_noise_duplicate_2d',
        raises(lambda: core.fit_gp([[0.0, 1.0], [0.0, 1.0]], [1.0, -1.0], sigma_n=0.0)))
    add('invalid.tau_nan', raises(lambda: core.fit_gp([[0.0]], [1.0], tau=float('nan'))))
    add('invalid.tau_string', raises_data(lambda: core.fit_gp([[0.0]], [1.0], tau='1e-10')))
    add('invalid.jitter_large', raises(lambda: core.fit_gp([[0.0]], [1.0], jitter_scales=(1e9,))))
    add('invalid.jitter_string',
        raises_data(lambda: core.fit_gp([[0.0]], [1.0], jitter_scales=('1e-12',))))
    add('invalid.overflow_sigma_f',
        raises_data(lambda: core.fit_gp([[0.0]], [1.0], sigma_f=1e308)))
    add('invalid.overflow_length_scale',
        raises_data(lambda: core.fit_gp([[0.0]], [1.0], length_scale=1e308)))
    add('invalid.overflow_sigma_n',
        raises_data(lambda: core.fit_gp([[0.0]], [1.0], sigma_n=1e308)))
    add('invalid.overflow_y', raises(lambda: core.fit_gp([[0.0]], [1e308])))
    add('invalid.overflow_x', raises(lambda: core.fit_gp([[1e308], [-1e308]], [1.0, 2.0])))
    add('invalid.coverage_empty', raises(lambda: core.coverage_row('x', [], [], [], [])))
    add('invalid.coverage_inf',
        raises(lambda: core.coverage_row('x', [0.0], [0.0], [float('inf')], [0.0])))
    add('invalid.coverage_reverse', raises(lambda: core.coverage_row('x', [0.0], [1.0], [0.0], [0.0])))
    add('invalid.coverage_2d',
        raises(lambda: core.coverage_row('x', [[0.0]], [[0.0]], [[0.0]], [[0.0]])))
    # 46—49 输出与绑定
    for name in ('conjugate.json', 'summary.json', 'lml.json', 'workflow.json'):
        txt = (run / name).read_text(encoding='utf-8')
        add(f'json.finite.{name}', 'NaN' not in txt and 'Infinity' not in txt)
    import csv as _csv
    import shutil as _shutil
    import tempfile

    def tampered(change):
        with tempfile.TemporaryDirectory() as td:
            for n in ('training_initial.csv', 'new_observation.csv', 'diagnostic_grid.csv'):
                _shutil.copy2(DATA / n, Path(td) / n)
            change(Path(td))
            try:
                data_io.load_all(Path(td), p)
            except core.DataError:
                return True
            return False

    def set_role(td):
        f = td / 'training_initial.csv'
        rows = list(_csv.DictReader(f.open(encoding='utf-8')))
        for r in rows:
            r['role'] = 'diagnostic_grid'
        with f.open('w', encoding='utf-8', newline='') as fh:
            w = _csv.DictWriter(fh, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)

    def dup_id(td):
        f = td / 'training_initial.csv'
        rows = list(_csv.DictReader(f.open(encoding='utf-8')))
        rows[1]['id'] = rows[0]['id']
        with f.open('w', encoding='utf-8', newline='') as fh:
            w = _csv.DictWriter(fh, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)

    def drop_col(td):
        f = td / 'new_observation.csv'
        rows = list(_csv.DictReader(f.open(encoding='utf-8')))
        fields = [k for k in rows[0] if k != 'noise_eps']
        with f.open('w', encoding='utf-8', newline='') as fh:
            w = _csv.DictWriter(fh, fieldnames=fields, extrasaction='ignore'); w.writeheader(); w.writerows(rows)

    def drop_row(td):
        f = td / 'diagnostic_grid.csv'
        rows = list(_csv.DictReader(f.open(encoding='utf-8')))[:-1]
        with f.open('w', encoding='utf-8', newline='') as fh:
            w = _csv.DictWriter(fh, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)

    def dup_header(td):
        f = td / 'training_initial.csv'
        rows = list(_csv.reader(f.open(encoding='utf-8')))
        idx = rows[0].index('x')
        with f.open('w', encoding='utf-8', newline='') as fh:
            w = _csv.writer(fh)
            w.writerow(rows[0] + ['x'])
            for r in rows[1:]:
                w.writerow(r + [r[idx]])

    def bad_number(td):
        f = td / 'training_initial.csv'
        rows = list(_csv.reader(f.open(encoding='utf-8')))
        idx = rows[0].index('y')
        rows[1][idx] = 'not-a-number'
        with f.open('w', encoding='utf-8', newline='') as fh:
            _csv.writer(fh).writerows(rows)

    add('loader.reject_role_mix', tampered(set_role))
    add('loader.reject_duplicate_id', tampered(dup_id))
    add('loader.reject_missing_column', tampered(drop_col))
    add('loader.reject_row_count', tampered(drop_row))
    add('loader.reject_duplicate_header', tampered(dup_header))
    add('loader.reject_non_numeric', tampered(bad_number))
    wf = json.loads((run / 'workflow.json').read_text(encoding='utf-8'))
    add('workflow.task_sha', wf['task']['sha256'] in
        (None, '60c0ee296720a1f143f79d135dc38704d0f6e64a48700f35cf50b0ad5eac5d71'),
        '学生包未附任务书时记为 not packaged')
    add('workflow.protocol_sha', wf['protocol']['sha256'] == core.sha256(Path(args.protocol)))
    add('workflow.output_sha', all(core.sha256(run / o['name']) == o['sha256'] for o in wf['outputs']))
    add('workflow.data_sha', all(core.sha256(Path(o['path'])) == o['sha256'] for o in wf['data']))
    summ = json.loads((run / 'summary.json').read_text(encoding='utf-8'))
    add('summary.jitter_zero', summ['gp']['jitter_initial'] == 0.0 and summ['gp']['jitter_updated'] == 0.0)
    add('summary.future_noise_separated',
        close(summ['gp']['lml_terms_updated']['total'], summ['gp']['lml_updated'], 1e-12))
    add('summary.no_manual_modifications', wf['manual_modifications'] == [] and wf['failures'] == [])

    if args.update_dir:
        ud = Path(args.update_dir)
        up = core.read_rows(ud / 'gp_updated.csv')
        add('update.rows', len(up) == 101)
        add('update.svg', (ud / 'update_plot.svg').exists() and
            '加入 O06' in (ud / 'update_plot.svg').read_text(encoding='utf-8'))
        uw = json.loads((ud / 'workflow.json').read_text(encoding='utf-8'))
        add('update.workflow_bind',
            all(core.sha256(ud / o['name']) == o['sha256'] for o in uw['outputs'])
            and uw['protocol']['sha256'] == core.sha256(Path(args.protocol)))
    if args.sensitivity_dir:
        sd = Path(args.sensitivity_dir)
        sr = core.read_rows(sd / 'sensitivity.csv')
        add('sensitivity.rows', len(sr) == 7)
        add('sensitivity.unique', len({r['unique_scheme'] for r in sr}) == 6
            and sum(1 for r in sr if r['reuse_of']) == 1)
        add('sensitivity.svg', (sd / 'sensitivity_kernel.svg').exists()
            and (sd / 'sensitivity_noise.svg').exists())
        sw = json.loads((sd / 'workflow.json').read_text(encoding='utf-8'))
        add('sensitivity.workflow_bind',
            all(core.sha256(sd / o['name']) == o['sha256'] for o in sw['outputs']))
    passed = sum(1 for i in ITEMS if i['passed'])
    report = {'run_dir': str(run), 'protocol': str(args.protocol),
              'protocol_sha256': core.sha256(Path(args.protocol)),
              'checks_passed': passed, 'checks_total': len(ITEMS), 'items': ITEMS}
    text = json.dumps(core.jsonable(report), ensure_ascii=False, indent=1, allow_nan=False)
    core.publish_file(report_path, text)
    core.safe_print(f'{passed}/{len(ITEMS)} checks passed')
    for i in ITEMS:
        if not i['passed']:
            core.safe_print('FAIL', i['name'], i['detail'])
    return 0 if passed == len(ITEMS) else 1


if __name__ == '__main__':
    try:
        code = main()
    except core.DataError as exc:
        core.safe_print(f'数据或报告错误：{exc}', file=sys.stderr)
        code = 2
    except (json.JSONDecodeError, KeyError, TypeError, IndexError) as exc:
        core.safe_print(f'文件结构错误：{type(exc).__name__}: {exc}', file=sys.stderr)
        code = 2
    except OSError as exc:
        core.safe_print(f'写盘失败：{exc}', file=sys.stderr)
        code = 3
    raise SystemExit(code)
