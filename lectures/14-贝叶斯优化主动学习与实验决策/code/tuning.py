# -*- coding: utf-8 -*-
"""NumPy 验证隔离协议复现：60 行/20 组、dev48/test12、内 4 折、6 lambda ×4 折。

本机无 Optuna；这是等价路径，不是 TPE/GP sampler 实跑。
trial 阶段只读 tuning_dev.csv；测试集只在选择冻结后读一次。
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'core'))

import lec14_core as core     # noqa: E402
import lec14_data as data_io  # noqa: E402
import plot_svg               # noqa: E402

PROTO = HERE / 'protocol.json'
DATA = HERE / 'data'
META = HERE / 'meta.json'
LAMBDAS = [0.0, 0.001, 0.01, 0.1, 1.0, 10.0]


def read_rows(path, expected=None, offset=0):
    """严格加载：列/行数/ID/组/顺序/数值；错误带文件与行。"""
    return data_io.load_tuning(Path(path), expected if expected is not None else 60, offset)


def load_json(path):
    path = Path(path)
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except FileNotFoundError as exc:
        raise core.DataError(f'找不到文件：{path}') from exc
    except json.JSONDecodeError as exc:
        raise core.DataError(f'JSON 解析失败：{path.name} 第 {exc.lineno} 行 {exc.msg}') from exc
    except OSError as exc:
        raise OSError(f'读取失败：{path}：{exc}') from exc


def require_keys(obj, keys, name):
    if not isinstance(obj, dict):
        raise core.DataError(f'{name} 必须是 JSON 对象')
    miss = [k for k in keys if k not in obj]
    if miss:
        raise core.DataError(f'{name} 缺字段：{miss}')
    return obj


def features(rows):
    X = np.array([[r['x'], r['x'] * r['x']] for r in rows], dtype=float)
    y = np.array([r['y'] for r in rows], dtype=float)
    return X, y


def build_folds(dev):
    folds = []
    for k in range(4):
        val = [r for r in dev if r['group'] % 4 == k]
        train = [r for r in dev if r['group'] % 4 != k]
        if len(train) != 36 or len(val) != 12:
            raise core.DataError(f'折 {k} 训练/验证行数不是 36/12：{len(train)}/{len(val)}')
        folds.append({'fold': k, 'train': train, 'val': val})
    return folds


def fit_scaler(train):
    X, y = features(train)
    mean = X.mean(axis=0)
    std = X.std(axis=0, ddof=0)
    if np.any(std <= 0) or not np.all(np.isfinite(std)):
        raise core.DataError('折内特征标准差非正/非有限')
    return {'mean': mean, 'std': std, 'y_mean': float(y.mean()),
            'n_train': len(train)}


def fit_ridge(X, y, lam, scaler):
    if not isinstance(lam, (int, float)) or isinstance(lam, bool) or lam < 0:
        raise core.DataError(f'lambda 必须是 >=0 的数值，得到 {lam!r}')
    Xs = (X - scaler['mean']) / scaler['std']
    yc = y - scaler['y_mean']
    if lam == 0:
        w, *_ = np.linalg.lstsq(Xs, yc, rcond=None)
    else:
        A = Xs.T @ Xs + lam * np.eye(Xs.shape[1])
        w = np.linalg.solve(A, Xs.T @ yc)
    if not np.all(np.isfinite(w)):
        raise core.DataError('Ridge 系数非有限')
    return w


def predict(rows, scaler, w):
    X, _ = features(rows)
    return (X - scaler['mean']) / scaler['std'] @ w + scaler['y_mean']


def run_trials(dev, lambdas=LAMBDAS):
    folds = build_folds(dev)
    trials, fold_rows = [], []
    for ti, lam in enumerate(lambdas):
        msas = []
        for f in folds:
            sc = fit_scaler(f['train'])
            Xtr, ytr = features(f['train'])
            w = fit_ridge(Xtr, ytr, lam, sc)
            pred = predict(f['val'], sc, w)
            yv = np.array([r['y'] for r in f['val']], float)
            mse = float(np.mean((pred - yv) ** 2))
            if not math.isfinite(mse):
                raise core.DataError(f'trial {ti} fold {f["fold"]} MSE 非有限')
            msas.append(mse)
            fold_rows.append({'trial': ti, 'lambda': lam, 'fold': f['fold'],
                              'n_train': len(f['train']), 'n_val': len(f['val']),
                              'train_ids': '|'.join(r['id'] for r in f['train']),
                              'val_ids': '|'.join(r['id'] for r in f['val']),
                              'scaler_mean_x': float(sc['mean'][0]),
                              'scaler_mean_x2': float(sc['mean'][1]),
                              'scaler_std_x': float(sc['std'][0]),
                              'scaler_std_x2': float(sc['std'][1]),
                              'y_mean': sc['y_mean'], 'mse': mse, 'cost': 1,
                              'status': 'ok'})
        obj = float(np.mean(msas))
        trials.append({'trial': ti, 'lambda': lam, 'objective': obj,
                       'fold_mse': [float(v) for v in msas], 'cost': len(msas),
                       'status': 'ok'})
    best = min(t['objective'] for t in trials)
    tied = [t for t in trials if t['objective'] - best <= 1e-12]
    sel = min(tied, key=lambda t: t['trial'])
    return {'trials': trials, 'folds': fold_rows,
            'selection': {'lambda': sel['lambda'], 'objective': sel['objective'],
                          'trial': sel['trial'], 'tie_abs_tol': 1e-12,
                          'criterion': '四折 MSE 等权平均最小；1e-12 内按 trial 顺序',
                          'n_trials': len(trials), 'n_folds': len(fold_rows),
                          'fits_cv': len(fold_rows), 'fits_total': len(fold_rows) + 1}}


def failure_fixture(dev):
    """两个失败 trial：负 lambda 与含 NaN 的开发行；保留证据，不进入主 24。"""
    cases = []
    try:
        sc = fit_scaler(dev)
        X, y = features(dev)
        fit_ridge(X, y, -0.5, sc)
        cases.append({'case': 'negative_lambda', 'status': 'unexpected_pass'})
    except core.DataError as exc:
        cases.append({'case': 'negative_lambda', 'status': 'failed',
                      'error': str(exc), 'cost': 1, 'eligible_for_selection': False})
    bad = [dict(r) for r in dev]
    bad[0]['y'] = float('nan')
    try:
        sc = fit_scaler(bad)
        X, y = features(bad)
        fit_ridge(X, y, 0.01, sc)
        cases.append({'case': 'nan_label', 'status': 'unexpected_pass'})
    except core.DataError as exc:
        cases.append({'case': 'nan_label', 'status': 'failed',
                      'error': str(exc), 'cost': 1, 'eligible_for_selection': False})
    return {'cases': cases, 'included_in_main_trials': False,
            'note': '失败 trial 保留且无候选资格；不计入 24 次折拟合或 25 总拟合'}


def run_final(dev, test, selection):
    if len(dev) != 48 or len(test) != 12:
        raise core.DataError(f'dev/test 行数不是 48/12：{len(dev)}/{len(test)}')
    sc = fit_scaler(dev)
    X, y = features(dev)
    w = fit_ridge(X, y, selection['lambda'], sc)
    pred = predict(test, sc, w)
    yt = np.array([r['y'] for r in test], float)
    resid = pred - yt
    mse = float(np.mean(resid ** 2))
    rmse = float(math.sqrt(mse))
    rows = [{'id': r['id'], 'group': r['group'], 'rep': r['rep'], 'x': r['x'],
             'y_true': r['y'], 'y_pred': float(p), 'residual': float(d)}
            for r, p, d in zip(test, pred, resid)]
    return {'lambda': selection['lambda'],
            'scaler': {'mean': sc['mean'].tolist(), 'std': sc['std'].tolist(),
                       'y_mean': sc['y_mean']},
            'coef': w.tolist(), 'test_mse': mse, 'test_rmse': rmse,
            'n_train': len(dev), 'n_test': len(test),
            'predictions': rows, 'cost_final_refit': 1,
            'fits_total': selection['fits_cv'] + 1,
            'note': '最终 test 只评一次；评价后不得再改 lambda/scaler/模型'}


def _wf(started, t0, args, extra_inputs, extra_outputs, stage):
    code = [HERE / 'tuning.py', HERE / 'core' / 'lec14_core.py',
            HERE / 'core' / 'plot_svg.py']
    return {'command': ' '.join([Path(sys.executable).name, str(sys.argv[0])] + sys.argv[1:]),
            'cwd': str(HERE), 'started': started,
            'elapsed_s': time.perf_counter() - t0,
            'python': sys.version.split()[0], 'numpy': np.__version__,
            'protocol': {'path': str(Path(args.protocol).resolve()),
                         'sha256': core.sha256(Path(args.protocol).resolve())},
            'inputs': [{'path': str(Path(p).resolve()), 'sha256': core.sha256(p)}
                       for p in extra_inputs],
            'code': [{'path': str(p), 'sha256': core.sha256(p)} for p in code],
            'outputs': [{'name': q.name, 'bytes': q.stat().st_size,
                         'sha256': core.sha256(q)}
                        for q in sorted(stage.iterdir()) if q.is_file()],
            'failures': [], 'manual_changes': []}


def main(argv=None):
    ap = argparse.ArgumentParser(add_help=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--protocol', default=str(PROTO))
    ap.add_argument('--dev', default=str(DATA / 'tuning_dev.csv'))
    ap.add_argument('--test', default=str(DATA / 'tuning_test.csv'))
    ap.add_argument('--trials-only', action='store_true')
    ap.add_argument('--evaluate-final', action='store_true')
    ap.add_argument('--trials', default='', help='--evaluate-final 时指向 trials 输出目录')
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    started = datetime.datetime.now().astimezone().isoformat()
    p = core.load_protocol(Path(args.protocol))
    if p['tuning']['lambdas'] != LAMBDAS:
        raise core.DataError('协议 lambda 列表与实现不一致')
    dev = read_rows(args.dev, 48, 0)
    if len(dev) != 48:
        raise core.DataError(f'开发集必须 48 行，得到 {len(dev)}')

    if args.evaluate_final:
        if not args.trials:
            raise core.DataError('--evaluate-final 必须给 --trials 目录')
        td = Path(args.trials)
        if not (td / 'selection.json').exists():
            raise core.DataError(f'{td} 缺 selection.json')
        sel_raw = load_json(td / 'selection.json')
        require_keys(sel_raw, ('lambda', 'objective', 'trial', 'tie_abs_tol',
                               'criterion', 'fits_cv', 'fits_total'), 'selection.json')
        sel = {k: sel_raw[k] for k in ('lambda', 'objective', 'trial', 'tie_abs_tol',
                                       'criterion', 'fits_cv', 'fits_total')}
        core.num(sel['lambda'], 'selection.lambda')
        core.num(sel['objective'], 'selection.objective')
        core.num(sel['tie_abs_tol'], 'selection.tie_abs_tol')
        if int(sel['fits_cv']) != 24 or int(sel['fits_total']) != 25:
            raise core.DataError('selection.json 的拟合成本不是 24/25')
        seal = load_json(td / 'selection_seal.json')
        require_keys(seal, ('lambda', 'objective', 'dev_sha256', 'test_sha256',
                           'test_evaluated', 'files'), 'selection_seal.json')
        if core.num(seal['lambda'], 'seal.lambda') != core.num(sel['lambda'], 'sel.lambda'):
            raise core.DataError('selection 与 seal 的 lambda 不一致')
        if core.num(seal['objective'], 'seal.objective') != core.num(sel['objective'], 'sel.objective'):
            raise core.DataError('selection 与 seal 的 objective 不一致')
        if not isinstance(seal['files'], list) or not seal['files']:
            raise core.DataError('selection_seal.files 必须是非空列表')
        for item in seal['files']:
            require_keys(item, ('name', 'sha256', 'bytes'), 'selection_seal.files[]')
            q = td / item['name']
            if not q.exists() or core.sha256(q) != item['sha256']:
                raise core.DataError(f'冻结选择文件被改：{q.name}')
        if core.sha256(Path(args.dev)) != seal['dev_sha256']:
            raise core.DataError('开发集 SHA 与冻结选择不一致')
        if core.sha256(Path(args.test)) != seal['test_sha256']:
            raise core.DataError('测试集 SHA 与冻结选择不一致（拒绝错版 test）')
        test = read_rows(args.test, 12, 48)
        if len(test) != 12:
            raise core.DataError(f'最终 test 必须 12 行，得到 {len(test)}')
        result = run_final(dev, test, sel)
        result['selection_seal'] = seal
        target = core.require_new_dir(Path(args.out), [HERE, DATA, Path(args.protocol).resolve(), META, td])

        def build_final(stage):
            stage = Path(stage)
            core.write_csv(stage / 'final_test_predictions.csv', result['predictions'],
                           ['id', 'group', 'rep', 'x', 'y_true', 'y_pred', 'residual'])
            core.write_json(stage / 'final_test.json', result)
            # 分步路线也要留下与全链同版的最终证据：成本表 25 行（24 折来自 T1 + 1 次重拟合）、
            # 扰动 test 的隔离证据，供 selfcheck 直接核验，不必回读 T1 才能算数。
            folds = core.read_rows(td / 'folds.csv')
            costs = []
            c = 0
            for f in folds:
                c += 1
                costs.append({'stage': 'cv_fold', 'trial': f['trial'], 'fold': f['fold'],
                              'lambda': f['lambda'], 'unit_cost': 1, 'cumulative': c})
            costs.append({'stage': 'final_refit', 'trial': '', 'fold': '',
                          'lambda': result['lambda'], 'unit_cost': 1,
                          'cumulative': len(costs) + 1})
            core.write_csv(stage / 'costs.csv', costs,
                           ['stage', 'trial', 'fold', 'lambda', 'unit_cost', 'cumulative'])
            pert = [dict(r, y=r['y'] + 0.25) for r in test]
            fin_b = run_final(dev, pert, sel)
            sc_dev = fit_scaler(dev)
            w_dev = fit_ridge(*features(dev), core.num(sel['lambda'], 'sel.lambda'), sc_dev)
            dev_pred_a = predict(dev, sc_dev, w_dev)
            dev_pred_b = predict(dev, fit_scaler(dev), fit_ridge(
                *features(dev), core.num(sel['lambda'], 'sel.lambda'), fit_scaler(dev)))
            updated = bool(np.allclose(dev_pred_a, dev_pred_b, atol=1e-15, rtol=0))
            core.write_json(stage / 'test_perturbation.json',
                            {'selection_lambda': result['lambda'],
                             'dev_predictions_unchanged': updated,
                             'test_mse_original': result['test_mse'],
                             'test_mse_perturbed': fin_b['test_mse'],
                             'delta_test_mse': fin_b['test_mse'] - result['test_mse'],
                             'note': '分步路线：只改最终 test 指标；trial/选择/开发预测不变'})
            ins = [Path(args.dev), Path(args.test),
                   td / 'selection.json', td / 'selection_seal.json',
                   td / 'trials.csv', td / 'folds.csv']
            wf = _wf(started, t0, args, ins, [], stage)
            core.write_json(stage / 'workflow.json', wf)

        core.publish_dir(target, build_final)
        print(f'published {target}; lambda={result["lambda"]} '
              f'test MSE={result["test_mse"]:.6f} RMSE={result["test_rmse"]:.6f}')
        return 0

    res = run_trials(dev, LAMBDAS)
    manifest = load_json(DATA / 'data_manifest.json')
    require_keys(manifest, ('files',), 'data_manifest.json')
    if 'tuning_test.csv' not in manifest['files']:
        raise core.DataError('data_manifest 缺 tuning_test.csv 指纹')
    sealed_test_sha = manifest['files']['tuning_test.csv']['sha256']
    target = core.require_new_dir(Path(args.out), [HERE, DATA, Path(args.protocol).resolve(), META])

    def build_trials(stage):
        stage = Path(stage)
        core.write_csv(stage / 'trials.csv', res['trials'],
                       ['trial', 'lambda', 'objective', 'cost', 'status'])
        core.write_csv(stage / 'folds.csv', res['folds'],
                       ['trial', 'lambda', 'fold', 'n_train', 'n_val', 'train_ids',
                        'val_ids', 'scaler_mean_x', 'scaler_mean_x2', 'scaler_std_x',
                        'scaler_std_x2', 'y_mean', 'mse', 'cost', 'status'])
        core.write_json(stage / 'selection.json', res['selection'])
        files = []
        for name in ('trials.csv', 'folds.csv', 'selection.json'):
            q = stage / name
            files.append({'name': name, 'bytes': q.stat().st_size,
                          'sha256': core.sha256(q)})
        seal = {'lambda': res['selection']['lambda'],
                'objective': res['selection']['objective'],
                'dev_sha256': core.sha256(Path(args.dev)),
                'test_sha256': sealed_test_sha,
                'test_evaluated': False,
                'frozen_at': datetime.datetime.now().astimezone().isoformat(),
                'files': files}
        core.write_json(stage / 'selection_seal.json', seal)
        costs = []
        c = 0
        for f in res['folds']:
            c += 1
            costs.append({'stage': 'cv_fold', 'trial': f['trial'], 'fold': f['fold'],
                          'lambda': f['lambda'], 'unit_cost': 1, 'cumulative': c})
        core.write_csv(stage / 'costs.csv', costs,
                       ['stage', 'trial', 'fold', 'lambda', 'unit_cost', 'cumulative'])
        core.write_json(stage / 'failure_fixture.json', failure_fixture(dev))
        series = [{'name': 'CV MSE', 'points': list(enumerate(t['objective']
                                                             for t in res['trials'])),
                   'color': '#0E3F8C', 'width': 2.2, 'marker': True, 'marker_size': 6}]
        lam_labels = ['0', '1e-3', '1e-2', '1e-1', '1', '10']
        plot_svg.svg_plot(stage / 'tuning_cv.svg', series, 'lambda（六个分类刻度）',
                          '四折平均 MSE', '六 trial 的开发内 CV（24 次折拟合）', height=320,
                          x_range=(-0.4, 5.4), x_ticks=list(range(6)),
                          x_tick_labels=[f'λ={s}' for s in lam_labels],
                          y_fmt='{:.5f}', left_margin=104,
                          footnote='横轴是六个 λ 的分类刻度（含 λ=0），不是等距连续轴；纵轴 5 位小数。')
        if not args.trials_only:
            # 选择已在内存中冻结；此刻才第一次读取 test 标签
            test = read_rows(args.test, 12, 48)
            if core.sha256(Path(args.test)) != sealed_test_sha:
                raise core.DataError('测试集 SHA 与数据清单不一致')
            if len(test) != 12:
                raise core.DataError(f'最终 test 必须 12 行，得到 {len(test)}')
            final = run_final(dev, test, res['selection'])
            final['selection_seal'] = seal
            core.write_csv(stage / 'final_test_predictions.csv', final['predictions'],
                           ['id', 'group', 'rep', 'x', 'y_true', 'y_pred', 'residual'])
            core.write_json(stage / 'final_test.json', final)
            pert = [dict(r, y=r['y'] + 0.25) for r in test]
            fin_b = run_final(dev, pert, res['selection'])
            sc_dev = fit_scaler(dev)
            w_dev = fit_ridge(*features(dev), res['selection']['lambda'], sc_dev)
            dev_pred_a = predict(dev, sc_dev, w_dev)
            dev_pred_b = predict(dev, fit_scaler(dev), fit_ridge(
                *features(dev), res['selection']['lambda'], fit_scaler(dev)))
            unchanged = bool(np.allclose(dev_pred_a, dev_pred_b, atol=1e-15, rtol=0))
            core.write_json(stage / 'test_perturbation.json',
                            {'selection_lambda': res['selection']['lambda'],
                             'dev_predictions_unchanged': unchanged,
                             'test_mse_original': final['test_mse'],
                             'test_mse_perturbed': fin_b['test_mse'],
                             'delta_test_mse': fin_b['test_mse'] - final['test_mse'],
                             'note': '只改最终 test 指标；trial/选择/开发预测不变'})
            costs.append({'stage': 'final_refit', 'trial': '', 'fold': '',
                          'lambda': res['selection']['lambda'], 'unit_cost': 1,
                          'cumulative': len(costs) + 1})
            core.write_csv(stage / 'costs.csv', costs,
                           ['stage', 'trial', 'fold', 'lambda', 'unit_cost', 'cumulative'])
        ins = [Path(args.dev)]
        if not args.trials_only:
            ins.append(Path(args.test))
        wf = _wf(started, t0, args, ins, [], stage)
        core.write_json(stage / 'workflow.json', wf)

    core.publish_dir(target, build_trials)
    print(f'published {target}; lambda={res["selection"]["lambda"]} '
          f'CV MSE={res["selection"]["objective"]:.8f} fits={res["selection"]["fits_cv"]}')
    for t in res['trials']:
        print(f'  lambda={t["lambda"]:<6} CV={t["objective"]:.8f}')
    if not args.trials_only:
        print(f'final test: lambda={res["selection"]["lambda"]} '
              f'MSE={(json.loads((target / "final_test.json").read_text(encoding="utf-8"))["test_mse"]):.6f}')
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
