# -*- coding: utf-8 -*-
"""与 lec6_baselines.py 等价的 scikit-learn 写法（**仅供拓展参考**）。

注意：本机未安装 scikit-learn，本文件**未在本机实跑**，因此不作为核心实践路径。
核心实践请用 `lec6_baselines.py`（numpy 实现，已实测）。

本文件按与主脚本相同的两阶段协议组织：
  1) 选模阶段：四类模型（mean / OLS / Ridge / Lasso）都在 **train** 上拟合，
     在 **val** 上按 MAE 选出一个模型与 λ；
  2) 冻结后：用 **train+val** 重新拟合被选中的模型，**test 只评一次**。
因此这里的均值基线也用最终的 yfit.mean()，与主脚本一致。

换算关系（与讲义第 28 页一致）：
    Ridge：本讲 SSE/(2n) + (λ/2)‖b‖²  ⇔  sklearn alpha = n·λ
    Lasso：本讲 SSE/(2n) + λ‖b‖₁      ⇔  sklearn alpha = λ
"""
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from lec6_baselines import (LAMBDA_GRID, load_data, load_elements,  # noqa: E402
                            make_split)


def mae(y, yhat):
    return float(np.mean(np.abs(y - yhat)))


def main():
    elements = load_elements()
    rows = load_data(elements)
    make_split(rows)

    def sub(split):
        sel = [r for r in rows if r['split'] == split]
        return (np.vstack([r['x'] for r in sel]),
                np.array([r['band_gap'] for r in sel], dtype=float))

    Xtr, ytr = sub('train')
    Xva, yva = sub('val')
    Xte, yte = sub('test')
    Xfit, yfit = np.vstack([Xtr, Xva]), np.concatenate([ytr, yva])

    # ── 1) 选模阶段：四类模型都在 train 上拟合、val 上评分
    tune = {}
    tune['mean'] = mae(yva, np.full(len(yva), ytr.mean()))

    ols_tune = Pipeline([('scaler', StandardScaler()),
                         ('lr', LinearRegression())]).fit(Xtr, ytr)
    tune['ols'] = mae(yva, ols_tune.predict(Xva))

    best = {}
    for name, cls, conv in (('ridge', Ridge, lambda lam, n: n * lam),
                            ('lasso', Lasso, lambda lam, n: lam)):
        scores = []
        for lam in LAMBDA_GRID:
            pipe = Pipeline([('scaler', StandardScaler()),
                             ('m', cls(alpha=conv(lam, len(ytr)), max_iter=50000))])
            pipe.fit(Xtr, ytr)
            scores.append(mae(yva, pipe.predict(Xva)))
        k = int(np.argmin(scores))
        best[name] = (LAMBDA_GRID[k], scores[k])
        tune[name] = scores[k]

    chosen = min(tune, key=tune.get)
    print('选模阶段（train 拟合 / val 评分）：')
    for k, v in tune.items():
        extra = f'  λ={best[k][0]:g}' if k in best else ''
        print(f'  {k:<6} val MAE {v:.4f}{extra}')
    print(f'选中：{chosen}')

    # ── 2) 冻结规则后：train+val 重拟合，测试集只评一次
    models = {
        'mean': None,
        'ols': Pipeline([('scaler', StandardScaler()), ('lr', LinearRegression())]),
        'ridge': Pipeline([('scaler', StandardScaler()),
                           ('m', Ridge(alpha=len(yfit) * best['ridge'][0]))]),
        'lasso': Pipeline([('scaler', StandardScaler()),
                           ('m', Lasso(alpha=best['lasso'][0], max_iter=50000))]),
    }
    print('测试集（train+val 重拟合后，只评一次）：')
    for name, pipe in models.items():
        if pipe is None:
            yhat = np.full(len(yte), yfit.mean())
        else:
            yhat = pipe.fit(Xfit, yfit).predict(Xte)
        mark = '  <- 选中' if name == chosen else ''
        print(f'  {name:<6} test MAE {mae(yte, yhat):.4f}  '
              f'RMSE {float(np.sqrt(np.mean((yte - yhat) ** 2))):.4f}{mark}')


if __name__ == '__main__':
    main()
