# 第14讲 来源索引（V5）

观察日期 2026-10-29（2026-11-03 限定优化）。只列本讲实际使用的定义/页码/入口；不声称通读整书或全文。

## 1 参考书

- **R2**：Tongyi Zhang, *An Introduction to Materials Informatics: Advanced Machine Learning*,
  Science Press / Springer 2026，ISBN 978-981-95-6090-5 / eBook 978-981-95-6091-2；本地 914 页。
  - §1.2.1 EI 推导 Eq 1.7c—g：印 37 / PDF 56（书中主要最小化方向；本讲统一最大化 U=y 后符号翻转）。
  - §1.2.5 UCB Eq 1.10a：印 59 / PDF 78 下部。
  - §1.2.6 PI Eq 1.11a—f：印 71 / PDF 90（课上导读）。
  - §1.3.1 Eq 1.16：印 110 / PDF 129；§1.3.2：印 114 / PDF 133；
    非支配定义 Eq 1.17：印 115 / PDF 134（文字与不等式方向歧义，以定义核定）。
  - §1.3.3 超体积：印 128 / PDF 147（只选读）。
- 版权 all rights reserved；不整本入包，不复制原图。

## 2 论文/教程

- Frazier, Peter I. 2018, *A Tutorial on Bayesian Optimization*, arXiv:1807.02811v1（22 页，
  题名页 July 10）。§2 Algorithm 1 / PDF 3；§4.1 / PDF 7 Eq 7—9 为无噪声最大化 EI；
  Fig 3 / PDF 8 解释均值与 std；含噪推广需 §5.1。本讲只借定义与自算图，不抄原图。
- Gao, D., Lu, S., Zhang, C. 等 2026, *Autonomous closed-loop framework for reproducible
  perovskite solar cells*, Nature 653, 707—714，DOI 10.1038/s41586-026-10482-y；
  出版索引 2026-04-14、version of record 05-13；代码/数据 Zenodo 10.5281/zenodo.18803626。
  本地只核题录与图题索引；Fig 1/Fig 3 直开受 idp 限制；框架参考导论 D5 已核来源。
  不声称通读 Methods，不引器件效率数字，不称本课堂复现。

## 3 Optuna 官方（静态）

- 当前 stable 文档 5.0.0（2026-10-29 观察）：
  - TPESampler：https://optuna.readthedocs.io/en/stable/reference/samplers/generated/optuna.samplers.TPESampler.html
  - GPSampler：https://optuna.readthedocs.io/en/stable/reference/samplers/generated/optuna.samplers.GPSampler.html
- TPESampler 是 TPE；GPSampler 用 GP/Matérn2.5/ARD 与相应采集逻辑；均不是本课手写三采集。
- 本机 Python 3.14.5 / NumPy 2.4.6 无 Optuna；不安装、不执行、无 Optuna trial 日志。

## 4 本地合成与冻结

- `code/protocol.json`：冻结协议（文字勘误一次：tuning.fold_rule 12 行/4 组、36 行/12 组）。
- `code/data/*`：候选/oracle/初始/Pareto/调参/回填/重复 fixture；seed 202614、20261499。
- 原讲义 32 Bayesian Optimization 34 页、32 Case Study HEA 58 页：只教师素材；
  HEA P34 硬度数据/代码不足、P53—P58 文献报告，不虚构实跑。
- MaterialsInformatics `bayesian_optimization` pyproject 要求 Python≥3.11,<3.12，Ax 等依赖复杂；
  未在本机复现；`hyperparameter_opt.ipynb` 实为 Grid/RandomizedSearchCV，不能当 Optuna 示例。
- Bgolearn 本地 LICENSE MIT（Copyright 2023 caobin）；代码许可与论文图许可分开；未安装/未运行。

> 课件 SHA256：`da30d23eca16a3c2e1ccd49b982761c271f529931a94aa9c83dc71f75acdbb5e`
