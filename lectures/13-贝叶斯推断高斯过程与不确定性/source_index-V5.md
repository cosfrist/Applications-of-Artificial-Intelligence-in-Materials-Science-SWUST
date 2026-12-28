# 第 13 讲 来源索引（V5）

> 课件 SHA256：`8b9ccdca9e437b933e45ab67f02bd4d3b2eb05eb90ec6b76b7c45c1329fb7f02`。印 = 印刷页，PDF = 本地 PDF 页；逐页行只列本页实际用到的证据。
> 本讲数值全部由本机 NumPy 按 `code/protocol.json` 实跑，不是论文/书上的实验数据。
> **来源勘误（不改冻结任务书）**：R1 §7.1 的完整 Bayes 式 Eq 7.3a—d 在**印 168 / PDF 180**；
> 印 167 / PDF 179 只是节起与联合/条件定义。P2 的唯一指定页据此改为印 168 / PDF 180，
> 仍保持“3 页指定”。任务书原 SHA 与 protocol 原 SHA 不变，此勘误只修来源定位。

## 一、教材与参考书（完整题录）

- **T**：James, G., Witten, D., Hastie, T., Tibshirani, R., Taylor, J. (2023).
  *An Introduction to Statistical Learning: with Applications in Python*. Springer（ISLP）。
  本讲只用 §4.4.4 朴素贝叶斯作分类背景（印 158 / PDF 171 起）；ISLP 无 GP 直接章节，不编对应。
  注意：PDF 165 只是先前提及，不是 §4.4.4 起始页；不套固定偏移。
- **R1**：Tongyi Zhang. *An Introduction to Materials Informatics: The Elements of Machine Learning*.
  Springer / Science Press，ISBN 978-981-99-7991-2（eBook 978-981-99-7992-9），
  © Science Press 2025，corrected publication 2026；本地 493 页。
  本讲用 §7.1 Eq 7.3a—d **印 168 / PDF 180**（节起印 167 / PDF 179 只是导入）；
  §7.4 印 184 / PDF 196 起；§7.6 印 218 / PDF 230 下部起，
  定义/式 7.54 在印 219 / PDF 231。**PDF 230 前半仍是 EM/XRD，不能整页当 GP。**
- **R2**：Tongyi Zhang. *An Introduction to Materials Informatics: Advanced Machine Learning*. 2026；本地 914 页。
  本讲只用 §1.1 GPR/OK 的定义与噪声背景，印 6 / PDF 25；RBF Eq 1.2b 的幅度是 σ_f²、分母 2ℓ²。
  印 5 / PDF 24 的 Eq 1.1c 是样本方差，原文 “standard deviation (estimator of variance)” 措辞不严，
  课程明确方差 ≠ 标准差。**不讲完整 BO 章。**
- **GPML**：Rasmussen, C. E., Williams, C. K. I. (2006). *Gaussian Processes for Machine Learning*.
  MIT Press，ISBN 026218253X；本地 266 页。专著，非本讲新增必读论文；版权页 all rights reserved，
  不整本打包、不把网上可读当再发布许可。本讲用：
  §2.1 权重空间视角 印 8—12 / PDF 26—30，k=φᵀΣφ 的 Eq 2.15 在印 14 / PDF 32；
  §2.2 Definition 2.1 / Eq 2.13—14 印 13 / PDF 31；Fig 2.2 印 15 / PDF 33；
  Eq 2.20—24 印 16 / PDF 34；噪声预测与 variance 不依赖 y 印 18 / PDF 36；
  Algorithm 2.1 / Eq 2.28—31 印 19 / PDF 37；§2.3 超参变化；
  §4.2 Matérn 与 ν>k 均方可微 印 85 / PDF 103 Eq 4.17；
  §5.2 超参边际似然/积分 节起印 108 / PDF 126，Eq 5.5—6 印 109 / PDF 127；
  §5.4.1 Marginal Likelihood 节起印 112 / PDF 130，Eq 5.8 印 113 / PDF 131（扩展来源；
  本讲 LML 公式精确定位仍用印 19 / PDF 37 Eq 2.30）。**§5.5 是 GP 分类，不能配本讲回归超参积分。**
  **原图 ±2σ 是约 95.45% 逐点区域；课程自算 95% 用 z=1.959963984540054，不称两者精确相等，也不称同时带。**

## 二、逐页来源

| 页 | 本页证据/来源 |
|---|---|
| P1 | 课程元数据；开课单位/授课教师按用户确认 |
| P2 | R1 §7.1 Eq 7.3a—d 印 168/PDF 180（唯一指定；节起 167/179 只是导入）；GPML 条件分布 Eq 2.21—24 印 16/PDF 34（唯一指定）、Algorithm 2.1 印 19/PDF 37（唯一指定）；GPML GP 定义 印 13/PDF 31、Fig 2.2 印 15/PDF 33、噪声 印 18/PDF 36 均为导读/选读；R2 §1.1 印 6/PDF 25；T §4.4.4 印 158/PDF 171 起 |
| P3 | 本讲 90 分钟路线（任务书第 2 节） |
| P4 | 本讲教学合成情景；`code/protocol.json` 的 x/T 映射 |
| P5 | R1 §7.1 Eq 7.3a—d 印 168/PDF 180（先验/似然/证据/归一化后验）；节起 167/179 只是导入 |
| P6 | 本讲密度/积分约定；证据=对 θ 积分后的边缘密度（R1 §7.1 印 168/PDF 180）；`conjugate.json` 的 evidence.p_y1 |
| P7 | `protocol.json` conjugate：θ~N(0.5,0.04)、y|θ~N(θ,0.01)、y1=0.7 |
| P8 | 同上；精度 25+100、后验 0.66/0.008（`conjugate.json`） |
| P9 | 同上；y2=0.55、串行=批量（`conjugate.json`） |
| P10 | 同上；95% 区间 z=1.959963984540054 |
| P11 | 同上；预测方差 0.004444+0.01 |
| P12 | 四种区间对象定义；GPML 印 18/PDF 36 的噪声预测 |
| P13 | T §4.4.4 朴素贝叶斯（印 158/PDF 171 起，Eq 4.29，仅背景） |
| P14 | GPML §2.2 函数空间 Eq 2.15（印 14/PDF 32）；权重空间 §2.1 印 8—12/PDF 26—30 |
| P15 | GPML Def 2.1、Eq 2.13—14（印 13/PDF 31） |
| P16 | GPML Algorithm 2.1（印 19/PDF 37）矩阵维度与预测步骤 |
| P17 | GPML §4.2 RBF；R2 Eq 1.2b（印 6/PDF 25） |
| P18 | GPML §4.2 Matérn3/2；本讲同参数曲线 |
| P19 | 本讲采样协议（51 点、seed 20261301、eigh） |
| P20 | GPML Eq 2.20—24（印 16/PDF 34）；噪声方差印 18/PDF 36 |
| P21 | GPML 联合分布 Eq 2.21（印 16/PDF 34） |
| P22 | GPML Eq 2.23（印 16/PDF 34） |
| P23 | GPML Eq 2.24（印 16/PDF 34）；本讲 RBF/Matérn 回先验上限的限定 |
| P24 | 本讲单点解析式（`summary.json` 的 oracle）；GPML Algorithm 2.1（印 19/PDF 37）对照 |
| P25 | 本讲 `gp_initial.csv`（加入 O06 前的 5 点）；两条带定义 |
| P26 | GPML Algorithm 2.1；本讲 jitter/对称/裁剪记录 |
| P27 | 本讲推导与复算脚本的加点单调性 |
| P28 | `protocol.json` 数据段；`code/data/*.csv` |
| P29 | 本讲 `code/README.md` 命令与输出目录规则 |
| P30 | `update.py` 输出（O06 前后） |
| P31 | `code/outputs/kernel_comparison.csv`（教师预计算）；`运行/L13-03/sensitivity.csv`（学生默认全表 7 行/6 唯一）；`运行/L13-03b` 为个人单方案对照（config.json 含 SHA256） |
| P32 | `code/outputs/noise_comparison.csv`（教师预计算）；`运行/L13-03/sensitivity.csv`（学生默认全表）；`运行/L13-03c` 为个人单方案对照 |
| P33 | `coverage.csv`（7 个唯一方案 × f/y，16 行含复用标记；分母 101） |
| P34 | 课堂表单与提交要求（本讲设计） |
| P35 | 本讲故障路径设计；不冒充 25 分钟全跑 |
| P36 | `coverage.csv` 的 main_initial/main_updated；曲线取 `gp_updated.csv`（6 点全标） |
| P37 | GPML 噪声假设印 18/PDF 36；R2 §1.1 噪声背景（印 6/PDF 25） |
| P38 | GPML 条件方差（印 18—19/PDF 36—37） |
| P39 | 本讲噪声/认知/失配分解（设计） |
| P40 | `protocol.json` mismatch；`mismatch.csv` |
| P41 | `mismatch.csv` 的 [0.50,0.70] 区间统计 |
| P42 | `extrapolation.csv`（x∈[−0.5,1.5]） |
| P43 | 本讲覆盖边界；第 8 讲评价框架衔接 |
| P44 | GPML Eq 2.30 / Algorithm 2.1（印 19/PDF 37）；§5.4.1 印 112/PDF 130、Eq 5.8 印 113/PDF 131 为扩展；`lml.csv` 三项 |
| P45 | `lml.csv` / `lml.json` 三档 ℓ 与选择 |
| P46 | 本讲局限说明；GPML §5.3—5.4 成本背景 |
| P47 | 本讲测量决策接口（第 14 讲再实现采集） |
| P48 | 第 11 讲 TASK3 任务书；第 12 讲 TASK3 补充说明 |
| P49 | 本讲任务书第 6 节 TASK4；第 14 讲接续契约；15 分模块“超参选择与测试隔离（Optuna机制/离线等价）”；执行路线 A/B 二选一、同一 15 分，TPE/GP 机制必讲；默认 NumPy 24+1，已有环境 Optuna；当前资源见第 14 讲接续入口 |
| P50 | 本讲退出题设计 |
| P51 | 本讲平方配方推导（与 `conjugate.json` 数值一致） |
| P52 | 本讲 2×2 行列式/显式逆；与 GPML Algorithm 2.1 的 Cholesky 路径对照 |
| P53 | 本讲 rank-one 条件协方差推导 |
| P54 | `protocol.json` 数值/重复/非法输入策略；`lec13_core.py` |
| P55 | GPML §5.2 印 108—109/PDF 126—127 Eq 5.5—6（超参边际）；§5.4.1 扩展；§5.5 分类不适用 |
| P56 | 本讲 `code/README.md`、`protocol.json`、`workflow.json`；来源页码同 P2 |

## 三、许可与复制范围

- GPML：MIT Press 2006，版权页 all rights reserved；本讲不打包 PDF、不复制原图；Fig 2.2 仅口头定位。
- R1/R2：本地参考书，只引页码/定义，不复制大段原文。
- ISLP：只引 §4.4.4，不复制原文。
- 本讲所有图由 `code/outputs/*.csv` 与协议参数在 PowerPoint 中原生绘制，可编辑；无 AI 装饰图。

## 四、已执行 / 未复现

- 已执行：`run.py`、`update.py`、`sensitivity.py`、`check.py`（基础 113/113；含两入口示例 120/120），Python 3.14.5 / NumPy 2.4.6。
- 未复现：`worked_examples/gaussian_process` 两个 Notebook；原环境 Python≥3.11,<3.13 与本机 3.14 不同，
  且原代码含显式 inv、σ_f 未平方、noise 命名/方差不清、预测 jitter/广播等问题。本讲为独立 NumPy 实现。
- 未使用 GP 库、外部权重、联网账号；不声称“跑通原仓库”。
