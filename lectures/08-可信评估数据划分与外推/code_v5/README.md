# 第 8 讲 code_v5：可信评估、数据划分与外推（学生实践代码）

> 2 学时 / 90 分钟｜学生独立实践 25 分钟｜只用 NumPy + 标准库，CPU 离线
> 开课单位：材料与化学学院｜授课教师：计算机科学与技术学院　何刚 教授

本目录是第 8 讲 V5 的**唯一学生入口**。冻结核心、两份冻结数据、真实课前输出与两个
包装器都在这里；原始 `code/`（V4）保持不动，不属于 V5 学生材料，也不进任何分发包。

---

## 1 这一讲要回答什么

同一份 NOMAD 快照（379 条记录 / 14 个化学式 / 计算带隙 eV），同一套 Ridge 与 λ 网格，
只换“谁被留出”：

- **random 5 折**：按记录随机留出，回答“当前记录分布下的新记录”；
- **group 5 折**：按 formula 分组留出，回答“未见化学式的小样本示例”。

两种协议都做 5 外层折 × 3 内层折的嵌套交叉验证：内层选 λ，外层评价“选 λ + 拟合”的
整套流程。四行指标（两协议 × 均值基线/Ridge）由 1516 条 OOF 预测复算。

**边界**：379 条在第 6 讲已全部展示，本讲没有新增封存测试集；外层折只叫“外层评价折”。
group 协议不是 LOCO、不是化学家族外推，也不证明材料发现。

---

## 2 目录与冻结身份

| 路径 | 内容 | SHA256 |
|---|---|---|
| `run_v5.py` | 学生入口 1（本版 v1.0.1）：校验 → 私有暂存 → 原子发布 → workflow | 以文件实际为准（workflow 记录） |
| `check_v5.py` | 学生入口 2（本版 v1.0.1）：标准库独立复算 624 项与完整性检查 | 以文件实际为准 |
| `core/lec8_nested_cv.py` | **冻结核心**（与 V4 同字节，未改一行） | `bf9da938176b8a773ce69105feba7edb89a5eedc47b413d4bf2eb920c997911d` |
| `core/data/nomad_snapshot.csv` | 379 条建模快照（4 列：formula / band_gap / density / entry_id） | `166edc1597faa6aa2bd4d4f7011a07e7a406cd61d41aad2a7e60e59bf152cfb3` |
| `core/data/element_properties.csv` | Z 与 Pauling 电负性教学近似表 | `35d43a8c7f3263364a893b0ebbb50da6f31a5514a8d658d3fec1a4d7413fe3ce` |
| `outputs/demo_run/` | 维护侧用本入口在**全新私有目录**实跑后逐字节复制的课前结果（21 个文件） | 逐文件见包内清单 |

核心与数据的字节身份由 `run_v5.py` 在运行前强制校验；不一致直接拒绝（exit 2），不会
“带病跑完”。本讲**不开放**自定义标签、任意数据或改核心参数；科研自选数据请另建独立
开发副本并自己记录身份，不要改本课程冻结源。

---

## 3 两条学生命令（Windows PowerShell，单行）

在**解压后的包根**（与 `code_v5` 同级）执行；路径可含中文与空格，必须整体加引号：

```powershell
python "code_v5/run_v5.py" --output-dir "学生运行/完整01"
python "code_v5/check_v5.py" --run-dir "学生运行/完整01" --output-dir "学生运行/复算01"
```

- 两条命令的 `--output-dir` 都必须是**还不存在**的新目录；已存在（空目录、文件、符号链接）
  一律拒绝，绝不覆盖。
- `run_v5.py` 会先在目标同卷的私有暂存目录里运行冻结核心（子进程固定 `-X utf8`），
  成功后才一次 `rename` 发布；失败或发布时被并发抢占，保留既有目标、清理暂存。
- `check_v5.py` 只读**完整 OOF**；`single` 单折运行会被明确拒绝（exit 2）。

### 3.1 单折观察（不完整，不用于四行指标）

```powershell
python "code_v5/run_v5.py" --mode single --protocol group --outer-fold 0 --output-dir "学生运行/单折01"
```

单折只含一个外层评价折（group F0 为 95 条 × 2 模型），workflow 明确写
`mode=single`、`complete_oof=false`，**不能**混进 full 目录，也不能拿来复算四行。
`--mode single` 必须同时给 `--protocol random|group` 与 `--outer-fold 0—4`；
`all + single`、无折号、full + 单协议都会被拒绝。

---

## 4 输出文件（full 模式，21 个）

| 文件 | 内容 |
|---|---|
| `protocol_comparison.csv` | 四行 pooled MAE / RMSE / R² / macro-formula MAE（n、14 式） |
| `fold_metrics.csv` | 每折 n_train/n_eval、式数、重叠式、选中 λ、MAE/RMSE |
| `oof_predictions.csv` | 1516 条逐条 y、ŷ、绝对误差、最近训练距离（17 位有效数字） |
| `inner_cv_scores.csv` | 每折 6 个 λ 的内层 OOF pooled MAE |
| `fold_manifest.csv` | 外层 train/eval 成员（逐条可重建） |
| `inner_fold_manifest.csv` | 内层 3 折成员（逐条可重建） |
| `formula_metrics.csv` | 4 组合 × 14 式的 n 与 MAE |
| `bootstrap_macro.csv` | 2000 份成分重采样的 macro MAE |
| `bootstrap_summary.json` | 观测值、bootstrap 均值、2.5%/97.5% 分位（条件区间，不是总体覆盖） |
| `bootstrap_hist.svg` | 由核心自带 `svg_hist` 渲染的直方图（40 个等宽箱；P42 课件原生图是同一 CSV 的 30 箱展示） |
| `data_card.json` / `versions.json` | 数据身份、协议、种子、环境与耗时 |
| `workflow.json` | 实际命令、cwd、UTF-8 模式、exit 0、输入/核心/包装器 SHA、逐输出 SHA |
| `fold_models.json` + 6 个 `*.svg` | 每折缩放/系数/内层分数；OOF 散点、formula 柱图、距离图 |
| `run_log.txt` | 核心本次运行的文字摘要 |

真实课前结果在 `outputs/demo_run/`，**不要写它**；自己的结果写自己的新目录。

---

## 5 入口语义、保护与退出码

### 5.1 保护

`run_v5.py` 与 `check_v5.py` 都拒绝把结果写进：`code_v5/`（含 core、data、随包
`outputs`/`demo_run`，以及**尚不存在**的子目录）、原 `code/`，也拒绝写进/包含本次输入
run 目录及其子孙/祖先；目标已存在也拒绝。路径比较不分大小写（Windows 别名同样拦住）。
正式课件、旧讲义、旧包都不需要覆盖，V5 一律另存。

### 5.2 退出码

| 码 | 含义 |
|---|---|
| 0 | 成功发布（或检查全部通过） |
| 1 | `check_v5.py` 有检查不通过（报告仍写出，便于定位） |
| 2 | 参数/保护/输入校验失败（目标已存在、SHA 不符、single 被拒、坏表/坏数/NaN 等） |
| 3 | 执行失败、核心非零返回、写 bootstrap/写报告/发布发生 OSError（可读诊断，既有目标不被修改） |

### 5.3 check_v5 的独立标准

`check_v5.py` **只用标准库**，不 import 核心、不调用任何拟合或汇总函数。它从运行 OOF、
源 CSV、正式 manifest 独立核对：

- 4 组合 × 379 = 1516 条、14 式；每条每协议恰好一次；ID / formula / y / 折号与源数据一致；
- group 训练/评价按 entry_id 与 formula 双重互斥；random 的重叠式数符合冻结设计；
- `abs_error = |y − ŷ|`、距离有限非负；负预测合法（线性模型没有非负约束）；
- pooled MAE / RMSE / R²（全 OOF SST）与 14 式等权 macro，逐格对照 4 位小数；
- `inner_cv_scores` 的 6 个 λ、选中 λ（≤1e-12 平分取小）、每折 MAE；
- **固定 21 个文件**（20 输出 + `workflow.json`）：少/多/未知文件都按输入错误拒绝；
- `fold_manifest` / `inner_fold_manifest`：冻结 SHA（`af67dcd1…` / `b94fc435…`）+ 逐行
  formula 与 y（外层按 4 位 CSV 公差）/ 每折无重复 / 内层 `train∪eval` 精确等于该外层
  训练集且三内折评价互斥覆盖 / group 内层整式进出；`fold_metrics` 10 键、`inner_cv_scores`
  60 键要求唯一全集；
- `bootstrap_macro.csv` 2000 份、summary 的观测/均值/分位与直方图；
- `workflow.json` 的入口/模式/种子/网格/核心与数据 SHA/逐输出 SHA（不是只看文件存在或
  作者自写的 `all_match`）。

必需文件缺失、表头重复、必需列空串、坏数/NaN/Inf 都按输入错误拒绝（exit 2）；指标或
成员不一致写报告并 exit 1。

---

## 6 已知缺陷与本版修复范围（必须如实记录）

**冻结核心的导出缺陷**：`core/lec8_nested_cv.py` 在**全新输出目录**运行时会写出
`bootstrap_macro.csv`（2000 行），但内部 `boot_rows` 从未填充，导致
`bootstrap_summary.json` 与 `bootstrap_hist.svg` 永远不会生成。V4 历史输出目录里这两个
文件是旧残留，不能据此声称“空目录完整实跑全通过”。

**V5 入口的修复范围**：核心保持同 SHA 不动；`run_v5.py` 在 full 模式核心正常结束后，
从**本次真实生成**的 `bootstrap_macro.csv` 与**本次** group-Ridge OOF 的 14 个 formula
MAE 重算 summary（观测值、bootstrap 均值、2.5/97.5 linear）。为与核心同口径，均值与分位
都走 NumPy（`np.mean`、`np.percentile(..., method='linear')`）；直方图**直接调用核心自带的
`svg_hist`**（40 箱），不另写渲染器。没有复制任何旧 summary / 旧 SVG，也没有改拟合、划分、
λ 选择或 2000 次重采样数字。single 模式不生成 full-bootstrap 摘要。

可核验性：本次全新目录产出的 `bootstrap_summary.json` 与 V4 历史文件相比，9 个科学字段
**数值完全相同**（仅多 `export` 溯源块）；`bootstrap_hist.svg` 与 V4 历史图**逐字节相同**
（5 248 B、`4a90faf0…`）。这不是“复制旧文件”，而是同一 CSV 经同一渲染器得到的同一结果。

`check_v5.py` 会独立重算上述 summary、核对 2000 份 replicate 的集合与分位，并核对
`export.by`、`bootstrap.hist` 元信息与 SVG 的 40 个柱；报告元信息同时写明
“PPT 30 箱 / SVG 40 箱，同一份 2000 次重采样”。因此“摘要与本次 CSV 不一致”
或“把补齐说成核心原生导出”都会被抓出来。

---

## 7 环境与实测

- Windows 11 + Python 3.14.5 + NumPy 2.4.6（本机实测）；不联网、不需要 GPU、不需要 sklearn。
- 完整两协议 5×3 实测约 1 秒（核心约 0.28 秒，含 SHA 校验、暂存与发布约 1 秒）。
- 本目录的 `outputs/demo_run/` 是维护侧用本入口在私有全新目录实跑后逐字节复制的，
  其 `workflow.json` 记录的是维护侧命令；学生自己运行会得到自己的 workflow（路径/耗时不同，
  科学 CSV 与图相同）。

---

## 8 最小科研记录字段（写报告/答辩时照此填）

| 字段 | 本讲怎么写 |
|---|---|
| 任务与验收 | 预测计算带隙；验收看协议、成员、指标能否被独立复算 |
| 输入身份 | `nomad_snapshot.csv` 的 SHA `166edc15…`、379 条 / 14 式；元素表 `35d43a8c…` |
| 数据/代码/划分/环境版本 | Python 3.14.5、NumPy 2.4.6；核心 `bf9da938…`；种子 2029/2030/2031/2032；λ 网格 1e-4…10 |
| 输出真实路径与 SHA | 自己的 `学生运行/完整01`；逐文件 SHA 见 `workflow.json` |
| 独立核验与失败/人工修订 | 跑 `check_v5.py`，记录 exit 码与 `check_report.json` 的 failures；不要只写“已通过” |
| AI 改动是否变 groups / fit / 评价隔离 | 本讲未改核心算法；V5 只加安全入口与 bootstrap 导出，groups/fit/评价隔离与 V4 同字节核心一致 |

---

## 9 常见问题

- **“目标已存在”**：换一个新目录名；不要删已有结果来“腾位置”。
- **“冻结核心 SHA 不符”**：文件被改过或复制不完整；重新解压分发包，不要手改核心。
- **check 报 `single` 拒绝**：单折只用于观察一个外层折；完整四行请跑 `--mode full`。
- **R² 为负**：OOF 的 SSE 高于“以合并评价 y 的全局均值为常数预测”的 SST；这是口径差，
  不是流程错误。均值基线本身已用各折训练均值。
- **bootstrap 区间很宽**：只反映 14 个成分误差的离散程度，未重训/未重调参，不是总体 95% 覆盖。
- **距离为 0 仍有误差**：random 协议下同式记录已在训练集里，但同式标签并不相同
  （如 BeO 9.587 与 7.549 eV）。
