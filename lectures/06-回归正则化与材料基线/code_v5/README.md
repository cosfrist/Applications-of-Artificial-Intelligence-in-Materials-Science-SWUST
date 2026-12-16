# 第 6 讲 配套代码 V5 · 学生入口

本目录是第 6 讲《回归、正则化与材料基线》的离线实践包：**CPU、只用 numpy + 标准库**，
不联网、不需要 GPU，也不需要 scikit-learn / pandas / matplotlib。

学生**只用** `run_v5.py`；`lec6_baselines.py` 是冻结的教学实现（源码可读，不要求改）。

## 1 最小任务与验收

同一数据、同一四维特征、同一固定划分下，比较四个回归基线（mean / OLS / Ridge / Lasso），交三样：

1. `baseline_comparison.csv` 的填写版（模型、λ、train/val MAE、test MAE/RMSE/R²、各阶段样本量）；
2. 测试集残差图（`residual_plot.html` 或自己按 `test_predictions.csv` 画的图），eV 坐标、0 线、按 formula 分组；
3. 80—120 字解释：数据范围、单位、哪个基线更好、一项局限。

验收看「别人能否按同样规则复现」，不看分数高低。

## 2 文件

| 文件 | 作用 |
|---|---|
| `run_v5.py` | **学生入口**：校验核心与数据 SHA → 调用冻结核心 → 输出到全新目录 |
| `lec6_baselines.py` | 冻结核心（27 073 B，`51f27207…3147c3`）：读数据 → 特征 → 固定划分 → 四个模型 → 验证选 λ → 冻结重拟合 → 测试一次 |
| `data/nomad_snapshot.csv` | 主数据 379 条（`166edc15…52cfb3`），列：formula / band_gap / density / entry_id |
| `data/element_properties.csv` | 元素表 16 个元素（`35d43a8c…3fe3ce`）：Z 与 Pauling 电负性（继承第 4 讲教学表） |
| `outputs/` | 随包真实输出（见第 5 节），**不要覆盖**；学生自己跑到新目录 |
| `sklearn_equivalent.py` | sklearn 等价写法，**本机无 scikit-learn、未实跑**，仅作拓展参考 |

## 3 环境与命令

实测：Windows 11（10.0.26300）+ Python 3.14.5 + numpy 2.4.6，2026-10-26 **09:03:35** 真实运行。
（随包结果的私有目录名带 `0915`，那只是目录名；实际起止时间以 `outputs/workflow.json` 的 `started_at` / `finished_at` 为准，两者都是 09:03:35。）

```bash
# 在项目根（含「课件/」的目录）执行；也可写 run_v5.py 的绝对路径。
# 路径可含中文与空格；--out 必须是还不存在的目录。
python "课件/第6讲 回归正则化与材料基线/code_v5/run_v5.py" --out "我的运行 01"

# 审查用（不用于调参）：扰动 test 标签重跑，检查选择是否变化
python "课件/第6讲 回归正则化与材料基线/code_v5/run_v5.py" --out "审查 01" --perturb-test
```

`--out` 已存在（目录或文件）、指向代码目录本身、数据目录 `data/` 及其任何子孙、随包 `outputs/`
及其任何子孙（**无论它们当前是否存在**）、父路径是文件，都会被**拒绝**（exit 2）；
发布时目标被别的进程并发创建，也按**拒绝**处理（exit 2，保留目标、不覆盖）。
普通输出目录（如 `code_v5/my_run`）允许。**执行或写入失败**（核心没产出预期文件、
`rename` 失败等）是另一类结局：exit 3，同样清理自己的临时目录，不会留下半套正式输出。

不要直接 `python lec6_baselines.py`：那会把结果写进随包 `outputs/`。核心源码只作冻结教学实现，
不是通用化学式解析器或任意 CSV 算法。

## 4 数据、特征与固定划分

- **目标 y**：本地 NOMAD 快照的 `band_gap`，单位 **eV**（快照内已换算；不要重复乘除 J 因子）。
  是**计算带隙**，不是实验带隙，也不是 Materials Project 数据。范围 0.000—9.587 eV。
- **输入 X**（固定四维，不换特征）：`mean_Z`、`var_Z`（按原子数加权的总体方差）、`mean_EN`、`range_EN`。
  Z 无量纲，EN 为 Pauling 标度。`density`、空间群、`entry_id` 与任何由标签推导的量都不进模型。
- **划分**：seed 2026；按 formula 排序后确定性打乱，train 8 / val 3 / test 3 个 formula，
  记录数 289 / 17 / 73（train+val 重拟合 306），formula 与 entry_id 均不跨集合。
  这是「未见成分」的小型教学演示，不保证独立方法 / 结构或元素家族。
- 同式多条记录带隙可因结构 / 计算方法不同而不同——这正是成分表示的信息边界，**不做同式平均**。

## 5 协议与真实结果

- Ridge：`SSE/(2n) + λ‖b‖²/2`，截距不罚；sklearn `alpha = n·λ`。
- Lasso：`SSE/(2n) + λ‖b‖₁`，截距不罚；sklearn `alpha = λ`。
- **与教材 T 的换算**：ISLP 式 6.5 / 6.7 写成 `RSS + λ_T·惩罚`（不除 2n），与本课约定差一个 `2n`。
  Ridge（本课惩罚带 1/2）：`λ_T = n·λ`；Lasso（本课不带 1/2）：`λ_T = 2n·λ`。
  本讲 n=289 或 306，所以 λ=0.1 对应教材口径约 28.9 / 30.6（Ridge）与 57.8 / 61.2（Lasso）。
  书里的 λ **不能**与本课 λ 直接比较，也不能跨 Ridge/Lasso 直接套用。
- λ 网格 1e-4 / 1e-3 / 1e-2 / 1e-1 / 1 / 10；**只用 train 拟合缩放与选模**（train 289 / val 17），
  按 validation MAE 选；平分按 mean / ols / ridge / lasso 顺序、λ 并列取较小；选定后 **train+val 重拟合**（306），
  在 test（73）一次报告；不看 test 改 λ / 模型 / 特征 / seed / 数据。

本次真实结果（`outputs/baseline_comparison.csv`）：

| 模型 | λ | train MAE | val MAE | test MAE | test RMSE | test R² |
|---|---|---|---|---|---|---|
| mean | — | 1.456881 | 1.886223 | 1.014325 | 1.178300 | −1.618468 |
| OLS | — | 0.640998 | 0.986490 | 1.684697 | 1.844300 | −5.415028 |
| **Ridge** | 0.1 | 0.661536 | 0.737966 | 1.379892 | 1.490096 | −3.187589 |
| Lasso | 0.1 | 0.675658 | 0.831096 | 1.358235 | 1.464235 | −3.043494 |

- 验证集选中 **Ridge（λ=0.1）**；但 test 上**均值基线 MAE 更低**（1.014325 < 1.379892），四个模型 test R² 全负。
  结论只能写「验证选择不保证留出胜过均值」，不能写成算法改进或材料发现。
- 本讲是**历史教学快照 + 冻结流程复用**，不是新的封存独立试验、正式研究预注册或材料发现。

## 6 真实输出（随包 `outputs/`）

随包 `outputs/` 是维护侧用原版入口在**私有新目录**实际运行后、逐字节复制到这里的副本
（入口本身禁止写 `outputs/`）。`workflow.json` 保留那次真实运行的 `--out` 参数与 `out_dir`
（私有路径），不伪造成学生命令。共 12 个文件：

| 文件 | 字节 | SHA256 |
|---|---|---|
| `baseline_comparison.csv` | 671 | `590e7f2c04af6bb5fda1afe1b867ce547045489612a9c62aeb1bd624a0dddcdd` |
| `test_predictions.csv` | 4 533 | `18a268e521e4866c3f67093864312e9e7c2590a1b3529554a4fe859c1fbcb85d` |
| `residual_plot.html` | 14 050 | `c28dbaa5b74055134ede37a57f9974ccbbe661c68df3044fbf385a8283345a9d` |
| `val_curves.csv` | 305 | `e38ea651aac348f13b3e90a020d5ad3503708b2b14209c5f293b80fcd9708f3b` |
| `ridge_path.csv` | 299 | `ba929f1d0c79a29cc88031a26dad598576cdf7f2c40aa6ece80027f26542dcc1` |
| `lasso_path.csv` | 299 | `2d47bc1f64a4a92d8af3aa9b440b8841c0f8c01dbe935336562becbf6b7dee69` |
| `coef_stability.csv` | 330 | `106b74652b41fcb1be9105194fa3d0fcc292f7a3d2abc41c9414f5e7d4f8a0e4` |
| `convergence_log.csv` | 785 | `4c47dbb9c832da4ab918d644d46f74671faeebe0d6e4b59f8bd4072cb2e7a770` |
| `split_manifest.csv` | 289 | `c2bdc59fb2afe9ce6ccf2a7bc639e28bbf75fae3bf36b26c060274119e116dd3` |
| `versions.json` | 844 | `00f94bb29a4246fff98015624511c69ae59bed439c0c98e1fb823f0e09ed27c7` |
| `run_log.txt` | 1 041 | `370a2757535d349a00d64893376f943af426c141f72c36e11f8e28c5cdecfb81` |
| `workflow.json` | 3 659 | `431d137f8941b4b0eed229aa29e0813cafe8120d7f85cd4b823d83ccf3f64cad` |

`workflow.json` 绑定：包装器版本与 SHA、核心 SHA、两份数据 SHA、逐输出 SHA、划分（8/3/3 与
289/17/306/73）、两条命令（`wrapper_command` = 学生实际执行的 `run_v5.py --out …`；
`core_command` = 包装器内部调用）、Python/numpy/平台、起止时间。时间、耗时与路径允许不同；
模型输出数值不变。`workflow.json` 不含自身 SHA。

## 7 独立复核（学生可复算）

1. **OLS vs 均值**：训练 SSE（196.9427）必须 ≤ 均值基线（921.2192）；同一批候选上 RMSE ≥ MAE。
2. **特征手算**：Al₂O₃（不在数据里，仅作单位检查）`mean_Z = 10`、`var_Z = 6`。
3. **划分互斥**：train/val/test 的 formula 与 entry_id 都不交叉；8/3/3 与 289/17/73 与 `split_manifest.csv` 一致。
4. **Lasso 收敛**：`convergence_log.csv` 的 `kkt_violation` 全部 ≤ 1e-7（本次 14 次拟合，最大 7.5e-13）。
5. **无泄漏自检**：`--perturb-test` 打乱 test 标签后，λ 与模型选择不变、test 指标变化。
   这是审查用自检，不据此调参。
6. **系数稳定性**：`coef_stability.csv` 的 5 次是「随机抽组 → 取唯一组」的**子集扰动**，
   不是有放回 bootstrap、不是置信区间，也不是标准误；抽中重复组会被合并，因此有效组数可能少于 8，
   个别子集还可能秩亏。

## 8 失败与人工修订

| 情况 | 行为 |
|---|---|
| `--out` 已存在（目录/文件）、指向代码目录本身、`data/` 及其子孙、随包 `outputs/` 及其子孙（无论是否存在）、父路径是文件 | exit 2，不写任何东西 |
| 核心或数据被改动（SHA 不符）、缺文件、缺 numpy | exit 2，明确报出是哪一项 |
| 执行或写入失败（核心未产出预期文件、`rename` 失败等） | exit 3，清理临时目录，不留正式目录 |
| 发布时目标已被并发创建 | exit 2（按拒绝处理），保留那个目标、不覆盖 |
| `sklearn_equivalent.py` | **未运行**（本机无 scikit-learn）；不安装、不宣称通过 |
| 化学式语法 | 只支持本快照经完整字符串检验的简单式；未知元素或明显非法式报错，但**不宣称普遍拒绝所有非法下标**（如 0 下标）；输入改动由固定 SHA 拒绝 |

人工修订记录：V5 仅新增包装器与文档，核心 `lec6_baselines.py` 与两份数据按原 SHA 原样复制，
模型函数、参数、数值、输出列均未改；`outputs/` 由本版包装器在私有新目录实跑后逐字节复制，数值与 V4 一致。
包装器 v1.0.1 修正三处：`data/` 全体子孙拒绝、`outputs/` 无论是否存在都拒绝、`workflow.json`
把「学生实际命令」与「内部核心命令」分开记录。
