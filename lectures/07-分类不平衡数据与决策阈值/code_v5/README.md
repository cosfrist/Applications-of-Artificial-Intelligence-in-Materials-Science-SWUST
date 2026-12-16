# 第 7 讲 配套代码 V5 · 学生入口

本目录是第 7 讲《分类、不平衡数据与决策阈值》的离线实践包：**CPU、只用 numpy + 标准库**，
不联网、不需要 GPU，也不需要 scikit-learn / pandas / matplotlib。

学生只走两条命令：`run_v5.py`（跑主流程）→ `check_v5.py`（用自己的输出复算）。
`core/lec7_classification.py` 是与 V4 **字节相同**的冻结核心（源码可读，不要求改）。

## 1 本讲任务与验收

同一份 600 条教学合成光伏情景、同一按批次划分、同一固定 λ=0.1 模型，回答一个问题：
**阈值取多少，取决于把哪类错误看得更贵。**

交三样（课堂产出，不新增作业、不新增评分门槛）：

1. 阈值—代价表：`t=.2/.5/.8` 与你所选 t 的 TN/FP/FN/TP、precision/recall、C=2·FP+10·FN；
2. 策略对照：五条冻结策略在 test 上的同一张表；
3. 80—120 字边界说明：标签定义、可用时点、一项明确限制。

验收看「换成别人也能按同样规则复现」，不看分数高低，也不看 test 排名。

## 2 文件与字节

| 文件 | 作用 |
|---|---|
| `run_v5.py` | **学生入口 1**：校验核心与数据 SHA → 私有暂存执行核心 → 一次 rename 发布 |
| `check_v5.py` | **学生入口 2**：只用 val 的 y 与 p 复算 22 个阈值点，并验证 `yhat_selected` 与所选 t 逐条一致 |
| `core/lec7_classification.py` | 冻结核心（28 094 B，`7e361531…3655be`）：与 V4 原核心同字节 |
| `data/photovoltaic_synthetic.csv` | 冻结数据 600 条（`f244c24a…1c09e1`）：sample_id / batch_id / temperature_C / precursor_ratio / thickness_nm / qualified |
| `data/generation_meta.json` | 生成机制元数据（seed 2027、30 批 × 20、115 正）；**只读参考**，核心不读它 |
| `outputs/demo_run/` | 课前真实运行结果（16 个文件），**不要覆盖**；学生自己跑到新目录 |

入口版本 **v1.0.1**：`run_v5.py` `964eea15…820b4c`（14 179 B）｜`check_v5.py` `05fc3714…965868`（21 922 B）。

本目录只放运行所需文件：冻结核心与数据、两个入口、本说明和课前真实输出；
不含任何数据生成器或 QA 脚本（它们会改写 `data/` 或 `outputs/`，不属于学生步骤）。

## 3 环境与两条命令

实测：Windows 11（10.0.26300）+ Python 3.14.5 + numpy 2.4.6，2026-10-26 19:07:57 真实运行（以 `outputs/demo_run/workflow.json` 的 `started_at` / `finished_at` 为准）。
两条命令都在 **Windows PowerShell** 里**单行**执行（不需要续行符，也不要当 CMD 语法用）；
路径可含中文与空格，`--out` 必须是还不存在的新目录。

**解压学生包后**（本目录就是包内的 `code_v5`，即包根下）：

```powershell
python ".\code_v5\run_v5.py" --out "运行01"
python ".\code_v5\check_v5.py" --pred "运行01\val_predictions.csv" --ref "运行01\val_threshold_cost.csv" --out "复算01"
```

**在课程项目目录里**（含「课件/」的目录）：把同一行里的入口路径换成
`"课件\第7讲 分类不平衡数据与决策阈值\code_v5\run_v5.py"` 即可，其余参数不变。

不要直接 `python core/lec7_classification.py`：它默认写到随包 `outputs/`，会覆盖课前结果。

## 4 数据、划分与固定协议

- **数据身份**：教学合成光伏情景，**不是**第 6 讲的 379 条 NOMAD 带隙，也不是任何实测器件数据；
  与「把上一讲带隙直接阈值化」无关。三输入 `temperature_C`（℃）、`precursor_ratio`（无量纲）、
  `thickness_nm`（nm）；`y = qualified`（1=合格）由生成规则产生；`sample_id` / `batch_id` 只溯源与分组，不进 X。
- **可用时点**：T/r 是工艺前可给定的设定；`thickness_nm` 若来自制后实测，就只能支持制后复测分流一类任务，
  不能冒充事前筛选输入。本合成练习把三者都当给定输入，真实任务必须按当时已知信息重定义。
- **舍入**：CSV 存 T 三位、r 四位、h 两位小数；标签由**未舍入**特征生成，所以不要用 CSV 值反推标签。
- **划分**：seed 2028，按 batch 排序后 `permutation(30)`，18/6/6 批 → 360/120/120 条，正类 66/23/26。
  同批记录共享工艺环境，随机按行划分会把同批信息带进测试。
- **模型**：逻辑回归，λ=0.1 固定，`J = mean[logaddexp(0,z) − y·z] + (λ/2)‖b‖²`，截距不罚；
  scaler 与系数只在 train 拟合（μ/σ 来自 train，零尺度设 1）；Newton 迭代 6 次，`|grad|∞ = 3.48e−15`。
- **阈值**：网格 `0, 0.05, …, 1.00, 1.01`；**1.01 是全拒绝哨兵**（不是概率）；主代价 `C = 2·FP + 10·FN`
  （教学相对代价，不是元）；取最小、**平分取较大 t**；选定后**不 refit**，同一模型冻结。
- **test**：五条事先固定的策略同时报（多数类基线、t=0.5、val 选 t、全通过、全拒绝），
  正式结论只用 val 选 t；test 只评一次。

## 5 真实结果（`outputs/demo_run/`）

课前结果由维护侧用**本版入口**在私有新目录实跑后逐字节复制（入口本身禁止写 `outputs/`）。
`workflow.json` 记录**实际调用**：`command` / `invocation.command` 取自 `sys.orig_argv`（含解释器与当时的参数），
`invocation.exit_code = 0`，`invocation.via = "cli"`；同时保留私有 `--out` 与 `out_dir`，不伪造成学生命令。
随包这一份是维护侧用 `-X utf8` 启动的，所以它的命令里带该参数；**学生按自己输入的命令记录**，
不带该参数也完全正常——UTF-8 由 `run_v5.py` 对核心子进程强制保证，不依赖父进程参数。

| t（val） | TN | FP | FN | TP | precision | recall | C |
|---|---|---|---|---|---|---|---|
| 0.2 | 71 | 26 | 4 | 19 | 0.422 | 0.826 | **92** |
| 0.5 | 97 | 0 | 23 | 0 | NA | 0.000 | 230 |
| 0.8 | 97 | 0 | 23 | 0 | NA | 0.000 | 230 |

test（t=0.2 冻结）：TN=70 FP=24 FN=7 TP=19，C=118；多数类基线 / t=0.5 / 全拒绝同为 260，全通过 188。
val 排序指标：AUC 0.8570147915732855、AP 0.5164823656796357、Brier 0.1286573954634566；
5 个等宽 bin 的 n = 75/44/1/0/0。

**结论口径**：只描述「本快照、本批次、本代价假设下代价较低」；没有总体最优、没有显著性检验、
没有重复划分不确定性，也没有校准拟合。

## 6 有效输入、坏输入与退出码

`run_v5.py` 只接受 `--out`；数据固定为 `data/photovoltaic_synthetic.csv`（不提供 `--data`，避免换输入）。
`check_v5.py` 要求 `--pred` / `--ref` / `--out` 三个都显式给。

| 情况 | 行为 |
|---|---|
| `--out` 已存在（含空目录）、是文件；指向源目录或其内部、`data/` 及其子孙、随包 `outputs/` 及其子孙；是源目录的上级；父路径是文件 | **exit 2**，不写任何东西（大小写别名同样拒绝） |
| 核心或数据被改（SHA 不符）、缺文件、缺 numpy | **exit 2**，明确报出哪一项 |
| 核心执行失败、未产出预期文件、`rename` 失败 | **exit 3**，清理本次私有暂存，不留正式目录 |
| 发布时目标被别的进程并发创建 | **exit 2**（按拒绝处理），保留那个目标、不覆盖 |
| `check`：缺列、空 `sample_id`、重复 `sample_id`、空 `batch_id`、`y`/`ŷ` 不是 0/1、`p` 非有限或越 `[0,1]`、阈值行重复或网格缺失、`n` 与四格之和/行数不符、**表头已有的可选列留空串** | **exit 2** |
| `check`：`--ref` 的 `t` **原始值**不等于 22 个网格点之一（如 `0.00001`，**不做四舍五入容忍**） | **exit 2** |
| `check`：22 点计数与 `accuracy` / `selected_count` 等正式列、代价与参考表不一致，或 `yhat_selected` 与所选 t 不一致 | **exit 1**，写出差异清单 |

- `y` 只接受字符串 `0` / `1`：`0.5`、`1.0`、空值都被拒绝，不做 `int()` 截断。
- 合法 `p = 0` 或 `p = 1` 允许；合法单类评价集也允许：precision/recall/AUC/AP 不可定义时如实 `NA`，
  Brier 仍计算。`check_summary.json` 的 `na_reason` **按指标分列**：`precision`（所选 t 下
  TP+FP=0，无预测阳性）、`recall`（TP+FN=0，评价集无正类）、`auc`（只有单一类别）、`ap`（无正类）。
  有正类但所选 t 无预测阳性时，`precision` 仍记原因，不因 `n_positive > 0` 就写 `null`。
- `check` 逐行核对参考表**正式列**：`n`（四格之和）、`accuracy = (TN+TP)/n`、
  `selected_count = TP+FP`，以及 `precision / recall / F1 / specificity / cost / cost_per_sample`
  （公开指标按 4 位小数舍入比较）。只比四格、放过这些列，等于允许参考表被改而静默通过。
- **可选列一旦出现在表头，就必须每行都有合法值**：不可定义写显式 `NA`，不能留空串。
  空串会被当作「绕过复算」直接拒绝（exit 2）；只带 `t/TN/FP/FN/TP` 的最小参考表仍然合法。
  需要判断某指标是否真的可定义时，用 `NA` 与 `check_summary.json` 的 `na_reason`，不要删列或留空。
- 数据固定为 `data/photovoltaic_synthetic.csv`，只按原 SHA 接受：这是**有意的最小接口**，
  不是通用训练框架；不提供 `--data`，也不声称对任意数据做语义审计。
- 冻结核心在「无正类」时会返回 0 作为 AP；V5 **不修改**核心的这一正常输出，改由复算入口
  在不可定义时如实记 `NA`，两者不矛盾。

## 7 独立复核（学生可做）

1. **四格与代价**：任取 t，四格相加 = 120；`C = 2·FP + 10·FN` 与表一致。
2. **阈值只来自 val**：`val_predictions.csv` 里 `yhat_selected` 应逐条等于 `1[p ≥ 0.2]`；
   `check_v5.py` 会替你验证这 120 条。
3. **平分取大**：`val_threshold_cost.csv` 里若出现同代价的平台，所选 t 取较大的那个。
4. **不做 refit**：`model.json` 的 scaler/coefs 与 `t=0.2` 同时冻结；test 表就是用它们算的。
5. **train fit 边界**：`split_manifest.csv` 的批次成员固定；μ/σ 只来自 train（见 `model.json` 的 `fit_on`）。

## 8 教学边界

- 合成数据与生成规则**没有物理验证**，不能当工艺窗口、最优配方或合格率结论。
- 没做校准拟合、没做重采样、没做重复划分；KNN / LDA / NB 只作假设对照，**未训练**。
- 理论阈值 `p* = Cfp/(Cfp+Cfn) = 1/6 ≈ 0.167` 需要「概率已校准、两类正确决策代价为 0、无产能约束」；
  本讲的 0.2 是**经验网格选点**，两者不是同一个数，不要互相替代。
- 类权重与重采样只讲「必须在训练折内」这一条边界，本讲不实现、不调参。
- **与第 6 讲的区别**：那里选 λ 后用 train+val 重拟合 306 条；本讲选 t 后**不 refit**，
  否则概率尺度变化会让阈值语义失效。两套协议各自成立，不能互相套用。

## 9 与 V4 的关系（字节事实）

- 核心 `core/lec7_classification.py` 与 `data/photovoltaic_synthetic.csv` 按原 SHA 原样复制，**未改一个字节**。
- 用 V5 入口实跑，15 个核心输出中 **13 个与 V4 课前输出逐字节相同**；
  只有 `run_log.txt`（含真实路径/输出目录）与 `versions.json`（含耗时）不同，另加 `workflow.json`。
- `check_v5.py` 验证 `yhat_selected` 与**所选 t** 逐条一致（不是只与某个单一阈值相容），
  逐行核对 `accuracy` / `selected_count` / `n` 与四位小数指标，并对坏输入、目标保全与并发竞争做处理。
