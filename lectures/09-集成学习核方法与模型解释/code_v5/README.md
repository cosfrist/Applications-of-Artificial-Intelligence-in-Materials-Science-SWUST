# 第 9 讲 V5 代码包说明

> 冻结核心 `lec9_models.py`、冻结独立检查器 `student_check.py`、冻结数据两份，
> 原字节不改；V5 只新增两个安全入口 `run_v5.py` / `check_v5.py` 与真实运行输出。

## 1 目录

| 路径 | 说明 |
|---|---|
| `run_v5.py` | 运行入口（v1.0.1）：`full` / `single` / `development` |
| `check_v5.py` | 检查入口（v1.0.1）：只收 `full`，独立复算 90 项 |
| `core/lec9_models.py` | 冻结核心 `f0c0714d…`（不 import 第三方 ML 库，仅 NumPy） |
| `core/student_check.py` | 冻结独立检查器 `ef549bde…`（不 import 核心） |
| `core/data/nomad_snapshot.csv` | 冻结快照 `166edc15…`（379 条 / 14 式） |
| `core/data/element_properties.csv` | 冻结元素表 `35d43a8c…` |
| `outputs/` | **本轮 V5 入口真实运行**的完整目录（23 输出 + 4 审计 + `workflow.json`） |

## 2 四条命令（包根；路径整体加引号）

```powershell
python "code_v5/run_v5.py" --mode full --output-dir "学生运行/完整01"
python "code_v5/run_v5.py" --mode single --protocol group --outer-fold 0 --output-dir "学生运行/单折01"
python "code_v5/run_v5.py" --mode development --output-dir "学生运行/开发01"
python "code_v5/check_v5.py" --run-dir "学生运行/完整01" --output-dir "学生运行/复算01"
```

| 模式 | 输出 | 说明 |
|---|---|---|
| `full` | 23 输出 + `rf_audit/`(4) + `workflow.json` | 两协议 5 折模型评价 + 开发解释（约 18 s） |
| `single` | 11 输出 + `rf_audit/`(4) + `workflow.json` | 一个外层折的模型层，**不完整** |
| `development` | 12 输出 + `rf_audit/`(4) + `workflow.json` | 只跑开发解释诊断 |

## 3 目标保护与退出码

- 目标必须**不存在**；空目录、文件、符号链接都拒绝。
- 拒绝写进 `code_v5/`（含 core、data、课前 `outputs/`，以及**尚不存在**的子目录）、原 `code/`；
  也拒绝写进/包含本次输入 run 目录。路径比较不分大小写（Windows 别名同样拦住）。
- `run_v5` 先建目标父目录，暂存目录建在**目标父目录**内；`check_v5` 不预建目标父目录，
  暂存目录取 `out.parent` 最近的**已存在祖先**（父目录已存在时即父目录）。两者都在同一卷内，
  成功后一次 `os.rename`；发布遇到 Windows 共享冲突（5/32/33）做 4 次有限重试，
  仍失败则报 3 并保全既有目标。
- 退出码：

| 码 | 含义 |
|---|---|
| 0 | 成功 / 全部检查通过 |
| 1 | 有检查不通过（报告仍写出） |
| 2 | 参数 / 保护 / 输入错误（不写报告） |
| 3 | 建目录、调用核心、收集输出、写 workflow、写报告、发布的 OSError（可读诊断，不抛 traceback） |

## 4 workflow.json 记什么

`full` 运行结束后由入口写入，包含：

- `schema=lec9-v5-workflow/1`、`lecture=9`、`task`、`mode`、`protocol`、`outer_fold`、`exit_code`；
- `seeds` 七组：`outer_random 2029`、`outer_group 2030`、`inner_base 2031`、
  `cart 9040`（内层候选）、`refit 9041`（外层重 fit）、`permutation 9042`、`development 9043`；
  `seed_rules` 给出每组的具体规则；
- `inputs` 两路径 + SHA；`code` 四 SHA：核心、冻结检查器、本入口、**检查入口 check_v5.py**；
- `coverage`：379 条 / 14 式 / 2274 行 OOF / `complete_oof` / `includes_development` / 各折评价数；
- `versions`：Python、NumPy、平台；`started_at_local` / `finished_at_local` / `elapsed_s`；
- `outputs`：逐文件 bytes/SHA；`acceptance.status=pending_independent_review`（运行记录不是验收）。

## 5 check_v5.py 检查什么（90 项）

1. **workflow 绑定**：schema/任务/模式（只收 full-all-foldnull）/exit_code/两输入 SHA 与路径/
   四代码 SHA（含检查入口自身）/七种子与规则/覆盖 379-14-2274/includes_development/
   固定文件集（23 输出 + 4 审计 + workflow）/逐输出 bytes 与 SHA；并与 `versions.json`、
   `data_card.json`、实际数据交叉核对。
2. **从冻结成员与数据重建**：379 条四特征、外层/内层折；逐折 scaler（均值/总体标准差）、
   均值模型、Ridge 系数与截距；6 个 λ 的内层全精度 pooled MAE 与选型（并列取较小 λ）；
   三模型逐条 OOF 与 `oof_predictions.csv` 比对（RF 用**审计森林**前向预测）；
   8 组 RF 内层全精度分数与选型（并列取网格前序）；外层森林 meta 的 params/stage/fit_indices/seed。
3. **开发解释**：group 外层 0 → inner0 的 194/90 成员（7 式 / 4 式；外层 284 条 11 式）、
   开发森林 meta、基准 MAE、40 次置换（逐次与摘要）、4 点 PDP、相关矩阵。
4. **调用冻结 `student_check.py`**：2274 行 OOF、6 组指标、成员与解释底表。

会话口径：`inner_cv_scores.csv` 是四位显示，比较按 `f"{x:.4f}"`；**选型用本脚本重算的
全精度值**，不用四位 CSV 重新判并列。RF 内层分数由审计森林前向预测得到，**不重训森林**。

已知边界：本脚本验证的是「与冻结协议/数据/底表自洽」，不等于可外推到新家族；
`single` / `development` 没有完整 OOF，按输入错误（2）拒绝。

## 6 输出与 V4 的关系

`outputs/` 不是复制旧目录，而是本轮入口真实运行的结果。与 V4 `code/outputs/` 逐字节比对：
19 个输出完全相同（23 个输出中另外 4 项仅路径/计时不同）；`data_card.json` 仅 `input_file` 路径；`fold_metrics.csv` 仅 `seconds` 列；
`run_log.txt` / `versions.json` 含路径与耗时；`rf_audit/` 两个 gzip 文件**解压内容逐字节相同**
（仅 gzip 头时间戳不同）。科学数值、折成员与树结构未变。

## 7 本轮失败与修订（如实记录）

- 首审：3 个 workflow 坏例与 7 个语义坏例在刷新文件 SHA 后仍错误通过；2 处 OSError 未按 3 退出。
- 二次复验补两处：① 失败详情含 `ŷ` 时，默认 GBK 控制台打印会抛 `UnicodeEncodeError`；
  ② `fold_models.json` 根为 `[]` 时 `.get` 抛 `AttributeError`。已分别改为控制台安全输出
  （`ŷ`→`yhat`、不可编码字符替换）与非 dict 根友好失败（`fold_models.root` 等）。
- 复验：原 10 例 + 缺字段/坏 JSON/错类型/NaN + 根为列表/字符串（fold_models / development_model /
  data_card）+ 故障与竞争 4 例 + 正例 = **24/24** 按预期（1/2/3/0），无自身 traceback。
- 检查器不重训模型、不改输出；所有负例只在私有副本上进行；不需要 `-X utf8`。
