# 第 3 讲 代码入口（code_v5）：离线快照审计 v1.2

本目录是第 3 讲的**离线核心**：只用 Python 标准库，不联网、不调用 API、不需要凭据。
课堂要完成的「数据卡 + 同式记录判别 + 决策日志」都由它给出可核对的起点。

## 1 目录

```
code_v5/
├── audit_snapshot.py        审计脚本（标准库；本文件）
├── data/                    冻结数据（字节未改，SHA 见下表）
│   ├── mp_be_snapshot.csv        379 行 × 7 列（NOMAD 快照；文件名为历史命名）
│   ├── nomad_eg_gap.csv          同一快照的 4 列逐行投影（不是另一个库）
│   └── nomad_entry_…HFO9A.json   单条 NOMAD 原始 JSON（不在 379 条内）
├── outputs/demo_run/        一次真实运行的完整输出（参考，不是测试垃圾）
├── teacher/                 教师参考（含核对答案，学生版不含）
└── README.md
```

## 2 运行（Windows PowerShell 一行可复制）

```powershell
cd code_v5
python audit_snapshot.py --input "data/mp_be_snapshot.csv" --output "输出/run01" --projection "data/nomad_eg_gap.csv"
```

- 只用标准库；任意工作目录、中文与空格路径均可。
- 输出目录**不得等于输入目录**，**不得已存在**（空目录也不接管；换 `run02` 即可；没有覆盖开关）。
- `--projection` 可省略：省略时若同目录有 `nomad_eg_gap.csv` 会自动核对，否则 `not_checked`。
  **显式给出但文件不存在、缺列、行数或取值不符 → 直接失败或 `needs_review`，不会返回“已核通过”。**
- 失败不留半套结果：先写临时目录，全部成功后才用一次改名发布；改名失败会重试，仍失败则**只清理本次自己的临时目录**并报错，绝不删除已存在的输出目录（含并发出现的目录）。

## 3 输出

| 文件 | 内容 | 谁填 |
|---|---|---|
| `audit.json` | 输入 SHA、379/7/14/379、逐列缺失与有限值、空必填键、ID 完全相同重复/ID 冲突、全行重复、**两列投影相同 48 组/79 行多余**、投影核对状态、化学式分布、空间群、误名列状态 | 工具 |
| `data_with_ids.csv` | 原 379 行全部保留（原始列不动），追加 source=NOMAD、单位、方法/结构=unknown、状态（含待核标记） | 工具 |
| `formula_audit.csv` | 逐式 n / min / max / mean / sd(ddof=0)；**描述统计，不是聚合训练输入** | 工具 |
| `data_card.md` | 数据卡骨架：已核事实 + 待你补的来源、时间、方法、许可 | 学生补 |
| `clean_log.md` | 决策日志骨架（≥3 条六列） | 学生填 |
| `run.md` | 运行记录：脚本路径、工作目录、可复制命令（含引号）、输入/输出、失败与人工修改 | 学生补 |
| `workflow.json` | 任务、验收标准、输入/代码版本、调用参数、真实结果、输出 SHA、独立复核（待填）、失败/改动 | 工具+学生补 |

`workflow.json` 的 `outputs` 只列数据类产物（不含 `run.md`/`workflow.json` 自身），避免自引用。

## 4 数据事实（可由脚本复算）

| 项 | 值 |
|---|---|
| 行 / 列 | 379 / 7 |
| 化学式 | 14（GaN 63、CSi 57、GaP 53、AsGa 53、AlN 50、BN 30，其余 8 式共 73） |
| entry_id | 379 个，互不相同；全行重复 0；ID 冲突 0 |
| 两列投影重复 | 48 组，共 79 行多余（`formula`+`band_gap` 相同、ID 不同） |
| 带隙 | 0—9.587 eV；<1e-6 有 36 条；四档 36 / 107 / 146 / 90（教学分箱） |
| 密度 | 0.473—6.911 g/cm³ |
| energy_above_hull | 374 缺失，5 条有值且全为 0；**历史误名列** |
| 空间群 | 6 个有效取值 + 1 条缺失 |

`mp_be_snapshot.csv` 的 SHA256：`4d99dbbfddb763ffe45e8c206b6d02848f28810ad1692049c6699fadd9fee68b`
`nomad_eg_gap.csv` 的 SHA256：`166edc1597faa6aa2bd4d4f7011a07e7a406cd61d41aad2a7e60e59bf152cfb3`

## 5 误名列的边界（必读）

`energy_above_hull` 这一列**不是凸包能**。历史脚本把
`results.properties.geometry_optimization.final_energy_difference`（末两步总能差，J）直接改名成它，
并对 `abs(x) < 1e-6` 在换算单位之前置 0。因此：

- 5 个 0 不能恢复成真实优化能差，也不能据此判断收敛；
- 不要用它做稳定性筛选、特征或模型标签；
- 需要真实凸包能时，另查 Materials Project 的 `energy_above_hull` 概念与出处，不混进本快照。

## 6 历史抓取脚本（课堂不运行）

本讲根目录随仓库公开 `fetch_snapshots.py` 与 `fetch_targeted.py`，用于说明冻结快照如何从 NOMAD 官方 API 真实抓取：`fetch_targeted.py` 复用前者的 `post / walk_leaves / pick` 做定向多化学式查询，并演示 `available_properties` 预筛、`required.include` 只投影、J→eV 与 kg/m³→g/cm³ 换算。两脚本按历史字节冻结，脚本注释里的“HW1 Task 1.2”按当前 HW3 / TASK1 口径理解；运行会联网并写入 `code/`，课堂核心不执行，评分只用本目录离线快照。

## 7 环境说明

- **已验范围**：`audit_snapshot.py v1.2.0` 在本机 Python 3.14.5 下用标准库跑通（379 行，输出见 `outputs/demo_run/`）；
  空 formula/entry_id、坏数值、空文件、缺列、输出目录已存在、显式坏投影、行数/取值不符、中文空格路径均已实测；
  并发保护另做受控注入：rename 持续失败且另一 writer 在期间创建目标时，目标字节不变、退出 3、无残留临时目录。
- **未验范围**：`environment.yml` 里的 numpy/pandas/scikit-learn 组合未逐包复验；
  `mp-api` 需要联网与 Key，本讲不要求，**V5 核心不实现联网查询**（文档仅示意）。
- 原 `mi` 的 macOS/arm64 导出不能当 Windows 环境锁；旧的示例 1/2/3 已冻结、未全部重跑，
  只作历史材料与课堂审查反例，不作为评分依据。
