# 第 13 讲代码说明（offline CPU，NumPy only）

`lec13-gp-v1`：正态共轭、GP 条件预测、加点更新、核/噪声敏感性、覆盖、失配与外推、训练 LML。
数据为无量纲教学合成，**不是** DFT、实测带隙、器件 PCE 或真实材料 GP 训练。

## 1 环境

- Python 3.14.5、NumPy 2.4.6（本机实测；脚本只用标准库 + NumPy）
- 不安装 GP 库、不联网、不加载外部权重；不需要 `-X utf8`，也不改系统编码
- 中文/空格路径已实测。**命令分两种工作目录**：
  - 在讲次根目录运行：保留 `code/` 前缀（本节与第 2 节示例都按这个写法）；
  - 在 `code/` 内运行：去掉 `code/` 前缀，例如 `python run.py --out "运行/L13-01"`。
  - `--out` 的相对路径按当前工作目录解析；两种写法不要把 `code/` 叠加两次。

## 2 命令

    python "code/run.py" --out "运行/L13-01"
    python "code/update.py" --out "运行/L13-02"
    python "code/sensitivity.py" --out "运行/L13-03"
    python "code/check.py" --run-dir "运行/L13-01" --report "复算/L13-01.json"
    # 可选：把两个小入口的输出也纳入复算（写在一行，Windows PowerShell 不用反斜线续行）
    python "code/check.py" --run-dir "运行/L13-01" --update-dir "运行/L13-02" --sensitivity-dir "运行/L13-03" --report "复算/L13-all.json"

- `--out` 必须是**全新目录**；已存在直接拒绝（exit 2），不覆盖旧结果。
- 三入口共用 `core/lec13_data.py` 严格加载器：列/行数/角色/ID/跨文件冲突/冻结 x/T/true_f/噪声一致性；
  诊断角色不能喂训练，诊断真值不参与 fit 或核选择。
- 任务书只以 `code/meta.json` 的发布前元数据（路径/SHA/bytes）记录；**运行不依赖外部项目目录或整份任务书**。
- 先写私有暂存（`.<name>.stage-*`），成功后一次 rename 发布；同步盘短暂锁只做有界重试，
  **不再退化 copytree**；仍失败则清自己的暂存并 exit 3，绝不动竞争者已发布的目标。
- `check.py --report` 也走暂存 + 不覆盖发布：拒绝写入 `code/`、`data/`、run/update/sensitivity 目录、
  协议或已有报告；写入失败不改写旧文件。
- 退出码：0 成功；2 数据/协议/路径错误；3 写盘错误。
- 默认 Windows 控制台（GBK）下，终端标签用 ASCII `ell`/`sigma_n`/`matern32`，不会因 `ℓ` 触发
  `UnicodeEncodeError`；CSV/SVG/JSON 仍用 UTF-8 原科学符号。成功发布后 exit 0，不必删除重跑。
- 受限执行环境若把系统 `%TEMP%` 设为不可写，`check.py` 的临时目录会以 OSError/WinError 5 结束并 exit 3；
  这是环境证据，不是复算项失败，也不通过 copytree/删竞争者绕过。

## 2b 只跑一个预定方案（对照，不改冻结主结果）

    python "code/sensitivity.py" --out "运行/L13-03b" --kernel rbf --length-scale 0.6 --sigma-n 0.08

- `--kernel/--length-scale/--sigma-n` 必须同时给出；只接受协议预定值：
  RBF ℓ=0.08/0.2/0.6，Matérn3/2 ℓ=0.2，σ_n=0.02/0.08/0.2。
- 单方案输出 `sensitivity.csv`（1 行）、`sensitivity_curves.csv`、`sensitivity_summary.json`、
  `config.json`、`sensitivity_selection.svg`、`workflow.json`；`config.json` 记录实际配置与 `config_sha256`。
- 这是原 P31 6 分钟 / P32 4 分钟内的**个人操作（必做）**：各选一个预定核/ℓ 与一个预定 σ_n，
  改配置、运行、看对应图；不另加时、不新增报告/评分/参数组合。
- 不改 `protocol.json` 原件、不改 seed/数据/主结果；允许改的只有这三个 CLI 字段，且只接受上述预定值。
  默认全量表仍完整报告；自创数据或预定集合外探索才是选学。非法值 exit 2 并列出允许集合。

## 3 数据（`code/data/`，只读输入）

| 文件 | 内容 | 角色 |
|---|---|---|
| `training_initial.csv` | O01—O05，5 行 | 初始 fit；更新/敏感性/训练 LML 也含这 5 点 |
| `new_observation.csv` | O06（x=0.60，1 行） | 更新/敏感性/训练 LML 的第 6 点；不是“只给 update” |
| `diagnostic_grid.csv` | D000—D100，101 行，含 true_f 与 y_new | 只作诊断，不喂 fit/不选型 |

生成顺序（`make_data.py`，seed 202613）：先 6 个 `standard_normal`（O01—O05 + O06），再 101 个（D000—D100）。
真函数 `f(x)=0.4+0.6sin(2πx)+0.3x`，真噪声 std 0.08；T=400+200x 只是示意映射。
`make_data.py` 已存在且内容一致则不覆盖；不一致拒绝。

## 4 协议（`protocol.json`）

- 版本 `lec13-gp-v1`，任务书 SHA256 绑定 `60c0ee29…5d71`。
- 模型：m=0.5、σ_f=0.8（方差 0.64）、RBF ℓ=0.2、σ_n=0.08（方差 0.0064）。
- 敏感性：RBF ℓ=0.08/0.2/0.6、Matérn3/2 ℓ=0.2；噪声 σ_n=0.02/0.08/0.20。
- 失配：jump 0.7 at x≥0.58，模型 ℓ=0.6、σ_n=0.02；外推 x∈[−0.5,1.5]。
- LML：RBF 三档 ℓ，训练 6 点，平局按 0.08→0.2→0.6。
- `protocol.json` 在任何数值运行前写定；不得据结果改 seed/点/核/噪声。

## 5 输出（`outputs/`，16 个文件，全精度）

| 文件 | 内容 |
|---|---|
| `conjugate.json` | 两步后验、95% 参数/预测区间、证据密度、离散归一化表、密度曲线 |
| `gp_initial.csv` / `gp_updated.csv` | 101 点：μ、var_f、var_y、上下界、true_f、y_new |
| `kernel_comparison.csv` / `noise_comparison.csv` | 4 核 / 3 噪声：覆盖、宽度、MAE/RMSE、LML |
| `coverage.csv` | 7 个唯一方案 × f/y 两对象（16 行，含复用标记），分母 101 |
| `lml.csv` / `lml.json` | 三项、合计、选中 ℓ |
| `mismatch.csv` | 101 点 jump 真值、均值、潜带、区间标记 |
| `extrapolation.csv` | 101 点外推均值/方差/带 |
| `samples_prior.csv` / `samples_posterior.csv` | 51 点 × 3 样本 + 均值 |
| `kernel_curves.csv` | RBF 三档与 Matérn 的核曲线 |
| `sensitivity_curves.csv` | 6 个唯一方案的均值与潜带 |
| `summary.json` | 关键数值、覆盖（含 7 个唯一方案/2 行复用标记）、LML、失配、外推、oracle、边界 |
| `workflow.json` | 任务/协议/代码/数据/输出 SHA、环境、耗时、命令、失败与人工修改（均为空） |

## 6 实现要点

- Cholesky + 两次三角求解；**无显式 inv**。
- `C=K(X,X)+σ_n²I`；`V=L⁻¹K(X,X*)`；`V_f=K(X*,X*)−VᵀV`；`V_y=V_f+σ_n²` **只加一次**。
- jitter 只用于训练分解：先 0，再 `σ_f²×[1e−12,1e−10,1e−8]`；本讲实际为 0。
- 小负方差/特征值：低于 −τ 报错，仅 `[−τ,0)` 裁 0 并记录（本讲无裁剪）；τ=1e−10·max(1,σ_f²)。
- 输入：bool/字符串/NaN/Inf/错维/错长/未知 kernel/重复 ID/角色非法均报错；σ_n=0 且重复输入向量一律拒绝
  （多维同样按完整向量判重）；中间量/核/α/μ/LML/采样非有限一律 DataError。
- tau 与每个 jitter 候选用同一严格数值类型校验（拒 bool/字符串），再用校验后的值计算；
  tau 必须正有限且不超过冻结上限；jitter 候选必须非负、严格递增、≤1e-8。
- σ_f/σ_n/length_scale 先核对 float64 表示范围再平方：`1e308` 这类“有限但平方不可表示”的值
  直接 DataError，不承诺任意大数皆可建模。
- 初始 fit 只用 O01—O05；update、sensitivity 与训练 LML 用 O01—O06；
  诊断文件始终不参与 fit 与核/超参选择。

## 7 已执行与未复现

- 已实际运行：`run.py`、`update.py`、`sensitivity.py`、`check.py`
  （基础 113/113；把 update/sensitivity 示例纳入复算 120/120）。这是作者复算，不是 Codex 独立验收。
- `check.py` 对 `gp_initial.csv`、`gp_updated.csv`、`mismatch.csv` 与 `diagnostic_grid.csv` 做逐点身份/schema 检查：
  必需表头、101 行、D000—D100 非空唯一且与 x=j/100 一一对应、数值列有限；重复 ID 或错 x 映射会 FAIL（exit 1），
  不只比行位置、SHA 或数值。
- 行数/维度不符属**结构失败**：`grid_schema` 记录行数检查后立即抛 `DataError`（exit 2），
  `require_aligned` 在读取后再兜底一次；不会继续做 100 维与 101 维的逐点相减。
  stderr 写明“行数不符：实际 N 行，应为 101 行（文件 …）；结构校验失败，停止后续逐点对齐与方差比较”，
  不出现 NumPy 广播 Traceback、也不写出半成品报告。
- `check.py` 的 `gp_update.psd_before` / `psd_after` / `psd_drop` 分别算 V_before、V_after
  与真正的 V_before−V_after 最小特征值；旧版只算 V_after 却命名 psd_drop，本轮已拆开。
- `update.py` 输出 `gp_updated.csv`、`update_summary.json`、`update_plot.svg`、`workflow.json`；
  `sensitivity.py` 默认全表输出 `sensitivity.csv`、`sensitivity_curves.csv`、`sensitivity_summary.json`、
  `config.json`、`sensitivity_kernel.svg`、`sensitivity_noise.svg`、`workflow.json`；
  单方案对照输出同样的表/曲线/摘要/配置，图名为 `sensitivity_selection.svg`。
- 两张敏感性 SVG 均画各自 95% **潜函数带**（浅色）与均值；噪声图不把 σ_n 画成未来观测带。
  `update_plot.svg` 画加入前/后两条 95% 潜带。
- 未复现：`worked_examples` 原 Notebook —— pyproject 要求 Python≥3.11,<3.13，本机 3.14 不在范围；
  原 Notebook 含显式 inv、σ_f 未平方、noise 命名/方差不清、预测 jitter/广播等问题，本讲不照抄。
- 未使用 GP 库/外部权重；不声称“跑通原仓库”。

## 8 结果边界

- 单条确定函数、一次噪声实现、固定 101 点网格；覆盖比例是诊断，不是总体 95% 保证。
- 逐点边际带，不是联合同时带；固定超参，不含超参不确定性。
- 高方差不等于可靠 OOD 识别；LML 是训练边际似然，不是校准证书。
- `check.py` 的负面/篡改测试覆盖角色混入、重复 ID、缺列、重复表头、非数值、错行数、有限性，
  以及 `tau='1e-10'`、`jitter_scales=('1e-12',)`、σ_f/σ_n/length_scale=1e308 五类参数边界；
  这些边界只认 DataError（OverflowError/TypeError 不算通过）。它仍不是独立第三方验收。
- 作者缺行负例（不随包分发）：复制 `code/outputs`，删 `gp_initial.csv` 或 `gp_updated.csv` 末行，
  并按真实新字节更新 workflow 中该文件的 `bytes`/`sha256`；`check.py` 必须 exit 2、不写报告、
  无 Traceback/广播异常，且 stderr 同时出现“行数不符”与“结构校验失败”。
  判定口径不是“退出码非零”：四项同时成立才算通过。
