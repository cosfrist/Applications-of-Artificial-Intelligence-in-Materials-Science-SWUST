# 第14讲代码与数据说明（V5）

本目录是“贝叶斯优化、主动学习与实验决策”的离线 CPU 教学包。所有数值由本机 NumPy 运行产生；
材料任务是无量纲教学合成代理，**不是** PCE、eV、DFT、真实实验或 NOMAD 数据拼接。

## 1 环境与路径

- Python 3.14.5 / NumPy 2.4.6（作者实测；代码只用标准库 + NumPy，不需要 Optuna、GPU、API、联网）。
- 在讲次根目录直接运行；中文/空格路径已实测。命令均为**单行**，Windows PowerShell 可直接复制，
  不需要 `-X utf8`、`PYTHONUTF8` 或反斜杠续行。
- 输出目录必须是全新目录；程序先写私有暂存，成功后一次 rename 发布；已存在直接拒绝。

## 2 入口

    python "code/run.py" --out "运行/L14-ALL"
    python "code/replay.py" --out "运行/回放"
    python "code/acqcheck.py" --out "运行/采集"
    python "code/tuning.py" --out "运行/L14-T0"
    python "code/manual_fill.py" --out "运行/回填" --input "code/data/manual_fill_legal.csv"
    python "code/selfcheck.py" "运行/回放"

- `run.py`：五组 × 四策略，各 12 请求；20 campaign/240 请求/480 事件。
- `replay.py`：课堂组 1 四策略；输出含 `summary.mode="replay"`，可直接交 `selfcheck.py`。
- `acqcheck.py`：`acquisition_check.py` 的短别名；A—E 手算与边界。异常边界与直接入口一致：
  坏协议/坏数据 exit 2、写盘失败 exit 3，均为可读中文，不因是短别名就冒 Traceback。
- `tuning.py`：默认全链（24 折 + 1 最终重拟合）；也可 `--trials-only` 与
  `--evaluate-final --trials 运行/L14-T1 --out 运行/L14-T2` 两步；三者输出目录必须不同。
- `manual_fill.py`：合法样例 exit 0；错误/部分失败 exit 1，报告仍写出并标 `partial`。
- `selfcheck.py`：包装 `check.py`；回放或全量都可；省略报告名时写 `复算/<run名>-check.json`。
  分步调参把 `--tuning-dir` 指向 T2（`--evaluate-final` 的输出）即可：selfcheck 按 T2 `workflow.json`
  登记的上游指纹自动定位并核对 T1，不需要手工拼接；也可显式 `--tuning-dir T1 --tuning-final-dir T2`。
  两条路线都实跑通过；只给回放/调参时按传入项计数（如 320/320），带齐采集/回填为 332/332。
  错误与 `check.py` 同策略：`DataError`/结构错 exit 2、写盘错 exit 3，均为可读中文，不冒 Traceback。

## 3 协议契约（lec14-bo-v1）

`protocol.json` 是**冻结主例**的完整声明，`core.load_protocol()` 在任何运行前校验；
不合规一律 `DataError`（exit 2），不会等到执行中途才 KeyError/TypeError：

- 结构：顶层与 `gp`/`acquisition`/`budget`/`candidates`/`service`/`oracle`/`tuning`/`pareto`
  必须是对象；`initial_designs`/`strategies`/`lambdas`/`feasible_ids`/`points` 必须是数组且长度固定。
- 数值：逐元素严格数值，`true/false`、`"0.01"`、`"abc"` 一律拒绝，不做隐式 `float()`。
- 声明即执行（本版本固定，不接受的其它值）：
  `gp` mean .5/σ_f .8/ℓ .2/σ_n .08/RBF；`kappa=2`、`ei_xi=.01`、`tie_abs_tol=1e-12`；
  `zero_sigma.threshold=1e-12`（实现用同一常量走确定性分支）；预算 12 = 3+9、单位成本 1、总预算 12、
  失败照收费/不训练/不自动重试/pending 占预算；`feasible_ids` 严格唯一有序 C004—C036；
  五组初始点与 `random_seed` 固定；`predeclared_failure_ids=[C012]`、`fixture_ids=[C012,C028]`、
  `delay_ticks={C028:2, default:1}`；`oracle` σ=.08、seed=202614、单次实现；
  `tuning` 60 行/20 组/48+12、4 折、λ 六值、24+1=25 次拟合、seed 20261499；Pareto P1—P6 与
  `front_expected=[P1,P2,P4,P5]`。
- 只对本讲冻结主例负责，不声称可泛化到任意实验配置；改任何一个被实现写死的值都会被拒绝，
  避免“协议写 A、程序按 B 跑”。旧冻结原件与唯一一次 `fold_rule` 文字勘误见
  `code/meta.json` 的 `protocol` 段（科学参数未变）。

## 4 数据与冻结身份

- `data/candidates.csv`：41 个候选 C000—C040，x=i/40，T=400+200x，可行 C004—C036（33）。
- `data/oracle.csv`：f、eps、y；seed 202614 一次生成 41 个 standard_normal；加载器核 ID 唯一/完整覆盖、
  `y=f+0.08eps` 且 eps 与 seed 序列一致。
- `data/initial_designs.csv`：五组各 3 点、slot/ID/seed 与 `protocol.json` 精确一致。
- `data/pareto_points.csv`：P1—P6 精确教学合成值；P2/P5 重复向量保留。
- `data/tuning.csv` + `tuning_dev.csv`（48 行/16 组）+ `tuning_test.csv`（12 行/4 组）：
  trial 只读 dev；test 在选择冻结后读一次。
- `data/manual_fill_legal.csv` / `bad.csv` / `mixed.csv`：回填合法、错误、同候选一好一坏。
- `data/repeat_fixture.csv`：同条件三次重复 + 异条件一行；不重抽主 oracle。
- `protocol.json` 在任何标签生成前冻结；`tuning.fold_rule` 有一次**文字勘误**（不改科学参数），
  旧协议与 amendment 记录在制作私有目录。

## 5 信息隔离与时序

- 策略只接收公开特征与 `status=available` 成功标签；oracle 由服务/事后评估器持有。
- 学生离线包里的 `oracle.csv` 仍可人为打开；这是可审计教学回放，不宣称密码学保密。
- 请求先记 `pending` 并扣费；`available_tick` 后才记录成功标签或失败。C012 预冻失败（label null、
  不训练、不自动重试），C028 需 2 tick。主程序串行等待，不称异步优化。
- 每策略 12 次请求含 3 初始与失败；失败照收费；pending 占预算。

## 6 采集与选择

- GP 固定 m=.5、σ_f=.8、ℓ=.2、σ_n=.08；C=K+σ_n²I；潜函数方差与 future variance 分开。
- UCB=μ+κσ（κ=2）；LCB=μ−κσ 取 argmin；EI/PI 用 h=b+ξ（ξ=.01），Δ=μ−h。
- σ≤1e−12 走确定性分支：EI=max(Δ,0)、PI=1[Δ>0]、UCB=μ。
- **σ>1e−12 且 Δ=0：PI=Φ(0)=0.5**，不是 0；D（σ=0）才是 0。
- 分数最大值的 1e−12 内取字典序最小 ID；保留真实分数，不按展示取整。
- 空池/预算不足给明确 `stop_reason`；NaN/Inf、负 σ、bool/字符串、重复 ID 一律 DataError。
- `bo_next_point`/starter 的策略参数只接受 `ucb/ei/pi`；`BAD`、空串、`None`、`Ei`、`random`
  在计算前就报 `DataError`，不会把 dict 查键漏成 KeyError。

## 7 输出

- `campaigns.csv`：每请求 repeat/strategy/phase/request_index/query_id/decision/request/available/
  status/label/b/h/μ/σ/费用/剩余/best/stop_reason 与选择前 available 与训练样本数。
- `events.csv`：requested（pending）与 available/failed 两事件。
- `eligible_scores.csv`：每次自适应决策的全部 eligible 候选 μ/σ/UCB/EI/PI。
- `best_curves.csv`、`stats.csv`、`summary.json`、`fixture.csv`、`teaching_state.csv`、
  `acquisition_cases.csv`、`pareto.csv`、`repeat_fixture_summary.json`。
- `tuning/`：trials/folds/costs/failure_fixture/selection/selection_seal/final_test/predictions/
  test_perturbation。
- `manual_legal|bad|mixed/`：校验 JSON 与按行身份导出的 validated CSV。
- 五张对外 SVG 的坐标约定：`best_group1`/`best_mean5` 横轴为整数请求 0—12（第 0 次无观测，
  不画伪 best）；`tuning_cv` 横轴是六个 λ 的分类刻度（含 λ=0，非等距连续轴）、纵轴 5 位小数；
  `pareto` 标 P1/P2-P5/P3/P4/P6 并保留重复向量；`acquisition_curves` 的浅色带在图例与脚注都标明
  是**潜函数后验 μ±2σ**，不是 future-y 带也不是采集值范围。所有图与 `code/outputs/*.csv` 同源。

## 7.1 HW4 starter 的输出保护

- `HW4-V5/starter/gp30.py --out` 必须是**全新目录**：已存在 → exit 2 可读拒绝；
  受保护路径（starter 自身、`code/`、`HW4-V5/`、`HW4-V5/lec13-gp/` 及其祖先/子树）→ exit 2；
  先写私有暂存再一次原子 rename，失败只清自己的暂存，并发时恰一个成功、不覆盖他人结果。
- 每次成功发布写 `gp30_workflow.json`（脚本/带入核心/输入数据/输出 SHA 与受保护清单），
  便于复核；不改 `lec13-gp/` 的核心/数据/协议一字节。
- 坏数据/坏协议在 `gp30.py` 直连与 `bo_hw4.py --gp30` **两个入口都是 exit 2**（可读中文、无部分输出）：
  gp30 复用第13核心，它的 `DataError` 与第14核心不是同一个类，已在入口内收口，不漏成 Traceback。

## 8 已执行与边界

- 作者实跑：run/replay/acqcheck/tuning（全链与两步）/manual_fill/selfcheck 全部通过；
  全量 selfcheck 332/332，回放 98/98。
- 这是作者复算，不是独立第三方验收。
- 教学合成单函数、单噪声、固定 41 点与 12 请求；不构成真实材料实验、总体 95% 保证或普遍 BO 优越。
- 本机无 Optuna，不安装；`tuning.py` 默认 T0 全链是“超参选择与测试隔离”的 NumPy 24+1 等价路径，
  不是 TPE/GPSampler 实跑。已有合法环境可选真实 Optuna，两条执行路线同一 15 分；
  T1 分步用 `--trials-only`，T2 用 `--evaluate-final` 封存 test（CLI 无额外封存旗标）。
- 原 Bgolearn/Notebook/HEA 数据未安装、未运行，不冒复现。
