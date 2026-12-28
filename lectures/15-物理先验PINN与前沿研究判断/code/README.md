# 第15讲代码与数据说明（V5）

本目录是“物理先验、PINN 与前沿研究判断”的离线 CPU 教学包。所有数值由本机 NumPy 运行产生；
热扩散是**教学合成算例**，不是某真实材料的热物性拟合，也不是 DFT/实验/文献数据拼接。

## 1 环境与路径

- Python 3.14.5 / NumPy 2.4.6（作者实测）；只用标准库 + NumPy，不需要 torch、GPU、API 或联网。
- 在讲次根目录直接运行；中文/空格路径已实测。命令均为**单行**，不需要 `-X utf8`、`PYTHONUTF8` 或反斜杠续行。
- 输出目录必须是全新目录；程序先写私有暂存，成功后一次 rename 发布；已存在直接拒绝。

## 2 入口

    python "code/run_train.py" --out "运行/L15-训练"
    python "code/diagnose.py" --weights "code/outputs/train/weights/step5000_balanced.json" --out "运行/L15-b"
    python "code/check.py" --run-dir "code/outputs/train" --report "复算/L15-check.json"
    python "code/zero_fixture.py" --out "运行/L15-零解"
    python "code/inverse_demo.py" --out "运行/L15-反演"
    python "code/run_workflow.py" --out "运行/L15-工作流"
    python "code/make_data.py" --out "运行/L15-点表"     # 作者生成用；学生不需要
    python "code/make_data.py" --check "code/data"       # 只核现有正式点表
    python "code/selfcheck_grad.py" --out "运行/L15-梯度自检"

- `run_train.py`：三权重方案各 5000 次全批量 Adam；写初末权重、51 行日志、861/41/42 诊断与指标。
- `diagnose.py`：用已保存权重做推理诊断，课堂不必全员重训；输出与训练诊断同列同值。
- `check.py`：独立复核（另写前向 + 中心差分），逐行核 861/41/42 全部字段与 ID；
  workflow 的 inputs/code 优先用包内 `rel` 定位（绝对 `path` 只作审计），换机/换目录仍可核；
  行数或 ID 不符时先记结构失败、跳过数组比较，给完整报告 exit 1（不冒广播 Traceback）；
  坏路径/坏 run/报告位于 code/ 或已存在 exit 2，写盘失败 exit 3。
- `zero_fixture.py`：v≡0 的解析失败函数，PDE/BC=0 但 IC 失败；不是训练结果。
- `inverse_demo.py`：x=L/2 两时点温差比反演 alpha；显式 `--out`；含噪声、非正 u、t2≤t1、
  u2>u1（升温比会得负 alpha）与 u2=u1（零衰减）的可读拒绝。
- `run_workflow.py`：真实执行 before/correct/intentional_bad 三版；三版预期 run/test 为 0/1、0/0、0/1，
  任一不符即 exit 2，不标 fixture 完成。三个 fixture 脚本自身也要求全新目录、拒绝 `code/` 内输出、
  经暂存原子发布，不覆盖已有 CSV。

## 3 协议契约（lec15-heat-v1）

`protocol.json` 是**冻结主例**的完整声明，`core.load_protocol()` 在任何运行前校验；不合规一律
`DataError`（exit 2），不静默忽略字段：

- 物理：L=0.001 m、t∈[0,1] s、T_ref=293.15 K、ΔT=20 K、alpha=1e-7 m²/s、t0=1 s；
  无源项/对流/相变；角点兼容。
- 无量纲：Fo=alpha·t0/L²=0.1；v=u/20；r=(20/t0)R=20R（K/s）。
- 网络：2—16—1、tanh、65 参数；init 用 `default_rng(20261515)`：W 的每个元素均值 0、标准差 √(2/18)
  （NumPy normal 第二参数是标准差；等价 W~N(0,2/18)，2/18 是方差），a 均值 0、标准差 √(2/17)，
  b=0、c=0；三方案从同一初值字节复制。
- 训练：内部 144（i/13,j/13）、IC 21（i/20）、BC 42（左右各 21，j/20）；Adam lr=0.003、
  β=(0.9,0.999)、eps=1e-8、恰 5000 次、全批量、无早停/调度/裁剪/weight decay。
- 权重：(1,0,0)、(1,10,10)、(100,1,1)，顺序固定；名称只描述预设，不含“最佳”含义。
- 诊断：内部 861（(i+.5)/41,(j+.5)/21）、IC 41（i/43）、BC 42（j/23，左右各 21）；
  与训练点不重合。
- 反演：x=L/2、t1=0.2 s、t2=0.8 s、alpha=−L²ln(u2/u1)/(π²(t2−t1))。

## 4 手工解析导数（未装 torch，不冒 autograd）

- 前向：v=c+Σ a_j tanh(wx_j ξ+wt_j τ+b_j)。
- 令 q=tanh z：p1=1−q²、p2=−2q p1、p3=−2+8q²−6q⁴。
- v_τ=Σ a p1 wt；v_ξξ=Σ a p2 wx²；R=v_τ−Fo v_ξξ。
- 参数梯度由链式解析推导，`core.loss_and_grad()` 返回 65 维解析梯度；`check.py` 另写前向与损失作
  差分参考（生产解析梯度是被检对象，不作参考），用中心差分核坐标导数与全部 65 参数（相对误差 <1e-5）。
  教学自动微分只用第11讲计算图复习与本网络解析对照，不以有限差分冒充自动微分。
- ReLU 在折点没有经典二阶导、二阶导几乎处处为 0，直接代入强形式二阶 PDE 有局限（见 P52）；
  这不等于任何情形都给出零残差。

## 5 点表与身份

- `data/training_points.csv`：207 行（内部 144 / IC 21 / BC 左右各 21）；列名、ID 完整集合与顺序、
  角色/index、坐标与 x_m/t_s 都按冻结规则核；读入不做去重、补缺或展平。
- `data/diagnostic_*.csv`：861 / 41 / 42；内部 ID 为 D0001—D0861、IC 为 IC001—IC041、
  BC 为 BCL01—BCL21 / BCR01—BCR21；诊断输出沿用这些输入 ID。
- 角点可在不同约束角色出现（如 ξ=0,τ=0 同时属 IC 与左 BC），按各自 mean 计权，不当独立样本。

## 6 损失与单位

- Lf=mean(R²)（144 点）、Lic=mean((v−sin πξ)²)（21 点）、Lbc=mean(v²)（42 点，左右合并 mean）。
- v、ξ、τ 都无量纲，所以 R、Lf、Lic、Lbc 与 total 都无量纲；`r=(20/t0)R=20R` 才是 K/s。
- L=λf Lf+λic Lic+λbc Lbc；三方案权重/目标不同，**total 不可跨方案横向排名**；
  这不是“量纲混合”，而是加权目标不同。若改用未归一化物理量做损失，才会出现 K² 与 (K/s)² 混在一起。
- 诊断指标：PDE RMS/maxabs（K/s）、IC/左右 BC RMSE/maxabs（K）、参考 RMSE/maxabs（K）、
  relative L2=√(Σerr²/Σref²)；不把 mean absolute relative 混入。
- 参考解 v*=sin(πξ)e^{−0.1π²τ} 由解析式独立代入，不由 PINN 自身生成；sin(π)≈1e-16 不当作严格零边界。

## 7 输出

- `outputs/train/weights/`：`initial_weights.json` + `step5000_<scheme>.json`（65 参数、step、权重、
  theta SHA）。
- `outputs/train/logs/train_log_<scheme>.csv`：51 行（step 0,100,…,5000），记录该 step 更新后状态。
- `outputs/train/diagnostics/<scheme>_{interior,ic,bc}.csv`：861/41/42 行，含 ID/坐标/物理量/单位列。
- `outputs/train/metrics.json` / `metrics/<scheme>.json`：全部指标与初末 total。
- `outputs/train/workflow.json`：命令、环境、输入/代码/输出 SHA。
- `outputs/zero_fixture/`、`outputs/inverse/`、`outputs/workflow/`：见各 `workflow.json`。

## 8 工作流 fixture（教学构造）

- 任务：为诊断输出增加 K/s 列且保持冻结物理/划分。
- `before`：无 `r_K_per_s` 列（测试 exit 1）；`after_good`：`r_K_per_s=20R`（测试 exit 0）；
  `after_bad`：把 R 当 K/s（测试 exit 1，漏 20 倍）。
- 三版 `run exit` 均 0；bad 的失败是**预期测试失败**，不是执行事故；真实日志与 diff 全部保留。
- 测试只核列存在/861 行/20 倍关系，**不核** PDE 物理正确性、不核训练收敛。

## 9 输入边界与保护

- 协议：所有嵌套对象/数组先核结构与长度、成员类型、必需/未知字段；`training.schemes` 非对象、
  `diagnostics.ic` 缺字段、`corner_compatible=1`、`network.formula` 改写、网格 rule 改写均为
  `DataError`（exit 2），不会 AttributeError/KeyError，也不会“协议写 A 实际跑 B”。
- core：`derivs` 拒空坐标、NaN/Inf、xi/tau 长度不等（不广播）、二维（不展平）、负 Fo；
  `loss_and_grad` 拒负权重；`unpack` 拒字符串/bool 参数向量；中间量非有限即 DataError。
- 输出：`run_train`/`diagnose`/`zero_fixture`/`inverse_demo`/`run_workflow`/`make_data`/`selfcheck_grad` 的
  PROTECTED 都是整个 `code/`，新子目录不能落进源码/数据/既有输出；已存在目录 exit 2；`make_data` 也走
  暂存发布，写盘失败不残留半成品。
- `check.py --report` 拒已存在文件、拒落在 `code/` 或 run 树内；用暂存文件 + `os.rename` 原子不覆盖，
  并发时恰一个成功、一个 exit 2。

## 10 已执行与边界

- 作者实跑：三方案训练（各 5000 次）、诊断、零解、反演、工作流三版、独立 check 全过。
- 这是作者复算，不是独立第三方验收。
- 单函数、单噪声、固定点表与预算；861 点最大误差是有限点最大值，不是连续域误差界；
  不构成真实材料热物性结论，也不宣称 PINN 普遍优于解析或数值解。
- KnowMat 只读流程/schema 概念，本机未跑模型、未下载权重、未引用未核性能数字；
  MacLeod 2020 只取旋涂工艺短片段，未报告的量不补。
