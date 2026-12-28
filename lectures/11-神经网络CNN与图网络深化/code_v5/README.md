# 第 11 讲 code_v5：神经网络、CNN 与图网络的最小可复算入口

CPU 离线，纯 NumPy + 标准库；不依赖 torch、CrabNet、网络或 GPU。所有数值都是本机真实运行输出，
不是示意值。学生可用课前 `outputs/` 的完整示例，也可自己跑一遍。

## 1 环境

| 项 | 值 |
|---|---|
| Python | 3.14.5（CPython，Windows x64） |
| NumPy | 2.4.6 |
| torch / torchvision / crabnet | **未安装**（本讲不训练、不推理） |
| 网络 | 不使用 |
| 输入数据 | `core/data/chain_1d.json`（第 5 讲原字节）、`core/data/gnn_spec.json`（显式图/模型）、`core/data/lec5/`（第 5 讲 `graph_core.py` 原字节与截断变体）、`core/data/author/`（CrabNet 作者固定提交） |

## 2 三条主命令

解压后的包根（路径整体加引号；目标必须是**未存在**的新目录）。先确认解释器：
`py -c "import sys, numpy; print(sys.version.split()[0], numpy.__version__)"`；
若 `python` 缺 NumPy，用 `py` 或已装 NumPy 的解释器，不现场安装（见包根 `课前预检与故障分析-V5.md`）。

```powershell
python "code_v5/run_v5.py" --out "学生运行/第11讲01"
python "code_v5/check_v5.py" --run-dir "学生运行/第11讲01" --report "复算/第11讲01.json"
python "code_v5/graph_entry.py" --spec "code_v5/core/data/gnn_spec.json" --perm 1,0
```

- `run_v5.py` 产出 10 个文件（见 §3）；`check_v5.py` 独立复算 **106 项**，不 import 核心。
- `graph_entry.py` 只读显式 JSON，按几何重新生成边并跑同一 forward；`--out` 省略时打印摘要。
- 图输入契约（继承第 5 讲）：`dim` 只接受整数 1（布尔不算）；`unit` 只接受 Å 别名
  （angstrom/Å/A），`nm` 不静默换算；`frac ∈ [0,1)`；节点 ≤ 2000、有向边 ≤ 200000、
  候选检查（节点对×像）≤ 2000000、cutoff ≤ 100 Å、单文件 ≤ 4 MiB。先完整校验节点/参数/
  维度/数值/有限/范围，再枚举；不是枚举后才 validate。
- `graph_entry --out` 与 `run --out` 同样保护：不得写入 `code_v5/` 或本次输入文件所在目录；
  已存在目标与并发目标都不覆盖。
- 退出码：0 成功 / 1 检查不通过 / 2 参数与保护 / 3 执行或写盘失败；中文可读，不 traceback。
- `run` 先在同卷暂存目录写全，再一次原子 `rename`；失败不留半套。
- `check` 只读 run 目录；`--report` 不能写进 run 目录，用独占链接发布（已存在或并发新建都不覆盖）。
- `run` 的目标不得落在源码/输出/实际 `--author-root` 及其父目录内；外部数据根同样受保护。

## 3 输出

| 文件 | 内容 |
|---|---|
| `mlp_example.json` | A 例前向 Z/H/ŷ/残差/损失、9 个梯度、中心差分、一次更新 |
| `autodiff.json` | 最小标量图反向累积（共享节点 u=x·x+x 与标量 MLP 图） |
| `cnn_example.json` | 5×5 输入、两通道互相关、stride2、池化、参数计数、教学 IoU |
| `gnn_example.json` | 几何生成的边、逐边消息、聚合/更新、sum/mean/标量、原/新整数边索引张量、重编号、失效读出、空边/孤立、19 类非法输入 |
| `train_curve.csv` | epoch 0—400 的 train/val 损失（401 行） |
| `train_summary.json` | 25 参数、seed=202611、η=0.03、best epoch/val |
| `hw3_report.json` | 日志对齐、覆盖、指标、top 误差、消融、预算边界 |
| `hw3_align.csv` | 732 条 test 记录级对齐（row/formula/target_GPa/actual_log/predicted_GPa；actual 为日志真值，不回填 target） |
| `hw3_missing.csv` | 9 条正常缺行审计（test 4 + val 5，原因 `single_element_filtered`） |
| `workflow.json` | 环境、输入/代码/输出 SHA、时长、失败与人工修改 |

## 4 四组冻结协议（数值可手算）

### A 单样本 MLP（9 参数）

X=[[1,2]]、W1=[[.1,.2],[.3,.4]]、b1=[.1,−.1]、W2=[[.5],[−.25]]、b2=.1、y=1。

- 前向：Z=H=[0.8,0.9]、ŷ=0.275、残差 −0.725、L=0.2628125。
- 反向：dW2=[−0.58,−0.6525]ᵀ、db2=−0.725、dZ=[−0.3625,0.18125]、
  dW1=[[−0.3625,0.18125],[−0.725,0.3625]]、db1=dZ、dX=[0,−0.03625]。
- 更新 η=0.1：ŷ→0.5940815625、L→0.082384888951。
- 中心差分 eps=1e-5，9 参数最大绝对误差 2e-12 量级。
- 完整 9 参数计算图标量图：L=0.2628125、dy=+0.725、dW2=[−0.58,−0.6525]、db2=−0.725，
  与手推逐项一致；共享例 u=x·x+x，x=2 → u=6、du/dx=5。**不是 torch/框架 autograd**。

### B 小训练曲线（合成，不是材料性能）

train x=[−1,−.6,−.2,.2,.6,1]，val x=[−.8,−.4,0,.4,.8]，y=sin(3x)+0.1cos(7x)；1—8—1 tanh、
25 参数；`default_rng(202611)`，W1/W2 按顺序 normal(0,.3)，bias=0；全批量 GD、η=.03、400 步、
L=Σe²/(2n)。实跑：epoch0 train 0.174173 / val 0.210551；epoch400 train 0.124921 / val 0.097257；
400 步内未观察到验证损失回升；实际跑满 400 步，按验证损失选择第 400 步；本讲未实现 patience 早停，本例没有提前终止训练；不能排除其他形式过拟合。无 test 集。

### C 周期图（教学给定）

a=2 Å、A=0、B=0.5、0<d<1.1 Å。边不是手写：由 `gnn_spec.json` 的 lattice/cutoff/frac 真实枚举，
得四条有向边 (A,B,−1)、(A,B,0)、(B,A,0)、(B,A,1)，d=1 Å；与第 5 讲原字节 `graph_core.py`
在 chain_1d 与截断 2.1 Å 变体上的边表逐项一致。
H0_A=[1,0]、H0_B=[0,2]；Wm=[[1,.5],[−.5,1]]、u=[.1,−.2]、Ws=I、b=[.2,.1]。
消息从邻居 j 的像送到中心 i：m=h_j Wm + d·u。

- m_B=[−0.9,1.8]（两条）、m_A=[1.1,0.3]（两条）；
- s_A=[−1.8,3.6]、s_B=[2.2,0.6]；H1_A=[0,3.7]、H1_B=[2.4,2.7]；
- sum=[2.4,6.4]、mean=[1.2,3.2]、标量 −0.51（无材料单位）。
- 张量：特征 2×2、坐标 [0,1]、整数边端点 [[0,1],[0,1],[1,0],[1,0]]、shift [−1,0,0,1]、d [1,1,1,1]。
- 重编号 p=[1,0]：新边索引 [[1,0],[1,0],[0,1],[0,1]]；按物理 id 逆映射 H1 等变，sum/mean/标量不变。
  “id 不变”不等于“索引未变”，两者分别输出。
- 顺序读出失效：flatten(H1)·[1,2,3,4] 原序 25.4、换序 22.6（差 2.8，违反置换不变）。
- 空边（N=2,E=0）sum=[1.4,2.2]；单孤立节点 A 的 H1=[1.2,0.1]。

### D CNN 数值例

5×5 输入按行 1…25；K1=[[1,0,−1]]×3、K2=中心 1。互相关 stride1/pad0 → 3×3×2：
K1 全 −6；K2 为 [[7,8,9],[12,13,14],[17,18,19]]。卷积参数 (3×3×1+1)×2=20；
同任务全连接 (25+1)×18=468；stride2/p0 → 2×2×2；maxpool 2×2/stride2 → 1×1/通道（边界舍弃）。
教学 IoU：4×4 二值，交集 6、并集 8、IoU 0.75（非真实显微图）。

## 5 TASK3：B 路线（作者日志离线复算，默认）与 A 路线（同协议实跑）

数据来自 `anthony-wang/CrabNet` 固定提交 `457b4d4835737ecbe4dd33e53174bd818bd82143`：
`data/benchmark_data/aflow__ael_shear_modulus_vrh/` 的 train 3428 / val 732 / test 736；
`publication_predictions/` 的 mat2vec、onehot、RF 日志。单位 GPa（AFLOW ael shear modulus VRH）。

**对齐规则**：split 内 formula 唯一；先按 `drop_unary` 求过滤后集合；每份日志的 formula 集合必须**恰好等于**
该集合（test 732、val 727），少一条多元素即 `DataError`/exit 2，不允许共同子集悄悄缩小；
再按唯一 formula 映射回原始 0 基行号，核 `|actual − target| ≤ 1e-4 + 1e-6·|target|`。不按日志行号硬配。

**实跑结果**：

| 项 | 值 |
|---|---|
| test 日志 | 每份 732 / 过滤后 732（缺 Te1、Er1、Sn1、Re1，均为单元素） |
| val 日志 | 每份 727 / 过滤后 727（缺 5 条单元素） |
| 三份 test 日志 | 同 732 记录、同序；集合相等作为通过条件 |
| mat2vec test | MAE 9.081957713 GPa、RMSE 15.652755179 GPa、median 4.388066010 GPa |
| onehot test | MAE 9.430198942 GPa、RMSE 15.152852596 GPa |
| RF test | MAE 10.093986560 GPa、RMSE 16.921199090 GPa |
| mean 有效 3390（同 732） | MAE 29.852450978 GPa、RMSE 40.179039118 GPa（主口径） |
| mean 全 3428（全 736） | MAE 29.990201938 GPa、RMSE 40.330349354 GPa（另列范围） |
| mean 全 3428（同 732） | MAE 29.867768975 GPa、RMSE 40.177209600 GPa（另列范围） |
| 表示消融（732） | ΔMAE −0.348（mat2vec 更低）；ΔRMSE +0.500（mat2vec 更高）；402/330 条；排序相反 |
| top 误差 | C1N2 row16 105.335；B1Co1Re1 row274 91.588；N2O1 row514 76.823（GPa） |
| CPU 分析 | 0.03 s（≤60 s 预算） |

**训练对象**：作者默认 `drop_unary=True`（`utils/utils.py`：`count=len(_element_composition(formula))`，
`df[df['count']!=1]`）→ train 3428 中 38 条单元素被过滤，有效 3390；val 727 / test 732 正好等于过滤后集合。
主均值只取 3390；3428 均值 53.654843549 另列，不称两者训练对象相同。

**预算边界（B）**：日志是已发布模型输出；本机未运行 CrabNet、未加载权重、未训练。历史训练预算不可重建，
“相同分析预算”不等于“同训练预算性能竞赛”，不据此排模型科研优劣。若走 A（同协议实跑），
须在已有合法环境中事前冻结资源/时长或更新步数、搜索次数、种子/早停，训练与推理成本分别计量；
统一推理或相同分析时长不能单独构成 A。旧 TASK3 的 5542 行
`shearmodulus_aflow.csv` 不是作者 4896 行拆分的同一字节数据，**禁止混用**。

**100 分如何由本入口完成**：

1. 40 分：`hw3_report.json` 的 `revision`/`counts`/`coverage` 给来源与身份 10；`hw3_align.csv` +
   `actual_log` 给日志真值 15；`metrics` 给 MAE/RMSE 复算；`top_errors` 至少两条 + `overlap`/`boundary`
   给失败案例与隔离审查 15。
2. 30 分：`counts` 与 `log_coverage` 核 3428/732/736 与 732/727 日志 10；`metrics.rf` 与
   **主口径 `metrics.mean_eff3390_732`（同一 732 条）**的单位/指标复算 10；3428 均值评 736/732
   只作另列范围，不称“同记录”；`boundary` + 本 README §5 的预算说明 10（可写“不可比”结论）。
3. 20 分：`ablation` 同 732 记录消融 10；源域/目标域/负迁移判断 10——入口只提供
   “历史训练预算不可重建、本机未训练、外部预训练重叠未知”等证据，具体判断由学生依据
   原作者 README/论文写进 `report.md`；`boundary` 字段不自动产出这些解释。
4. 10 分：`workflow.json` 的成本与环境证据 5（A 训练/推理分别记录，B 记 CPU 分析）；
   `manual_changes` 与独立检查报告 5。

以上 40/30/20/10 是本入口（B）的证据映射。A 路线（仅在已有合法环境中）用同一提交结构，
但来源身份写本机运行/预测与权重 SHA，覆盖写自己的实际过滤与原因，指标对齐自己的真值，
独立 oracle 核自己的预测与协议——不要求 A 的新结果通过作者固定预测的 106 黄金值；
共同有效域仍事前冻结 3390/727/732（另取范围须事前固定且全模型相同）。A/B 只在 30 分项中的
预算审查 10 分（二选一、不相加）证据类型不同：A 评协议与真实训练/推理成本，B 评不可比性证据与结论限制。
自训 RF/MLP 与作者日志混排但缺全部模型同训练协议证据时，归 B 的不可比审查，不改名 A。
本讲不安装、不改名其它权重、不把本课 NumPy 图/MLP 冒 CrabNet。

## 6 代码结构

```
code_v5/
  run_v5.py            入口（暂存 + 原子发布 + workflow）
  graph_entry.py       显式图 JSON 入口（几何生成边 + 原/新索引）
  check_v5.py          独立复算（106 项，不 import 核心）
  core/lec11_core.py   A—D 四组协议
  core/hw3_core.py     TASK3 日志对齐与指标
  core/data/chain_1d.json
  core/data/gnn_spec.json
  core/data/lec5/      第 5 讲 graph_core.py 原字节 + chain_1d_r2p1.json
  core/data/author/    CrabNet 作者数据/日志/许可（只读复制）
  outputs/             课前真实运行结果（本 README 的所有数字）
```

## 7 失败与人工修改

- 初版按日志行号硬配只对 339/736；改为 split 内唯一 formula 映射回原始 0 基行号并核 target 容差，
  得到 732/736。缺 4 条如实报告，不补造。
- 首版自动微分只有单隐藏单元且 sub 反向对 y 给 +1；改为完整 9 参数图并修正 `sub`（对 y 给 −1），
  增加 `dy` 校验，与手推逐项一致。
- 首版均值用 3428 全训练集，与作者默认有效训练对象不一致；改为 3390 主口径，3428 另列。
- 首版未拒绝 NaN actual；现在 read_split/read_log/align 先检查非有限，损坏输入 exit 2 不跳过。
- 首版暂存目录可删他人目录、报告可覆盖输入、空 outputs 可通过；改为 mkdtemp 唯一暂存、
  报告保护 + 暂存发布、workflow 精确集合校验。
- `read_log` 需兼容 mat2vec/onehot val 的不同列名（`formula`/`composition`、`actual`/`target`、
  `predicted`/`pred-0`）；不靠猜列序。
- 标量图初版把 0.5 当单父节点乘，反向报错；改为常量节点参与双父 `mul`。
- 补充 07：graph_entry 新增 dim/unit/frac 契约与 N/候选/文件大小前置界限，先校验后枚举；
  输出保护覆盖源码与输入目录；`equiv_by_id` 改为每节点两个分量都核。
- 图构造初版把 order 当 (id,frac) 对；改为按 id 查 FRAC。
- `check_v5` 初版对缺文件返回 2；改为缺文件即记为失败并 exit 1（报告仍写出）。
- 补充 06：日志覆盖改为集合相等并逐条核 reason；三份同时缺多元素 Tc1V1 也 exit 2。
- 补充 06：参数先做严格类型/有限/形状校验（含 E=0 不用的项），布尔/字符串/超大整数直接拒绝。
- 补充 06：图改为几何生成边 + 整数边索引张量；显式输出原/新索引，不再把“id 未变”当索引变换。
- 补充 06：`hw3_align.csv` 的 `actual_log` 填真实日志值；`check --report` 用独占链接，不覆盖并发目标。
- 补充 06：`run --author-root` 的外部输入根及其父目录纳入保护，不只 `code_v5/`。

## 8 许可与边界

- 单位 GPa 来自 AFLOW 官方字段 `ael_shear_modulus_vrh`（AEL shear modulus VRH）：
  https://www.aflow.org/documentation/#ael_shear_modulus_vrh ；schema 源码
  https://www.aflow.org/aflow-documentation/d0/d6c/aflow__init_8cpp_source.html 。
  不是实验值/硬度，也不是 Matbench 的 log10(GPa)；作者 `bm_units_dict` 该字段为 None，
  不能据此称作者代码已给单位。

- CrabNet 仓库 MIT 许可（`core/data/author/LICENSE.md`）；AFLOW 原始数据来源/单位需按原论文与源库核，
  不以代码 MIT 推断一切图片/实验授权。
- 作者日志不证明未见过评估材料；公式重叠审计只在已提供 split 范围内有效；外部预训练重叠未知。
- 本讲的图像案例只有本地枝晶原图与论文原图，不含新材料 CNN 预测；不报材料 accuracy/IoU。
- 本讲的图模型是一维教学链，不是真实晶体；标量读出无材料单位，不称带隙。
