# 第 11 讲　来源索引（V5，2026-12-19 版式重制）

> 对应教师课件 `AI在材料科学中的应用-第11讲 神经网络CNN与图网络深化-V5.pptx`，SHA256 见文末绑定行。
> 印 = 印刷页，PDF = 本地 PDF 页；逐页行只列本页实际依据。科学代码、作者数据/日志、课前 outputs 与原生媒体保持源字节。

## 一、阅读定位

**三页最小指定**
- T（ISLP）印 400 / PDF 411：Fig10.1、§10.1（MLP 结构）。
- T 印 428 / PDF 439：§10.7.1 **梯度下降与反向传播** 起始（不是 CNN 卷积章节）。
- Gilmer 等 2017 arXiv:1704.01212v2 PDF 3：§2、Eq1—3（MPNN 消息传递框架）。

**导读与背景**
- T §10.2 印 402 起；§10.3 印 406 起（Fig10.6 在印 407 / PDF 418，池化在印 410 / PDF 421）；§10.6 印 425 / PDF 436；§10.7 印 427 起。
- R1 §9.1 印 245 / PDF 257、§9.2 印 247 / PDF 259、§9.3 印 257 / PDF 269、§9.4 印 270 / PDF 282。
- R2 §5.1 印 445 / PDF 460、§5.2 印 447 / PDF 462、§7.3.8 印 636 / PDF 650、§7.3.11 印 647 / PDF 661、§7.5.1 印 658 / PDF 672。

**完整题录**
- T：James, G., Witten, D., Hastie, T., Tibshirani, R., Taylor, J. (2023). *An Introduction to Statistical Learning: with Applications in Python*. Springer（ISLP；本地 PDF 617 页）。ISBN 978-3-031-38747-0；DOI 10.1007/978-3-031-38747-0；https://www.statlearning.com/ 。
- R1：Zhang, Tongyi. *An Introduction to Materials Informatics: The Elements of Machine Learning*. Science Press / Springer, ©2025（corrected publication 2026）. ISBN 978-981-99-7991-2；eBook 978-981-99-7992-9；DOI 10.1007/978-981-99-7992-9。§9.1—9.4 为神经网络章。
- R2：Zhang, Tongyi (2026). *An Introduction to Materials Informatics: Advanced Machine Learning*. Science Press / Springer, 2026（本地 914 页）. ISBN 978-981-95-6090-5；eBook 978-981-95-6091-2；DOI 10.1007/978-981-95-6091-2。本讲用 §5.1—5.2、§7.3.8、§7.3.11、§7.5.1。
- Gilmer, J., Schoenholz, S. S., Riley, P. F., Vinyals, O., Dahl, G. E. (2017). Neural Message Passing for Quantum Chemistry. arXiv:1704.01212v2。
- Veličković, P., Cucurull, G., Casanova, A., Romero, A., Liò, P., Bengio, Y. (2018). Graph Attention Networks. arXiv:1710.10903v3（PDF3 §2.1 Eq1—3、PDF4 Fig1/Eq4—6）。
- Xie, T., Grossman, J. C. (2018). Crystal Graph Convolutional Neural Networks for an Accurate and Interpretable Prediction of Material Properties. *Phys. Rev. Lett.* 120, 145301. DOI 10.1103/PhysRevLett.120.145301；本地 PDF 2 Fig1。
- Ronneberger, O., Fischer, P., Brox, T. (2015). U-Net: Convolutional Networks for Biomedical Image Segmentation. arXiv:1505.04597v1；PDF2 Fig1、PDF5 Fig3（a 原图、b 真值、c 训练掩膜、d 权重图）。
- CrabNet 作者仓库 `anthony-wang/CrabNet`，固定提交 `457b4d4835737ecbe4dd33e53174bd818bd82143`；Wang et al. 2021, DOI 10.1038/s41524-021-00545-1；MIT 许可原文保留在 `code_v5/core/data/author/LICENSE.md`。

## 二、代码、数据与入口

- `code_v5/` 的科学源码、作者数据/日志、`core/data/chain_1d.json`、`gnn_spec.json`、`outputs/` 与 `check_v5.py`、`run_v5.py`、`graph_entry.py` 保持源字节；仅 `code_v5/README.md` 同步现行 TASK3 口径。
- `core/data/chain_1d.json`：继承第 5 讲一维链，a=2 Å，A frac 0、B frac 0.5；0<d<1.1 Å 得四条有向边 (A,B,−1)、(A,B,0)、(B,A,0)、(B,A,1)，d=1.0 Å。
- `core/data/gnn_spec.json`：几何边枚举与模型参数 H0_A=[1,0]、H0_B=[0,2]、Wm=[[1,0.5],[−0.5,1]]、u=[0.1,−0.2]、Ws=I₂、b=[0.2,0.1]。
- `run_v5.py` 产出 10 文件：`autodiff.json`、`cnn_example.json`、`gnn_example.json`、`hw3_align.csv`、`hw3_missing.csv`、`hw3_report.json`、`mlp_example.json`、`train_curve.csv`、`train_summary.json`、`workflow.json`；`hw3_*` 为 TASK3 兼容历史技术文件名，不改为 HW3 逐讲作业。
- 运行命令（解压包根，CPU 离线、无 torch）：`python "code_v5/run_v5.py" --out "学生运行/第11讲01"`；`python "code_v5/check_v5.py" --run-dir "学生运行/第11讲01" --report "复算/第11讲01.json"`；`python "code_v5/graph_entry.py" --spec "code_v5/core/data/gnn_spec.json" --perm 1,0`。目标必须未存在，已有目录拒绝覆盖；退出码 0/1/2/3；解释器以可 `import numpy` 者为准，不安装。
- 真值：A 例 ŷ=0.275、L=0.2628125、9 参数；更新后 ŷ=0.5940815625、L=0.082384888951；差分最大绝对误差 2.42e-12。B 例 25 参数、epoch0 train 0.174173 / val 0.210551，epoch400 train 0.124921 / val 0.097257；实际跑满 400 步，验证最小在最后一步，不称 patience 提前停止。C 例 E=4、N=2、m_B=[−0.9,1.8]、m_A=[1.1,0.3]、sum=[2.4,6.4]、mean=[1.2,3.2]、标量 −0.51、flatten 读出 25.4 / 22.6 差 2.8。D 例 3×3×2、20 参数、全连接 468、池化 1×1、教学 IoU 0.75。
- TASK3 作者数据：train/val/test=3428/732/736（4896），formula 唯一且两两无重叠；有效 3390/727/732；mat2vec、onehot test 732、val 727；RF 仅 test 732 无 val；test 缺 Te1、Er1、Sn1、Re1，val 缺 5 条单元素。mat2vec MAE 9.0820 GPa、onehot 9.4302 GPa、RF 10.0940 GPa；mean 主口径 3390 评 732 为 29.8525 GPa，3428/736 另列 29.9902 GPa；旧 5542 行不同字节数据禁用。A 仅在已有合法环境、事前冻结同数据/split/可用信息/资源与训练预算后实跑；B 为当前 CPU 日志复算默认，两路线均可满分。

## 三、原生图、媒体与嵌入

- 冻结的 10 个相关部件：`ppt/media/image1.png`（封面 logo，624×154）、`image2.png`（页眉 logo，944×232）、`image3.png`（P27 枝晶，536×400）、`image4.png`（P29 U-Net Fig1，1240×807）、`image5.png`（P30 U-Net Fig3，1134×317）、`image6.png`（P44 GAT Fig1，1391×684）、`image7.png`（P54 CGCNN Fig1，1042×668）、`ppt/charts/chart1.xml`（P11 训练曲线）、`ppt/charts/_rels/chart1.xml.rels`、`ppt/embeddings/Microsoft_Excel_Sheet1.xlsx`。全部与正式源逐字节一致。
- 仅调整幻灯片上图片/原生图表形状位置尺寸：P11 原生图约 7.73×3.75；P27 原 5.03×3.75；P29 原 6.27×4.08；P30 改 10.70×2.99（原比例 1134:317）；P44 改 7.20×3.54（原比例 1391:684）；P54 原 5.42×3.47。均保持原比例、不裁切；未改图表 XML、工作簿、缓存、系列或媒体字节。
- 所有表格/矩阵为原生可编辑表格，未栅格化；其余图形为原生形状与文本。

## 四、逐页来源（56 页）

| 页 | 来源与说明 |
|---|---|
| P1 | 课程方案：封面；开课单位材料与化学学院、教师计算机科学与技术学院何刚教授分列；副题“训练机制与图模型计算”。 |
| P2 | 阅读导航：T 印 400/PDF411、印 428/PDF439 §10.7.1 梯度下降与反向传播、MPNN arXiv:1704.01212v2 PDF3 Eq1—3；R2 §7.3.8、§7.3.11、§7.5.1 完整列；T/R1/R2/MPNN/GNN 缩写简注。 |
| P3 | 课程方案：五块（表示与 MLP、反向传播、CNN 与图像、独立实践、讲评与 TASK3）；补充 P51—56。 |
| P4 | 第 10/3/4/6/8/9 数据链 NOMAD 379 条/14 式 vs TASK3 固定 AFLOW split 4896 条、3428/732/736、有效 3390/727/732、VRH 剪切模量 GPa；独立教学例身份注。 |
| P5 | A 例 2—2—1 网络与 9 参数（W1/b1/W2/b2）；给定参数教学例；T 印 400/PDF411 Fig10.1。 |
| P6 | 行向量形状 X/Z/H 1×2、ŷ 1×1、L 标量；b1 广播；反向形状 dW1 2×2、db1 2、dW2 2×1、db2 1、dX 1×2。 |
| P7 | `mlp_example.json` 前向 z1=0.8、z2=0.9、h=0.8,0.9、ŷ=0.275、残差 −0.725、L=0.2628125；单样本 n=1，1/2 为半平方因子，不写成分母 1。 |
| P8 | ReLU/tanh 定义与导数；ReLU z=0 不可微；恒等激活时仿射复合公式；非线性只保证表达。 |
| P9 | 单样本半平方、batch [1/(2n)]Σe²、MAE/RMSE/MSE 分母与单位；A 例 n=1、B 例 n=6/5。 |
| P10 | train/val/test 职责；B 例 6/5/无 test；第 6—9 讲训练内预处理与独立评价边界。 |
| P11 | `chart1.xml`、`train_curve.csv`、`train_summary.json`：1—8—1 tanh、25 参数、seed 202611、η=0.03、400 步；epoch0/400 train 与 val 值；验证最小在第 400 步，按验证损失选择第 400 步，本例未提前终止；400 步内未见回升不保证其它形式不过拟合。 |
| P12 | 计算图 X→Z→H→ŷ→L；反向公式；共享节点 u=x·x+x，x=2 → u=6、du/dx=5；Z/H 命名约定。 |
| P13 | 输出层 r=−0.725、dW2=[−0.58,−0.6525]ᵀ、db2=−0.725、dZ=[−0.3625,0.18125]。 |
| P14 | 隐藏层 dW1=[[−0.3625,0.18125],[−0.725,0.3625]]、db1=[−0.3625,0.18125]、dX=[0,−0.03625]；批量损失含 1/n，反向只计入一次。 |
| P15 | 一步更新 η=0.1 的新旧 9 参数、ŷ=0.5940815625、L=0.082384888951；差分与更新核对不同。 |
| P16 | `autodiff.json`：30 节点标量图、共享节点 u、L=0.2628125、dy=0.725、dW2/db2；纯 Python 非 torch。 |
| P17 | 手写链式/符号微分/反向自动微分/有限差分四类对象与代价；差分 eps=1e-5 只作校验。 |
| P18 | 中心差分 9 参数、eps=1e-5、最大绝对误差 2.42e-12；ReLU 零点不可微；只验证给定参数点。 |
| P19 | 步长过大/激活饱和/梯度爆炸消失/非有限值；η 固定教学值；本讲未实现逐层范数记录；NaN/Inf 即失败。 |
| P20 | 对参数求导 vs 对输入求导；PINN（物理信息神经网络）PDE 残差与初边值/观测约束；第 15 讲接口。 |
| P21 | CNN 局部感受野、参数共享、通道、下采样；R2 §5.1 印 445/PDF460、§5.2 印 447/PDF462。 |
| P22 | 5×5 输入 1…25；K1 三行 [1,0,−1]、K2 中心 1；互相关首窗 1−3+6−8+11−13=−6；数学卷积翻转 180° 注；R2 §5.1。 |
| P23 | 卷积输出 3×3×2、参数 (3×3×1+1)×2=20；全连接 (25+1)×18=468；stride2 2×2×2；池化 2×2/stride2 → 1×1×2；dilation>1 仅说明有效核变大，本例用 dilation=1。 |
| P24 | K1 输出 3×3 全 −6；K2 输出 [[7,8,9],[12,13,14],[17,18,19]]；固定未训练核。 |
| P25 | 池化 3×3 → 1×1：K1 [[−6]]、K2 [[13]]；边界舍弃；条件化平移稳健性表述（窗口内小位移可能保留最大响应；跨窗口/边界/相位可变，不宣称普适提高稳健性）。 |
| P26 | 图像分类/目标检测/语义分割/实例分割的输出、标注单位与指标；材料图像案例边界。 |
| P27 | `image3.png` 枝晶 536×400，含 100 μm 嵌入比例尺；无独立掩膜/实验标签，阈值只叫阈值基线；独立标定未核。 |
| P28 | 分割按试样/视野分组，先分组再切块；训练掩膜不能当测试真值；U-Net Fig3 c 是训练掩膜非预测。 |
| P29 | `image4.png`（Ronneberger 2015 arXiv:1505.04597v1 PDF2 Fig1）；输入 572×572、输出 388×388 valid 卷积；跳跃连接；生物医学来源。 |
| P30 | `image5.png`（PDF5 Fig3 a—d，c 训练掩膜）；G/P 4×4 教学矩阵交集 6、并集 8、IoU 0.75；本例 P 含于 G 并集恰等于真值 8，一般分母仍是并集。 |
| P31 | 资源状态：NumPy 可跑 5×5 例；枝晶无独立掩膜/标定；U-Net 权重未加载、Foundry 未核、torch/torchvision 未安装；不报材料 accuracy/IoU。 |
| P32 | MLP/CNN1D/RNN（循环神经网络）/LSTM（长短期记忆）与 Transformer 输入组织、优势与边界；信息时点决定可用性；本讲不训练。 |
| P33 | 独立实践五步与产出；表单 `课堂表单-V5/学生版/图消息与等变检查表.md`、`表示训练与评估边界检查表.md`；HW11 两表 + 一条适用界限，按公布截止；教师参考不进学生包。 |
| P34 | `core/data/gnn_spec.json`、`chain_1d.json`：四条有向边 (A,B,−1)/(A,B,0)/(B,A,0)/(B,A,1)，d=1 Å；src=中心、dst=邻居，邻居像→中心并按其行聚合；src/dst 互换不保证只是转置；H0/Wm/u/Ws=I₂/b；多像保留。 |
| P35 | E=4、N=2；M 4×2、聚合/更新 2×2、图向量 2 维、标量 1 个；完整规则 s_i=Σ_j m(i←j,n)、H1_i=ReLU(H0_i Ws+s_i+b)、g=Σ_i H1_i、sum=g/mean=g/N、标量=g·[0.3,−0.2]+0.05、顺序 flatten 点乘 [1,2,3,4]；标量无材料单位。 |
| P36 | `gnn_example.json`：m_B=[−0.9,1.8]（两条）、m_A=[1.1,0.3]（两条）；手算分解；多像不去重。 |
| P37 | s_A=[−1.8,3.6]、s_B=[2.2,0.6]；H1_A=[0,3.7]、H1_B=[2.4,2.7]；sum=[2.4,6.4]、mean=[1.2,3.2]、标量 −0.51；Ws=I₂ 简化；晶胞节点图读出；无单位。 |
| P38 | p=[1,0] 节点行/H0/边索引/shift 同步；按物理节点逆映射 H1 等变，sum/mean/标量不变；对称图漏改边可能不暴露。 |
| P39 | flatten 读出原序 25.4、换序 22.6、差 2.8，违反置换不变；与去多像改图区别。 |
| P40 | E=0、N=2 → sum=[1.4,2.2]；单孤立节点 A → H1=[1.2,0.1]；N=0 非法；N≤2000、E≤200000 等前置校验；资源边界。 |
| P41 | 真实输出 `gnn_example.json`/`mlp_example.json`/`cnn_example.json`/`hw3_report.json`/`workflow.json`；历史修复 339/736→732/736（unique formula、target/actual 容差、缺 4 条单元素 Te1/Er1/Sn1/Re1）。 |
| P42 | HW11 讲评：重编号等变、顺序读出失效、成立条件；提交两张表 + 一条适用界限，合计一次，不逐表扣分。 |
| P43 | 图构造 2 节点 4 有向边（压成无向边须连同反向 shift 配对：(A,B,−1)/(B,A,1) 与 (A,B,0)/(B,A,0)，共 2 条无向周期边，距离 1 Å）；教学图非真实晶体；材料任务标量无单位非带隙；不变性不推出结构唯一。 |
| P44 | `image6.png` GAT arXiv:1710.10903v3 PDF4 Fig1、PDF3—4 Eq1—6；注意力系数 e_ij 与邻居 softmax；自环/邻域约定与头数分别写；本讲不训练。 |
| P45 | 小样本诊断：样本单位、标签、结构、简单基线、外推；第 6—9/8 讲基线/分组口径；不设硬阈值或深度更强结论。 |
| P46 | 验证选 epoch 与 patience 早停区分；本讲只按验证损失选最优 epoch，未实现 patience 早停；B 例跑满 400 步、验证最小在最后一步；不设样本硬阈值；未观测回升不保证其他形式过拟合。 |
| P47 | TASK3 评分：40（身份 10、对齐与指标 15、失败案例/隔离 15）、30（split 10、同记录基线 10、预算审查 10 A/B 二选一）、20（消融 10、迁移判断 10）、10（成本/环境 5、工作流 5）；第 11 发布、第 13 截止，4—5h，100 分，占总评 7.5%；A/B 平等，无 GPU 不扣。 |
| P48 | TASK3 数据：作者 commit 457b4d48、3428/732/736、有效 3390/727/732、日志 732/727、RF 无 val、缺 Te1/Er1/Sn1/Re1 与 5 val 单元素、旧 5542 禁用；B CPU 默认 vs A 同协议实跑。 |
| P49 | 源域/目标域/可用信息/负迁移/证据；mat2vec/onehot 是表示消融非迁移策略；无真实迁移运行写无。 |
| P50 | 三选一退出题只列三条短题、不附标准答案（不新增评分）；深度模型证据按诊断维度、不设四项硬门槛；第 12/15 讲接口；HW11 vs TASK3 分清。 |
| P51 | batch 半平方 [1/(2n)]Σe²；1—8—1 参数 8+8+8+1=25；∂L/∂W2=Hᵀe/n、∂L/∂b2=Σe/n；η=0.03、400 步；分母不重复/不漏。 |
| P52 | 邻居聚合与晶胞图读出两集合；sum/mean 随复制规模性质；归一/截断/边约定一致条件；广延/强度任务相反。 |
| P53 | 节点置换等变、平移/周期像取决于构图、距离标量旋转/反射不变、手性不辨、截断并列、结构不唯一；一维实跑范围，不作三维手性测试声明。 |
| P54 | `image7.png`（Xie & Grossman 2018 PRL 120,145301，DOI 10.1103/PhysRevLett.120.145301，PDF2 Fig1）；(a) 晶体图 (b) 卷积+池化输出图级性质；未训练/未复现。 |
| P55 | 运行入口两条核心命令 18 磅；check 报告独立目录；退出码 0/1/2/3；run 10 文件、check 106 项；图入口完整命令见 README/学生说明；可 import numpy 解释器，不安装。 |
| P56 | 阅读索引：T/R1/R2 与 MPNN/GAT/CGCNN/U-Net 指定/导读/背景/选读；完整题录 DOI 与本地页见本文件。 |

## 五、核验与边界

- 第 10/3/4/6/8/9 数据链与 TASK3 作者数据不是同一对象：NOMAD 379 条/14 式成分探索不等于 TASK3 AFLOW 剪切模量预测；不跨数据比较模型优劣。
- 本讲 A/B/C/D 为教学例或作者日志复算，不是新材料模型；MLP/CNN 数值为无量纲教学值；枝晶与 U-Net 图为图像方法证据；一维图非真实晶体；标量读出无材料单位。
- MLP A 例：9 参数、前向/反向/一步更新/差分可复算；batch 半平方分母 1/(2n)，反向只计入一次。B 例：25 参数、无 test、实际 400 步跑满，不称 patience 早停或泛化证明。
- 图：继承第 5 讲一维周期链；距离标量消息对旋转/反射不变但不辨手性；节点置换等变与 sum/mean 不依赖相对读出等条件；顺序 flatten 可破坏置换不变；未做三维手性测试。
- TASK3：作者日志复算（B，默认）与同协议实跑（A）两条平等路线；A 仅已有合法环境并事前冻结数据/split/可用信息/资源与训练预算；两路线均可得满分，无 GPU 或未重训不扣分；混合基线缺全部模型同训练证据归 B，不改名 A；旧 5542 行禁用；历史训练预算不可重建；同分析预算不等于同训练预算竞赛。
- 未运行 A 路线、CrabNet/torch 未安装/未加载权重、无材料 CNN 预测、未复现原论文性能；教师参考仅教师目录，不进任何 ZIP；学生包含学生说明、两张空白表、TASK3 文件（兼容 HW3-V5/）、代码与课前 outputs、清单，不含教师讲义/教师参考/复算记录。

SHA256 绑定：见 `SHA256-清单-V5.md` 与教师 PPT 文件；当前教师 PPT SHA256 为 `2a8dd52aa9f924e60bcfb9f8f01209ad81bb5fcc0092dcdaf3069fb56baf7d27`；本文件不写自身哈希。
