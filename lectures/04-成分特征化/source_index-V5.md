# 第 4 讲 来源索引（V5）

> 逐页列来源与图片状态；“已核”指本次实际打开/复算，“未核”不写成已核。
> 2026-12-03 教师修订：P16/P18/P22/P28/P38/P39 配图更新；P3/P12/P15/P17—P19/P21—P28/P39/P42/P51/P52/P57/P58 可见文字调整；58 页备注仅 P28 随图例补词。
> 对应课件 `AI在材料科学中的应用-第4讲 成分特征化-V5.pptx`｜SHA256 `317d06987145464d80c7aad5eaf3e4fe2194e488be6a2537d5a2760b58d8099b`｜58 页｜2,962,306 B。

## 一、书章与论文（完整题录 + 实际定位）

| 项 | 完整题录 | 定位与阅读深度 | 本讲用法 |
|---|---|---|---|
| R1 | Tongyi Zhang, *An Introduction to Materials Informatics: The Elements of Machine Learning*, Science Press / Springer, 2025（corrected publication 2026），ISBN 978-981-99-7991-2 / 978-981-99-7992-9 | §11.2 Feature Selection：印刷 381–382 / PDF 391–392；381 上半是前节 Fig. 11.10（SVDD），从下半节标题起，382 续讲过滤/嵌入。两页文本与页面图已实看 | 特征选择与冗余判断的框架；指定读约 2 页 |
| T | Gareth James, Daniela Witten, Trevor Hastie, Robert Tibshirani, Jonathan Taylor, *An Introduction to Statistical Learning: with Applications in Python*, Springer Texts in Statistics, 2023，ISBN 978-3-031-38746-3 / 978-3-031-38747-0 | §6.3 Dimension Reduction Methods：印刷 253–254 / PDF 265–266，从 265 下半开始（254/266 讲线性组合、降维与 PCR）。两页完整图文已实看 | 共线性/降维背景，不教化学式解析；选读 |
| Ward 2016 | Ward, Agrawal, Choudhary, Wolverton, *A general-purpose machine learning framework for predicting properties of inorganic materials*, npj Computational Materials 2: 16028 (2016), DOI 10.1038/npjcompumats.2016.28 | 期刊页受 cookie 重定向；实读作者版 arXiv:1606.09551（23 页）的 PDF 4–5 属性构造段与四类定义。其 145 属性 = 化学计量 + 元素性质统计 + 电子结构 + 离子属性，**不能**改称“8 均值 + 5 统计”或 3p。未把预印本页码当期刊印刷页，未逐图核全文 | 通用特征框架（CBFV 思路）；框架选读 |
| mat2vec | Tshitoyan, Dagdelen, Weston, Dunn, Rong, Kononova, Persson, Ceder, Jain, *Unsupervised word embeddings capture latent knowledge from materials science literature*, Nature 571: 95–98 (2019), DOI 10.1038/s41586-019-1335-8 | 读作者版 PDF 文本：印刷 95/PDF 1 给语料 1922–2018 约 330 万摘要、skip-gram 与 **200 维**；96/PDF 2 区分“未用 DFT 训练嵌入”与后续计算/实验排序；97/PDF 3 含 Fig. 2 图注；Extended Data Fig. 1 为元素嵌入二维 t-SNE。在线图未做视觉验收 | 元素向量的来源与边界；词嵌入可作下游输入，不笼统说“不适合性质预测” |
| γ-Al₂O₃ 案例 | Qiang Wang et al., *Mapping the oxygen structure of γ-Al2O3 by high-field solid-state NMR spectroscopy*, Nature Communications 11: 3620 (2020), DOI 10.1038/s41467-020-17470-4 | 摘要/引言述 γ 氧结构与形貌、表面的复杂性；本讲只用“同式同向量不能确定同成分的不同真实结构” | P52 反例支撑 |
| γ-Al₂O₃ 晶体 | Smrčok, Langer, Křesťan, *Gamma-alumina: a single-crystal X-ray diffraction study*, Acta Cryst. C62: i83–i84 (2006), DOI 10.1107/S0108270106026850 | 特定晶体的四/六配位实证，不能把该比例当所有 γ 的通则；本讲不教配位比例 | P52 反例支撑 |
| ElemNet | Jha, Ward, Paul, Liao, Choudhary, Wolverton, *ElemNet: Deep Learning the Chemistry of Materials From Only Elemental Composition*, Scientific Reports 8: 17593 (2018), DOI 10.1038/s41598-018-35934-y | 读 Design / Assessing Accuracy / Learning Interaction 段：输入是 elemental fractions；图 4 的 RF-Comp 也用 elemental fractions，不能把 ElemNet 说成“只记存在” | 分数编码的深度模型；本讲未复现 |

## 二、专业阅读本地文件核验（非论文评议候选）

| 文件（相对项目根） | 页数 | SHA256 | 已核内容 |
|---|---|---|---|
| `MaterialsInformatics/papers/paper_selfies.pdf` | 9 | `4c7a197bca1c0e28572f93bb794efdb4870772a2639d4b4a7d2e2399cdf85356` | Krenn 等 2020, Mach. Learn.: Sci. Technol. 1: 045024, DOI 10.1088/2632-2153/aba947；PDF 1 为出版封面，正文从 PDF 2 起 |
| `MaterialsInformatics/papers/GNN_neural_message_passing.pdf` | 14 | `37dc4ad74bf3da3ee000474cc85cabfad9bc9daa47f1aced6e8b8eea71467741` | Gilmer 等 2017, PMLR 70（arXiv:1704.01212）；首两页题名/摘要已核 |
| `MaterialsInformatics/papers/GNN_graph_attention_networks.pdf` | 12 | `a7d811a44e1c65bf27da3a01859f23a8edbe33b8f96114b4b5066aedb078f284` | Veličković 等 2018, ICLR 版（arXiv:1710.10903）；首两页已核 |
| `MaterialsInformatics/papers/paper_loco_cv.pdf` | 7 | `80013bc730201b2b672d93e08a6bc7122c4d4b6e1ce9a3305bcf072167c5c898` | Meredig 等 2018, Mol. Syst. Des. Eng. 3: 819 起, DOI 10.1039/C8ME00012C；首两页已核 |
| `MaterialsInformatics/papers/paper_benchmark_overfitting.pdf` | 9 | `af0fdf7955ad1b46047d633cdaaa1c5976aed41e40330120b610045d8878714d` | Li, DeCost, Choudhary, Greenwood, Hattrick-Simpers 2023, *A critical examination of robustness and generalizability of machine learning prediction of materials properties*, npj Comput. Mater. 9: 55, DOI 10.1038/s41524-023-01012-9；首两页已核 |

- 以上 5 份本地 PDF 用于成分/结构表示的专业阅读与历史参考，不是论文评议候选。
- 论文评议候选为课程导论 D1—D5、F1—F5 十篇；清单与评分表见 `课堂表单-V5/学生版/04`。Ward、mat2vec 只作专业阅读，不作候选。
- 获取：DOI 拼 `https://doi.org/<DOI>`；arXiv 用 `https://arxiv.org/abs/<编号>`；Ward 作者版 `https://arxiv.org/pdf/1606.09551`；mat2vec 作者版 `https://ceder.berkeley.edu/publications/Tshitoyan_et_al-2019-Nature.pdf`。

## 三、数据与代码（字节事实）

| 文件 | 字节 | SHA256 | 说明 |
|---|---|---|---|
| `code_v5/featurize_composition.py` | 25293 | `4965152a81c2507240c09c41bd46e499f775f7e2f488735b5d746779ada57949` | 核心脚本 v1.3.0（仅标准库） |
| `code_v5/data/element_properties.csv` | 1932 | `69dec7de5ab8245d16ffc614fe5f66077c0f69ce89ad97cf9c7279bba9f306fe` | 19 行：16 与第 6/8/9/10 讲对齐 + H/Ca/Cu |
| `code_v5/data/examples.csv` | 123 | `427cc6773b4c3f5eb9601d5d4f859f542aa50fb923874e462eeac56a4a73bbde` | 8 条课堂示例（同成分两条 + 小数写法两条） |
| `code_v5/outputs/demo_run/features.csv` | 461 | `5116ce8be632941dc0dbeb098ad43dcbe586696e120c7205dc4fc17ab2f9d074` | 真实输出：四列，逐条记录一行 |
| `code_v5/outputs/demo_run/snapshot_379x4.csv` | 25707 | `4d97917d29cf5a66b795b741a7dfc2959aafe32e4de4f2087e4da3387a7094e3` | 379×4 逐 ID 证据（第 3 讲快照） |
| `code/cbfv_from_scratch.py` | 11823 | `479a895a1b392cca0a89f3f85ae84b063f94f6d8e629662f263b9b1f2e0106ac` | 旧 13 维教学脚本（冻结） |
| `code/compare_featurizers.py` | 6377 | `c201fbbcb1d0e714a861c22d773fc39a042828604bea9ea602f824979184cc6c` | 旧内部对照脚本（冻结，不调用外部包） |

- 第 3 讲快照 `mp_be_snapshot.csv`：379 行 × 7 列，SHA256 `4d99dbbfddb763ffe45e8c206b6d02848f28810ad1692049c6699fadd9fee68b`。
- 16 个继承元素的 Z / EN 与第 6/8/9/10 讲 `element_properties.csv`（SHA `35d43a8c…`）逐项相同；另补 H / Ca / Cu。
- 379×4 证据只用于核对后续讲次的成分特征，不替换后续划分与数据。

## 四、图片处理

| 页 | 原图 | 处理 | 理由 |
|---|---|---|---|
| P13 | 四个尺度栅格图（含“数据越少/单条越贵”箭头） | 删除，改原生四行表 | 箭头方向与普遍化结论不成立 |
| P18 | 讲义 9 的多性质表截图（14 行，含 Family / Metal 列） | 保留，改图注 | 不是本讲 19 行 Z/EN 核心表；课堂实际表是 `code_v5/data/element_properties.csv`，须说明二者不同 |
| P22 | 摩尔分数条形图 | 删除，改原生条形 | 本讲统一用“原子分数”；质量分数须先除原子量 |
| P30 | 最近邻投影图（标题含“天然聚在一起”） | 重做同源合成图 | 去绝对化标题，标注“教学合成示例” |
| P31 | 趋势线图（标题含“内插区可信”） | 重做同源合成图 | 横轴是假设投影坐标，本讲未做 PCA |
| P44 | 原「元素 ↔ 性质」双向箭头 | 改成文字“元素与性质” | 双向箭头在 PowerPoint 原生图呈方框替代字形 |
| P48 | 标准化前后对比图（标题上沿被裁） | 重做同源合成图 | 修复裁切；图轴为半径 1.09–1.60 Å、电离能 4.7–10.9 eV，说明按此写 |
| P28 | 元素二维投影（讲义 9 原图） | 改用本地 `元素投影示意.gif`，原图保留 | 原图无坐标轴与投影方法，只作描述性观察 |
| P38 | mat2vec 词向量近邻图（原图 panel c） | 本轮替换配图 | 出处与许可未核，已在正文与备注标注 |

## 五、逐页来源

| 页 | 类型 | 来源 |
|---|---|---|
| P1 | 必讲·封面 | 课程信息 1012680110，2 学分 / 32 学时；V5 授课计划第 4 讲（第 2 周，2 学时，学生实践 25 分钟）。 |
| P2 | 必讲·导航 | R1：Tongyi Zhang, An Introduction to Materials Informatics: The Elements of Machine Learning, Science Press / Springer 2025（corrected 2026），ISBN 978-981-99-7991-2 / 7992-9；§11.2 印刷 381–382 / PDF 391–392，381 上半为前节 Fig. 11.10，从下半节标题起。T：James, Witten, Hastie, Tibshirani, Taylor, An Introduction to Statistical Learning: with Applications in Python, Springer 2023，ISBN 978-3-031-38746-3 / 38747-0；§6.3 印刷 253–254 / PDF 265–266，从 265 下半起。Ward 等 2016, npj Comput Mater 2:16028, DOI 10.1038/npjcompumats.2016.28；属性构造段读 arXiv 版 PDF 4–5，未把预印本页码当期刊页，未逐图核全文。 |
| P3 | 必讲·路线 | V5 授课计划第 4 讲：20 + 20 + 25 + 15 + 10 = 90；必讲 33 页（含 5 个分隔），补充 25 页。 |
| P4 | 必讲·分隔 | 课程方案；与 R1 §11.2 的“先筛后建”顺序一致。 |
| P5 | 必讲 | 课程方案；R1 §11.1（数据可靠性）背景；空间群、Family / Metal 与 ID 的处理与第 3 讲数据卡一致。 |
| P6 | 补充 | 课程方案；与第 3 讲“审计可全量、拟合只在训练折”衔接。 |
| P7 | 必讲 | 课程方案；ISLP §6.3 只作降维背景，不引用具体阈值。 |
| P8 | 补充 | 课程方案；树与随机森林的分裂规则按各自原始描述，不混为一种。 |
| P9 | 必讲 | 课程方案；VIF/条件数只作量级提示，不设硬阈值。 |
| P10 | 补充 | 课程方案；单位换算常数 1 eV = 1.602176634×10⁻¹⁹ J（精确值）。 |
| P11 | 补充 | 课程方案；泄漏识别与第 3 讲 P39 一致。 |
| P12 | 补充 | 课程方案；R1 §11.2 的选择步骤属于特征工程一侧。 |
| P13 | 补充 | 课程方案；四尺度只作分类示意，不构成规模或成本的排序。 |
| P14 | 必讲 | 课程方案；指纹的碰撞与截断为表示本身的性质，不是实现缺陷。 |
| P15 | 必讲 | 课程方案；与 P5、P17 的口径一致。 |
| P16 | 必讲·分隔 | 课程方案；四列定义见 code_v5/outputs/demo_run/column_definitions.md；页内新增 Al2O3 语义词示意。 |
| P17 | 必讲 | 课程方案；ElemNet 的分数输入见 P36。 |
| P18 | 必讲 | 讲义 9（Utah MSE5540/6640）PDF 4 的多性质表（本轮更换图）；本地 oliynyk 表快照 44 列（冻结）；课堂核心表 code_v5/data/element_properties.csv（19 行）。 |
| P19 | 补充 | 课程方案；EN 为 Pauling 标度近似值，非权威数据源。 |
| P20 | 必讲 | code_v5 实跑（四列）；历史实现只读本地 MaterialsInformatics/worked_examples/best_practices/notebooks/CBFV/cbfv/composition.py（未修改、未打进 V5 包）；外部包本讲未安装、未调用。 |
| P21 | 必讲 | code_v5/featurize_composition.py v1.3.0；私有实跑记录 55 项（不入学生包）；明确拒绝嵌套括号、方括号、变量 n、电荷 Fe^(3+) 与通配。 |
| P22 | 必讲 | code_v5 手算与实跑一致（Al2O3 与 AlO1.5：0.400 / 0.600）；Al_(2)O_(3) 分母为 5。 |
| P23 | 必讲·实践 | V5 授课计划学生实践；脚本命令与输出见 code_v5/README.md 与 outputs/demo_run/run.md。 |
| P24 | 必讲·实践 | code_v5/outputs/demo_run/handcheck.md（实跑生成）；算例为 Al_(2)O_(3)。 |
| P25 | 必讲·实践 | code_v5/outputs/demo_run/features.csv、column_definitions.md、run.md（v1.3.0 实跑）。 |
| P26 | 补充 | code_v5/data/element_properties.csv；code/cbfv_from_scratch.py（冻结，55 元素，13 维）；MaterialsInformatics/.../CBFV/cbfv/composition.py（另一套，只读未改）。表内另列存在编码与分数编码。 |
| P27 | 必讲 | 课程方案；与第 5 讲结构表示衔接。 |
| P28 | 补充 | 本地 `元素投影示意.gif`（2026-12-03 更新）+ 讲义 9 原图；原图无坐标轴与投影方法，只作定性观察。 |
| P29 | 补充 | 课程方案；性质表为教学近似值。 |
| P30 | 补充 | 本讲自绘合成图（make_figs_v5.py，固定随机种子）；非原始论文图。 |
| P31 | 补充 | 本讲自绘合成图（make_figs_v5.py）；仅示意方法边界，不是实测带隙，也未做 PCA。 |
| P32 | 必讲 | 课程方案；α/γ 的结构来源见 source_index，不由成分向量推断。 |
| P33 | 必讲·分隔 | 课程方案；各实现的包名与 API 见 P35，均未安装。 |
| P34 | 补充 | 本地 cbfv 表快照（冻结）；列数与统计规则按 composition.py 源文件核对；当前 PyPI 版本未安装、未核。 |
| P35 | 补充 | 课程方案；本地 composition.py 已读；包名与入口按各自文档，具体版本未在本机核。 |
| P36 | 补充 | Jha 等 2018, Sci. Rep. 8:17593, DOI 10.1038/s41598-018-35934-y（题录核；未复现）。 |
| P37 | 补充 | 课程方案；√2 为二值向量距离，不是普适常数。 |
| P38 | 补充 | Tshitoyan 等 2019, Nature 571:95–98, DOI 10.1038/s41586-019-1335-8（题录核；本轮替换配图，图许可仍未核）。 |
| P39 | 补充 | Tshitoyan 等 2019（题录核）；本轮新增配图；语料规模与训练细节按原文，本讲未复现。 |
| P40 | 补充 | 课程方案；Tshitoyan 等 2019, Nature 571: 95–98（印刷 95 给 200 维与 skip-gram 设定）；元素表编码按全表 118 计，本讲核心表是 19 行。 |
| P41 | 补充 | 课程方案；与 TASK1 数据卡和第 6 讲基线衔接。 |
| P42 | 必讲·分隔 | 课程方案；与第 8 讲数据划分衔接。 |
| P43 | 必讲 | 课程方案；对照设计原则与第 8 讲一致，本讲不提供实跑数字。 |
| P44 | 必讲 | 课程方案；本讲不提供该对照的实跑数字。 |
| P45 | 补充 | 课程方案；不给出可到处套用的百分比。 |
| P46 | 补充 | 课程方案；重复 CV 的独立性限制为统计常识。 |
| P47 | 必讲 | 课程方案；与第 8 讲 Pipeline 纪律一致。 |
| P48 | 必讲 | 课程方案；图为合成点（make_figs_v5.py），图上已标“合成点，非真实样本”。 |
| P49 | 补充 | 课程方案；不推荐无条件 log。 |
| P50 | 必讲 | code_v5 行为：元素表性质缺失即失败退出（见 README 与负例实测）。 |
| P51 | 必讲 | 第 3 讲 mp_be_snapshot.csv（379×7，SHA 4d99dbbf…）；code_v5 snapshot_379x4.csv 逐 ID 核对。 |
| P52 | 必讲 | Wang 等 2020, Mapping the oxygen structure of γ-Al2O3 by high-field solid-state NMR spectroscopy, Nature Communications 11: 3620, DOI 10.1038/s41467-020-17470-4（摘要/引言述 γ 氧结构与形貌、表面的复杂性）；Smrčok, Langer, Křesťan 2006, Gamma-alumina: a single-crystal X-ray diffraction study, Acta Cryst. C62: i83–i84, DOI 10.1107/S0108270106026850（特定晶体的四/六配位实证，不作所有 γ 的通则）。 |
| P53 | 必讲·分隔 | 课程方案；论文与 TASK 节点按 V5 大纲与授课计划。 |
| P54 | 必讲 | 课程方案；三条对应全讲。 |
| P55 | 补充 | 课程方案；与 P47/P50 口径一致。 |
| P56 | 补充 | code_v5 实跑；旧脚本 SHA 见 source_index；外部包版本未核。 |
| P57 | 必讲 | 课程导论十篇清单（D1—D5、F1—F5）；TASK1 已随第 3 讲发布（第 6 讲截止），TASK2 计划第 5→10 讲、尚未布置；HW4 课后按公布截止。 |
| P58 | 必讲 | 课程方案；与 code_v5 输出和第 23 页实践要求一致；Al_(2)O_(3) 六项数值为核对样例。 |

## 六、未核与限制

- 论文评议候选为导论十篇；上述 5 份本地 PDF 与 Ward/mat2vec 只作专业阅读/历史参考，题录级核验，不声称全文科学结论已复现。
- Ward、mat2vec、ElemNet 的在线全文只读文本段落；网页图未做视觉验收，图中关系不等于新的物理验证。
- P28 已改用本地 `元素投影示意.gif`（随仓库分发）；P38 仍为原论文图，版权未核，课程内使用，对外公开或录制前须替换或取得许可。
- α/γ-Al₂O₃ 只用晶体学常识（刚玉型 / 缺陷尖晶石型）说明“同式同向量不能确定结构”，不教固定配位比例，不引用具体数值表。
- 元素表 EN 为 Pauling 标度教学近似值，非权威数据源；对外发表须换权威表并重跑。
- 本讲未安装、未调用 matminer / jarvis-tools / cbfv 等外部包（含当前 PyPI 版本），**未实跑**；API、版本与列定义以安装时文档为准，属未核项。
- 旧 13 维 `code/cbfv_from_scratch.py`（55 元素）是**另一套**：8 个性质分数加权均值 + len/max/min/std(ddof=0) + (Σf)²=1，没有 var_/range_ 输出列；不要把它的末列性质写到 composition.py 名下。
- 本地 `MaterialsInformatics/.../CBFV/cbfv/composition.py` 只读未改：`_assign_features` 拼的是 [avg, range, var]，`column_names` 却写 [avg_, var_, range_]，故 `var_` / `range_` 列名互错；且 `comp_mat.var(axis=0)` 是对出现元素等权求总体方差，不是按原子分数加权。P20 / P26 / P34 / P35 按“本地默认 132 列，但标签错位、方差等权”写，不声称等同本课四列；其它版本未核，不外推。
- 原 V4 目录 `rendered/` 的 58 张图来自 editor_sdk 截图，不是 PowerPoint 原生导出；本讲 V5 的 58 张为本机 PowerPoint 原生导出并绑定课件 SHA（不改变原 V4 的历史验收状态）。

