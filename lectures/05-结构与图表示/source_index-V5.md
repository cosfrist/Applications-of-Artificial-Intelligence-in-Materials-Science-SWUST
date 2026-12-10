# 第 5 讲 来源索引（V5）

> 逐页列来源；“已核”指本次实际打开/复算，“未核”不写成已核。

## 一、书章与论文（完整题录 + 实际定位）

| 项 | 完整题录 | 定位与阅读深度 | 本讲用法 |
|---|---|---|---|
| R2 | Tongyi Zhang, *An Introduction to Materials Informatics: Advanced Machine Learning*, Science Press / Springer, 2026（本地 914 页） | §7.1 Graph Representation：印刷 536 / PDF 550，图定义 538 / 552；§7.3.8 Message Passing Neural Networks (MPNNs)：印刷 636 / PDF 650；§7.3.11 CGCNN 从印刷 647 / PDF 661 末开始；648 / 662 是周期多像的解释文字，**该页没有图 7.63**（正文只提及该图，本地 PDF 未定位到实际图页，不声称已核）；附录 B SMILES：印刷 895 / PDF 906；附录 C ECFP：印刷 897 / PDF 907，Fig. C.1 在 898 / PDF 908。**页偏移在附录处变化，不能一律 +14** | 图的定义、消息传递骨架；CGCNN/附录只查阅 |
| T | James, Witten, Hastie, Tibshirani, Taylor, *An Introduction to Statistical Learning: with Applications in Python*, Springer 2023 | 第 10 章 Deep Learning | 仅深度背景；**没有直接周期图教程**，不要求通章 |
| CGCNN | Xie & Grossman 2018, *Crystal Graph Convolutional Neural Networks for an Accurate and Interpretable Prediction of Material Properties*, Phys. Rev. Lett. 120: 145301, DOI 10.1103/PhysRevLett.120.145301 | 图 1 在印刷 145301-2 / PDF 2：周期多重边、卷积、池化；作者机构版 https://gg.mit.edu/wp-content/uploads/2018/06/PhysRevLett.120.145301-2.pdf | 构造示意；选读 |
| MPNN | Gilmer, Schoenholz, Riley, Vinyals, Dahl 2017, *Neural Message Passing for Quantum Chemistry*, PMLR 70: 1263–1272；arXiv:1704.01212v2（本地 14 页） | §2 式 1–3：消息、更新与 readout；只读这两段，不要求 QM9 训练 | 消息传递骨架 |
| SELFIES | Krenn, Häse, Nigam, Friederich, Aspuru-Guzik 2020, *Self-referencing embedded strings (SELFIES): A 100% robust molecular string representation*, Mach. Learn.: Sci. Technol. 1: 045024, DOI 10.1088/2632-2153/aba947（本地 9 页，含下载封面） | Fig. 1 在印刷 2 / PDF 3；鲁棒性、语义约束与物理边界 | 指定图示导读 |
| SchNet | Schütt, Kindermans, Sauceda, Chmiela, Tkatchenko, Müller 2017, *SchNet: A continuous-filter convolutional neural network for modeling quantum interactions*, NeurIPS 2017；arXiv:1706.08566 | 距离高斯展开做连续滤波；本讲只作设计对照，不推导公式 | P17 / P26 提及 |
| MEGNet | Chen, Ye, Zuo, Zheng, Ong 2019, *Graph Networks as a Universal Machine Learning Framework for Molecules and Crystals*, Chem. Mater. 31: 3564–3572, DOI 10.1021/acs.chemmater.9b01294 | 全局状态；同一框架处理多类性质但分别训练 | P26 提及 |
| ALIGNN | Choudhary & DeCost 2021, *Atomistic Line Graph Neural Network for improved materials property predictions*, npj Comput. Mater. 7: 185, DOI 10.1038/s41524-021-00650-1 | 边图（line graph）显式建模键角 | P26 提及 |
| RDKit | RDKit 官方 *GettingStartedInPython* 文档 | SMILES 非唯一、可选立体、解析失败、Morgan 参数、MACCS 167 位（bit 0 未用） | 只读文档；本讲未安装、未调用 |

## 二、代码与数据（字节事实）

| 文件 | 字节 | SHA256 | 说明 |
|---|---|---|---|
| `code_v5/graph_core.py` | 27900 | `ccea20e15505e9b9b6c08fa0d31e5edc70978f41d17eb535785df300c6cc11a5` | 一维周期图核心 v1.1.0（仅标准库） |
| `code_v5/molecule_core.py` | 22756 | `f6969e4b1131e128d50dab59bf47896da0ee96029fed5b460f0024001dc7cde8` | 给定分子图描述符与层壳摘要教学指纹 v1.1.0（仅标准库） |
| `code_v5/README.md` | 8625 | `9a1dd03d441e3b45e88ca765d2ae234e3485feb8dbedc57491e87e7becd5c743` | 代码入口、输入、真实输出、失败边界 |
| `code_v5/data/chain_1d.json` | 333 | `f6aba04c526f334b6fc5e0f22fc8c72fbd275487beb6d1dba5030d005df80131` | 默认教学模型（1.1 Å） |
| `code_v5/data/chain_1d_rcut1p0.json` | 427 | `9f66edf0da905480362a7e580aba18d7853998d77ffba663c2ce43b6f6608139` | 截断 1.0 Å → 0 条边 |
| `code_v5/data/chain_1d_r2p1.json` | 431 | `54d58ee8c3cdca21e1dfbfdb7b4e65813935033575eb87e6bc7184d4f944171d` | 截断 2.1 Å → 8 条边 |
| `code_v5/data/chain_1d_r3p1.json` | 424 | `e877af04b91484f9f0b9f577307f129d24824edb991b1706e1c9ace5f151790b` | 截断 3.1 Å → 12 条边（用到 n=±2） |
| `code_v5/data/chain_1d_none.json` | 415 | `ebdb20f94b90de98d9a5b37a7ba94917a9dc063c0a007202efb6279a6edd818a` | 截断 0.5 Å → 空图 |
| `code_v5/data/molecules.json` | 2785 | `9ace175a217033bf7be33f3b14d900681ffb092badfafe47a94600374f8f7c1a` | 乙醇 / 二甲醚 / 甲醇 / 丙烷（显式氢） |

- 输出共 48 个文件，每个目录都有 `run.md` 与 `workflow.json`；SHA 见清单。
- 旧脚本 `code/structure_features.py`、`code/mol_features.py` 冻结、未重跑；`mol_features.py` 实际依赖 rdkit + numpy（**无 sklearn**）。

## 三、图片处理

正文图片均为教师自行制作，无版权风险。2026-12-10 版共 10 个媒体对象：P7 自绘周期示意、P24 引用 PNG（UTAH 11 PDF 21）、P35 自绘 RDF 曲线（标「教学合成」）；本轮新增 6 张教师示意图——P28 关系归纳偏置图、P29 四步实践流程、P35 RDF 公式表、P39 SMILES 记号表、P42 分子指纹类型表、P57 TASK2 分值表。P35 的 `image9.png` 为本轮更新。其余各页的表格、卡片与步骤条保持原生可编辑形状。

| 页 | 原图 | 处理 | 理由 |
|---|---|---|---|
| P5 | 三层结构栅格图（写「第 4 讲已解决」） | 删除，改原生三卡 | 「已解决」过强；改为可编辑卡 |
| P7 | 周期镜像栅格图（写「划超胞」） | 重绘同源示意图（自绘 PNG） | 正确做法是周期邻居搜索，不必手造超胞 |
| P13 | 同一分子三种写法截图（UTAH 11） | 删除，改原生表 | 5 cm 宽时正文不可读；表更清楚 |
| P17 | 二值邻接矩阵图 | 删除，改原生表 | 需区分二值 / 加权 / 多重边，不能一概说「无距离」 |
| P22 | 消息三步图 | 删除，改原生卡 + 一维例子 | 与 P29/P30 的 4 条边、5/4/9 对齐 |
| P35 | partial RDF 曲线（标题写「只数原子对」） | 重绘同源示意曲线（自绘 PNG） | 与 g_AB 定义一致；标注「教学合成」 |
| P49 | 四条路线栅格图（写「最强」、`**` 未渲染） | 删除，改原生四卡 | 去绝对化措辞与排版错误 |
| P24 | 三种聚合方式示意 | 保留（引用 PNG，UTAH 11 PDF 21，42 页复现） | 示意图正确，仅补「非互斥分类」 |

## 四、逐页来源

| 页 | 类型 | 来源 |
|---|---|---|
| P1 | 必讲 | 课程信息 1012680110（2 学分 / 32 学时）；V5 授课计划第 5 讲（第 3 周，2 学时）。 |
| P2 | 必讲·导航 | R2 §7.1 印刷 536 / PDF 550（图定义 538 / 552）；§7.3.8 636 / 650；§7.3.11 从 647 / 661 末起，648 / 662 为周期多像解释文字（该页无图 7.63）；附录 B 895 / 906、C 897 / 907、Fig. C.1 898 / 908。ISLP 2023 第 10 章。CGCNN 图 1 在 PDF 2（印刷 145301-2，已实看）；MPNN 式 1–3 在本地 PDF 3（已实看）；SELFIES Fig 1 印刷 2 / PDF 3（已实看）。 |
| P3 | 必讲 | V5 授课计划第 5 讲：10 + 25 + 20 + 15 + 10 + 10 = 90 分钟。γ-Al₂O₃ 的氧结构与形貌/表面复杂性见 Wang 等 2020, Nat. Commun. 11: 3620, DOI 10.1038/s41467-020-17470-4；配位实证见 Smrčok, Langer, Křesťan 2006, Acta Cryst. C62: i83–i84, DOI 10.1107/S0108270106026850（特定晶体，不作所有 γ 的通则）。 |
| P4 | 必讲·分隔 | 课程方案；与第 4 讲「成分特征」衔接。 |
| P5 | 必讲 | 课程方案；R2 §7.1 图表示（印刷 536 / PDF 550）作背景。 |
| P6 | 补充 | 课程方案；与第 3 讲数据卡、第 4 讲成分特征的口径一致。 |
| P7 | 必讲 | 课程方案；本讲自绘示意图（make_figs_v5.py），教学模型 a = 2.0 Å、A 在 0、B 在 1.0，r_cut = 1.1 Å。 |
| P8 | 必讲 | 课程方案；本讲 code_v5 graph_core.py 的 shift_range() 给出可复算的 n 范围。 |
| P9 | 补充 | pymatgen 文档（Structure.from_file / get_neighbors / density / volume / lattice）；旧脚本只作历史对照，本讲未执行。 |
| P10 | 补充 | 课程方案；邻居算法差异见 pymatgen 文档（VoronoiNN / CrystalNN）；本讲不引用旧脚本数值。 |
| P11 | 补充 | 课程方案；与第 11 讲图模型衔接。 |
| P12 | 必讲·分隔 | 课程方案；R2 §7.1。 |
| P13 | 必讲 | 课程方案；R2 附录 B（SMILES，印刷 895 / PDF 906）；图同构与邻接矩阵置换为标准图论结论。 |
| P14 | 补充 | 课程方案；R2 §7.1（图定义 538 / PDF 552）。 |
| P15 | 必讲 | 课程方案；R2 §7.3.8 消息定义中的边 / 全局特征。 |
| P16 | 补充 | 课程方案；Gilmer, Schoenholz, Riley, Vinyals, Dahl 2017, *Neural Message Passing for Quantum Chemistry*, PMLR 70: 1263–1272；arXiv:1704.01212v2（本地 14 页）（消息沿边定义）。 |
| P17 | 必讲 | 课程方案；SchNet 见 NeurIPS 2017 原文（本讲不展开）。 |
| P18 | 补充 | 课程方案；图论量定义见标准教材；材料解释需独立证据。 |
| P19 | 补充 | 课程方案；与第 3 讲结构可靠性、第 11 讲图模型解释衔接。 |
| P20 | 必讲 | 课程方案；SchNet / DimeNet / EGNN / NequIP 只列名，不展开公式。 |
| P21 | 必讲·分隔 | 课程方案；R2 §7.3.8（印刷 636 / PDF 650）。 |
| P22 | 必讲 | Tongyi Zhang, *An Introduction to Materials Informatics: Advanced Machine Learning*, Science Press / Springer, 2026（本地 914 页） §7.3.8（印刷 636 / PDF 650）；Gilmer, Schoenholz, Riley, Vinyals, Dahl 2017, *Neural Message Passing for Quantum Chemistry*, PMLR 70: 1263–1272；arXiv:1704.01212v2（本地 14 页） §2。 |
| P23 | 必讲（拆分页） | 同 P22：三步循环骨架；本页把公式落到本讲一维例子，数值来自 `code_v5/data/chain_1d.json`。 |
| P24 | 必讲 | R2 §7.3.8（636 / 650）；Gilmer 等 2017（PMLR 70: 1263–1272；arXiv:1704.01212v2）；Veličković 等 2018（ICLR，arXiv:1710.10903）。三栏原图来自 `MaterialsInformatics/course_notes/11. crystal graph neural networks.pdf` 第 21 页（同图在第 42 页复现；本地 59 页版，已实际渲染核对）。 |
| P25 | 必讲（拆分页） | 同 P24：三种聚合方式；本页给出聚合/更新公式示意（a、c 两邻居）。 |
| P26 | 补充 | CGCNN：PRL 120: 145301, DOI 10.1103/PhysRevLett.120.145301。SchNet：Schütt, Kindermans, Sauceda, Chmiela, Tkatchenko, Müller, NeurIPS 2017（arXiv:1706.08566）。MEGNet：Chen, Ye, Zuo, Zheng, Ong, Chem. Mater. 31: 3564–3572 (2019), DOI 10.1021/acs.chemmater.9b01294。ALIGNN：Choudhary & DeCost, npj Comput. Mater. 7: 185 (2021), DOI 10.1038/s41524-021-00650-1。（SchNet / MEGNet / ALIGNN 的完整论文题名见第一节） |
| P27 | 补充（拆分页） | 同 P26：四个关键设计选择的承接页，无新增文字。 |
| P28 | 必讲 | 课程方案；R2 §7.3.8（消息函数与读出）。 |
| P29 | 必讲·实践 | 本讲 code_v5 graph_core.py 的模型定义与 data/chain_1d.json。 |
| P30 | 必讲·实践 | code_v5 实跑：outputs/demo_chain（4 有向边、2 无向周期边、messages.csv、renumber.md）。 |
| P31 | 补充 | 课程方案；与第 8、9 讲评估协议一致。 |
| P32 | 补充 | 课程方案；与第 8 讲「可信评估」衔接。 |
| P33 | 必讲 | 课程方案；R2 §7.3.11（CGCNN，647 末 / 661 末；648 / 662 是周期多像解释文字，该页无图 7.63；实际构造见图 1，CGCNN 原文 PDF 2 / 145301-2）。 |
| P34 | 必讲·分隔 | 课程方案；UTAH 12 的图是微结构两点统计，不作 RDF 使用。 |
| P35 | 必讲 | 课程方案；本讲自绘示意曲线（make_figs_v5.py），已标「教学合成」。 |
| P36 | 补充 | 课程方案；两点统计的非唯一性是经典结论。 |
| P37 | 补充 | 课程方案；归一化与 bin 选择为标准做法，具体取值依体系。 |
| P38 | 必讲·分隔 | 课程方案；Krenn, Häse, Nigam, Friederich, Aspuru-Guzik 2020, *Self-referencing embedded strings (SELFIES): A 100% robust molecular string representation*, Mach. Learn.: Sci. Technol. 1: 045024, DOI 10.1088/2632-2153/aba947（本地 9 页，含下载封面）；RDKit GettingStartedInPython 文档。 |
| P39 | 补充 | 课程方案；R2 附录 B（印刷 895 / PDF 906）——书内「唯一」的表述过宽，不照抄。 |
| P40 | 必讲 | Krenn, Häse, Nigam, Friederich, Aspuru-Guzik 2020, *Self-referencing embedded strings (SELFIES): A 100% robust molecular string representation*, Mach. Learn.: Sci. Technol. 1: 045024, DOI 10.1088/2632-2153/aba947（本地 9 页，含下载封面）（Fig. 1 在印刷 2 / PDF 3）。 |
| P41 | 必讲 | 课程方案；RDKit 文档对 Morgan 指纹的说明（半径、位数、手性选项）。 |
| P42 | 补充 | RDKit 文档：MACCS 167 位（含 1 个未用位）、Morgan 半径与 nBits 参数；本讲未安装、未实跑。 |
| P43 | 必讲 | RDKit GettingStartedInPython 文档（读取范围：SMILES 解析、Morgan 指纹、描述符）；本讲未安装、未调用。 |
| P44 | 必讲 | 课程方案；R2 附录 B / C；RDKit 文档。 |
| P45 | 必讲·分隔 | 课程方案。 |
| P46 | 必讲 | 课程方案；MDL SDF 格式说明（2D/3D 标志）；本讲不解析 SDF。 |
| P47 | 必讲 | 课程方案；各格式官方说明：CIF（IUCr CIF 规范；core 字典 `_exptl_crystal.preparation` / alias `_exptl_crystal_preparation` 可记录晶体生长与制备细节，https://www.iucr.org/__data/iucr/cifdic_html/3/CORE_DIC/Iexptl_crystal.preparation.html 已核条目页）、VASP Wiki POSCAR https://vasp.at/wiki/index.php/POSCAR（已读原文；本讲不解析、不逐字段实现）、MDL SDF、XYZ、PDB。 |
| P48 | 必讲 | 课程方案；与 code_v5 graph_core.py 的去重规则一致。 |
| P49 | 补充 | 课程方案；与第 4 讲四列、第 3 讲 379 条快照的口径一致。 |
| P50 | 补充 | 课程方案；与第 8、9 讲消融与评估协议一致。 |
| P51 | 必讲 | 课程方案；容差因子定义见 Goldschmidt 1926 及后续文献（本讲不引用具体数值）。 |
| P52 | 补充 | 课程方案；与第 3 讲数据卡、第 8 讲分组评估衔接。 |
| P53 | 必讲·分隔 | 课程方案。 |
| P54 | 必讲 | 课程方案；三条对应全讲。 |
| P55 | 必讲 | 课程方案；与 P11/P17/P40/P41 口径一致。 |
| P56 | 补充 | 各包官方文档；旧脚本 import 段已核对（mol_features.py 无 sklearn）。 |
| P57 | 必讲 | V5 大纲与授课计划：TASK2 第 5→10 讲；第 5 讲 V4 第 54 页的分值结构。 |
| P58 | 必讲 | V5 授课计划；固定作业节点（TASK1 3→6、TASK2 5→10、论文评议从导论十篇选一 / 第 10 讲截止）。 |
| P59 | 必讲 | 课程方案；与 P29/P30 实践、P57 TASK2 衔接。 |

## 五、未核与限制

- R2 书内把 SMILES 说成「唯一」、把 ECFP 画成哈希示意；本讲不照抄为 RDKit 实际实现。
- CGCNN / MPNN / SELFIES 只读指定页/段，未复现实验；论文图未做像素级许可核验。
- RDKit 未安装、未调用；任何 Morgan / TPSA / SDF 输出都不是本讲生成的。
- 本讲不解析 CIF / POSCAR / SDF；结构核心只读明确 JSON，分子核心只读给定原子/键表。
- 图 7.63 只在 R2 正文被提及；本地 PDF 未定位到实际图页，本讲不写「该图已核」，改用 CGCNN 原文图 1（PDF 2 / 印刷 145301-2，已实看）作构造示意。
- UTAH 12 共三页：P1 封面、P2 是 PyMKS 微结构空间相关（两点统计 S2）截图、P3 转分子字符串封面；**不是原子 RDF 图**，本讲不给 g_AB 图配 UTAH12 出处。官网 https://pymks.readthedocs.io/en/stable/rst/notebooks/intro.html 原段已核；本讲未安装 PyMKS。
- P24 三栏原图来自 UTAH 11 PDF 第 21 页（第 42 页同图复现，59 页版，已渲染核对）。
- POSCAR 只读 VASP Wiki 官方格式说明 https://vasp.at/wiki/index.php/POSCAR：确认其无显式空间群 / 对称操作字段，对称性可由晶格与坐标推导；本讲不解析、不逐字段实现，也不声称已核对称推导流程。
- CIF 不是「绝不含合成信息」：IUCr core 字典 `_exptl_crystal.preparation`（alias `_exptl_crystal_preparation`）可记录晶体生长与制备细节，官方条目页 https://www.iucr.org/__data/iucr/cifdic_html/3/CORE_DIC/Iexptl_crystal.preparation.html 已核；本讲只提醒「不保证有、需核字段完整性」，不展开教学内容。
- α/γ-Al₂O₃ 只用「同成分不同结构」作反例；物相细节见备注引用，不教固定配位比例。
