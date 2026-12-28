# 第 10 讲　来源索引（V5，2026-12-17 版式重制）

> 对应教师课件 `AI在材料科学中的应用-第10讲 无监督学习与研究方案中期检查-V5.pptx`，SHA256 见文末绑定行。
> 印 = 印刷页，PDF = 本地 PDF 页；逐页行只列本页实际依据。科学数值、成员、4 张原生科学图及其工作簿/缓存与 `code/` 75 个文件沿用冻结源；本讲新增 `code_v5/` 编码安全入口与顶层/讲授配套文档。

## 一、阅读定位

**指定（五页，三个阅读块）**
- ISLP §12.2.1 PCA 定义：印 505—506 / PDF 515—516。
- ISLP §12.2.4 尺度：印 512—513 / PDF 522—523（标准化权重与尺度约定；符号自由度正文在印 514 / PDF 524，单列导读/按需，不并入 512—513）。
- ISLP §12.4 K-means：印 523 / PDF 533（算法 12.2、式 12.17/12.18；§12.4 全节印 521—524 / PDF 531—534）。

**导读 / 按需**
- ISLP §12.2.4 符号自由度正文：印 514 / PDF 524。
- ISLP §12.2.2 重建：印 509—510 / PDF 519—520；§12.2.3 方差与 PVE：印 510—512 / PDF 520—522。

**背景与选读**
- 教材 T：James, G., Witten, D., Hastie, T., Tibshirani, R., Taylor, J. (2023). *An Introduction to Statistical Learning: with Applications in Python*. Springer. ISBN 978-3-031-38747-0；DOI 10.1007/978-3-031-38747-0；https://www.statlearning.com/ （本地 617 页）。
- R1：Zhang, Tongyi. *An Introduction to Materials Informatics: The Elements of Machine Learning*. Science Press / Springer, ©2025（corrected publication 2026）；DOI 10.1007/978-981-99-7992-9。§2.2 PCA / PCR 印 24—33 / PDF 39—48 仅背景；PCA 与 PCR 不同，本讲未运行 PCR。
- Huang, Wang, Rudin & Browne (2022). *Towards a comprehensive evaluation of dimension reduction methods for transcriptomic data visualization*. Communications Biology 5:719. DOI 10.1038/s42003-022-03628-x；https://www.nature.com/articles/s42003-022-03628-x 。PDF 1 摘要（五类指标）、PDF 2 Fig 1（HIV 感染者 PBMC，即外周血单个核细胞，转录组；细胞类型来自差异表达与既有知识注释）；只作课内方法阅读，不列为新增正式论文候选。
- McInnes, Healy & Melville (2018). *Uniform Manifold Approximation and Projection for Dimension Reduction*. arXiv:1802.03426（2018 初版，2020 年 v3 修订；https://arxiv.org/abs/1802.03426）；官方参数页 https://umap-learn.readthedocs.io/en/latest/parameters.html 。选读，本讲未安装/未运行。
- 导论十篇：D1—D5、F1—F5（第 4 讲已核名单）；本讲只作为论文评议范围，不在此重复书单，学生说明与表单给出自足入口与 DOI。

## 二、代码、数据与入口

- `code/` 共 75 文件原字节冻结：`lec10_unsupervised.py`（57,798 B，SHA 见清单）、`student_check.py`（47,692 B）、`README.md`（7,586 B，历史技术记录）；`code/data/nomad_snapshot.csv` `166edc15…`（25,758 B，379 条 / 14 式）；`element_properties.csv` `35d43a8c…`（1,458 B）；`code/outputs/` 为 2026-10-23 真实四分支输出（含 `run_index.json`、四分支各 16 文件与 5 张比较表）。
- `code_v5/run_v5.py`：包装冻结 `code/lec10_unsupervised.py`；stdout/stderr UTF-8（errors=replace）；强制 `--output-dir`，拒绝写 `code/`、`code_v5/`、课前 `outputs/`、已有非空目录、尾点尾空格与非法路径；通过 `runpy` 调用原源码。
- `code_v5/check_v5.py`：包装冻结 `code/student_check.py`；同样处理输出编码；拒绝未提供 `--compare` 的单侧 `--report`（exit 2）；报告只允许独立新文件。
- 实测：普通 Python（无 `-X utf8`、清空 UTF-8 环境变量，含 `PYTHONIOENCODING=gbk` 重定向）在中文空格路径包根跑通四条命令；单分支输出 16 文件；`raw01` / `std01` 检查 exit 0；无效输出/保护路径/已有输出 exit 2；无 `__pycache__`。
- 科学口径：记录 379、化学式 14；四特征 mean_Z/var_Z/mean_EN/range_EN；band_gap 为已转换计算带隙 eV，不参与 PCA/K-means 拟合及选择，也不用于选列/K/seed；输入文件 SHA 按完整文件（含带隙列）计算；记录为快照记录，不是独立结构。K=3、n_init=20、max_iter=300；种子 SeedSequence([10010, mode_code, scale_code, r])；raw 中心化、standardized σ ddof=0；零 σ 列置 1 并记标志。

## 三、图表与媒体

- 原生科学图 4 张：`chart1.xml`（P14 records/raw 气泡图）、`chart2.xml`（P15 records/standardized 气泡图，系列为簇 0/1/2，色值 #0E3F8C/#B26A00/#2E7D32）、`chart3.xml`（P16 PC1 PVE 与 PC2 PVE 两个系列柱图，四分类为 records/raw、records/standardized、14 式/raw、14 式/standardized 四分支）、`chart4.xml`（P23 raw 分支 20 个起点 inertia 的簇内平方和柱图，标题为“raw 分支各起点 inertia”），各带 `_rels` 与 `Microsoft_Excel_Sheet1—4.xlsx`；`ppt/media/image1.png` 校徽。以上 13 个部件与源逐字节一致；仅修改幻灯片形状位置/尺寸，未改图表 XML、工作簿、缓存或数据系列。P15 保留 chart2 原生可见图例（簇 0/1/2），不新增外加图例、不改 chart2 字节。
- 气泡面积编码记录数（P14/15），不是统一散点；20 起点柱全保留；未栅格化图表。
- 其余图形为可编辑原生形状/表格/文本；无新增外部截图或链接。

## 四、逐页来源（54 页）

| 页 | 来源与说明 |
|---|---|
| P1 | 课程方案：封面；开课单位材料与化学学院、授课教师计算机科学与技术学院何刚教授分列；主线“比较尺度与样本权重，限定探索结论”。 |
| P2 | 课程方案：四条学习目标、三项产出（探索图含尺度比较、风险清单、论文材料）；HW10 两件一次；TASK2/论文第 10 讲截止。 |
| P3 | 阅读导航：指定五页（505—506/515—516、512—513/522—523、523/533）；符号正文 514/524 导读/按需；R1 §2.2 背景；Huang 2022 DOI、McInnes 2018 arXiv；完整五位教材作者、题录与 URL 见本文件第一节。 |
| P4 | 课程方案：五部分（PCA 与尺度、距离与聚类、项目中期检查、独立实践、论文研讨②）；补充页 10/13/16/24/27/29/52/53。 |
| P5 | 分节 01；核心陈述“变换尺度会改变方差方向与距离”。 |
| P6 | `code/outputs/records_standardized/run_metadata.json`：μ=(19.9369,60.7672,2.2118,0.8476)，σ=(10.3921,87.7811,0.1936,0.3973)；379/14/4；缺完整结构/计算方法信息；band_gap 未用于 fit/选列/K/seed。 |
| P7 | 由 σ 计算 σ²=108.00/7705.52/0.0375/0.1578，占总量 1.38%/98.62%/<0.01%/<0.01%；raw PC1 载荷 var_Z 0.9996；raw A=X−μ、std A=(X−μ)/σ（ddof=0）。 |
| P8 | ISLP §12.2.1 印 505—506 / PDF 515—516：单位向量最大化投影方差；解释方差占比（PVE）；v 与 −v 得分反号；不白化。 |
| P9 | 本讲自设四点教学例（非材料数据）：μ=(2.5,4.0)、v₁=(0.5760,0.8174)、PVE₁=99.55%、残差平方和 RSS₁/TSS=0.0045（总平方和 TSS=15.0）；表内坐标为真实算术。 |
| P10 | `records_raw/pca_model.json` 与 `records_standardized/pca_model.json`：S、秩=4、t_us_maxdiff；SVD A=U diag(S)Vᵀ，T=AV=U diag(S)；U 不落盘。 |
| P11 | `pca_model.json` 载荷矩阵：左表为标准化四 PC（z=(X−μ)/σ，T=zV），右表为原始尺度前二 PC；PVE；t₁ 展开系数取整；重建先回 A 再反变换加 μ/乘 σ。 |
| P12 | `pca_summary.csv`、`reconstruction_summary.json`：两分支残差比与 PVE；高 PVE 只说明相对重建误差较小，不代表二维近似够用或预测准；ISLP §12.2.2 印 509—510 / PDF 519—520、§12.2.3 印 510—512 / PDF 520—522。 |
| P13 | 符号规则同 `pca_model.json`；重根例 A=diag(3,3,0) 完整奇异值 (3,3,0)；子空间旋转 37° 后重建在浮点误差内一致；不编精确误差数。 |
| P14 | `records_raw/formula_projection.csv`、`pca_figure_points.csv` 与 `chart1`；PC1 极值 InN 380.31、CdS 195.48、GaN 83.18；其余 11 种约为 −60.1 至 3.3（BN −60.1151、GaP 3.3122）；气泡面积与记录数成正比（最多 63、最少 2）。 |
| P15 | `records_standardized/formula_projection.csv` 与 `chart2`；PC1/PC2 PVE 58.7510%/29.5771%；BeO 3.02、InN 4.31、CdS 2.48；两图分别聚类，同色不代表同一簇。保留 `chart2.xml` 原生图例（簇 0/1/2，色值 #0E3F8C/#B26A00/#2E7D32），移除重复外加图例，chart2 字节未动。 |
| P16 | `formula_equal_comparison.csv` 与 `chart3`：14 式 raw 98.98%/1.02%（累计 99.9988%）、std 52.91%/31.02%（83.9364%）；ARI(14)=0.2425196850；不是结构去重。页内表为 14 式两分支摘要；原生 `chart3` 实际含 records/raw、records/standardized、14 式/raw、14 式/standardized 四分支的 PC1/PC2 两系列。 |
| P17 | `run_metadata.json` 与特征定义（`features.csv` 四列）：成分相近、物相、预测带隙、二维保距四行证据边界；材料解释需额外领域证据。 |
| P18 | 第 8/9 讲监督评估规则与本讲描述性探索对比；每个训练折内拟合标准化器/PCA，评价折只做变换；第 6/8/9 讲未跑 PCA。 |
| P19 | 分节 02；陈述“尺度决定距离的各列权重”。 |
| P20 | `code/outputs/records_*/features.csv` 与 σ 计算：AlN–AsGa raw 549.2325（88.1/11.7/0.0/0.2%）、std 14.514013（30.9/0.1/20.0/49.0%）；AlN–BN raw 80.231125（19.9/79.8/0.1/0.2%）、std 2.561261（5.8/0.3/48.2/45.7%）。 |
| P21 | ISLP §12.4 印 521—524 / PDF 531—534，算法 12.2 与式 12.18 在印 523 / PDF 533；式 12.17 成对目标=2×本讲 inertia；inertia/中心/并列（目标值绝对差≤1e−10 取最小 r）/失败/停止规则见 `kmeans_model.json`。 |
| P22 | 四点教学例 (0,0)(0,2)(8,8)(8,10)，初始中心 c₁=(0,0)、c₂=(8,8)，分别对应簇 0 和 1；更新中心 (0,1)(8,9)；所属簇新中心 d² 均为 1；label 不变停止。 |
| P23 | `records_*/starts.csv` 与 `chart4`：20 起点；chart4 为 raw 的 20 个起点 inertia；raw 3 种目标值、最小 447034.1819658263（r=4/6/15 并列选 4）、最大 856727.4690186478（约 1.92 倍）；std 11 种、最小 495.40389130766505（r=0）；跨尺度不可比。 |
| P24 | K 的算法含义：固定 K=3 教学；平方欧氏与中心划分的紧凑偏好、尺度/离群敏感；本次两流程分区 ARI 0.3362 且未隔离初始随机流；替代方法仅选读，未运行。 |
| P25 | `records_standardized/assignments.csv`：141/149/89（37.2/39.3/23.5%）；簇号由四维拟合确定再映射到二维显示，投影不改变已有簇号；成员 379 记录 vs 14 坐标；不画二维 Voronoi。 |
| P26 | `contingency.csv`、`scale_comparison.csv`：3×3 交叉表（行合计列）；ARI=0.3361736818577825（n=379）；簇号任意，未匹配时对角和 204/379 非准确率；raw 簇1 26 条全落 std 簇2。 |
| P27 | 层次聚类方法定义：linkage 为连接准则；single/complete/average；average 为全部跨簇成对距离均值，不是质心距离；本讲未运行。 |
| P28 | 簇与物相边界：同式必同簇因四特征相同，真实结构未必同；3 簇≠3 相；需独立结构/衍射/谱学证据。 |
| P29 | UMAP 参数与来源：McInnes 等 2018 arXiv:1802.03426（2018 初版/2020 v3 修订）；官方 parameters 页；未安装/未运行；降维表示需另设标签。 |
| P30 | Huang 等 2022, Commun Biol 5:719, DOI 10.1038/s42003-022-03628-x：PDF 1 五类指标、PDF 2 Fig 1 HIV/PBMC（外周血单个核细胞）免疫细胞数据注释；本讲只用方法阅读、未复现。 |
| P31 | 分节 03；复用第 8 讲一页计划与基线，补一条风险与行动。 |
| P32 | `run_metadata.json` 的 `data`/`band_gap` 标志与第 8 讲样本身份：来源/许可、单位、记录 vs 结构、标签时点、样本单位；SHA 只完整性不证明许可全核。 |
| P33 | 第 9 讲包 `code_v5/outputs/protocol_comparison.csv`：同一 379 条记录 OOF；表头“第9讲折外结果”；random mean 1.3318/−0.0099、Ridge 0.7580/0.6872、RF 0.4404/0.8512；group RF 1.2126/0.1077；同 group 另列 pooled 按记录与 macro 按式等权（单位 eV）：Ridge 1.2768/1.3021、RF 1.2126/1.3753，按记录 RF 较低、按式等权 Ridge 较低；不跨协议或第 6 讲固定划分排名；本讲无新监督运行。 |
| P34 | 第 9 讲现行 P37 矩阵（解释训练子集 194 条，非全 379）：mean_EN/range_EN r=+0.959、mean_Z/mean_EN −0.764、mean_Z/range_EN −0.758、mean_Z/var_Z +0.044；重复权重 2—63；raw/std ARI 0.3362；载荷与分区均受上游设置影响；seed 含 scale_code。 |
| P35 | 风险记录八字段教学示例：路径 `code/outputs/records_standardized/run_metadata.json` 与 `formula_counts.csv`；工时为教学估计非实测；方法元数据不足只作可能影响表述。 |
| P36 | 课程方案：11—30 人两两配对/奇数班末组三人；互查与反馈；HW10 与过程旧计分无关，不新增报告。 |
| P37 | 课程方案与 V5 教学大纲：表头短名“TASK2评分项”，首列仅表示/模型与验证/解释与复现，末列分值 40/40/20；右卡明确论文内部书面占 80%、讨论占 20%，书面内理解 40/批判 40/表达与引用 20，与全课总评论文 20% 分开；总评 30/10/20/40 与 HW 10 分及时性；十篇范围与第 10 讲截止。 |
| P38 | 课程方案：八字段可选风险清单；本次风险清单与既有探索图合计 HW10 一次，项目自身仍占 40%；第 14 讲前代码反馈、第 16 讲前 24 小时终稿；示例 2 h/0.5 h 为教学估计，学生区分实际投入与个人预估；不新增通过线。 |
| P39 | 分节 04；独立实践动作；教师不代跑，故障如实标记。 |
| P40 | 顶层 README、`code_v5/README.md` 与学生说明四条普通命令；`code_v5/run_v5.py`/`check_v5.py` 保护规则；`code/outputs` 为课前冻结输出非学生自产。 |
| P41 | `run_metadata.json`：SHA、379/14/n_fit、四列；raw sigma=[1,1,1,1]/sigma_ddof=null；std 真实 σ ddof=0；两分支均有 band_gap 未使用 false 标志。 |
| P42 | `pca_summary.csv` 与 `reconstruction_summary.json` 两分支真实值（对照/讲评）；学生空白表独立在 `课堂表单-V5/学生版/探索图与尺度比较-学生填写-V5.md`。 |
| P43 | `contingency.csv`、`records_*/kmeans_model.json`/`starts.csv`/`scale_comparison.csv`：交叉表、raw r=4 inertia 447034.182、std r=0 inertia 495.404、“有效 / 总起点”20/20；ARI=0.3361736818577825。 |
| P44 | `records_raw/formula_counts.csv` 与 `formula_equal_comparison.csv`：14 式计数；“每式等权”；records vs 每式等权 raw 的 PC1/PC2 页面显示 98.68/1.31 与 98.98/1.02，累计仍 99.9986%/99.9988%，备注保留全精度；映射 ARI raw 0.5233464620、std 0.6964581253（n=379）；最大 63/最小 2=31.5。 |
| P45 | 六字段图注示例取 P14 raw 图；学生填写入口 `课堂表单-V5/学生版/探索图与尺度比较-学生填写-V5.md`；与尺度比较合并、HW10 一次。 |
| P46 | 结论讲评：前两条过度、后两条有效；标准化 PC1 方向系数 mean_EN +0.62、range_EN +0.58、mean_Z −0.50、var_Z +0.14（原值 −0.4998/+0.1447/+0.6224/+0.5847）；ARI=0.336、n=379 只述 raw 与 standardized 两流程在此快照分区不同、未隔离初始随机流，不称纯尺度因果；判断以数据/协议证据为准。 |
| P47 | 课程方案：卡头“提交内容/自检范围”；HW10 = 探索图 + 风险清单一次；六字段图注含尺度比较（PVE、ARI 写清 n），可复用课堂表；student_check 只证自洽；未完成写缺口；不新增通过线/罚档。 |
| P48 | 分节 05；两项完整报告与质询；从导论十篇中选一篇论文评议；是否上台都交本人选文材料，不改变评分标准。 |
| P49 | 课程方案与教学大纲：论文 20%、内部 80/20、书面 40/40/20；十篇 D1—D5/F1—F5；1000—1500 字 + 约 300 字讨论第 10 讲截止；是否上台不改变评分标准，书面 80 / 讨论 20 分别评分；卡片下方单行表单入口“表单：课堂表单-V5/学生版/论文评议与讨论记录-学生填写-V5.md”。 |
| P50 | 报告流程与质询三问（源页/换分组/反例）；常见问题取代扣分点；书面按 P49 标准。 |
| P51 | 两条依据局限、一项可检验改进、讨论记录约 300 字；不增加第三场/第二篇长评议；换场在既有块内完成（具体分钟仅见授课路线）。 |
| P52 | 阅读索引与 P3 一致：教材指定五页 505—506/515—516、512—513/522—523、523/533；Huang PDF2 Fig1 为课内方法导读（不另交评议）；符号自由度 514/524 单独导读；选读 509—511/519—521、521—524/531—534、R1 24—33/39—48。 |
| P53 | 六个术语符号/定义/出现页/常见误用：score、loading、PVE、centroid、inertia、ARI；正文首次出现已展开。 |
| P54 | 课程方案：左侧课堂产出与截止（HW10两件一次、论文与TASK2本讲截止、TASK3第11讲发布/第13讲截止）；底部概念总结 PCA 从数据方差学习线性无监督表示、监督神经网络不保证更好；项目节点“第 14 讲前代码反馈；第 16 讲前 24 小时终稿”；第 11 讲用 AFLOW 作者数据预测剪切模量（GPa），本讲只探索成分分布、两讲指标不能直接比较；图网络用于教学、AFLOW 日志用于复算，不表示恢复结构或在本机新训练。 |

## 五、核验与边界

- 数据为 NOMAD 计算带隙快照（379/14/4）；不是独立结构或实验重复；缺完整结构/计算方法信息；来源许可未全部核实。SHA 仅完整性；输入文件 SHA 按完整文件（含 band_gap 列）计算；带隙不参与 PCA/K-means 拟合及选择，不声称任何输出字节都不依赖带隙列。
- 本讲所有 PCA/K-means/ARI 为全快照或 14 式等权描述性探索；无封存测试集，未做显著性、seed 稳健性、四维联合支持或独立外推检验；不宣称材料发现或模型普遍更优。
- 未安装/运行 UMAP、层次聚类、GMM、PCR；Huang 2022 只用方法阅读、未复现；教材例不改称 NOMAD 结果。
- `code/` 75 文件与 `code_v5` 包装入口已实测；原 `code/README.md` 为历史记录不作当前入口说明。
- 教师参考表单不进入任何 ZIP；学生包不含教师讲义/路线/教师参考/复算构建脚本；学生 PPT 备注全空。

SHA256 绑定：见 `SHA256-清单-V5.md` 与教师 PPT 文件；本文件不写自身哈希。
