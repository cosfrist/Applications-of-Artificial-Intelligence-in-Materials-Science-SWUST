# 第 8 讲 来源索引（V5，2026-12-16 版式重制）

> 54 页逐页列来源；页码为书内印刷页 / 本地 PDF 页。核验级别：题名级 / 摘要级 / 本地页级。
> 2026-12-16 重排与返修01只改版式、表述与呈现；科学数值、图表工作簿、论文原图与 `code_v5` 均沿用冻结源。

## 一、教材与参考书（实际定位）

| 项 | 完整题录 | 定位 | 本讲用法 |
|---|---|---|---|
| T（ISLP） | James, G., Witten, D., Hastie, T., Tibshirani, R., Taylor, J. (2023). An Introduction to Statistical Learning: with Applications in Python. Springer. ISBN 978-3-031-38747-0. DOI 10.1007/978-3-031-38747-0（本地 617 页） | §5.1.1 印 202 / PDF 214；§5.1.3 印 206—207 / PDF 218—219（Fig. 5.5 印 207 / PDF 219）；§5.2 印 212—213 / PDF 224—225；式 (5.8) 印 214 / PDF 226 | 必读 §5.1.1、§5.1.3、§5.2；选读式 (5.8) |
| R1 | Zhang, Tongyi. An Introduction to Materials Informatics: The Elements of Machine Learning. Science Press / Springer, ©2025 corrected publication 2026. DOI 10.1007/978-981-99-7992-9（本地 493 页） | §11.2 Feature Selection 印 381 / PDF 391（页首 Fig. 11.10 是 SVDD 示意，不是特征选择图） | 背景选读，不作分组 CV 教程 |

## 二、评估方法阅读（不是报告选题）

> 课堂两项报告与统一书面评议均从导论十篇（D1—D5、F1—F5）选题；下列两篇只作本讲评估方法读图的方法例 1、方法例 2，不另布置报告。

- **Meredig 2018（方法例 1：LOCO 与整簇留出）**：Meredig, B., Antono, E., Church, C., Hutchinson, M., Ling, J., Paradiso, S., Blaiszik, B., Foster, I., Gibbons, B., Hattrick-Simpers, J., Mehta, A., Ward, L. (2018). Can machine learning identify the next high-temperature superconductor? Examining extrapolation performance for materials discovery. Molecular Systems Design & Engineering 3, 819—825. DOI 10.1039/C8ME00012C。Fig. 1 在本地 PDF 3 / 期刊 821；实际面板：(a) k-means（k=5）多色簇，聚类在全输入空间进行；(b) 传统 CV 化学分布（青=训练 80%、洋红=测试 20%）；(c) 传统 CV 绝对误差；(d) LOCO 留出整簇（青=训练簇、洋红=留出簇，YNi2B2C 为例）；(e) LOCO 绝对误差。原论文图注对 (a)—(c) 的编号与面板有错位，本讲按实际面板定位，不改原图。t-SNE 只展示局部相似，不是精确物理距离。RSC CC BY 3.0，图片原字节等比显示。
- **Li 2023（方法例 2：数据库版本迁移）**：Li, K., DeCost, B., Choudhary, K., Greenwood, M., Hattrick-Simpers, J. (2023). A critical examination of robustness and generalizability of machine learning prediction of materials properties. npj Computational Materials 9: 55. DOI 10.1038/s41524-023-01012-9。Fig. 1 在本地 PDF 2：(a) 预测 vs DFT 形成能；(b) 纵轴为 E_DFT − E_ALIGNN（低估时为正）；单位均为 eV/atom。AoI = alloys of interest（目标合金集合）：前 34 种金属元素 Li 至 Ba 及仅由这些元素组成的合金空间。MP21 中 AoI 共 7800 条 = MP18 已有训练 2261 条（橙圈）+ 新 AoI 测试 5539 条（蓝色 hexbin，颜色条为计数 Counts，一个六边形不是一条记录）。MAE：训练组 0.013 来自 PDF 2 正文，**不是 Table 3 里的训练指标**；Table 3 在 PDF 3，列新 AoI 测试 0.297 与 MP18 全库 4239 条测试 0.022（不同测试集合，不能当同分布配对比较）。CC BY 4.0，图片原字节等比显示。

## 三、官方文档（方法定义，不是数据来源）

| 主题 | 链接 | 用途 |
|---|---|---|
| 交叉验证 | https://scikit-learn.org/stable/modules/cross_validation.html | K 折、嵌套 CV、groups |
| 嵌套 CV 示例 | https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html | 内外层职责 |
| GroupKFold | https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupKFold.html | 组不跨折 |
| TimeSeriesSplit | https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html | 时间划分定义 |
| 常见陷阱 | https://scikit-learn.org/stable/common_pitfalls.html | 全量预处理、重复身份、外层调参 |
| Ridge | https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html | SSE + alpha‖b‖² 目标 |

> 本机未安装、未运行 scikit-learn；以上仅方法定义参考，不能据此假称复现了 sklearn 实验。

## 四、代码与数据（字节事实）

| 文件 | 字节 | SHA256 | 说明 |
|---|---|---|---|
| `code_v5/run_v5.py` | 20882 | `31c2fe545c7fe3524ba25ecd9e69b0f0c3f1b25b1de696d7446eebac06050f9d` | 学生入口 1：SHA 校验、私有暂存、UTF-8 子进程、一次 rename 发布 |
| `code_v5/check_v5.py` | 43599 | `9fa1122ed98f12e90c883205b8a4db567cdfba1f7e13c511ba3336abe24e7039` | 学生入口 2：标准库独立复算指标、覆盖、折号、bootstrap 与 workflow |
| `code_v5/core/lec8_nested_cv.py` | 37145 | `bf9da938176b8a773ce69105feba7edb89a5eedc47b413d4bf2eb920c997911d` | 冻结核心（与源同字节） |
| `code_v5/README.md` | 12091 | `34fd66a3b5a1221332d6c4f9d0919de534814d643b8d3edc4b495065fbeae2b2` | 任务、命令、失败边界与已知导出说明 |
| `code_v5/core/data/nomad_snapshot.csv` | 25758 | `166edc1597faa6aa2bd4d4f7011a07e7a406cd61d41aad2a7e60e59bf152cfb3` | 379 条 × 4 列建模快照（166edc15…） |
| `code_v5/core/data/element_properties.csv` | 1458 | `35d43a8c7f3263364a893b0ebbb50da6f31a5514a8d658d3fec1a4d7413fe3ce` | Z 与 Pauling 电负性教学近似（35d43a8c…） |

- 随包结果 `code_v5/outputs/demo_run/` 共 21 个文件（含 `workflow.json`），由 V5 入口在私有全新目录实跑后逐字节复制。
- `code_v5` 全部文件原字节冻结；当前作业、评分与提交口径以 README、授课路线和教师公告为准；原 `code/`（V4）保留不改、不纳入交付。

## 五、图表与媒体

| 页 | 图 | 来源与保护 |
|---|---|---|
| P32 | 两协议 OOF 预测散点 + y = ŷ（原生 XY） | `demo_run/oof_predictions.csv`（各 379 点）；保留原图表 XML 与工作簿 `Microsoft_Excel_Sheet1.xlsx` |
| P36 | Meredig 2018 Fig. 1（原图 1919×935） | 本地 PDF 3 / 期刊 821；RSC CC BY 3.0；原字节等比 7.55×3.679 in |
| P37 | Li 2023 Fig. 1（原图 950×1472） | 本地 PDF 2；CC BY 4.0；原字节等比 2.98×4.617 in |
| P42 | 成分重采样直方图（原生柱图，30 箱） | `demo_run/bootstrap_macro.csv`（2000 份）；保留原图表 XML 与工作簿 `Microsoft_Excel_Sheet2.xlsx`；代码导出 SVG 为同数据 40 箱 |
| P44 | 最近训练距离 vs 绝对误差（原生 XY，两协议各 379 点） | `demo_run/oof_predictions.csv`；保留原图表 XML 与工作簿 `Microsoft_Excel_Sheet3.xlsx` |

每页右上角校标沿用源 `ppt/media/image1.png`；无其他位图、无整页截图、无装饰性 AI 图。

## 六、逐页来源（54 页）

| 页 | 来源与说明 |
|---|---|
| P1 | 课程方案：开课单位材料与化学学院、授课教师计算机科学与技术学院何刚教授；引导句来自本讲设计。 |
| P2 | ISLP §5.1.1/§5.1.3/§5.2 与式 (5.8)；R1 §11.2；Meredig 2018 Fig. 1（PDF 3 / 期刊 821，DOI 10.1039/C8ME00012C，方法例 1）；Li 2023 Fig. 1（PDF 2）/ Table 3（PDF 3），DOI 10.1038/s41524-023-01012-9，方法例 2；本讲数据 379 条 / 14 式。 |
| P3 | 课程方案：6/7→8 承接、四项能力、三项产出（两张表合计 HW8；一页计划归项目 40%）。 |
| P4 | 课程方案：五部分与页范围；补充页见各页页眉与授课路线。 |
| P5 | 章节过渡页。 |
| P6 | data_card.json 与 nomad_snapshot.csv 实读（379/14；每式 2—63；四列建模快照无结构/方法/时间字段；第 3 讲原始 7 列链仅粗空间群摘要）。 |
| P7 | 课程方案：四种拟应用与留出单位；新家族可按事先有依据的家族键分组，LOCO 特指聚类后留一簇，参考 Meredig 2018（本讲未实现聚类）。 |
| P8 | fold_metrics.csv 的 overlap_formula 列（13/12/10/11/12；F2 评价 11、训练 13、交集 10）；BeO 两条计算带隙 9.58694 与 7.5486 eV（显示 9.587 / 7.549）。 |
| P9 | fold_manifest.csv 汇总：random 76/76/76/76/75；group 95/76/37/68/103（3/3/3/3/2 式）；两矩阵全部 14 行数字保持原顺序。 |
| P10 | 冻结核心 parse_formula：元素符号 + 整数下标、整串消费、未知元素报错；当前 14 式无等价别名；BeO1/GaAs/AsGa 仅建键示例。 |
| P11 | Meredig 2018 DOI 10.1039/C8ME00012C 与 LOCO 定义；Group 5 折为 2—3 式；本讲未聚类。 |
| P12 | 课程方案：时间划分、gap 与可用时点示意；参考 TimeSeriesSplit 官方文档；本快照无时间字段。 |
| P13 | data_card.json：NOMAD 计算快照（并非 MP）、计算带隙读入已为 eV，本讲不重复换算、方法元数据缺失；合适划分不能修复标签/方法/单位不匹配。 |
| P14 | 课程方案 + scikit-learn common pitfalls：四类泄漏与信息流判据；同一 entry_id 跨侧始终泄漏，同式不同记录是否错配取决于预测目标。 |
| P15 | 课程方案：固定教学协议（对象、组键、5/3 折、MAE、6 λ、种子 2029/2030/2031/2032）；非科研预注册。 |
| P16 | 章节过渡页。 |
| P17 | fold_metrics.csv 与 fold_manifest.csv：折规模、评价式数、训练重叠；OOF 定义。 |
| P18 | 课程方案：内层 3 折选 λ、外层评价五步流程；平局容差 1e-12 取较小 λ。 |
| P19 | 课程方案 + scikit-learn cross_validation 文档；校准/阈值在开发数据或内层 OOF 定，评价折只应用冻结规则；本机未运行 sklearn。 |
| P20 | 课程方案：SSE/(2n)+λ‖b‖²/2；将本讲目标整体乘 2n 得 SSE+nλ‖b‖²，故 alpha=nλ（只乘本讲目标）；总体标准差 ddof=0；Ridge 官方文档。 |
| P21 | fold_metrics.csv：λ、训练/评价 n、评价式数、折 MAE；inner_cv_scores.csv：6 个 λ 内层 OOF MAE。 |
| P22 | protocol_comparison.csv 四行；fold_mean 参考 fold_metrics.csv（random 0.758、group 1.139）；formula_metrics.csv 的 14 式 macro；R² 全 OOF 一次计算。 |
| P23 | 课程方案：OOF 估流程、全 379 重训只作部署模型；不把重训模型说成验证过。 |
| P24 | 教师私有固定折 QA（group F0 95 条 +10000 eV）：λ 0.01、scaler/系数差 0、190 条 ŷ 差 0、MAE 1.4064→10000.42；私有 QA 脚本及完整私有输出不随包，PPT 讲评数值保留。 |
| P25 | 教师私有全量缩放 QA：1.2768→1.1044、RMSE 1.5259→1.3506、最大预测差 0.695 eV；不进入正常 outputs；私有 QA 脚本及完整私有输出不随包，PPT 讲评数值保留；common pitfalls 文档。 |
| P26 | 课程方案 + code_v5/README.md：四步实践、HW8 产出、环境故障替代说明。 |
| P27 | 章节过渡页。 |
| P28 | nomad_snapshot.csv（SHA 166edc15…）与 element_properties.csv（SHA 35d43a8c…）；data_card.json；四特征定义与教学近似说明；带隙读入已为 eV，不重复换算。 |
| P29 | fold_manifest.csv 与 inner_fold_manifest.csv：外层/内层可逐条重建；random 训练∩评价式 13/12/10/11/12，group 恒 0。 |
| P30 | run_v5.py / check_v5.py：两条命令各为完整一段（均含 `-X utf8`）、全新目录保护、关键输出、`-X utf8`；full 21 文件含 workflow，single random 13 输出 + workflow 共 14 文件、group 15 输出 + workflow 共 16 文件，不混总数；全部输出与返回码见随包说明。 |
| P31 | protocol_comparison.csv（讲评版，四行真实数值）；学生用空白表复算。 |
| P32 | oof_predictions.csv；原生 XY 散点两协议各 379 点 + y=ŷ；横轴为快照计算带隙 y、纵轴为折外预测 ŷ（eV）；24 个负预测、最小 −1.437 eV；纵轴 −2—10。 |
| P33 | 课程方案 + 课堂表单-V5/学生版/01；HW8 两张表合计一次、未按时扣 1 分、逐讲共 10 分最低 0 分；项目一页计划另列归项目；提交规则见 README。 |
| P34 | 章节过渡页。 |
| P35 | 课程方案：报告结构、质询要求、两项报告使用导论十篇（D1—D5、F1—F5）选题；Meredig/Li 为方法例 1/2，仅读图参考；不列分钟。 |
| P36 | 方法例 1：Meredig 2018 Fig. 1（原字节）；实际面板定位与错位说明；RSC CC BY 3.0。 |
| P37 | 方法例 2：Li 2023 Fig. 1 / Table 3：AoI = alloys of interest（目标合金集合，前 34 种金属 Li 至 Ba 及仅由这些元素组成的合金空间）；7800 = 2261 训练 + 5539 新测试；(b) 纵轴 E_DFT − E_ALIGNN，低估时为正；MAE 0.013（PDF 2 正文）/0.297/0.022（不同测试集合）；CC BY 4.0。 |
| P38 | 课堂表单-V5/学生版/02：证据记录为自用整理工具，不额外提交；第 10 讲交统一评议与约 300 字讨论记录，现场不单独计分。 |
| P39 | 课程方案：导论十篇任选 1 篇、1000—1500 字、约 300 字讨论记录、第 10 讲截止、论文环节 20%（书面 80%/记录 20%）、现场报告与质询不单独计分。 |
| P40 | 章节过渡页。 |
| P41 | fold_metrics.csv 折 MAE；样本标准差 ddof=1（random 0.0566、group 0.5127）；std/√5 不是独立标准误。 |
| P42 | bootstrap_macro.csv（2000 份）与 bootstrap_summary.json：group-Ridge 固定 OOF、14 式等权、B=2000、seed=2032、linear；观测 1.3021、区间 0.8369/1.8125；PPT 30 箱；14 式独立性与代表性未经证实，无总体 95% 覆盖保证。 |
| P43 | 课程方案：条件区间的能与不能；组间相关时独立重采样可能低估波动；推荐图注含条件。 |
| P44 | oof_predictions.csv 的 nearest_train_distance 与 abs_error；group-Ridge 379 条 r=−0.1316、random 379 条 r=−0.0062；group 最小距离 0.9474，random 377 个 0；OOD = out-of-distribution（分布外）。 |
| P45 | 第 7 讲：C_FP=2、C_FN=10、默认 0.5 对照、验证网格 t=0.2、校准仅概念未 fit；本讲只讲职责迁移。 |
| P46 | 课程方案 + Li 2023（PDF 5—7）：模型分歧与 UMAP 作为诊断线索；非普适 OOD 保证；本讲未训练委员会。 |
| P47 | 课程方案：成分外推、描述符外推、物理外推三类区分；group 协议边界。 |
| P48 | 课程方案：项目一页计划七栏与虚构示例；1—3 人、原则 ≤10 项；B 形式先确认相标签或目标性能数据、许可可得，不得编造硬度标签；填写随包《03-项目一页计划》表；本讲当堂提交即立项，第 10 讲中期检查。 |
| P49 | 课程方案：立项检查核对数据、标签、可用时点、验证协议与评价指标；证据要求；把数据、协议与指标三项写进一页计划。 |
| P50 | 教学大纲：项目占总评 40%，内部问题 20、方法 30、结果 25、复现 15、表达与贡献 10；本表是方法 30 + 结果 25 的 55 分子项；组内共享 90 + 个人 10；不新增分数。 |
| P51 | 课程方案：课堂练习四题任选两题口头作答；课堂反馈关注判断与依据，不单独计分。 |
| P52 | 课程方案：结论—适用范围—不能推出；无新增封存测试集；下一讲集成、核方法与模型解释。 |
| P53 | ISLP §5.1/§5.2 定位；方法示例 1（Meredig 2018 Fig. 1）；方法示例 2（Li 2023 Fig. 1 / Table 3）；ISLP 第 8、9 章；完整链接见本文件第三节与备注。 |
| P54 | 课程方案：HW8 两张表合计一次、未按时扣 1 分、逐讲共 10 分最低 0 分；项目一页计划当讲提交；第 10 讲 TASK2 7.5%、论文评议与讨论记录截止；TASK1—4 各 7.5%。 |

## 七、核验级别与未核项

- T / R1：本地 PDF 已按印刷页 / PDF 页打开核对（本地页级），不声称通读全书。
- 两篇论文仅作评估方法读图示例，不是报告选题；已核正文、图注与 Table 3 数值。Li 的训练 MAE 0.013 来自 PDF 2 正文，Table 3 只列两个测试集合（MP18 全库 0.022、新 AoI 0.297）；只对图/文许可作 CC BY 3.0 / 4.0 说明，不替未核的数据许可作保证；图片按原图字节、等比显示，未改数据。
- scikit-learn：只核官方文档方法定义，本机未安装、未运行；官方页为 stable 版本。
- 379 条为 NOMAD 计算带隙快照；第 6 讲已展示，本讲无新增封存测试集。
- 只有一组固定划分（2029/2030/2031/2032），未做重复随机划分、未在 bootstrap 内重新训练或调参；正常嵌套流程仍有折内拟合及外层重拟合。不声称显著性或总体最优。
- 冻结核心已知导出缺陷（空目录不写 bootstrap summary/hist）由 V5 入口按本次 CSV 补齐，细节见 `code_v5/README.md` 第 6 节。
- 私有 QA 脚本（P24/P25）及完整私有输出不随学生包分发；40 箱 `bootstrap_hist.svg` 实际在冻结 `code_v5/outputs/demo_run/` 内，随学生包；学生正常 full 输出为 21 个文件（含 `workflow.json`）。
