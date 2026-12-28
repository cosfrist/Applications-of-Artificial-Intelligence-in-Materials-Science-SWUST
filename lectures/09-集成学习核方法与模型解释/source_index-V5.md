# 第 9 讲 来源索引（V5，2026-12-16 版式重制）

> 对应教师课件 `AI在材料科学中的应用-第9讲 集成学习核方法与模型解释-V5.pptx`，SHA256 `91610dc51a7f8f018b49cd3ad2bb278d7f4087981a2b88e3e9e4ffd30625f92f`。
> 印 = 印刷页，PDF = 本地 PDF 页；逐页行只列本页实际用到的证据。本讲为 2026-12-16 版式重制，只重排版式、精简文字并同步考核口径；科学数值、成员、7 张原生图表与 `code_v5` 数据/代码/输出均沿用冻结源。

## 一、阅读定位（三页指定，其余导读或选读）

**唯一最小指定（3 页）**
- ISLP §8.2.2 随机森林：印 346—347 / PDF 357—358（mtry 与 bootstrap）。
- ISLP §9.2.2 软间隔的 C 对照：印 375 / PDF 386（页眉 §9.2，承接 §9.2.2 的 Eq9.12—9.15；§9.3 自印 377 / PDF 388 起；不扩大阅读量）。

**课上导读（不要求通读）**
- ISLP §8.1 The Basics of Decision Trees：印 334—337 / PDF 345—348（Eq8.1—8.3、递归二分、剪枝、Algorithm 8.1）；§8.2.1 Bagging 与 OOB 印 343—345 / PDF 354—356（OOB 正文印 345 / PDF 356）；§8.2.3 Boosting 印 348—349 / PDF 359—360（Algorithm 8.2）；§9.1—9.3 分类间隔与核印 370—381 / PDF 381—392（线性/多项式背景 379—380 / PDF 390—391；RBF 核 Eq9.24 在印 381 / PDF 392）。
- 书目：James, G., Witten, D., Hastie, T., Tibshirani, R., Taylor, J. (2023). *An Introduction to Statistical Learning: with Applications in Python*. Springer. ISBN 978-3-031-38747-0；DOI 10.1007/978-3-031-38747-0（本地 617 页）。

**背景选读**
- R1：Zhang, Tongyi. *An Introduction to Materials Informatics: The Elements of Machine Learning*. Science Press / Springer, ©2025 corrected publication 2026；DOI 10.1007/978-981-99-7992-9（本地 493 页）。
  - 第 4 章 Support Vector Machine 印 85 / PDF 98 起：§4.1 印 85 / PDF 98、§4.2 印 91 / PDF 104、§4.3 印 100 / PDF 113、§4.4 SVR 印 107 / PDF 120（Eq4.23a）。
  - 第 6 章 Ensemble Learning 章起始印 141 / PDF 154（AdaBoost 正文印 142 / PDF 155 起；印 143—145 / PDF 156—158；印 158—160 / PDF 171—173）。
  - 第 12 章 Interpretative SHAP Value and Partial Dependence Plot 印 429 / PDF 438 起：SHAP 印 429—430 / PDF 438—439；PDP 印 447—449 / PDF 456—458（Eq12.29a 印 448 / PDF 457、Eq12.29b 印 449 / PDF 458）。

**原文选读**
- Breiman, L. (2001). Random Forests. *Machine Learning* 45, 5—32. DOI 10.1023/A:1010933404324；作者稿 PDF 8—9（§3.1 / §4）。
- Lundberg, S. M., Lee, S.-I. (2017). A Unified Approach to Interpreting Model Predictions. arXiv:1705.07874v2；PDF 2/4/5（Definition 1 / Eq1；Properties 1—3 与 Theorem 1 / Eq8；条件价值与 Eq9—12）。

## 二、代码、数据与复算（原字节冻结）

- 代码/数据：`code_v5/run_v5.py` `3e411831…`（16885 B）、`check_v5.py` `cd1e98e7…`（58851 B）；冻结核心 `core/lec9_models.py` `f0c0714d…`（61061 B）；冻结检查器 `core/student_check.py` `ef549bde…`（26192 B）；快照 `core/data/nomad_snapshot.csv` `166edc15…`（25758 B，379 条 / 14 式）；元素表 `core/data/element_properties.csv` `35d43a8c…`（1458 B）。
- `code_v5/outputs/` 为 2026-10-27 V5 入口真实 full 运行输出：23 个输出 + 4 个 `rf_audit` 文件 + `workflow.json`；`code_v5/README.md` 原字节冻结，其历史说明不替代本讲口径。`复算记录-V5/check_report.json` 为冻结 `check_v5.py` 的 90/90 历史复算记录。
- 版本与耗时：Python 3.14.5、NumPy 2.4.6、Windows 11；`versions.json` 的 `elapsed_s=18.044`（2026-10-27 历史运行），`fold_metrics.csv` 每折 `seconds` 为 0.989—1.766 s（含 24 候选 + 1 外层重 fit）。本讲不声称重新计时。
- 种子：outer_random 2029、outer_group 2030、inner_base 2031（内层 = 2031 + 外层折号）、cart 9040、refit 9041、permutation 9042、development 9043。
- 真实六行 OOF（`protocol_comparison.csv`）：random mean/Ridge/RF = MAE 1.3318/0.7580/0.4404、RMSE 1.7260/0.9605/0.6626、R² −0.0099/+0.6872/+0.8512、macro 1.8162/0.9348/0.6694；group = 1.3661/1.2768/1.2126、1.7926/1.5259/1.6224、−0.0894/+0.2107/+0.1077、1.8782/1.3021/1.3753。单位 eV（R² 无量纲）。
- 开发解释：group 外层 0 训练 284 / 11 式 → inner0 训练 194 / 7 式、inner0 评价 90 / 4 式（Be2Si、CSi、CdS、SeZn）；外层评价 95 条不参与解释。基准 MAE 0.8279 eV；置换 4×10=40 次；PDP 网格 10/23/32/50，4 点值 3.0551/1.5324/1.1171/1.1171 eV。
- 独立复算，样本与口径：`check_v5.py` 只收 full 目录；`single`/`development` 无完整 OOF，按参数错误拒绝。

## 三、图表与媒体

| 页 | 图 / 媒体 | 数据与来源 |
|---|---|---|
| P7 | 原生 XY 散点 `chart1.xml` + 工作簿 | 6 点教学例 x=1…6、y=0.2/0.3/2.9/3.1/3.0/5.2；叶均值、切点与图例 |
| P18 | 可编辑原生形状示意（非图表） | w=(0,4)、b=−2.4，2 个红圈 ξ>0；二维示意，非材料数据 |
| P19 | 原生 XY 曲线 `chart2.xml` + 工作簿 | 核相似性 exp(−γd²)，γ=0.5/2.0/8.0，21 个距离点；示意非拟合 |
| P29 | 原生簇状柱图 `chart3.xml` + 工作簿 | 六行 pooled MAE 柱；`protocol_comparison.csv` |
| P30 | 原生簇状柱图 `chart4.xml` + 工作簿 | 14 式 Ridge/RF 的 group MAE；`formula_metrics.csv` |
| P32 | 原生 XY 散点 + 误差线 `chart5.xml` + 工作簿 | 4 特征 10 次置换均值 ± 标准差；`permutation_importance.csv` |
| P38 | 原生 XY 曲线 `chart6.xml` + 工作簿 | 4 点 PDP；`pdp.csv` |
| P40 | 原生 XY 散点 `chart7.xml` + 工作簿 | 14 个 formula 的 (mean_Z,var_Z) 投影；非逐条记录 |
| P46 | 原生可编辑范围条（形状）+ 表 | `fold_manifest.csv` 训练范围与 `oof_predictions.csv` RF 预测范围；示意 0—10 eV |
| 全页 | 校徽 `ppt/media/image1.png`（原字节） | 原比例；无其他照片、无整页截图、无装饰性图 |

- 7 张原生科学图的 `chart1—7.xml`、`_rels`、`Microsoft_Excel_Sheet1—7.xlsx`、数据缓存、系列与公式保持原字节；仅移动位置与尺寸（P18 与 P46 为可编辑原生形状示意）。
- 各图数据源：`code_v5/outputs/` 的 `protocol_comparison.csv`、`formula_metrics.csv`、`permutation_importance.csv`、`pdp.csv`、`fold_manifest.csv`、`oof_predictions.csv`；可由 `check_v5.py` 复算。配套 SVG（`oof_group_rf.svg`、`pdp_mean_Z.svg`、`support_meanZ_varZ.svg` 等）保留在 `code_v5/outputs/`，与页面的 14 式投影/子集范围不同，不混用。

## 四、逐页来源（54 页）

| 页 | 来源与说明 |
|---|---|
| P1 | 课程方案：封面、引导句“相同划分下比较模型，用解释图提出材料假设”；开课单位与教师分列。 |
| P2 | 阅读导航：三页最小指定 ISLP RF 印 346—347 / PDF 357—358、软间隔 印 375 / PDF 386；ISLP 用途为树、集成、分类间隔与核（RBF Eq9.24 印 381 / PDF 392）；R1 背景含 §4.4 SVR 印 107 / PDF 120（Eq4.23a）；SHAP 印 429—430 / PDF 438—439、PDP 印 447—449 / PDF 456—458；Breiman 2001 / Lundberg & Lee 2017。 |
| P3 | 课程方案：四项能力、三项课堂产出；HW9 为模型选择记录 + 解释图与可证伪假设合计一次，TASK2 清单不另算 HW。 |
| P4 | 课程方案：五个部分与页范围；补充页 P12/15/21/39/43/48/50/53。 |
| P5 | 章节过渡页 01。 |
| P6 | `data_card.json`（379/14/4 特征/eV）；四模型假设对照（ISLP §8.1、§9.1）。 |
| P7 | teaching 6 点例与 `chart1`；ISLP 印 334—337 / PDF 345—348（Eq8.1—8.3）；叶均值与 SSE 定义。 |
| P8 | 6 点例的深度/叶样本表；ISLP 印 336—337 / PDF 347—348；P11 选型与 `fold_metrics.csv` 对照仅作示例。 |
| P9 | ISLP §8.2.1 印 343—344 / PDF 354—355；`rf_audit/bootstrap_members.csv.gz` group 外层 0 每树覆盖 173/179/188（61%/63%/66%）；期望覆盖比例 1−(1−1/n)^n，63.2% 为大 n 近似。 |
| P10 | ISLP §8.2.2 印 346—347 / PDF 357—358；`rf_audit/trees.jsonl.gz` 三棵根节点；`inner_cv_scores.csv` group 外层 0 两组 mtry 候选（1.002/1.276、1.057/1.501），表内 m=mtry，差值 +0.274/+0.444。 |
| P11 | `inner_cv_scores.csv` 8 组候选（1.0016—1.5010）；`versions.json` 历史全流程 18.044 s；`fold_metrics.csv` 单折 0.989—1.766 s（含 24 候选 + 1 外层重拟合）；`rf_audit` 计数 275 森林 / 8 800 树。 |
| P12 | ISLP 印 345 / PDF 356（OOB）；`data_card.json`（同式四特征相同）；记录级留出 ≠ 成分级留出，留出单位为记录而非每棵只留一个样本，约 37% 未入树；本讲未计算 OOB。 |
| P13 | 6 点 GB 示例（F0=ȳ=2.450，MSE 3.0292→0.0816）；ISLP §8.2.3 印 348—349 / PDF 359—360（Algorithm 8.2）。 |
| P14 | 4 点 AdaBoost 示例（ε=0.25，α=0.5493，权重 0.1667/0.5000）；R1 印 142—145 / PDF 155—158（指数损失与 α）；备注明确本页原始二分类形式不直接用于带隙回归。 |
| P15 | AdaBoost 原始二分类与 GB 机制对照；弱学习器写深度 1 分类树（树桩）；ISLP Algorithm 8.2；R1 印 142—145 / PDF 155—158。 |
| P16 | 课程方案 + ISLP §8/§9；`data_card.json` 尺度与标签范围；`protocol_comparison.csv` group 行仅示例；分布外（OOD）、训练折 fit 与随机森林 32 树口径。 |
| P17 | 章节过渡页 02。 |
| P18 | 原生示意：w=(0,4)、b=−2.4；ISLP §9.1—9.2 印 370—376 / PDF 381—387（Eq9.9—9.15 软间隔）；scikit-learn SVM 文档；增大 C 时总违例损失不增、‖w‖ 不减，间隔可缩小或不变；高维映射改变表示、不增加新的物理测量信息，核映射可构造非线性特征，结构信息仍缺。 |
| P19 | `chart2` 核曲线；ISLP §9.3 印 377—381 / PDF 388—392（线性/多项式背景 379—380 / PDF 390—391；RBF Eq9.24 印 381 / PDF 392、Fig9.9）；scikit-learn SVM 文档 §1.4.6；RBF=径向基函数，表列“见下式”，完整 k(x,x′)=exp(−γ‖x−x′‖²) 见下方全宽浅蓝框；Pearson 精确表述在备注。 |
| P20 | `data_card.json` / 特征表：GaN、BeO 的 4 列差异、σ、平方贡献；σ 仅 group 外层 0 训练 284 条 ddof=0；原始距离 140.604、标准化 2.5941、var_Z 平方贡献 99.14%。 |
| P21 | SVR 概念（R1 §4.4 印 107 / PDF 120，Eq4.23a；scikit-learn SVR §1.4.7）；ε 为双侧半宽，损失 max(0,|y−f(x)|−ε)，目标 ½‖w‖²+CΣᵢmax(0,|yᵢ−f(xᵢ)|−ε)；本讲未训练。 |
| P22 | `data_card.json` 与折规模：14 式、2—63 条、GaN 63、最小式 2；SVR 三维网格 64 组合 × 内层 3 折只作预算示例。 |
| P23 | `fold_manifest.csv`、`protocol_comparison.csv`、`formula_metrics.csv`、`inner_cv_scores.csv`：同协议比较与 pooled/macro。 |
| P24 | `code_v5/README.md` 与入口脚本：四条命令、保护、退出码；本页列单折运行与完整复算检查 2 条命令，check 指向课前 `code_v5/outputs`（或先跑 full 后指向 `学生运行/完整01`）。 |
| P25 | 章节过渡页 03。 |
| P26 | `data_card.json` 与 `fold_metrics.csv`：379/14；random 训练/评价 303/76（F4 304/75），group 284/95、303/76、342/37、311/68、276/103；与第 8 讲同成员。 |
| P27 | `fold_metrics.csv`、`fold_models.json`、`inner_cv_scores.csv`：λ 6 档、RF 8 候选、重拟合与种子表。 |
| P28 | `versions.json` 历史 18.044 s；`fold_metrics.csv` 单折 seconds 0.989—1.766 s；`rf_audit` 275 森林 / 8 800 树。 |
| P29 | `protocol_comparison.csv` 六行；`chart3` 柱图。 |
| P30 | `formula_metrics.csv` group 行；`chart4` 柱图；14 式、6 低/1 等/7 高；CdTe 2.13→0.51、InN 0.13→1.75。 |
| P31 | `development_manifest.csv` / `permutation_summary.json`：外层 0 训练 284/11 式、inner0 train 194/7 式、eval 90/4 式、外层评价 95 条；基准 MAE 0.8279 eV。 |
| P32 | `permutation_importance.csv` 40 行与 `chart5`；`permutation_summary.json` 的均值/std；图横轴 0/1/2/3 = mean_Z/var_Z/mean_EN/range_EN；本页表只列均值/std；P36 列出 40 次置换的三位显示值及均值/std，四特征完整精度的 min/max 见 `permutation_summary.json`；seed 9042。 |
| P33 | `课堂表单-V5/学生版/模型选择记录.md`、`protocol_comparison.csv`、`inner_cv_scores.csv`；表单路径为解压后学生 ZIP 根路径；HW9 两项合计一次。 |
| P34 | 章节过渡页 04。 |
| P35 | 置换方法定义（scikit-learn `permutation_importance` 文档 §5.2.1—5.2.3）；本讲自实现，不调用第三方库。 |
| P36 | `permutation_importance.csv` 逐次 40 行（17 位有效数）与 `permutation_summary.json`（均值/std/min/max）；本页列出 40 次逐次 ΔMAE 的三位显示值及均值/std（两张横表：#0—#4 与 #5—#9+均值/std）；三位显示舍入说明（0.000 可为舍入值）；四特征完整精度的 min/max 见 JSON；seed 9042。 |
| P37 | `feature_correlation.csv`（194 条解释训练成员）：+0.959、−0.764 等；列头用平均电负性/电负性极差，脚注对应 mean_EN/range_EN；模型在开发集依赖相关成分信息，不能视为独立物理贡献。 |
| P38 | `pdp.csv` 四点与 `chart6`；R1 印 447—449 / PDF 456—458（Eq12.29a 印 448 / PDF 457、Eq12.29b 印 449 / PDF 458）；背景为 inner0 train 194 条 / 7 式。 |
| P39 | 补充页：PDP/ICE 对照；来源 scikit-learn 官方 `partial_dependence` 文档 §5.1（https://scikit-learn.org/stable/modules/partial_dependence.html）；R1 印 447—449 / PDF 456—458 只支撑 PDP 的拼接/平均；本讲未跑 ICE。 |
| P40 | `chart7` 全 14 式 (mean_Z,var_Z) 投影；与 `support_meanZ_varZ.svg` 的 194 成员投影区分；四维联合支持未逐点核。 |
| P41 | SHAP 概念（Lundberg & Lee 2017 arXiv:1705.07874v2 PDF 2/4/5）；f(x)=φ₀+Σᵢφᵢ 并注明 φ₀ 背景基准、φᵢ 特征贡献、S 为保留特征集合；本讲未运行 shap。 |
| P42 | 条件价值与边缘价值、背景定义（Lundberg & Lee v2 PDF 4—5）；与置换重要性比较。 |
| P43 | 补充页：四种解释方法（置换重要性、PDP、ICE、SHAP）的对象、输入、主要限制、本讲状态；置换重要性状态每特征 10 次；来源同 P35/P38/P41。 |
| P44 | 四段式假设模板；观察卡写 mean_Z ΔMAE 均值 +0.318 eV、std=0.071、每特征 10 次；`permutation_importance.csv` 与 `pdp.csv` 可复算；未取数、未验证。 |
| P45 | 章节过渡页 05。 |
| P46 | `fold_manifest.csv` 训练标签范围 + `oof_predictions.csv` RF 预测范围；原生范围条与表；全数据 0.000—9.587 eV；三类外推与新计算方法（PBE→HSE）口径。 |
| P47 | 课程方案 + `code_v5/outputs/workflow.json`：评价前冻结选型流程，改则新开发迭代；用于第 15 讲工作流审查。 |
| P48 | 补充页：高熵合金（HEA）迁移数据/标签/单位/许可准备清单；`data_card.json` provenance_limits；无 HEA 分数、不判许可。 |
| P49 | 选择理由四句话模板；`protocol_comparison.csv` / `formula_metrics.csv` 的 group pooled 与 macro 反向；限制含未做显著性、独立外推或稳定性检验（已有 group OOF 仍为留出化学式的评价，不被否定）。 |
| P50 | 补充页：回归与分类对照；第 7 讲 C_FP=2/C_FN=10/t=0.2 只作背景；379 条 NOMAD 与 600 条合成分类数据不混用。 |
| P51 | 现行 V5 教学大纲：TASK2 40/40/20、第 10 讲截止、论文导论十选一 20%、项目节点；分子表示与格式各 20，本讲四个成分特征不替代；解释复现 20 为解释图 + 四段式假设且能由底表复算（置换或 PDP 均可）；HW9 合计一次。 |
| P52 | 课程方案：课堂练习四题任选两题口头作答；答案仅教师参考。 |
| P53 | 补充页：最小指定三页 + 其余导读/选读；详细章节、R1 与原文定位见第一节与备注。 |
| P54 | 课程方案：HW9 含一张真实解释图（置换或 PDP）+ 四段式可证伪假设，不增加提交物/分值/截止；TASK2 自查、第 10 讲预告、论文截止；末句指出模型复杂度只改变四个量的用法、不能补足缺失信息；数据身份与边界同 `data_card.json`。 |

## 五、核验与边界

- 教材与 R1：按本地 PDF 已核章节起始与页码；不声称通读全书。两篇原文为选读；SHAP 只作概念定义，未安装/运行 shap。scikit-learn 只查官方文档定义，本讲未调用 scikit-learn，使用 NumPy 自实现；未安装新软件。
- 数据：NOMAD 计算带隙快照，`nomad_snapshot.csv` 379 条 / 14 式，四特征；同式记录共享相同特征，不能当独立重复；文件名历史含 `mp` 不代表 Materials Project。
- 所有分数为外层折外 OOF 或开发诊断；无新封存测试集，未做显著性、seed 稳健性或四维联合支持检验；不宣称任一模型普遍更好或材料发现。
- 未实跑 SVR、GB、AdaBoost、SHAP、ICE、OOB；页内仅机制/概念/教学示例。HEA 无实测分数、无许可判断。
- `code_v5/README.md` 为历史冻结技术记录，其中 `acceptance.status=pending_independent_review` 只表示历史运行记录，不代表本讲口径；本讲顶层 README、路线、学生说明与教师参考负责当前口径与提交节点。
