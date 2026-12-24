# 第 7 讲 来源索引（V5）

> 56 页逐页列来源；页码为书内印刷页 / 本地 PDF 页。核验级别：题名级 / 摘要级 / 作者回顾级 / 本地页级。

## 一、教材与参考书（实际定位）

| 项 | 完整题录 | 定位 | 本讲用法 |
|---|---|---|---|
| T（ISLP） | James, G., Witten, D., Hastie, T., Tibshirani, R., Taylor, J. (2023). An Introduction to Statistical Learning: with Applications in Python. Springer. ISBN 978-3-031-38747-0. DOI 10.1007/978-3-031-38747-0（本地 617 页） | §4.3 Logistic Regression 起印 138 / PDF 151；§4.3.1—4.3.3 印 139—141 / PDF 152—154；§4.3.4 印 142 / PDF 155；§4.4 印 146 / PDF 159；§4.4.2 印 150 / PDF 163；§4.4.4 印 158 / PDF 171；§4.5 印 161 / PDF 174；§4.5.2 印 164 / PDF 177；图 4.11 印 165 / PDF 178；§4.7.6 印 183 / PDF 196 | 最小指定 §4.3.1—4.3.3；其余按需 |
| R1 | Zhang, Tongyi. An Introduction to Materials Informatics: The Elements of Machine Learning. Science Press / Springer, ©2025 corrected publication 2026. DOI 10.1007/978-981-99-7992-9（本地 493 页） | 第 3 章 Linear Classification 印 53 / PDF 67；指标印 54 / PDF 68；§3.2 Logistic Regression 印 59 / PDF 73，公式与似然印 60—61 / PDF 74—75；§3.3 LDA 目录标印 73，PDF 87 为旋转续表，正文对照印 74—75 / PDF 88—89 | 材料语境的指标与似然；选读 |
| 书目页 | T：题名 PDF 4、版权 PDF 5、目录 PDF 10；R1：题名 PDF 3、版权 PDF 4、目录 PDF 8 | 只用于核对页码偏移，不作阅读正文 |

## 二、官方文档（方法定义，不是数据来源）

| 主题 | 链接（stable，2026-10-26 实际访问） | 用途 |
|---|---|---|
| 阈值与行动 | 《Classification Thresholding》user guide（scikit-learn developers）https://scikit-learn.org/stable/modules/classification_threshold.html | 预测与行动分离、开发阈值 |
| 概率校准 | 《Probability calibration》user guide（scikit-learn developers）https://scikit-learn.org/stable/modules/calibration.html | 可靠性图、校准器、Brier |
| 指标 | 《Metrics and scoring: quantifying the quality of predictions》user guide（scikit-learn developers）https://scikit-learn.org/stable/modules/model_evaluation.html | precision/recall/F1、ROC/AUC |
| AP | 《sklearn.metrics.average_precision_score》API reference（scikit-learn developers）https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html | 阶梯加权 AP 定义 |

## 三、代码与数据（字节事实）

| 文件 | 字节 | SHA256 | 说明 |
|---|---|---|---|
| `code_v5/run_v5.py` | 14179 | `964eea158872b0a3fab31da3dc118cda043f78bea36d72be0cad7be036820b4c` | 学生入口 1（v1.0.1）：SHA 校验 + 私有暂存（UTF-8 子进程）+ 一次 rename；workflow 记完整命令与 exit 0 |
| `code_v5/check_v5.py` | 21922 | `05fc37149aeddcde46de71889598fc5daab2341aca41b93ee153a995ab965868` | 学生入口 2（v1.0.1）：22 点复算 + 核对 accuracy/selected_count/n + yhat 与所选 t 逐条一致；t 网格严格 |
| `code_v5/core/lec7_classification.py` | 28094 | `7e3615318b4b1310642c982e8529defe63624f22c1b00e1a31b2bb52363655be` | 冻结核心（与 V4 原核心同字节） |
| `code_v5/README.md` | 11723 | `0ee56d9de0cd11ff884c73283f35841555463aaa42fcf6025e7a008a55967986` | 任务/命令/有效输入/失败边界/教学边界 |
| `code_v5/data/photovoltaic_synthetic.csv` | 20952 | `f244c24a516e33167d67c4e9a11f76731785bfa742368fb89db25503351c09e1` | 600 条教学合成，30 批 × 20，正类 115 |
| `code_v5/data/generation_meta.json` | 516 | `42375c0a02c9d93ffa59aefddb7d926b8febde6cc2982379a3ca1c96366a9e07` | 生成元数据（seed、列名、SHA），只读 |

- 随包结果 `code_v5/outputs/demo_run/` 共 16 个文件（含 `workflow.json`），由本版入口在私有新目录实跑后逐字节复制；`workflow.json` 绑定真实命令、cwd、核心/数据 SHA、划分与逐输出 SHA。
- 原 `code/`（V4）保留不改，核心与数据 SHA 与上表相同；V4 的旧 checker 与历史扰动输出不属于 V5 学生材料，也不进任何分发包。

## 四、图表处理

表格（25 张）与 9 张数据图均为**原生可编辑**对象（PowerPoint 表格/图表）；位图共 3 个媒体对象：每页校标（`image1.png`）、P1 课程 GitHub 仓库截图（`image2.png`，2365×1583 px，配超链接）、P22 阈值选择与测试冻结流程图（`image3.png`，1600×1438 px）。无整页 PPT 截图。

| 页 | 图 | 来源 |
|---|---|---|
| P8 | sigmoid：z → p（图例 `sigmoid(z)`，含 `p = 0.5` 参考线；原生折线） | 课程方案自绘函数，不是数据集 |
| P11 | 单样本似然：`y=1：p` 与 `y=0：1−p`（原生折线） | 课程方案自绘函数 |
| P12 | 负对数似然 / 交叉熵：`−log p` 与 `−log(1−p)`（原生折线） | 课程方案自绘函数 |
| P14 | 训练集 (T,h) 二维投影散点（原生散点） | `code_v5/data/photovoltaic_synthetic.csv` 的 360 条训练样本 |
| P23 | 验证集阈值—代价曲线（原生折线） | `demo_run/val_threshold_cost.csv`（t=0.2、C=92） |
| P25 | val ROC 曲线（原生折线） | `demo_run/val_roc_pr.csv` |
| P26 | 验证集 PR 曲线（原生折线） | `demo_run/val_roc_pr.csv`（含 (0,1) 绘图锚点） |
| P33 | 五条策略筛入条数柱图（原生柱图） | `demo_run/test_strategy_comparison.csv` |
| P41 | 可靠性图：5 个等宽 bin 中 3 个非空 + `y = x`（原生散点/折线） | `demo_run/val_calibration_bins.csv` |

P43/P44 是 KNN / LDA 的方法说明与文字表格页，**没有残差图**；P37 也**没有柱图**。其余各页的图注均写明纵轴/横轴与单位，与冻结输出一致。

## 五、逐页来源（56 页）

| 页 | 来源与说明 |
|---|---|
| P1 | 课程方案：开课单位与教师行分列（课件可见教师行为「计算机科学与技术学院　何刚」）；新增课程 GitHub 仓库首页截图与「课程 GitHub 仓库」文字，二者均指向 https://github.com/cosfrist/Applications-of-Artificial-Intelligence-in-Materials-Science-SWUST 。 |
| P2 | 三个阅读层次：必读 ISLP §4.3.1—4.3.3（印 139—141 / PDF 152—154）；选读 R1 第 3 章（印 53—61 / PDF 67—75，本页可见文字将 R1 标为「张统一院士」教材）；查阅 scikit-learn 指标与校准文档。长章节与完整题录见备注。 |
| P3 | 课程方案（V5）：四项学习目标；合格概率是模型对合成标签的估计，不是器件效率。 |
| P4 | 课程方案：五个部分目录（本版表格为「部分 / 内容」两列，不再列范围列）；补充页页码见授课路线与讲义。 |
| P5 | 章节过渡页（课程方案）。 |
| P6 | 课程方案：正类语义与代价归属；合格筛选与缺陷识别并列；标签为合成结果，不是器件实测。 |
| P7 | 生成规则：z = −2 + 0.9(T−130)/25 + 0.6(r−1)/0.1 − 0.7(h−450)/100 + 0.4u，p=1/(1+e^(−z))，y~Bernoulli(p)，seed 2027，30 批 × 20。生成器 code/gen_data.py 仅只读参考。可用时点：T/r 为工艺前设定；膜厚为制后实测时只能支持制后分流。 |
| P8 | sigmoid 与无量纲 z；scikit-learn 逻辑回归文档 https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression 。 |
| P9 | code_v5/outputs/demo_run/model.json：标准化系数 b 与 exp(b)，train 拟合、λ=0.1；原单位系数同文件。 |
| P10 | 课程方案：ŷ=1[p≥t] 的等号方向；0.5 仅为本例对照。 |
| P11 | 课程方案：Bernoulli 似然与条件独立近似；同批共享 u，独立性只是近似。 |
| P12 | 课程方案：logaddexp(0,z)−y·z 的稳定写法；损失曲线为原生图表。 |
| P13 | code_v5/outputs/demo_run/convergence_log.json：Newton + 回溯线搜索，6 次迭代，|梯度|∞ = 3.48e-15，判据 ≤1e-8。 |
| P14 | 课程方案：训练集 360 条在 (T,h) 平面的投影（原生散点图），颜色为合成标签，不是模型预测。 |
| P15 | 课程方案：无惩罚 MLE 的完全分离与有限估计；本讲 L2 后 6 次收敛。 |
| P16 | 章节过渡页（课程方案）。 |
| P17 | code_v5/outputs/demo_run/test_strategy_comparison.csv 的 logreg_val_t 行：70/24/7/19。 |
| P18 | 课程方案手算例（1000 例、50 正 950 负），不是本讲数据；train 正类 66/360 来自 demo_run/split_manifest.csv。 |
| P19 | 测试集 120 条、t=0.20；精确率 19/43≈0.442、召回率 19/26≈0.731；NA 口径见 https://scikit-learn.org/stable/modules/model_evaluation.html 。 |
| P20 | 同上：F1 与特异度定义；代价 2:10 的教学设定见第 22 页。 |
| P21 | code_v5/outputs/demo_run/val_threshold_cost.csv（22 点，1.01 为全拒绝网格末端）。 |
| P22 | 课程方案：误送与漏检说明、C=2·FP+10·FN、验证集 C=2×26+10×4=92；新增阈值选择与测试冻结流程图位图，数值对应 `demo_run/val_threshold_cost.csv` 与 `test_strategy_comparison.csv`（t*=0.20、val C=92、test C=118）。 |
| P23 | demo_run/val_threshold_cost.csv 与 threshold_cost.svg（原生图表，选点 t=0.2、C=92）；1.01 只表示全拒绝。 |
| P24 | 课程方案：Bayes 阈值 p*=Cfp/(Cfp+Cfn)=1/6 的前提；与经验 0.2 分开。 |
| P25 | demo_run/val_roc_pr.csv；ROC 端点与 ties 处理；https://scikit-learn.org/stable/modules/model_evaluation.html#roc-metrics 。 |
| P26 | demo_run/val_roc_pr.csv（AUC 0.8570、AP 0.5165）；AUC 为 ROC 曲线下面积，AP 按召回率增量加权；随机排序对应对角线 AUC=0.5；PR 锚点 (0,1) 仅绘图。 |
| P27 | 章节过渡页；阈值选择实践（时间分配仅见授课路线）。 |
| P28 | 冻结数据 code_v5/data/photovoltaic_synthetic.csv（600 条、SHA f244c24a…、六列、T 三位/r 四位/h 两位小数）；生成元数据 data/generation_meta.json。 |
| P29 | code_v5/outputs/demo_run/split_manifest.csv：18/6/6 批、360/120/120 条、正类 66/23/26，seed 2028 固定划分。 |
| P30 | code_v5/README.md 第 3 节完整命令；run_v5.py/check_v5.py；workflow.json 记录命令、退出码、输入输出 SHA 与划分。 |
| P31 | demo_run/val_threshold_cost.csv（讲评版）；学生用空白表自己算。 |
| P32 | demo_run/test_strategy_comparison.csv：五条冻结策略（260/260/118/188/260）。 |
| P33 | demo_run/test_strategy_comparison.csv 的 selected_count 与 FP/FN 计数。 |
| P34 | demo_run/val_cost_sensitivity.csv：1:1→t=0.25、2:10→0.2、10:2→1.01。 |
| P35 | 课件标题 `HW7`（副题「三件产出与三份表单」）：阈值—代价表、策略对照、80—120 字适用边界，对应课堂表单 01/02/03；课件内合并计一次 HW7，实际 HW 编号与提交口径以教师布置为准。版本字段见 demo_run/workflow.json。 |
| P36 | 章节过渡页（课程方案）。 |
| P37 | demo_run/split_manifest.csv 与 data_card.json；单划分、无重复采样，不声称显著。 |
| P38 | 课程方案：类权重 / 过采样 / SMOTE 只动训练折；本讲未实跑。 |
| P39 | 课程方案：方法、作用对象、概率变化、后续处理四列；新增概率校准行；本讲不调类权重、不做重采样。 |
| P40 | 课程方案 + https://scikit-learn.org/stable/modules/calibration.html ：校准定义与 120/23 的限制。 |
| P41 | demo_run/val_calibration_bins.csv（n=75/44/1/0/0）与 reliability.svg；Brier 0.1287 非纯校准。 |
| P42 | 补充页：校准拟合需独立开发集或 OOF；本讲未校准。https://scikit-learn.org/stable/modules/calibration.html 。 |
| P43 | KNN 对照（未训练）：https://scikit-learn.org/stable/modules/neighbors.html 。 |
| P44 | LDA 对照（未训练）：协方差描述特征共同变化程度；合并类内协方差需满秩，共线或高维时可收缩。ISLP §4.4.2 印 150 / PDF 163；R1 §3.3 印 74—75 / PDF 88—89。 |
| P45 | NB 对照（未训练）：https://scikit-learn.org/stable/modules/naive_bayes.html 。 |
| P46 | 课程方案：四类方法的假设、主要失败与本讲用法；不是性能排名。 |
| P47 | 独立教学数值情景（非本次验证集实跑）：π 为正类比例，TPR=0.73、FPR=0.20；π=0.192 时精确率 0.464（三位小数），π=0.05 时 0.161。 |
| P48 | 章节过渡页（课程方案）。 |
| P49 | 课程方案：五步流程；第 4 步不重新拟合，重拟合会改变概率尺度；与第 6 讲重拟合协议的区别。https://scikit-learn.org/stable/modules/classification_threshold.html 。 |
| P50 | 课程方案：测试污染示例（页面标注「错误做法（示例）」）；教师私有扰动检查曾实跑（系数/缩放/val 表/阈值不变，test 118→738），不进入学生结果。 |
| P51 | 课程方案：五项边界；事前设定与制后膜厚的区别。 |
| P52 | TASK2 第 5 讲发布、第 10 讲截止：分子描述符或指纹 20 + 格式比较 20（合计 40）、模型与验证 40、解释与复现 20；项目本讲问题与数据意向、第 8 讲一页计划、第 10 讲中期；第 10 讲 TASK2 与论文评议截止。 |
| P53 | 课程方案：课堂练习四题选二（陈述式）；参考判断见教师参考与备注。 |
| P54 | HW7 提交要求：阈值—代价表（含策略对照）与 80—120 字边界说明；按公布截止，未按时交本项扣 1 分；逐讲 HW 总分 10 分最低 0 分；不另交报告。 |
| P55 | T/R1 核心章节与 scikit-learn 文档；页码细节见备注。 |
| P56 | 课程方案：三句话小结；数据身份与第 8 讲分工。 |

## 六、核验级别与未核项

- T / R1：本地 PDF 全文可读，按上述印刷页 / PDF 页实际打开核对（本地页级）；不声称通读全书，不用上一讲的固定偏移套 R1。
- scikit-learn：只核官方文档的方法定义，**未安装、未运行**；网页版本是本次返回的 stable 版本。
- 原课程视频：只核文件名与课次，未逐分钟观看。
- 600 条合成数据由课程生成规则产生，关系无物理验证；不是 NOMAD 带隙，也不是器件实测。
- 只有一个批次划分（seed 2028），未做重复划分、重采样或校准拟合；不声称显著性或总体最优。
- 旧 `outputs_perturbed/` 与旧 checker 只作历史证据，不作为 V5 学生结果或入口。
- 有效输入边界以 code_v5/README.md 为准：`y`/`ŷ` 只接受 0/1，`p` 需有限且落在 [0,1]；合法单类评价集允许，NA 如实报告。
