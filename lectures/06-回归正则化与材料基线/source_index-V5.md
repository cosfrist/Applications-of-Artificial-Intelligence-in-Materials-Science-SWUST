# 第 6 讲 来源索引（V5，2026-12-15 版）

> 58 页逐页列来源；核验级别分开写：题名级 / 摘要级 / 作者回顾级 / 全文或本地页。
> 页码为印刷页 / 本地 PDF 页。

## 一、教材与参考书（实际定位）

| 项 | 完整题录 | 定位 | 本讲用法 |
|---|---|---|---|
| T（ISLP） | James, G., Witten, D., Hastie, T., Tibshirani, R., Taylor, J. (2023). An Introduction to Statistical Learning: with Applications in Python. Springer. ISBN 978-3-031-38747-0；DOI 10.1007/978-3-031-38747-0（本地 617 页） | §3.1 起印 70 / PDF 83；§3.1.1 印 71—72 / PDF 84—85；§3.2.1 印 81 / PDF 94；§3.3 印 91 / PDF 104；§6.2.1 印 240—241 / PDF 252—253；§6.2.2 印 244—245 / PDF 256—257；§6.2.3 印 252 / PDF 264 | 最小二乘、正则化目标与选 λ；第 7 章仅作基函数拓展背景 |
| R1 | Zhang, Tongyi. An Introduction to Materials Informatics: The Elements of Machine Learning. Science Press / Springer, ©2025 corrected publication 2026. DOI 10.1007/978-981-99-7992-9（本地 493 页） | 第 2 章：§2.1 印 13 / PDF 28；§2.3 印 34 / PDF 49；§2.4 印 38 / PDF 53 | 材料实例与两个惩罚的对照 |

## 二、Hall–Petch 与纳米反例（历史关系，只作形式示例）

| 项 | 题录与定位 | 核验范围 |
|---|---|---|
| Hall 1951 | Hall, E. O. (1951). The Deformation and Ageing of Mild Steel: III Discussion of Results. Proc. Phys. Soc. B 64: 747–753. DOI 10.1088/0370-1301/64/9/303 | 题名级 + DOI 页；对象为室温钢初始屈服；未通读全文 |
| Petch 1953 | Petch, N. J. (1953). The cleavage strength of polycrystals. J. Iron Steel Inst. 174: 25–28 | 未取得原文；经 Petch 1982 作者回顾核对（低温解理/屈服）：https://garfield.library.upenn.edu/classics1982/A1982NM35100001.pdf |
| 纳米铜个案 | Schiøtz, J., Vegge, T., Jacobsen, K. W. (1998). arXiv:cond-mat/9812102（作者预印本） | 摘要页级：https://arxiv.org/abs/cond-mat/9812102 ；纳米铜至约 13 nm 晶界滑移主导软化，模拟个案 |

## 三、代码与数据（字节事实）

| 文件 | 字节 | SHA256 | 说明 |
|---|---|---|---|
| `code_v5/run_v5.py` | 11186 | `ebccf611f1982eff47dd0b02ad03aa71d74638ba20bd5bb3483b802d5b0c41ef` | 学生入口：SHA 校验 + 原子发布 |
| `code_v5/lec6_baselines.py` | 27073 | `51f27207885177c6b91f14d4e4c5343700978649d984cd8ce5dfacc6413147c3` | 冻结核心 v1.0（原 SHA 复制） |
| `code_v5/sklearn_equivalent.py` | 3891 | `416a9280d121100115b05c0f4e399d42fc0c3c2d0fd10bb1bbb412354bbaaedc` | 等价写法（未安装、未运行 sklearn） |
| `code_v5/README.md` | 10553 | `82d228dba3f08cd1d9a96de74da63c1b7f1752772a3ce655db7e007de3cfdce7` | 任务 / 数据 / 协议 / 输出 / 失败边界 |
| `code_v5/data/nomad_snapshot.csv` | 25758 | `166edc1597faa6aa2bd4d4f7011a07e7a406cd61d41aad2a7e60e59bf152cfb3` | 379 条 / 14 式，NOMAD 计算带隙 eV |
| `code_v5/data/element_properties.csv` | 1458 | `35d43a8c7f3263364a893b0ebbb50da6f31a5514a8d658d3fec1a4d7413fe3ce` | 16 元素 Z 与 Pauling 电负性 |

- 随包结果 12 个文件（含 `workflow.json`，记录入口命令、退出状态、核心/数据/逐输出 SHA 与划分）。
- 旧 `code/`（V4）保留不改且不进入任何 V5 包；`code_v5/` 全部文件与源目录逐字节一致。

## 四、图表与媒体

- 原生科学图表 12 张（chart2—chart13，含嵌入工作簿与缓存、系列数据），位于 P13（双图）、P17、P18、P21、P24、P26、P29、P39、P45、P46、P50；可编辑图表与表格共 21 张原生表。
- 位图 7 个媒体对象：原校标（每页页眉）、P1 课程 GitHub 仓库截图、P8 一张 OLS 示意位图、P9 两张 QR / SVD 分解示意位图、P18 一张基函数示意位图、P43 一张 R² 几何示意位图；P10 求解方式对照为原生可编辑表格，无整页 PPT 截图。
- P39 为真实残差（73 点）；P45/P46 为标注清楚的教学合成诊断图，纵轴均为残差 y−ŷ / eV。

## 五、逐页来源（58 页）

| 页 | 来源与说明 |
|---|---|
| P1 | 封面；课程方案。右侧课程 GitHub 仓库截图与短链接为课程仓库 URL。 |
| P2 | 阅读导航：ISLP §3.1.1 印 71—72 / PDF 84—85；§3.2.1 印 81 / PDF 94；§3.3 印 91 / PDF 104；§6.2.1 印 240—241 / PDF 252—253；§6.2.2 印 244—245 / PDF 256—257；§6.2.3 印 252 / PDF 264；R1 §2.1 印 13 / PDF 28、§2.3 印 34 / PDF 49、§2.4 印 38 / PDF 53。完整题录见备注。 |
| P3 | 课程方案：承接第 4—5 讲；四项学习目标与 HW6 产出。 |
| P4 | 课程方案：五部分目录；补充页固定清单。 |
| P5 | 章节过渡页（课程方案）。 |
| P6 | 第 3 讲 NOMAD 教学快照（379 条 / 14 式）；字段与目标口径见 code_v5/data。 |
| P7 | 课程方案；均值基线由 code_v5 冻结核心计算。 |
| P8 | ISLP §3.1（印 70 起 / PDF 83 起；§3.1.1 印 71—72 / PDF 84—85）：OLS 定义；残差 e=y−ŷ、SSE=Σ(y−ŷ)²；课程方案。 |
| P9 | 课程方案：最小化 SSE 对 b 求导得到正规方程 XᵗXb=Xᵗy；QR 的 R 上三角回代与 SVD 的 U / Σ / V 分解示意；numpy.linalg.lstsq 文档。 |
| P10 | 课程方案：求解方式三行对照表（显式求逆、正规方程、QR / SVD 的 lstsq）与 BeO 残差示例 +0.587 eV；OLS 不依赖正态假设。 |
| P11 | 课程方案：线性于参数的形式对照。 |
| P12 | Hall 1951（DOI 10.1088/0370-1301/64/9/303）；Petch 1953；Petch 1982 作者回顾。图为教学合成（d∈[2,40] μm）。 |
| P13 | 自绘教学合成（同一数据换横轴），点含小扰动；不是 code_v5 运行的产物。 |
| P14 | 第 4 讲四维特征；记录取自 code_v5/data/nomad_snapshot.csv。 |
| P15 | numpy.linalg.lstsq 官方文档：https://numpy.org/doc/stable/reference/generated/numpy.linalg.lstsq.html 。 |
| P16 | code_v5/outputs（训练集 OLS 未标准化系数复算）；Pauling 与 Mulliken 定义差异。 |
| P17 | code_v5/outputs/coef_stability.csv：5 次唯一组子集扰动。 |
| P18 | 课程方案：基函数拓展；ISLP 第 7 章仅背景。 |
| P19 | Schiøtz, Vegge, Jacobsen 1998，arXiv:cond-mat/9812102（MD 纳米铜至约 13 nm）。 |
| P20 | 章节过渡页（课程方案）。 |
| P21 | ISLP 第 2 章（偏差—方差）；图为教学合成。 |
| P22 | ISLP §6.2.1（印 240—241 / PDF 252—253）：Ridge 目标；本讲改用 SSE/(2n) 并给换算。 |
| P23 | scikit-learn common pitfalls：https://scikit-learn.org/stable/common_pitfalls.html 。 |
| P24 | code_v5/outputs/ridge_path.csv（真实计算路径）。 |
| P25 | ISLP §6.2.2（印 244—245 / PDF 256—257）；code_v5/outputs/lasso_path.csv 与 val_curves.csv。 |
| P26 | ISLP §6.2（收缩方法）；课程方案的常见倾向对照。 |
| P27 | 课程方案：本讲未实跑重复入选率，只作概念提醒。 |
| P28 | 课程方案：固定划分（seed 2026，8/3/3）。 |
| P29 | code_v5/outputs/val_curves.csv（真实验证误差）。 |
| P30 | ISLP §6.2.1—6.2.3；scikit-learn Ridge / Lasso 文档。 |
| P31 | 课程方案：六步协议与固定枚举顺序。 |
| P32 | 课程方案：各 6 个 λ 点；四模型测试只作冻结对照。 |
| P33 | 章节过渡页（课程方案）。 |
| P34 | 第 3 讲 NOMAD 快照；code_v5/data/nomad_snapshot.csv（379 条 / 14 式）。 |
| P35 | 第 4 讲成分特征（由化学式和元素属性表计算）；本讲复算 Al₂O₃ 手算断言。 |
| P36 | code_v5/outputs/split_manifest.csv；seed 2026。 |
| P37 | code_v5（run_v5.py + 冻结核心）；Python 3.11+ / numpy；最终命令带 -X utf8。 |
| P38 | code_v5/outputs/baseline_comparison.csv（真实数值）。 |
| P39 | code_v5/outputs/test_predictions.csv（73 点真实残差）。 |
| P40 | 课程方案：HW6 三项产出与运行记录合并计一次 HW6。 |
| P41 | 章节过渡页（课程方案）。 |
| P42 | MAE / MSE / RMSE 标准定义；课程方案。 |
| P43 | R² 标准定义；code_v5/outputs 的三阶段均值。新增 R² 几何示意位图（977×335 px）：拟合线与评价集均值线间标出 yᵢ−ŷ 与 yᵢ−ȳ，配 R²=1 / 0 / <0 三档解释卡。 |
| P44 | 课程方案：阈值是情景设定，不是领域门槛。 |
| P45 | 教学合成诊断图（不是本讲数据）。 |
| P46 | 教学合成诊断图（不是本讲数据）；本版标题补为「异方差(heteroscedasticity, 误差的方差随条件变化)」，备注同步补入异方差 / 同方差定义。 |
| P47 | 课程方案：异常核查顺序与测试集不删点。 |
| P48 | ISLP 第 2 章（偏差—方差分解的前提）。 |
| P49 | ISLP 第 3 章（回归区间与预测区间的前提：正确线性模型、同一输入、同一置信水平）。 |
| P50 | code_v5/outputs/test_predictions.csv 与 data（CdS 带隙范围）。 |
| P51 | 课程方案 + 本讲真实结果：证据不足的推断（不能由单次划分证明岭回归始终更好）；用途是教学基线与诊断。 |
| P52 | 章节过渡页（课程方案）。 |
| P53 | 课程方案：三项协议复核。 |
| P54 | 课程方案：TASK1 评分项与课程总评 7.5%；以上为常见错误示例。 |
| P55 | 课程方案：TASK1 第 3 讲发布第 6 讲截止；TASK2 5→10，分子表示 40、模型与验证 40、解释与复现 20；项目第 7 讲意向、第 8 讲提交一页计划、第 10 讲中期检查；论文评议占课程总评 20%，从导论的 10 篇论文中选 1 篇，第 10 讲截止。 |
| P56 | 课程方案：课堂练习四条，任选两题；参考判断见教师参考与备注。 |
| P57 | T / R1 实际页码（见第一节）；scikit-learn 官方文档；Hall DOI；纳米铜预印本。 |
| P58 | 课程方案：HW6 三项产出与第 7 讲预告。 |

## 六、核验级别与未核项

- T / R1：本地 PDF 全文可读，按上述印刷页 / PDF 页实际打开核对（本地页级）。
- Hall 1951：题名级 + DOI 页；Petch 1953：作者回顾级；Schiøtz 1998：摘要页级；均未通读全文。
- scikit-learn：只核官方文档的目标函数、参数说明与常见陷阱，未安装、未运行。
- 原始课程视频：只核对文件名与课次，未完整观看。
- 快照方法元数据不齐；14 个化学式不是材料总体；测试仅 3 个化学式组，统计独立性未证明。
- 冻结核心只支持当前教学数据与规定简单式；输入改动由固定 SHA 拒绝。
- 教材 T 式 6.5/6.7 用 RSS + λ_T 惩罚与本讲 SSE/(2n) 不同：Ridge λ_T = n·λ、Lasso λ_T = 2n·λ；sklearn alpha 另有一套（Ridge alpha = n_fit·λ、Lasso alpha = λ，截距不罚）。
- 本讲是历史教学快照与冻结流程复用，不是新的封存独立试验、科研预注册或材料发现。
- 课件页脚与 P4 目录范围已按 58 页修正；仓库文档页码与课件一致。
