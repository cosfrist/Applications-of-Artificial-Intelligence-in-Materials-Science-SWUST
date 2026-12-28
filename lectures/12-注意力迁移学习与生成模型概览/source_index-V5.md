# 第 12 讲 来源索引（V5）

> 课件 SHA256：`75d9c45ad4a5ace4ac487c5d4d460ff8717ade789f30c0bd6661f72f2bcaba5a`。印 = 印刷页，PDF = 本地 PDF 页；逐页行只列本页实际用到的证据。

## 一、教材与参考书（完整题录）

- **T**：James, G., Witten, D., Hastie, T., Tibshirani, R., Taylor, J. (2023).
  *An Introduction to Statistical Learning: with Applications in Python*. Springer（ISLP）。
  本讲用第 10 章 §10.1—10.7；§10.1 印 400 / PDF 411 起。
- **R2**：Tongyi Zhang (2026). *An Introduction to Materials Informatics: Advanced Machine Learning*.
  Springer / Science Press，ISBN 978-981-95-6090-5（eBook 978-981-95-6091-2）；
  本地 `参考书/An Introduction to Materials Informatics_Advanced Machine Learning.pdf`。
  本讲用 §3.1.1（印 188 / PDF 205）、§3.4（印 245 / PDF 262，仅背景）、
  §10.1（印 812 / PDF 825）、§10.1.2（印 814 / PDF 827）、§10.2（印 816 / PDF 829）、
  位置编码（印 817 / PDF 830）。第 8 章 GAN 自 PDF 709 起、第 9 章 Diffusion 自 PDF 789 起（仅概览）；
  其中 §9.1 DDPM 的正文自 **印 776 / PDF 790** 起，PDF 789 只是第 9 章引言，不作具体去噪公式来源。
- **R1**：Tongyi Zhang. *An Introduction to Materials Informatics: The Elements of Machine Learning*.
  Springer / Science Press，ISBN 978-981-99-7991-2（eBook 978-981-99-7992-9），
  © Science Press 2025，corrected publication 2026；本地
  `参考书/An Introduction to Materials Informatics_The Elements of Machine Learning.pdf`。
  §9.5.4 Variational Autoencoder，印 298 / PDF 310，Fig9.21；仅背景。
- 说明：R1/R2 为 Tongyi Zhang 的英文专著，不冒称张统一中文上下卷；VAE 概率与损失以 Kingma/Welling 原文为准。

## 二、阅读定位（三页指定，其余导读/选读）

**唯一最小指定（3 页）**

- R2 §3.1.1 Basic Concepts/Definitions：印 188 / PDF 205。
- Vaswani et al. 2017：本地 v7 PDF 4 的 Fig2 与 Eq1。
- Kingma & Welling 2013：本地 **v11（[stat.ML] 10 Dec 2022；首次 2013）** PDF 5 的 §3 与 Eq9—10。

**课上导读**

- R2 §10.1 印 812 / PDF 825；§10.1.2 印 814 / PDF 827；§10.2 印 816 / PDF 829；位置编码印 817 / PDF 830。
- T 第 10 章 §10.1 印 400 / PDF 411 起（神经网络基本结构，作为背景）。

**背景选读**

- R1 §9.5.4 印 298 / PDF 310。
- R2 第 8 章 GAN（PDF 709 起）、第 9 章 Diffusion（PDF 789 起；§9.1 DDPM 印 776 / PDF 790）：只读概念图，不全章必读。
- CrabNet Methods Fig6（EDM：元素嵌入与分数正弦/余弦编码相加）、Fig7（Q/K/V 多头自注意力）、
  Fig8（逐元素输出、门控与有效元素均值读出）；Fig2 为 mp_bulk_modulus 训练示例；polyBERT Fig1。
  分数编码不是按原子分数乘权，最终读出不是原子分数加权池化；注意力内部 AV 与最终 readout 分开。

## 三、论文原文

- Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł.,
  Polosukhin, I. (2017). *Attention Is All You Need*. NIPS 2017；arXiv:1706.03762。
  本地 PDF 为 v7（2023-08-02），PDF 3 Fig1、PDF 4 Fig2/Eq1、PDF 6 §3.5。
  论文年份 2017 与本地版本日期分列；机器翻译成绩不当材料成绩。
- Kingma, D. P., Welling, M. First version 2013; local version
  *Auto-Encoding Variational Bayes*, arXiv:1312.6114v11 [stat.ML] **10 Dec 2022**。
  本地 14 页；PDF 2 Fig1、PDF 3 §2.2 Eq3（KL(q‖p)+重构期望，ELBO 的依据）、
  PDF 5 §3 Eq9—10（高斯潜变量例）。首次年份与本地版本日期分列。
- Wang, A. Y.-T., Kauwe, S. K., Murdock, R. J., Sparks, T. D. (2021).
  *Compositionally restricted attention-based network for materials property predictions*.
  npj Comput. Mater. 7, 77. DOI 10.1038/s41524-021-00545-1。
  P21 原图 Fig2 取自 Springer Nature 媒体资源：
  https://media.springernature.com/lw685/springer-static/image/art%3A10.1038%2Fs41524-021-00545-1/MediaObjects/41524_2021_545_Fig2_HTML.png
  （复制件 `source-assets/crabnet_fig2.png`，SHA `fb68fc0c60bd8273edd87c096b123ff782d6d1437e8545d66f3cda4f5875c8e4`，
  按比例缩放、未改绘）。Fig2 来自 `mp_bulk_modulus` 训练示例，与 TASK3 的 AFLOW 剪切模量日志不是同一目标。
  Methods Fig6/7/8 分别支撑 EDM 编码、Q/K/V 多头自注意力、门控与有效元素均值读出；
  PDF 直链返回的是 JS 门页，不是论文，本讲不使用门页或假 Fig7。
- Kuenneth, C., Ramprasad, R. (2023). *polyBERT: a chemical language model to enable fully
  machine-driven ultrafast polymer informatics*. Nat. Commun. 14, 4099.
  DOI 10.1038/s41467-023-39868-6。本地 PDF 11 页；PDF 2 Fig1；PDF 3 语料 1 亿、**8000 万训练 / 2000 万验证**；
  PDF 8 为 Methods（PSMILES 规范化）与 Fig6；**Data/Code availability 在 PDF 9**；PDF 11 为文章 CC BY 4.0。
- polyBERT 代码/权重：**2026-10-27 实核**作者仓库 README 为 *Academic Research Use License*
  （限非商业学术研究/教学，**禁止再分发**）；公开树只见 LICENSE/README，源码需机构邮箱申请；
  HuggingFace 页面抓取 401。本讲未下载/未加载/未分发，未发申请邮件、未改账号；
  论文 CC BY 4.0 与代码/模型许可分开。
- Goodfellow, I., Pouget-Abadie, J., Mirza, M., Xu, B., Warde-Farley, D., Ozair, S.,
  Courville, A., Bengio, Y. (2014). *Generative Adversarial Nets*. NIPS 2014；arXiv:1406.2661。
  本地 9 页；**PDF 3 的 Eq1（§3 Adversarial nets 的 minmax 目标）**。仅概览/选读。
- Ho, J., Jain, A., Abbeel, P. (2020). *Denoising Diffusion Probabilistic Models*.
  NeurIPS 2020；arXiv:2006.11239v2（**16 Dec 2020**）。本机私有副本 25 页已核：
  PDF 2 前向链 Eq1—4、PDF 4 算法 1/2 与 Eq11—12。本讲只讲 R2 §9.1（印 776 / PDF 790）的直觉，
  不引用图像生成成绩当材料成绩。

## 四、代码、数据与身份

- `code_v5/core/lec12_core.py`、`run_v5.py`、`check_v5.py`、`attention_entry.py`：本讲新增。
- 输入：`core/data/attention_spec.json`、`core/data/transfer_spec.json`、`core/data/generation_eval.json`。
- 数据：`core/data/transfer_data.csv`（220 行，SHA `a0846f94…`），列含 id/原始 0 基行号/split/
  x1,x2/源 A/B 与目标标签/公式/canonical_identity；`make_data.py` 只在制作阶段生成一次。
  run 只读该 CSV，逐行校验公式、行号连续划分、ID/canonical 唯一且无重叠；不在 run 内重新生成。
  初始化 `default_rng(202612)`；全部无量纲。
- 日志与成本：源 A/B 各 801 行（step 0—800）；A/B 分别计时；目标 freeze 2100 次、
  finetune/scratch 7500 次参数更新；best 与 last 参数分列；25 参数全梯度中心差分
  max|err|≈1.07e-11（给定参数点、3 条小批量）。
- 身份：ID 前缀 S/T；canonical 为 2 个输入 `float.hex` 的有序对；实测无重叠。
  这不证明物理实体不同；同一实体多次测量也可能数值不同。同式异构是相同化学式对应不同结构，
  本合成任务不涉化学结构；未加载外部权重写“不适用/本讲未用”，讨论作者权重语料时才写重叠未知。
- 输出：`code_v5/outputs/` 9 个数据文件 + `workflow.json`；独立复算以当次报告为准。
  check 先核 workflow 结构/路径/bytes/SHA，再精确核预测身份、曲线 step、源逐步 loss 与 66 个注意力坐标全集；
  重绑 SHA 不能掩盖重复或缺失。生成 valid 只是教学布尔标记，不是真实语法/结构解析。
- 第 11 讲作者资源（CrabNet 固定提交 `457b4d4835737ecbe4dd33e53174bd818bd82143`）未复制、未修改；
  本讲只引用其日志口径（3428/732/736，有效 3390/727/732）。
- 本机环境：Python 3.14.5、NumPy 2.4.6；无 torch、未加载任何模型权重。
  核心代码运行不使用网络/API；资源核查与下载合法引用图使用过网络，二者分开记录。
- 数值边界：p_i>0 且 q_i=0 时 CE/KL 按定义为 **+∞（数学合法扩展值）**；正式 JSON 写
  字符串 `"+inf"` 并标 `status=math_infinite`，不写非标准 `Infinity/NaN`，不静默加 ε，
  也不把合法的 q 误称非法概率。全屏蔽行等输入契约错误才 `DataError`。
- 注意力边界：mask 必须严格 bool（0/1、字符串拒绝）；temperature 拒 bool/字符串/非正/非有限；
  Q/K/V/S/A/O 全部核有限；全屏蔽行拒绝。图级读出沿 token 轴 sum/mean 得 dv 向量，逐分量核不变。
- 迁移边界：本实验只改变**标签任务**；源 A/B 用同一 160 条输入，目标 60 条独立采样，
  输入边缘同为 U[-1,1]² 且 ID/canonical 无重叠；未模拟真实计算→实验或域偏移。
  成本只记步数/样本/参数更新与实测墙钟，不等 FLOP 或全生命周期成本；结果照实报告，不按结果调参。

## 五、逐页来源（56 页）

| 页 | 来源 |
|---|---|
| P1 | 封面；90 分钟结构与开课单位、授课教师；本讲无外部图 |
| P2 | R2 §3.1.1（印188/PDF205）；Vaswani PDF4 Fig2/Eq1；Kingma/Welling 本地 v11（2022-12-10）PDF5 §3/Eq9—10；R1 §9.5.4（印298/PDF310） |
| P3 | 本讲路线：五个模块与补充页；第 11 讲 TASK3 口径 |
| P4 | 自算：p=[.5,.5]、q=[.75,.25]；0log0 约定 |
| P5 | 自算：H(p)=1 bit；最大熵 log2 K（只受归一约束） |
| P6 | 自算：CE=1.207518749639422 bit |
| P7 | 自算：KL(p‖q)=0.20751874963942185；KL(q‖p)=0.18872187554086717 |
| P8 | 自算：p=[1,0]、q=[0.9,0.1]；q 零支撑反例 |
| P9 | Kingma & Welling 2013（本地 v11，2022-12-10）, arXiv:1312.6114v11, PDF2 Fig1 |
| P10 | 自算：NLL=0.5798184952529422；KL=0.8181471805599453；总=1.3979656758128876 |
| P11 | ELBO 定义（选读）；生成评价边界 |
| P12 | Vaswani et al. 2017, arXiv:1706.03762v7, PDF4 Fig2；R2 §10.1（印812/PDF825） |
| P13 | 自算：X/WQ/WK/WV 形状；S=QKᵀ/√2 |
| P14 | code_v5/outputs/attention.json 的 base 块；attention_tables.csv |
| P15 | attention.json 的 base/A、O；行和=1 |
| P16 | attention.json 的 masked、stable 块；全 mask 报错 |
| P17 | Vaswani et al. 2017, arXiv:1706.03762v7, PDF3 Fig1 |
| P18 | attention.json 的 perm/readout 块（sum/mean 为 dv 向量）；causal 反例 |
| P19 | 注意力解释边界；CrabNet 原文 Fig2（P21 合法复制并标出处） |
| P20 | CrabNet 2021, DOI 10.1038/s41524-021-00545-1, Methods Fig6 EDM/嵌入相加、Fig7 QKV 多头、Fig8 门控+有效元素均值（重绘） |
| P21 | CrabNet 原文 Fig2：mp_bulk_modulus 示例（Springer 媒体资源，SHA fb68fc0c…）；TASK3 AFLOW 剪切模量日志 732/727、有效3390，目标不同 |
| P22 | Kuenneth & Ramprasad 2023, DOI 10.1038/s41467-023-39868-6；PDF2 Fig1、PDF3 80M/20M、PDF8 Methods/PSMILES+Fig6、PDF9 可得性、PDF11 CC BY 4.0 |
| P23 | 两篇原文的方法与数据范围对照 |
| P24 | 本讲 P15—P18 注意力手算对照 |
| P25 | R2 §3.1.1（印188/PDF205）；R2 §3.4（印245/PDF262）背景 |
| P26 | 本讲设计；迁移学习四类知识 |
| P27 | 本讲 code_v5：25 参数、freeze/finetune |
| P28 | transfer_report.json 的 costs 块（A/B 分别计时、freeze 2100/finetune 7500 更新） |
| P29 | 计算/实验标签与单位差异；第 4/5 讲边界 |
| P30 | transfer_report.json 的 identity 块；本讲数据 |
| P31 | core/data/transfer_data.csv 220 行；本讲协议：train/val/test 边界 |
| P32 | core/data/transfer_spec.json；transfer_data.csv；seed 20261227/202612 |
| P33 | transfer_spec.json 的 schemes；本讲实现 |
| P34 | transfer_curves.csv；frozen_maxdelta |
| P35 | transfer_report.json 的 metrics/deltas |
| P36 | 同上；负迁移解释 |
| P37 | 真实材料迁移判断（本讲设计，不引用未核数据） |
| P38 | 第 11 讲 TASK3 四文档（A/B 平等、30=10+10+10、预算审查 10 二选一）；本讲补充说明 |
| P39 | 本讲 code_v5/README 的命令与退出码 |
| P40 | 空白学生表；实跑用自己的输出/耗时，环境失败走教师既有日志并标未测；答案在教师参考 |
| P41 | 空白学生表；identity 字段 |
| P42 | 本讲入口与 check 的失败契约；数据 SHA 与 freeze 检查 |
| P43 | 学生提交要求；教师参考含示例 |
| P44 | VAE/GAN/扩散目标对照（R2 第 8 章 GAN PDF709 起；第 9 章 Diffusion PDF789 起） |
| P45 | Goodfellow et al. 2014, arXiv:1406.2661, 本地 PDF3 Eq1（§3 Adversarial nets） |
| P46 | R2 §9.1 DDPM（印776/PDF790；PDF789 仅章引言）；Ho et al. 2020 arXiv:2006.11239v2 PDF2 Eq1—4、PDF4 算法1/2 |
| P47 | 本讲证据层级设计；评价卡分母 |
| P48 | code_v5/outputs/generation_eval.json；core/data/generation_eval.json |
| P49 | generation_eval.json 的 proxy/unevaluated |
| P50 | 第 12 讲 transfer_spec.json / transfer_data.csv（220 行，24/12/24）；第 13 讲 code/protocol.json 与 training_initial.csv / new_observation.csv / diagnostic_grid.csv（O01—O06、D000—D100）；两句退出 |
| P51 | 信息论/VAE 约定汇编（选读） |
| P52 | attention.json 的 A/A_causal/stable；入口上限 |
| P53 | transfer_params.json；transfer_curves.csv |
| P54 | transfer_report.json 的完整 metrics |
| P55 | 本机环境与资源状态（未运行项） |
| P56 | source_index 本文件；code_v5/README；许可 |
