# 第 10 讲　无监督学习与研究方案中期检查（V5）

> 2026-12-17 版式与配套重制。54 页课件、教师讲义、六份课堂表单、顶层 README / 授课路线 / 来源索引、学生分发材料与两个 V5 ZIP 同版同步。课件正文、备注与逐页讲义逐页对应；学生分发版只清空备注，并附学生说明、空白表单与清单。

## 1 本讲定位

用同一份 NOMAD 四维成分描述符快照（379 条记录 / 14 个化学式）：

- PCA 与尺度：raw（仅中心化）与 standardized（ddof=0）的得分、载荷、PVE、重建与符号/重根；
- 距离与聚类：两对化学式的距离改写、K-means 目标与更新、20 起点、ARI 与簇的解释边界；
- 项目中期检查：数据身份、既有基线、一条风险与下一步；
- 学生独立实践：用包根包装入口跑两尺度、复算核对、写探索图与结论；
- 论文研讨②：从导论十篇中选一篇，书面评议与讨论记录。

**边界**：PCA 与 K-means 只做描述性探索，不是封存验证，不产生监督性能或物相结论；`band_gap` 已转换为计算带隙 eV，但不参与 PCA/K-means 拟合及选择，也不用于选列、选 K 或选 seed。探索结果的二维图不能替代结构/衍射/谱学证据。

## 2 目录与文件

```
第10讲 无监督学习与研究方案中期检查/
├── AI在材料科学中的应用-第10讲 无监督学习与研究方案中期检查-V5.pptx   教师版（含备注）
├── 讲义-第10讲 无监督学习与研究方案中期检查-V5.md                     54 节，逐节对应备注
├── README-V5.md           本文件
├── 授课路线-V5.md         教师授课路线与逐页角色
├── source_index-V5.md     来源、页码与逐页依据
├── SHA256-清单-V5.md      教师包清单（86 个文件，不含清单自身与 ZIP）
├── 课堂表单-V5/
│   ├── 学生版/ 中期风险清单-学生填写-V5.md
│   ├── 学生版/ 探索图与尺度比较-学生填写-V5.md
│   ├── 学生版/ 论文评议与讨论记录-学生填写-V5.md
│   ├── 中期风险清单-教师参考-V5.md
│   ├── 探索图与尺度比较-教师参考-V5.md
│   └── 论文评议与讨论记录-教师参考-V5.md（教师参考不进入任何 ZIP）
├── code/                  冻结的共享代码 75 文件（含 README、数据、outputs）
├── code_v5/               run_v5.py、check_v5.py、README.md（编码安全入口）
├── 学生分发-V5/           学生 PPT、学生说明-V5.md、source_index-V5.md；
│                          课堂表单-V5/学生版/（三份空白表）；SHA256-清单-学生版.md
├── 第10讲-完整授课包-V5.zip
└── 第10讲-学生分发包-V5.zip
```

## 3 数据身份

- `code/data/nomad_snapshot.csv`：原表表头为 `formula,band_gap,density,entry_id`（379 条唯一 `entry_id`、14 个化学式）；SHA256 `166edc1597faa6aa2bd4d4f7011a07e7a406cd61d41aad2a7e60e59bf152cfb3`。四个描述符 `mean_Z,var_Z,mean_EN,range_EN` 由 `formula` 与元素表计算，并保存在 `code/outputs/records_*/features.csv`（表头 `entry_id,formula,mean_Z,var_Z,mean_EN,range_EN`）及 `formula_equal_*/features.csv`；原快照本身不含这四列。
- `code/data/element_properties.csv`：元素 Z 与 Pauling 电负性教学近似表；SHA256 `35d43a8c7f3263364a893b0ebbb50da6f31a5514a8d658d3fec1a4d7413fe3ce`。
- 特征定义：`mean_Z = Σ c·Z`；`var_Z = Σ c·(Z − mean_Z)²`（原子分数加权总体方差，不除 n−1）；`mean_EN = Σ c·EN`；`range_EN = max EN − min EN`（仅所含元素，不按分数加权）。四列由化学式决定；同式记录四特征相同。这四项是教学用成分统计，不是独立结构、电子结构或同方法实验重复。
- 缺完整结构与计算方法元数据；`band_gap` 虽然存在但 `used_for_fit` 等标志均为 false：带隙不参与 PCA/K-means 拟合及选择，也不用于选列、选 K 或选 seed；输入文件 SHA 按完整文件（含带隙列）计算，审计元数据会随整个文件而变。快照 SHA 只证明文件完整性，不证明原始出处/许可已全部核实。
- 379 条记录是快照计数，不是 379 个独立结构或实验样本。

## 4 环境与普通命令

### 4.1 环境

- 计算只用 Python 标准库 + NumPy；原 `code/outputs/` 为 2026-10-23 用 Python 3.14.5 / NumPy 2.4.6 生成的冻结输出。
- 本轮 `code_v5` 包装入口已在 Python 3.14.5 / NumPy 2.4.6 与 MICourse（Python 3.11.17 / NumPy 2.4.6）普通命令与 GBK 重定向下复测通过。不需要 pandas、scikit-learn、UMAP 或联网。
- 原 `code/README.md` 是冻结历史技术记录（其“在 code 目录下执行”的旧四条命令在 GBK 下会报编码错误）；当前普通命令以本 README 与 `code_v5/README.md` 为准。学生包没有本 README，以 `学生说明-V5.md` 与 `code_v5/README.md` 为准。原 `code/` 75 个文件未改。

### 4.2 四条普通命令（解压包根执行）

```bash
python code_v5/run_v5.py --mode records --scale raw --output-dir "学生运行/raw01"
python code_v5/run_v5.py --mode records --scale standardized --output-dir "学生运行/std01"
python code_v5/check_v5.py --results "学生运行/raw01" --data code/data/nomad_snapshot.csv --elements code/data/element_properties.csv
python code_v5/check_v5.py --results "学生运行/std01" --compare "学生运行/raw01" --data code/data/nomad_snapshot.csv --elements code/data/element_properties.csv
```

- 推荐仍可用 `python -X utf8 ...`；`code_v5` 已内置 stdout/stderr 的 UTF-8 处理，不加 `-X utf8` 在 GBK 重定向下也能正常打印 U+2212、U+1D40 等字符。
- Windows PowerShell 长命令可在行尾用反引号续行；Git Bash / macOS 用反斜线续行。
- 上例四条命令中：两条 `run_v5.py` 不写 `--data`，使用默认 `code/data`；两条 `check_v5.py` 的 `--data` 与 `--elements` 必须给文件路径，因此显式写 `code/data/nomad_snapshot.csv` 与 `code/data/element_properties.csv`。主入口 `run_v5.py` 的 `--data` 是目录而不是单文件，不要把 `nomad_snapshot.csv` 传给 `run_v5.py --data`。
- 结果写入包根 `学生运行/raw01`、`学生运行/std01`；每个单分支目录 16 个文件。重复运行必须换新目录（如 `raw02`）。

### 4.3 输出与保护

- `run_v5.py` 必须给 `--output-dir`，且目标必须在包根内、为不存在或空目录（包根自身与包根外路径都拒绝）；拒绝写入 `code/`、`code_v5/`、课前 `code/outputs/`、已有非空目录、Windows 尾点/尾空格别名与不可访问路径（exit 2，干净中文提示）。
- **不要直接运行** `code/lec10_unsupervised.py`：它的默认输出是 `code/outputs/`，会覆盖课前冻结结果。`code/outputs/` 与 `code_v5` 不是学生输出位置。
- `check_v5.py` 只读；`--report` 只能写独立新文件，且必须同时提供 `--compare`（单侧 `--report` 会 exit 2 干净拒绝，不触发冻结检查器对 None 的崩溃）。报告不能落在结果目录内、不能写 `code/`/`code_v5/`、不能覆盖已有文件。
- 冻结参数：`K=3`、`n_init=20`、`max_iter=300`；种子 `SeedSequence([10010, mode_code, scale_code, r])`（records 模式 `mode_code=0`；raw `scale_code=0`，standardized `=1`）。
- 运行后 `code/` 与 `code_v5/` 不应出现 `__pycache__`（入口已设置 `dont_write_bytecode`）。

### 4.4 常见问题

| 现象 | 原因 | 处理 |
|---|---|---|
| `拒绝运行：必须用 --output-dir...` | 未给输出目录 | 加 `--output-dir "学生运行/raw01"` 或 `std01` |
| `输出目录非空` | 上次结果还在 | 换新目录，如 `raw02`；没有 `--force` |
| `拒绝运行：不允许写入受保护目录` | 指向 `code/`/`code_v5/` | 改到包根下的 `学生运行/...` |
| `拒绝写入 --report：单侧...` | 报告缺 `--compare` | 同时给 `--results` 与 `--compare` |
| 普通 Python 旧路径 `code/lec10_unsupervised.py` 报 UnicodeEncodeError | 冻结共享源码按旧入口设计 | 用 `code_v5/run_v5.py`，不要改 `code/` |

## 5 拟合与结果

- 四分支：`records_raw`、`records_standardized`、`formula_equal_raw`、`formula_equal_standardized`。records 模式 `n_fit=379`；formula_equal 模式每式取字典序首条特征向量、`n_fit=14`、每式等权，仅作权重敏感性，不是结构去重。
- `records` 全体 fit μ/σ：μ = (19.9369, 60.7672, 2.2118, 0.8476)；σ = (10.3921, 87.7811, 0.1936, 0.3973)，ddof=0，本数据无零 σ 列。raw 的元数据保存 `sigma=[1,1,1,1]` 与 `sigma_ddof=null` 占位；standardized 保存真实 σ。
- PCA：`A = U diag(S) Vᵀ`，`T = A V = U diag(S)`；PVE = S²/ΣS²；本讲解释方差 = S²/(n_fit−1)。符号规则：每列 V 最大绝对元素取正；V/T/U 同步翻号。重根子空间可旋转。
- 关键值（真实输出）：

| 项目 | raw | standardized |
|---|---|---|
| PC1 PVE | 98.6839% | 58.7510% |
| PC2 PVE | 1.3147% | 29.5771% |
| 累计前两个 | 99.9986% | 88.3281% |
| RSS₂/TSS | 1.40086e−05 | 0.116718894 |
| K-means 选中起点 r | 4 | 0 |
| inertia | 447034.182 | 495.404 |
| ARI(379) | 0.3361736818577825 | 0.3361736818577825 |

- 14 式等权：raw PVE₁/PVE₂ 98.9775%/1.0212%，累计 99.9988%；standardized 52.9118%/31.0246%，累计 83.9364%；ARI(14)=0.2425196850（n=14，不能与 ARI(379) 比较判优）。
- 映射回 379 的 ARI：raw 0.5233464620、std 0.6964581253。
- 3×3 交叉表（raw 行 × std 列）：raw0→141/96/0（行 237）；raw1→0/0/26（行 26）；raw2→0/53/63（行 116）；列合计 141/149/89，总计 379。
- ARI(379)=0.3361736818577825 是两尺度 379 条成员分区的一致度（同值列于两列仅便于对齐表格，不是两个不同指标）；它只度量一致性，不代表哪个分区更对。
- 这些是固定协议的一次描述性探索；未做显著性、seed 稳健性、四维联合支持或独立外推检验。不同尺度 inertia 单位不同，不可判优。

## 6 课堂练习与考核口径

- 90 分钟教师路线见 `授课路线-V5.md`（唯一列课堂时段与分钟的位置）：其中学生独立实践为连续自主操作，论文研讨②为两项完整报告与质询；具体分钟见该文件。课件、备注与讲义不写课堂分钟。
- **TASK2**（第 5 讲发布、第 10 讲截止，占总评 7.5% 分项纳入 TASK 总 30%）：内部 100 = 表示 40（分子描述符/指纹 20 + 格式 20）+ 模型与验证 40（固定协议基线 15 + 随机/分组无泄漏比较 25）+ 解释与复现 20。本讲四特征/PCA 不替代分子描述符与格式 40 分。
- **论文评议**（占总评 20%）：导论十篇 D1—D5、F1—F5 任选 1 篇；书面 80（理解 40 / 批判 40 / 表达引用 20）+ 讨论 20；1000—1500 字书面 + 约 300 字讨论记录，第 10 讲截止；现场报告与质询不作评分；是否上台不改变评分标准，书面 80 / 讨论 20 分别评分。
- **HW10**：探索图（含尺度比较图注）+ 中期风险清单，合计一次，按公布截止；不另交长报告、不新增提交物。HW 共 10 分、每讲一项；未按时有效提交该讲扣 1 分，同项只扣一次，最低 0 分。
- **项目**：第 8 讲一页计划即立项；第 10 讲带原计划与现有基线做中期检查、补一条风险与下一步；第 14 讲前代码反馈；第 16 讲前 24 h 终稿。项目占总评 40%。
- TASK1—4 各 7.5% 共 30%；HW 10%；论文 20%；项目 40%。不设额外过程分或第二套总分。

## 7 表单与自检

- 学生空白表在 `课堂表单-V5/学生版/`（学生包里也是 `课堂表单-V5/学生版/`）：探索图与尺度比较、中期风险清单、论文评议与讨论记录。课堂内先独立填写，再用 PPT 讲评（P42/P43/P46）核对；教师参考三份放在 `课堂表单-V5/` 根目录（含答案与常见缺口，不进任何 ZIP）。
- 自检通过只说明结果自洽、符合冻结协议，不代表科学结论或物相判断；未完成/故障如实写进风险清单“缺口”。

## 8 来源与阅读

- 教材：James, Witten, Hastie, Tibshirani & Taylor (2023). *An Introduction to Statistical Learning: with Applications in Python*. Springer. DOI 10.1007/978-3-031-38747-0；https://www.statlearning.com/ 。指定阅读：§12.2.1 PCA 定义印 505—506 / PDF 515—516；§12.2.4 尺度印 512—513 / PDF 522—523（符号自由度正文印 514 / PDF 524，按需导读）；§12.4 K-means 与算法 12.2 印 523 / PDF 533。重建/方差来源：§12.2.2 印 509—510 / PDF 519—520，§12.2.3 印 510—512 / PDF 520—522。
- R1：Zhang, Tongyi. *An Introduction to Materials Informatics: The Elements of Machine Learning*. Science Press / Springer, ©2025 (corrected publication 2026). DOI 10.1007/978-981-99-7992-9。§2.2 PCA/PCR 印 24—33 / PDF 39—48 仅背景选读；PCR 未运行。
- Huang, Wang, Rudin & Browne (2022). *Towards a comprehensive evaluation of dimension reduction methods for transcriptomic data visualization*. Communications Biology 5:719. DOI 10.1038/s42003-022-03628-x；https://www.nature.com/articles/s42003-022-03628-x 。PDF 1 摘要、PDF 2 Fig 1 作课内方法阅读，不另交评议，不列为新增正式候选。
- McInnes, Healy & Melville (2018). *Uniform Manifold Approximation and Projection for Dimension Reduction*. arXiv:1802.03426（2018 初版，2020 v3 修订）；官方参数页 https://umap-learn.readthedocs.io/en/latest/parameters.html 。选读，本讲未安装/未运行。
- 完整逐页来源与数据出处见 `source_index-V5.md`。

## 9 包边界

- 教师完整包 **87 成员**：教师 PPT、讲义、README、授课路线、来源索引、3 份学生空白表单、`code/` 75 文件、`code_v5/` 3 文件与教师清单（86 个文件 + 清单 1 个）。教师参考不进入任何 ZIP。
- 学生分发包 **85 成员**：学生 PPT（备注清空）、学生说明、来源索引、3 份学生空白表单、`code/` 75 文件、`code_v5/` 3 文件与学生清单（84 个文件 + 清单 1 个）；不含教师讲义、教师参考、授课路线、复算/构建脚本或缓存。
- `code/` 与数据、输出保持原字节；`code_v5` 为本轮新增包装入口；`ppt/charts`、`ppt/embeddings`、`ppt/media` 13 个原生部件原字节冻结（4 张原生科学图及工作簿）。
