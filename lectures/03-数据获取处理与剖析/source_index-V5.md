# 第 3 讲 来源索引（V5）

> 逐页列来源与图片状态；“已核”指本次实际打开/复算，“未核”不写成已核。
> 对应课件：59 页，1,121,863 B，SHA256 `c3246705825637368a4d6a0fd690b95b896b3e4497c4136bfdfeee83563065cb`（2026-11-26 教师修订版）。
> `fetch_snapshots.py` / `fetch_targeted.py` 随仓库公开，供学习数据库取数；脚本内“HW1 Task 1.2”等为历史命名，按当前 HW3 / TASK1 口径理解。旧 `code/` 示例不分发。

## 一、书章与论文（实际定位）

| 项 | 定位 | 本讲用法 | 状态 |
|---|---|---|---|
| James 等 (2023) ISLP with Applications in Python，§2.3.7 Loading Data | 印刷 55 起；本地 PDF 第 69 页起（页首“2.3 Lab…55 / 2.3.7”） | 只读 CSV 读入与缺失标记约 2 页 | 已核页首 |
| Zhang《An Introduction to Materials Informatics: The Elements of Machine Learning》（2025/2026 订正版）§11.1 | 印刷 364；本地 PDF 第 374 页起（页首“364 / 11 / 11.1 Reliable Data…”） | 数据可靠性背景，不要求异常算法 | 已核页首 |
| Ong 等 (2013) Python Materials Genomics (pymatgen): A robust, open-source Python library for materials analysis | Comput Mater Sci 68: 314–319；DOI 10.1016/j.commatsci.2012.10.028；选读 **§2 Overview of pymatgen**（印刷 315 / PDF 2） | 核心对象与用途 | 原文 PDF 已核该节标题与核心对象段；整篇未逐页核 |
| MP 官方文档 Querying Data | https://docs.materialsproject.org/downloading-data/using-the-api/querying-data（检索 2026-10-25） | 查询语法、字段、origins/run_type | 文档已核；未在线调用 |
| MP 官方 FAQ（数据许可与引用） | https://docs.materialsproject.org/frequently-asked-questions（检索 2026-10-25） | CC BY 4.0 与引用 | 文档已核 |
| NOMAD REST API 参考 | https://docs.nomad-lab.eu/develop/reference/api.html（检索 2026-10-25） | 方法由 endpoint 定义；include 只选字段；indexed quantities 依部署/schema | 文档已核；未联网重跑 |
| NOMAD 结果 schema（字段与化学式定义） | https://raw.githubusercontent.com/nomad-coe/nomad/develop/nomad/datamodel/results.py（检索 2026-10-25） | 带隙/密度等结果字段的层级与单位定义 | 源码已核字段名；未逐版本比对 |
| JARVIS 官方下载字段说明 | https://jarvis-materials-design.github.io/dbdocs/thedownloads/（检索 2026-10-25） | dft_3d 字段含义与固定流程 | 文档已核；未下载数据 |
| Rubin (1976) Inference and missing data | Biometrika 63(3): 581–592；DOI 10.1093/biomet/63.3.581；https://academic.oup.com/biomet/article-abstract/63/3/581/270932 | MCAR/MAR/MNAR 定义 | 书目已核 |
| Meredig 等 (2018) | https://pubs.rsc.org/en/content/articlelanding/2018/me/c8me00012c | LOCO 原义为留一簇 | 已核摘要与术语 |

## 二、数据与脚本（字节事实，冻结未改）

| 文件 | 字节 | SHA256 | 说明 |
|---|---|---|---|
| `code_v5/data/mp_be_snapshot.csv` | 30 672 | `4d99dbbfddb763ffe45e8c206b6d02848f28810ad1692049c6699fadd9fee68b` | 379×7，NOMAD 快照；文件名为历史命名 |
| `code_v5/data/nomad_eg_gap.csv` | 25 758 | `166edc1597faa6aa2bd4d4f7011a07e7a406cd61d41aad2a7e60e59bf152cfb3` | 379×4，上一文件的逐行投影 |
| `code_v5/data/nomad_entry_---OWGSfJGTXSTY71gcX0l_HFO9A.json` | 41 647 | `81af564559f100422e740b094882917a5cd8aca69fdc30a209a050f87bef4c43` | 单条 NOMAD entry；不在 379 条内 |
| `code/示例1-MP-API取数与去重.py`（历史，不入仓库） | 18 245 | `63726432647e6c1e1453bd2edf8387262ac45e83b9d5257b165e2724d070410f` | 历史脚本（冻结） |
| `code/示例2-数据剖析与泄漏识别.py`（历史，不入仓库） | 15 325 | `401255b264584b9ca7968dbcab808e2899d47de2cbb75c0b6f06971885513e9a` | 历史脚本（冻结） |
| `code/示例3-NOMAD访问与多源对照.py`（历史，不入仓库） | 18 385 | `a09f3fca95bcfa80ba8ddc7004b93f27010d86ce6627923755d59b701d0a2743` | 历史脚本（冻结） |
| `fetch_snapshots.py` | 11 190 | `e08137aab9dd56b4a0160ea5fbe1b58c2f77dbd3c51c70528f9f4d7b0c3e1b95` | 历史抓取脚本（冻结） |
| `fetch_targeted.py` | 8 854 | `14fcca207a4aa578f40f3921b61c48e33805eee5ffa77db0faaf8106f6eeb682` | 复用上者做定向多化学式抓取（冻结） |
| `code/输出/integrated_dataset.csv`（历史，不入仓库） | 355 949 | `f8cd1e3461604e3fb0d1ba1309aafee175d7adff8954f171df1dcb5ff24bfbdf` | 旧合并输出（历史，不作跨库证据） |
| `code/输出/nomad_downloaded_data.csv`（历史，不入仓库） | 4 118 | `c72b5bab96e885ae9d9c1f2cebaa5753bbd78f266f216d015e9f08a3aa93d9f7` | 旧下载输出（历史） |

- 4 列投影：按 formula / band_gap / density / entry_id 逐行比较，379 行全部相同（`projection.status = ok`）。
- 单条 JSON：`origin = AFLOW`、`parser = parsers/vasp`、`license = CC BY 4.0`、化学式 `LiSr2Zr`、空间群 `P4/mmm`；`results.properties.electronic` 下只有 `dos_electronic`，其 `band_gap` 元素只含 `index`，无数值与单位；`band_structure_electronic` 为 null。不能从该文件取带隙。
- 许可缺口：快照 CSV 没有许可字段，许可须回源核对；未核不写“已授权”。

## 三、图片与图的处理

| 页 | 原图 | 处理 | 理由 |
|---|---|---|---|
| P5 | 三种访问方式栅格图 | 删除，改原生：三列 + 判据条 | 原图写“网页导出无法复现”，与“固定文件+SHA 可复核”矛盾 |
| P6 | 缓存流程栅格图 | 删除，改原生四步 + 限流/缓存两卡 | 原图过小、左下两行挤叠 |
| P8 | 64 万→1 100→379→14 柱状图 | 删除，改原生快照身份图 | 两个规模数字无绑定来源；379→14 是旧聚合反例 |
| P11 | MP/NOMAD 对照栅格图 | 删除，改原生请求体 + 三坑 | 图与本节主题不符，且把两库 ID 写反 |
| P36 | 剖析四类信息栅格图 | 删除，改原生四列 | 原图把“高相关”写成泄漏判据 |
| P39 | 三种泄漏栅格图 | 删除，改原生三列 | 原图把“识别信号”写成判据 |
| P30 | pymatgen 对象栅格图 | 删除，改原生四卡 | 原图写“结构信息不能直接塞进 DataFrame”，与“可存对象/引用”冲突 |
| 其余 | P4/P19 | 保留原图 | 图内无与正文冲突的事实断言（P30 旧图已删） |

## 四、逐页来源

| 页 | 类型 | 来源 |
|---|---|---|
| P1 | 必讲·封面 | 课程信息：1012680110，2 学分 / 32 学时，16 讲；V5 授课计划第 3 讲（第 2 周）。 |
| P2 | 必讲·导航 | James 等 (2023) ISLP §2.3.7，印刷 55 起 / 本地 PDF 69（已核页首）；Zhang《Elements of Machine Learning》（2025/2026 订正版）§11.1，印刷 364 / PDF 374（已核页首）；Ong 等 (2013) Comput Mater Sci 68: 314–319，DOI 10.1016/j.commatsci.2012.10.028，§2 Overview of pymatgen（PDF 2 / 印刷 315，已按原文 PDF 核该节标题与核心对象段；整篇未逐页核）；MP/NOMAD 官方文档（检索 2026-10-25）。 |
| P3 | 必讲·路线 | V5 授课计划第 3 讲；必讲 25 页，其余为补充与课后阅读。 |
| P4 | 必讲 | 课程方案；网页下载与 API 的可复现性边界为课程判断，不引用具体产品承诺。 |
| P5 | 必讲 | 访问方式与限制按 MP / NOMAD 官方文档（检索 2026-10-25）；403 为历史单次观测，未重跑。 |
| P6 | 必讲 | 课程方案；缓存设计为通用工程实践，不声称具体仓库的限额数值。 |
| P7 | 补充 | mp-api 官方文档（检索 2026-10-25）；示例参数为文档写法，未在线执行。 |
| P8 | 补充 | code_v5/data/mp_be_snapshot.csv 实测（379 行 × 7 列；14 式；379 ID；48 组投影重复共 79 行）。 |
| P9 | 必讲 | 抓取脚本 fetch_snapshots.py（冻结未改）；快照来源为 NOMAD 官方 API（历史抓取），非 MP 记录。 |
| P10 | 必讲 | MP summary / task 关系与 NOMAD 处理层级按各自官方文档（检索 2026-10-25）；JARVIS 按 dft_3d 文档。 |
| P11 | 必讲 | NOMAD API 文档（查询体结构；检索 2026-10-25）。MP 与 NOMAD 的正确对照见 P10/P54。 |
| P12 | 补充 | 路径取自历史抓取脚本与 NOMAD schema（本讲未在线执行）；换算常数 1 eV = 1.602176634×10⁻¹⁹ J（精确值）。 |
| P13 | 补充 | 课程方案；本快照为定向多化学式 NOMAD 抓取（历史脚本 fetch_snapshots.py / fetch_targeted.py，冻结），带隙 0—9.587 eV；实际数量以冻结文件为准。 |
| P14 | 补充 | 课程方案；增量字段（last_updated 等）按各库文档，本讲未在线验证。 |
| P15 | 补充 | pymatgen 文档与晶体学常识；本讲未随包分发 CIF 样本。 |
| P16 | 补充 | CC 许可条款（creativecommons.org）；MP 数据论文 Jain et al. (2013) APL Mater 1, 011002；快照许可字段缺失为实测（7 列均无许可列）。 |
| P17 | 补充 | 课程与历史脚本的异常分支归纳（脚本冻结未改）；具体状态码含义按各库文档，历史单次失败不外推。 |
| P18 | 分隔 | 课程方案；与第 2 讲任务卡、第 8 讲分组验证衔接。 |
| P19 | 补充 | pandas 官方 API 文档；速查图为历史素材（课程内使用）。 |
| P20 | 补充 | 课程方案；pandas API 文档。 |
| P21 | 必讲 | 快照实测（GaN n=63，min 0.00 / max 2.92 eV，均值 1.771，ddof=0 标准差 0.689）。 |
| P22 | 必讲 | 快照实测：379 行 / 379 ID / 14 式；48 组投影重复共 79 行（Codex 与本地复算一致）。 |
| P23 | 必讲 | 字段实测；误名列来自历史脚本 FIELDS 映射（fetch_snapshots.py，冻结未改）与抓取时归零逻辑。 |
| P24 | 必讲 | 快照实测（式分布、spg 频次：P3m1 137 / P6_3mc 123 / F-43m 94 / R3m 20 / Ia-3 2 / Fd-3m 2 / 缺失 1）。 |
| P25 | 必讲 | 快照实测（BeO 2 行 spg 均 186/P6_3mc；GaN spg 156:27 / 186:23 / 216:13；AlN 3.305—5.43；CSi 0—3.377）。 |
| P26 | 必讲 | 课程方案；快照字段实测（无 method/batch 列）。 |
| P27 | 必讲 | 课程方案；四种情形与第 8 讲分组验证衔接。 |
| P28 | 必讲 | 快照实测（BeO 2 行，Δgap = 2.038 eV）；日志格式为课程方案。 |
| P29 | 必讲 | 课程方案；与 P21、P28 同一判据。 |
| P30 | 补充 | pymatgen 官方对象定义（Composition / Lattice / Structure）；本讲未安装或调用 pymatgen。 |
| P31 | 补充 | 缺失定义为教科书内容（Rubin 1976, Inference and missing data, Biometrika 63(3): 581–592, DOI 10.1093/biomet/63.3.581）；374/379 为逐列计数实测。 |
| P32 | 补充 | 课程方案；与第 8 讲“拟合只在训练折”一致。 |
| P33 | 补充 | 快照实测（36 条 < 1e-6）；归零阈值为历史抓取加工（fetch_targeted.py，冻结未改）。 |
| P34 | 补充 | 换算常数 1 eV = 1.602176634×10⁻¹⁹ J；快照实测密度 0.473—6.911 g/cm³、带隙 0—9.587 eV。 |
| P35 | 必讲·分隔 | 课程方案；与第 8 讲数据划分衔接。 |
| P36 | 补充 | 课程方案；相关不等于因果/泄漏的边界与 P46 一致。 |
| P37 | 补充 | code_v5/data/mp_be_snapshot.csv 逐列统计（379 行；Python csv 标准库）。 |
| P38 | 补充 | 课程方案；旧示例2 已冻结、不入 V5 核心包。 |
| P39 | 必讲 | 课程方案；与 P46/P48 一致。 |
| P40 | 补充 | 快照实测四档计数 36 / 107 / 146 / 90；阈值为课程约定。 |
| P41 | 补充 | 课程方案；LOCO 原义按 Meredig 等 2018（DOI 10.1039/C8ME00012C）与第 8 讲口径。 |
| P42 | 补充 | 课程方案；快照实测（GaN 63 条 / 379）。 |
| P43 | 补充 | ydata-profiling 官方文档（未安装、未执行）；输出项按本讲 code_v5 实跑。 |
| P44 | 补充 | MP / NOMAD / JARVIS 官方文档（字段名与层级；检索 2026-10-25）。 |
| P45 | 补充 | 课程方案；pymatgen 功能范围按官方文档（io/结构处理），不含 DFT 重算。 |
| P46 | 补充 | 课程方案；平均电负性为候选描述符，不假定同向。 |
| P47 | 补充 | 课程方案；与第 8 讲一致。 |
| P48 | 补充 | 课程方案；与第 8 讲划分协议一致。 |
| P49 | 分隔 | 课程方案；TASK1 分值与节点按 V5 大纲与授课计划。 |
| P50 | 补充 | 课程方案；与 P21—P48 逐页一致。 |
| P51 | 补充 | 课程方案；三条观念对应 P21—P29、P35—P48。 |
| P52 | 补充 | 课程与历史脚本的异常归纳（脚本冻结）；状态码含义按各库文档。 |
| P53 | 必讲 | V5 大纲 TASK1 节点（第 3 讲发布、第 6 讲截止）与分值；本讲 HW3 与 TASK1 分开记。 |
| P54 | 必讲 | 两份 CSV 逐行投影关系实测（379 行、4 列取值完全相同）；文件名为历史命名，不改变来源。 |
| P55 | 补充 | code_v5 实测运行（见 code_v5/README 与 run 记录）；旧脚本 SHA 见 source_index-V5。 |
| P56 | 补充 | V5 授课计划第 3 讲课后与第 4 讲衔接；HW3 可复用至 TASK1。 |
| P57 | 必讲·实践 | V5 授课计划第 3 讲独立实践；数据为 code_v5/data/mp_be_snapshot.csv。 |
| P58 | 必讲·实践 | 快照实测；79 条为 (formula, band_gap) 投影重复，与 P22/P41 口径一致。 |
| P59 | 必讲·实践 | 课程方案；断言与自查项与 P28 一致。 |

## 五、未核与限制

- 旧示例 1/2/3 未重跑：其输出（2241 行、54 行等）只作历史材料，不能当跨库匹配结果。
- `environment.yml` 的 numpy/pandas/scikit-learn 组合未逐包复验；本讲核心只用标准库。
- NOMAD/MP 接口只做文档核验，未联网重跑；状态码与参数以当前部署 OpenAPI 为准。
- Ong 2013 只核 §2 Overview of pymatgen 这一节（PDF 第 2 页 / 印刷 315）的标题与核心对象段；全文其余部分未逐页核，不据此冒称整篇已读。
- 第三方历史图（P4/P19）版权未逐张核；课程内使用，对外公开或录制前需替换或取得许可。

