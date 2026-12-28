# 第10讲 代码说明：四维成分描述符的 PCA 与 K-means（协议 v1）

本目录是第 10 讲的离线实践入口。全部计算只用 **NumPy + 标准库**，CPU 离线，不调用任何在线 API，
不安装任何包。PPT 里的图与表都由这里产出的 CSV/JSON 重建为原生可编辑对象。

## 1 环境

| 项 | 要求 |
|---|---|
| Python | 3.11 及以上（本机实测 3.14.5） |
| NumPy | 2.x（本机实测 2.4.6） |
| 其他 | 无（不依赖 sklearn / UMAP / matplotlib） |
| 网络 | 不需要 |

跨 NumPy 版本只承诺**数值容差与分区等价**，不承诺逐字节一致。

## 2 目录

```
code/
├── lec10_unsupervised.py     主程序：读数据 → 变换 → PCA → K-means → 落盘
├── student_check.py          独立自检器：重算全部结果并核一致性（只读）
├── data/
│   ├── nomad_snapshot.csv    379 条记录 / 14 个化学式（SHA 见下）
│   └── element_properties.csv 元素 Z 与 Pauling EN（第 4 讲教学近似表）
└── outputs/                  课前构建的正式结果（四分支 + 比较表）
```

数据指纹（`run_metadata.json` 内同样记录）：

- `nomad_snapshot.csv`：`166edc1597faa6aa2bd4d4f7011a07e7a406cd61d41aad2a7e60e59bf152cfb3`
- `element_properties.csv`：`35d43a8c7f3263364a893b0ebbb50da6f31a5514a8d658d3fec1a4d7413fe3ce`

## 3 学生主命令（在 `code` 目录下执行）

```bash
python lec10_unsupervised.py --mode records --scale raw --output-dir student_runs/raw
python lec10_unsupervised.py --mode records --scale standardized --output-dir student_runs/standardized
python student_check.py --results student_runs/raw --data data/nomad_snapshot.csv --elements data/element_properties.csv
python student_check.py --results student_runs/standardized --compare student_runs/raw --data data/nomad_snapshot.csv --elements data/element_properties.csv
```

规则：

- **不要改** K=3、n_init=20、seed（这些是冻结参数）。
- 输出目录必须为空或不存在；非空一律拒绝，**没有 `--force`**。重复运行请换新目录。
- 路径含空格/中文均可。
- 数据与元素表默认取 `code/data/`；用 `--data`/`--elements` 显式指定也可。

## 4 参数（`--help` 有完整说明）

| 参数 | 取值 | 含义 |
|---|---|---|
| `--data` | 目录，默认 `./data` | 内含 `nomad_snapshot.csv` |
| `--elements` | 文件，默认 `<data>/element_properties.csv` | 元素表 |
| `--mode` | `records` / `formula_equal` / `all` | 379 条记录等权 / 14 式等权 / 两者 |
| `--scale` | `raw` / `standardized` / `all` | 仅中心化 / 标准化（ddof=0） / 两者 |
| `--output-dir` | 路径 | 输出目录（必须为空） |
| `--k` | 整数，默认 3 | 簇数（仅教学分区；接口支持合法 K 做小例子 QA） |
| `--n-init` | 整数，默认 20 | 起点数 |
| `--max-iter` | 整数，默认 300 | 单起点最大轮数 |

`mode × scale` 的 9 种组合都受支持：单分支只写该分支；多分支另写比较表。
只有课前构建才用 `--mode all --scale all --output-dir outputs`。

## 5 每个分支输出什么

| 文件 | 内容 |
|---|---|
| `run_metadata.json` | 数据/元素 SHA、版本、全部冻结参数、fit 范围、n_records/n_formula/n_fit、特征名、μ/σ、零 σ 列 |
| `features.csv` | fit 行的 `entry_id`、`formula` 与四特征（全精度） |
| `pca_model.json` | S、V（行=特征、列=PC）、解释方差、PVE、累计、符号规则、`t_us_maxdiff` |
| `scores.csv` | fit 行的全部 4 个 score（不截断） |
| `pca_summary.csv` | 每个主成分的 S、解释方差、PVE、累计 PVE |
| `reconstruction_summary.json` | RSS₂、TSS、RSS₂/TSS、`1−PVE₁−PVE₂`、闭合差 |
| `kmeans_model.json` | K、n_init、max_iter、种子方案、目标定义、停止/并列/选择规则、选中起点与 inertia、各状态计数 |
| `assignments.csv` | fit 行的 `label`（簇号无语义） |
| `centroids.csv` | 变换空间中心 + 逆变换回原单位的中心，逐行注明单位 |
| `starts.csv` | 每个起点的状态、迭代数、inertia、初中心下标与原行号、是否选中 |
| `iterations.jsonl` | 每起点每轮的 label、更新后中心、目标值（全精度） |
| `formula_counts.csv` | 各化学式记录数、首条 `entry_id`、label |
| `formula_projection.csv` | **14 个化学式**的展示坐标、count、label、marker 半径 |
| `pca_figure_points.csv` | 同上，另附 PVE 与来源说明（图底表） |
| `pca_scatter.svg` | 自包含二维散点（面积 ∝ 记录数，不抖动） |
| `pve_bar.svg` | 四主成分 PVE 柱状图 |

多分支时还会在输出根写：`scale_comparison.csv`、`contingency.csv`、
`contingency_formula_equal.csv`、`formula_equal_comparison.csv`、`pve_comparison.csv`、`run_index.json`。

**精度约定**：模型与底表保存完整 float64（JSON 全精度、CSV 用 `repr` 往返无损）。
PPT/讲义里的可读位数只是展示层，不影响任何选择或判断。

## 6 `student_check.py` 做什么

独立重实现化学式解析、四特征、标准化、SVD-PCA、K-means 重放与 ARI，**不 import 主程序**，只读被查目录：

1. 必需文件齐备、数据 SHA 与记录覆盖（唯一 `entry_id`）
2. 四特征按化学式重算（阈值 1e-11）
3. μ/σ 重算、标准化后列标准差 = 1、零 σ 列处理
4. loadings 正交单位、S 非增、`T = U·diag(S)`、**用公布的 V 重算 score**
5. PVE / 解释方差 / 累计 / `pca_summary.csv` 一致性、`RSS₂/TSS = 1−PVE₁−PVE₂`
6. 20 个起点：种子重推初中心、逐轮 label/目标/中心重放、状态与收敛轮次、空簇与未收敛标注
7. 选中起点必须是**真实最小 inertia**（并列取最小 r）、选后未重排
8. 每条记录指向最近中心、中心=成员均值
9. 中心表逆变换、展示底表 14 行与 score 独立复算、marker 半径 ∝ √count
10. `band_gap` 未参与 fit/选列/K/seed；`whiten=false`

`--compare` 会把另一目录也完整检一遍，两边都通过才按真实成员算 ARI（n=14 为 ARI(14)，n=379 为 ARI(379)）。
`--report` 只写独立新文件：落在结果目录内、等于数据/元素表、或目标已存在，一律在写入前拒绝。

任一检查失败即非零退出，并打印具体原因；它**不会**修改你的结果文件，也不会「帮你修好」。

## 7 常见问题

| 现象 | 原因 | 处理 |
|---|---|---|
| `输出目录非空` | 目录里已有上次结果 | 换新目录（如 `student_runs/raw2`） |
| `数据 SHA 不符` | 用了别处的 CSV | 用本包 `data/` 的两个文件 |
| `未知元素 Xx` | 化学式含表外元素 | 检查数据或补元素表，不要手改结果 |
| `K=20 超过唯一坐标数` | 14 式只有 14 个唯一坐标 | 用 K ≤ 14；正式结果固定 K=3 |
| 自检 `feature 行数 ≠ n_fit` | 混用了别的分支的 metadata | 每个分支目录独立，不要混放 |
| `--report` 被拒 | 目标在结果目录内或已存在 | 换独立路径 |

## 8 与 PPT 的对应

- 第 40 页：四条命令
- 第 41 页：输入与拟合范围核验（SHA / 379 / 14 / 四列）
- 第 42 页：两分支 PVE 与 RSS/TSS 对照
- 第 43 页：3×3 交叉表与 ARI
- 第 44 页：各化学式记录数与 379 vs 14 式等权

> 本讲的 fit 是**描述性探索**（全快照或 14 式等权），不是封存验证，不产生监督性能结论。
> 若把 PCA/标准化用于监督预测，必须在每个训练折内 fit，再 transform 验证/评价折。
