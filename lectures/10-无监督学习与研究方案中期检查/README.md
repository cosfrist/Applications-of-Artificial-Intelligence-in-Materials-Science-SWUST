# 10 无监督学习与研究方案中期检查

> 第 10 讲 · 2 学时 / 90 分钟 · 课件 54 页 · 当前发布版对应 319,249 B，SHA256 `62ba001b3ce795a73866f2b79c74fe189c8dfa5108de77a38e237945f301106e`
> 用同一份 NOMAD 四维成分描述符快照做 PCA 与 K-means 描述性探索，区分尺度选择与簇解释边界，并完成研究方案中期检查与第二次论文研讨。

## 本讲目标

比较 raw 与 standardized 尺度下的得分、载荷、PVE 与重建；说明距离、K 值、起点与 ARI 的含义；坚持簇不等于材料物相、PVE 不等于预测性能；提交中期风险与下一步。

## 文件入口

| 文件 | 内容 |
|---|---|
| `AI在材料科学中的应用-第10讲 无监督学习与研究方案中期检查-V5.pptx` | 正式课件，54 页，保留讲者备注 |
| `讲义-第10讲 无监督学习与研究方案中期检查-V5.md` | 54 节逐页讲义（与课件同源） |
| `README-V5.md` | 本讲交付说明（验收原文件；其中提到的教师参考、复算、ZIP 与任务书目录未在本仓库公开） |
| `授课路线-V5.md` | 90 分钟授课路线、页码与节奏 |
| `source_index-V5.md` | 教材章节 / 官方文档定位、逐页来源与未核项 |
| `课堂表单-V5/学生版/` | 中期风险清单、探索图与尺度比较、论文评议与讨论记录（学生版 3 份）（3 份空白表） |
| `code/` 与 `code_v5/` | 学生可运行代码、数据与课前输出 |
| `SHA256-清单-V5.md` | 本讲公开文件的字节数与 SHA256 |

## 90 分钟路线（摘要）

| 页码 / 段落 | 内容 |
|---|---|
| P1—P18 | PCA 与尺度（raw 与 standardized） |
| P19—P30 | 距离与聚类（K-means、ARI 与解释边界） |
| P31—P38 | 项目中期检查（数据身份、基线与风险） |
| P39—P47 | 学生独立实践（连续自主操作） |
| P48—P51 | 论文研讨②（选文评议与讨论记录） |

## 代码与运行

`code/`（冻结核心与数据）+ `code_v5/`（UTF-8 安全包装入口），两者需一起使用：

```bash
python -X utf8 code_v5/run_v5.py --mode records --scale raw --output-dir "我的运行/raw01"
python -X utf8 code_v5/run_v5.py --mode records --scale standardized --output-dir "我的运行/std01"
python -X utf8 code_v5/check_v5.py --results "我的运行/raw01" --data code/data/nomad_snapshot.csv --elements code/data/element_properties.csv
python -X utf8 code_v5/check_v5.py --results "我的运行/std01" --compare "我的运行/raw01" --data code/data/nomad_snapshot.csv --elements code/data/element_properties.csv
```

隔离实跑四条命令全部 exit 0，raw/std 主检查（11 项）与两尺度交叉比较（11 项）全通过。请勿直接运行 `code/lec10_unsupervised.py`（其默认输出目录为 `code/outputs/`）；`code/README.md` 为冻结历史说明，命令以本节与 `code_v5/README.md` 为准。

## 作业与提交口径

- 论文评议书面成果与讨论记录计入独立的论文评议项（20%），不与逐讲 HW 重复计质量分；其余课堂产出按当讲教师公布认定。
- **本学期实际 HW 编号与课件内嵌 HW 命名不对应**；本讲对应的实际作业编号、提交清单与截止以教师布置为准。提交统一走钉钉课程群单聊，GitHub 仓库只分发资料、不收作业。

本讲阅读导航见 [`docs/逐讲教材章节与论文导航-V5.md`](../../docs/逐讲教材章节与论文导航-V5.md)。规则见 [`assignments/提交规范.md`](../../assignments/提交规范.md)。
