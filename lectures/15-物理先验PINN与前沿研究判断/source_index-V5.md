# 第15讲 来源索引（V5）

> 方法与来源页（P2/5/6/9/10/11/13/14/20/23/31/38—44/49/51—56）的备注给出版本/页节/许可/定位；
> 纯数值页备注给出脚本与 `code/outputs/...` 相对路径。本文件汇总可复核的版本/定位/用途，课件 SHA 由打包脚本回填。

## 1 依据与冻结

- 任务书：`教学文件/第15讲-Codex设计与WorkBuddy制作任务书-V5.md`，26037 B，
  SHA256 `5d6e93d912c526a7b3f2cc7578ff7178868715b45399868c5f93e4e9456d0e5c`。
- 协议：`code/protocol.json`，`lec15-heat-v1`；训练前冻结记录（任务书 SHA、协议内容、A1 勘误、环境）见私有 `frozen-design.json`。
- 设计勘误 A1：IC/BC 诊断网格改为 i/43、j/23，避免与训练点重合；训练点/网络/seed/权重/预算不变。

## 2 教材与论文

| 来源 | 定位 | 用途 |
|---|---|---|
| R2, Tongyi Zhang, *An Introduction to Materials Informatics: Advanced Machine Learning*, 2026 | §11.1 起印 869/PDF 882；Fig 11.1 印 870/PDF 883；MSE Eq 11.3—11.7 印 871/PDF 884；反问题印 872/PDF 885；§11.2 起印 873/PDF 886；§11.2.5 印 878/PDF 891；精度比较印 879/PDF 892 | 指定两页：印 871/PDF 884、印 878/PDF 891 |
| Raissi, Perdikaris, Karniadakis 2019，*Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations* | JCP 378:686—707；DOI 10.1016/j.jcp.2018.10.045；作者方法页 https://maziarraissi.github.io/PINNs/（只核方法页，不冒称全文已读） | 连续时间残差与两项 MSE 定义 |
| KnowMat 本地 v2，*KnowMat: An Agentic Approach to Transforming Unstructured Material Science Literature into Structured Data*（Sayeed、Clark、Mohanty、Sparks） | ChemRxiv v2，9 页；DOI 10.26434/chemrxiv-2025-l296q-v2；CC BY 4.0；PDF2 Fig1、PDF3 Fig2/§2.3—2.4 | 流程与 schema 概念；Fig1 原图 |
| KnowMat 正式 2026，题名用复数 *Materials* | Integrating Materials and Manufacturing Innovation 15:465—474；DOI 10.1007/s40192-026-00455-4 | 版本/题名/卷页核对；本地 v2 为单数 Material |
| MacLeod 等 2020 | Science Advances 6:eaaz8867；DOI 10.1126/sciadv.aaz8867；PMC7220369；CC BY-NC 4.0 | Methods 旋涂三句短引用（20 词） |
| 课程视频 | U5sB19DLnOk（2026-08-10 导航记录） | 待可用；非必看 |

## 3 本地资产

| 资产 | 说明 |
|---|---|
| `assets/KnowMat_Fig1.jpeg` | 本地 PDF 第 2 页 Fig1 原图 4800×2250，CC BY 4.0，署名 Sayeed、Clark、Mohanty、Sparks |
| `assets/KnowMat_Fig2.png` | 本地 PDF 第 3 页 Fig2 原图 1260×1462，仅备课；PPT 未使用 |
| `code/outputs/train/weights/*.json` | 初值与三方案末态权重（65 参数 + theta SHA） |
| `code/outputs/train/logs/*.csv` | 51 行训练日志 |
| `code/outputs/train/diagnostics/*.csv` | 861/41/42 独立诊断 |
| `code/outputs/workflow/` | before/good/bad 真实运行、diff、测试、SHA |

## 4 引用限额

- MacLeod 英文原句合计 20 词（9+6+5），低于 25 词上限；中文转述与定位另列。
- 不复制 R2/Raissi 原文段落；KnowMat 仅用 Fig1 原图并署名。

> 课件 SHA256：`a7fed46320ca8e8a1aadc3837479474f5849580b3a0d987ac2d9b2f539a734e2`
