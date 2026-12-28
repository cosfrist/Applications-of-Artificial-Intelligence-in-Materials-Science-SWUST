# code_v5：第 12 讲离线复算代码

> 仅依赖 Python + NumPy；不联网、不读权重、不安装任何包。全部数值 float64，迁移/生成任务无量纲。

## 1 文件

```
code_v5/
  run_v5.py             唯一正式入口（暂存 + 原子发布 + workflow）
  check_v5.py           独立复算（不 import 核心）
  attention_entry.py    可选注意力 JSON 入口（长度≤128、维≤64、文件≤1 MiB）
  make_data.py          制作阶段一次性生成 transfer_data.csv（run 不调用）
  core/lec12_core.py    A 信息论/VAE、B 注意力、C 迁移、D 生成评价
  core/data/attention_spec.json
  core/data/transfer_spec.json
  core/data/generation_eval.json
  core/data/transfer_data.csv   冻结的 220 行数据（S000—S159 / T000—T059）
  outputs/              真实运行结果（9 数据文件 + workflow.json）
  README.md             本文件
```

## 2 命令与退出码

```powershell
# 包根目录；普通 python，无需 -X utf8
python "code_v5/run_v5.py" --out "学生运行/第12讲01"
python "code_v5/check_v5.py" --run-dir "学生运行/第12讲01" --report "复算/第12讲01.json"
python "code_v5/attention_entry.py" --spec "code_v5/core/data/attention_spec.json" --out "图运行/attn01"
```

- `run_v5.py`：0 成功；2 输入/协议/保护错误；3 执行或写盘失败。目标必须是未存在的新目录。
- `check_v5.py`：0 全过；1 有检查失败；2 参数或报告保护；3 写报告失败。
- `attention_entry.py`：0 成功；2 输入错误；3 写盘失败。

保护规则：

- 不得写入 `code_v5/`、输入文件所在目录、正式 `outputs/`；目标不得已存在。
- 暂存目录用 `mkdtemp(prefix='.<name>.stage-')` 建在目标父目录，成功一次 `rename` 后立即解除暂存所有权；
  `finally` 只清理本次自建目录，并对同步盘短暂锁做最多20次有界等待，不删除竞争者或预存 stage。
- `check --report` 不能写进 run 目录，不覆盖已有报告（独占链接发布）；报告 stage 同样在 `finally` 中
  仅按本次所有权有界清理，写盘失败/竞争失败不覆盖竞争者 sentinel。
- 可选全 mask 自检：把 `attention_spec.json` 复制到受保护源码/输入目录外的私有练习路径，
  只修改副本，再用 `attention_entry.py --spec 副本 --out 另一个新目录`；不得修改冻结原文件再还原，
  以免影响 workflow SHA。该自检无新增提交。

## 3 输出（10 个文件）

| 文件 | 内容 |
|---|---|
| `info_vae.json` | 离散小例 log2/bit；VAE ln/nat、feature-sum NLL、latent-sum KL、负ELBO单MC、batch=1 的 batch-mean；另名 feature-mean 加权变体 |
| `attention.json` | X/Q/K/V/S/A/O、mask、causal、温度、稳定 softmax、置换等变、dv 维 sum/mean 读出 |
| `attention_tables.csv` | 上述矩阵的全精度长表（66 行） |
| `transfer_report.json` | 协议、七方案 metrics、Δ、身份、数据绑定、成本、源 801 行曲线、梯度差分 |
| `transfer_curves.csv` | 五神经方案 step0—300 的 loss/MAE/梯度范数/frozen maxdelta |
| `transfer_predictions.csv` | 七方案 val/test 逐 ID 预测（252 行） |
| `transfer_params.json` | 初始、源 A/B 最终、五方案目标起点、best 选中与 last 末步参数 |
| `generation_eval.json` | 8 条候选的教学 valid 布尔标记、去重/新颖/标签覆盖/代理分母、未评估项；非真实语法解析 |
| `run_summary.json` | 版本、耗时、计数、头条数值、未运行项 |
| `workflow.json` | 输入/代码/输出逐项 SHA、环境、时长、退出码、失败与人工修改 |

## 4 协议（冻结）

- 数据：`core/data/transfer_data.csv` 220 行（S000—S159 / T000—T059），SHA `a0846f94…`；
  `make_data.py` 只在制作阶段用 `default_rng(20261227)` 生成一次。run 只读并逐行校验公式、
  0 基行号、连续 train/val/test、ID/canonical 唯一且无重叠；不在 run 内重新生成。
- 源 A：`sin(2x1)+0.5x2`；源 B：`sin(3x2)-0.5x1`；目标：`0.8sin(2x1)+0.3x2+0.2+0.03cos(7x1+3x2)`。
- 模型 2-6-1 tanh，25 参数；初始化 `default_rng(202612)`，W1(2,6) 后 W2(6,1)，normal(0,0.3)，b=0。
- 源 A/B 各 800 步全批量 GD，eta=0.03，L=Σ(f−y)²/(2n)，末步 800 为预训练权重；
  每步 0—800 记 loss（各 801 行），A/B 分别计时。
- 目标七方案：mean、ridge（截距不罚，λ=0.01）、scratch、freeze_A、finetune_A、freeze_B、finetune_B。
- 四迁移方案：W1/b1 取源最终值，W2/b2 重置为共同初始；freeze 只更新 W2/b2（7 个），finetune 更新 25 个。
- 五个神经方案：300 步、eta=0.03、同损失；val MAE 选 step 0—300 最早最小；test 在选择冻结后评价一次。
  best 快照与 last 末步分列；freeze 总参数25、只更新7（2100 次），finetune/scratch 更新25（7500 次）。

### 输入结构与复算完整性

- 正式协议不变。自定义转移 spec 仅支持同一冻结 CSV 的 160/60、24/12/24 身份；
  `src_steps/tgt_steps` 为 0—2000 的整数（不接受 bool/浮点/负数/巨大预算），eta>0 且 ≤1，
  ridge λ≥0，所有数值先核类型/有限性/范围，再开始训练；非法输入 exit2、无部分发布。
- `check_v5.py` 先核 workflow 顶层类型、必需字段、列表成员、合法路径、非负整数 bytes 与64位 SHA；
  结构损坏清晰 exit1/2，无 traceback。
- 预测 CSV 精确核 `(scheme,split,id)` 唯一全集=七方案×val/test；曲线精确核五方案×step0—300；
  源曲线逐源核 step0—800 与 loss；注意力长表精确核66个 `(matrix,row,col)` 坐标。
  仅重绑 SHA/bytes 不能掩盖重复、漏行、多余或错误索引。
- 生成 `valid` 仅为教学布尔标记。全部 false 时去重/新颖比例无定义，本入口 DataError exit2；
  无代理评分时 proxy `value=null`、`status=undefined/no_scored`；空标签全集时 coverage 同样为 null，
  不伪造0，不写 NaN/Infinity。

## 5 关键真实数值

- H=1 bit；CE=1.207518749639422；KL(p‖q)=0.20751874963942185；KL(q‖p)=0.18872187554086717。
- VAE（ln/nat）：feature-sum NLL=0.5798184952529422；latent-sum KL=0.8181471805599453；
  负ELBO单MC=1.3979656758128876；batch=1，batch-mean同值。feature-mean NLL+KL=1.1080564281864165
  仅作另名加权变体，不是 batch-mean。
- 注意力：S 3×3，A 行和=1；mask key3 后该列严格 0；稳定 softmax [1000,1001] → 0.2689414213699951/0.7310585786300049。
- 图级读出：sum=[1.5,4.5]、mean=[0.5,1.5]（dv 维）；置换逐分量不变；
  perm_new_to_old=[2,0,1]、old_to_new=[1,2,0]。
- 迁移（val MAE）：mean 0.466752637；ridge 0.118396305；scratch 0.092854391；
  freeze_A 0.088286893；finetune_A 0.080833818；freeze_B 0.225451703；finetune_B 0.112092056。
- 主方案 finetune_A；Δ：−0.004567498、−0.012020573、+0.132597312、+0.019237665。
- 生成：教学 valid 标记 6/8、唯一 5/6、新颖 3/5、标签覆盖 5/8、代理 2/3；非真实语法解析。
- 独立复算：以当次 `check_report.json` 为准；检查契约扩充时总数会变化，不沿用旧162。

## 6 与第 11 讲的关系

- 本讲不复制、不修改 CrabNet 作者副本；第 11 讲的 3428/732/736、有效 3390/727/732 只作为 TASK3 接口引用。
- 本讲不训练 CrabNet/polyBERT/VAE/GAN/扩散，也不加载权重。
- 数据与日志：run 只读 CSV；源 A/B 各 801 行；freeze 2100 / finetune 7500 次更新；
  25 参数全梯度中心差分 max|err|≈1.07e-11（给定参数点、3 条小批量）。
- 数值边界：p_i>0、q_i=0 时 CE/KL 按定义为 +∞（数学合法扩展值），JSON 写字符串 `"+inf"` +
  `status=math_infinite`；不写非标准 `Infinity/NaN`，不静默加 ε，不把合法 q 误称非法概率。
  全屏蔽行、形状/类型不符等输入契约错误才 `DataError`。

## 7 已知限制

- 单种子、小样本、教学合成；不模拟协变量漂移；不证明真实材料迁移获益。
- test 只描述；不作显著性结论。
- 生成评价只统计给定教学 valid 标记与标签分母；未运行真实语法/结构解析器，稳定性、可合成性、实验均未评估。
- 注意力权重不是因果/键能证据。
