# 第15讲 PINN 诊断单（学生版）

> 课堂 30 分钟独立：预检 3 + 手算/尺度 6 + 独立点诊断 8 + 三权重对照 7 + 零解/错误 4 + 保存 2。
> 只填这张单，不另交报告、不新增作业分。所有数值来自你亲自运行的 `code/diagnose.py` 或 `code/outputs/train`。
> 启动：讲次根目录、普通 Python + NumPy、输出目录全新（已存在 exit 2，换新目录、不删旧结果）。
> 缺环境或坏路径：记录实际报错与“未本机执行”，转读同包冻结 CSV，独立抽 3 行算 `r−20R`
> 及解析参考，完成三方案/负例判断；不装依赖、不伪称亲自运行，不减六动作。正常环境仍三方案各跑一次。

## 0 预检（3 分钟）

| 项 | 你核到的值 | 依据 |
|---|---|---|
| 协议版本 |  | `code/protocol.json` |
| 训练点（内部/IC/BC） |  /  /  | `code/data/training_points.csv` |
| 诊断点（内部/IC/BC） |  /  /  | `code/data/diagnostic_*.csv` |
| 网络/参数个数 | 2—16—1 /  | `protocol.json` |
| 优化器与更新次数 | Adam lr= /  | `protocol.json` |
| 三个权重方案 |  /  /  | `protocol.json` |

## 1 手算与尺度（6 分钟）

- $v=\sin(\pi\xi)e^{-0.1\pi^2\tau}$，取 $\xi=0.5,\ \tau=0.2$：$v=$ ______，$u=$ ______ K，$T=$ ______ K。
- 物理残差 $r$ 与无量纲 $R$ 的关系：$r=$ ______ $R$，单位 ______。
- 若把 $R$ 直接当 K/s 写入 CSV，会差 ______ 倍。

## 2 独立点诊断（8 分钟）

运行（讲次根目录，三条各用全新目录、各执行一次）：

    python "code/diagnose.py" --weights "code/outputs/train/weights/step5000_residual_only.json" --out "运行/L15-r"
    python "code/diagnose.py" --weights "code/outputs/train/weights/step5000_balanced.json" --out "运行/L15-b"
    python "code/diagnose.py" --weights "code/outputs/train/weights/step5000_physics_heavy.json" --out "运行/L15-p"

| 指标（单位） | residual_only | balanced | physics_heavy |
|---|---|---|---|
| PDE RMS（K/s） |  |  |  |
| PDE maxabs（K/s） |  |  |  |
| IC RMSE（K） |  |  |  |
| 左 BC RMSE（K） |  |  |  |
| 右 BC RMSE（K） |  |  |  |
| 参考解 RMSE（K） |  |  |  |
| relative L2（–） |  |  |  |
| 训练 final total（–） |  |  |  |

## 3 判断（7 分钟）

1. 哪个方案 PDE 残差最小？它的 IC/BC/参考误差是否也最小？
2. 哪个方案参考误差最小？它的 PDE 残差排第几？
3. 为什么不能按训练 total loss 给三个方案排名？
4. total loss 的单位是什么？为什么不同权重的 total 不可直接比？

## 4 零解与错误尺度（4 分钟）

- 零解 fixture：PDE=______，BC=______，IC=______ K。它满足 PDE 是否等于学会了解？
- 若某脚本把 `r_K_per_s` 写成 `R`，测试应报什么？你会先看哪一列核对？

## 5 保存（2 分钟）

| 项 | 内容 |
|---|---|
| 运行命令 |  |
| 权重文件与 SHA 前 12 位 |  |
| 你的诊断输出目录 |  |
| 一条局限（必须写） |  |

## 6 自检

- [ ] 我没有用训练点当独立诊断点。
- [ ] 我没有把 PDE 残差小当成参考误差小。
- [ ] 我写清了单位（K/s 与 K 分开）。
- [ ] 我保留了一个失败/无改善的事实，没有只挑最好看的方案。
