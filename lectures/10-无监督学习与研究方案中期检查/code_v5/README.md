# 第10讲 V5 入口说明（code_v5）

本目录只放两个编码安全包装入口与说明；原 `code/` 75 个文件（含 `README.md`、数据与 `outputs/`）全部原字节冻结，不改共享 V4 源。当前学生普通命令以本文件与包根 `学生说明-V5.md` 为准（教师完整包另有 `README-V5.md`）；`code/README.md` 是冻结历史技术记录，其四条旧命令在本机 GBK 重定向下会因 Unicode 字符报错，不作为当前入口。

## 入口

- `run_v5.py`：包装 `code/lec10_unsupervised.py`。显式将 stdout/stderr 配为 UTF-8（errors=replace）；通过 `runpy` 调用冻结源码，保留参数、算法、种子与返回码。
- `check_v5.py`：包装 `code/student_check.py`。同样处理输出编码；只读检查结果，可写独立新报告；拒绝单侧 `--report`（缺 `--compare`）。

## 四条普通命令（解压包根执行）

```bash
python code_v5/run_v5.py --mode records --scale raw --output-dir "学生运行/raw01"
python code_v5/run_v5.py --mode records --scale standardized --output-dir "学生运行/std01"
python code_v5/check_v5.py --results "学生运行/raw01" --data code/data/nomad_snapshot.csv --elements code/data/element_properties.csv
python code_v5/check_v5.py --results "学生运行/std01" --compare "学生运行/raw01" --data code/data/nomad_snapshot.csv --elements code/data/element_properties.csv
```

- Windows PowerShell 长命令可用行尾反引号 ` 续行；`-X utf8` 仍可加（推荐但不必需），不加也可在 GBK 重定向通过。
- `code/data/` 是默认数据目录；`--data` 也可只给目录（主程序默认读 `nomad_snapshot.csv`），检查器的 `--data` 与 `--elements` 必须给文件路径。

## 保护与边界

- `run_v5.py` 要求 `--output-dir`；目标须在包根下、为不存在或空目录；拒绝写入 `code/`、`code_v5/`、课前 `code/outputs/`、已存在非空目录、包根/祖先、尾点尾空格别名与无法访问路径，返回 exit 2。
- 原 `lec10_unsupervised.py` 的 `--output-dir` 默认是 `code/outputs`（课前构建），包装入口会直接拒绝缺 `--output-dir`，不覆盖预构建结果。
- `check_v5.py` 的 `--report` 必须同时给 `--compare`（否则 exit 2 干净拒绝）；报告只能写独立新文件，不能落在结果目录、数据、`code/`、`code_v5/` 或覆盖已有文件。
- 本讲冻结 K=3、n_init=20、max_iter=300 与 SeedSequence 种子方案；不改数据、算法、容差或自检阈值。

## 实测

在中文空格路径解压包根，用普通系统 Python（无 `-X utf8`、清空 UTF-8 环境变量）与 `PYTHONIOENCODING=gbk` 重定向实测：两条运行命令 exit 0、两次检查 exit 0；`raw01` 与 `std01` 各 16 个文件；检查第二遍与课前 `code/outputs` 数值一致；错误参数/已有输出/保护路径均 exit 2，无目标残留；运行后 `code/`、`code_v5/` 无 `__pycache__`。详见进度记录。
