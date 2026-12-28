# -*- coding: utf-8 -*-
"""第 11 讲实践入口：真实运行核心四组例与 HW3 离线日志复算。

用法（普通 python，CPU 离线，无需 torch/联网）：
    python code_v5/run_v5.py --out "学生运行/第11讲01"

约定：
  · --out 必须是**不存在**的新目录（已存在，含空目录，都拒绝）；
  · 暂存目录用 tempfile.mkdtemp 生成本次唯一名，只清自己创建的目录；
  · 先写全、再一次原子 rename 发布；并发目标冲突保全他人目标并非零退出；
  · 退出码 0 成功 / 1 检查不通过 / 2 参数、保护或输入损坏 / 3 执行或写盘失败；
  · 中文可读、不 traceback。
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CORE = HERE / 'core'
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

from core import hw3_core, lec11_core  # noqa: E402


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _out(text):
    try:
        sys.stdout.write(text + '\n')
        sys.stdout.flush()
    except UnicodeEncodeError:
        enc = getattr(sys.stdout, 'encoding', None) or 'utf-8'
        sys.stdout.write(text.encode(enc, 'replace').decode(enc, 'replace') + '\n')
        sys.stdout.flush()


def die(code, msg):
    _out(f'[run_v5] {msg}')
    raise SystemExit(code)


def check_target(out: Path, author_root: Path):
    """目标不得落在源码/输出/实际输入根及其父目录内；也不得反过来包含这些目录。"""
    if out.exists():
        die(2, f'目标已存在，拒绝覆盖：{out.name}')
    protected = [HERE.resolve(), author_root.resolve(), author_root.resolve().parent]
    for root in protected:
        try:
            out.relative_to(root)
        except ValueError:
            pass
        else:
            die(2, f'目标不能写在受保护目录内：{root.name}')
        try:
            root.relative_to(out)
        except ValueError:
            pass
        else:
            die(2, f'目标不能包含受保护目录：{root.name}')


def publish(stage: Path, target: Path):
    last = None
    for i in range(4):
        try:
            os.rename(stage, target)
            return
        except OSError as exc:
            last = exc
            if target.exists():
                shutil.rmtree(stage, ignore_errors=True)
                die(2, '目标被并发创建，已保全原目标')
            time.sleep(0.25)
    shutil.rmtree(stage, ignore_errors=True)
    die(3, f'发布失败（目标未生成）：{last}')


def write_json(p: Path, obj):
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding='utf-8')


DATA_FILES = ['mlp_example.json', 'autodiff.json', 'cnn_example.json', 'gnn_example.json',
              'train_curve.csv', 'train_summary.json', 'hw3_report.json', 'hw3_align.csv',
              'hw3_missing.csv']
INPUT_FILES = ['core/data/chain_1d.json', 'core/data/gnn_spec.json',
               'core/data/lec5/graph_core.py', 'core/data/lec5/chain_1d_r2p1.json']


def main(argv=None):
    ap = argparse.ArgumentParser(add_help=True)
    ap.add_argument('--out', required=True, help='未存在的新目录')
    ap.add_argument('--author-root', default=str(CORE / 'data' / 'author'))
    args = ap.parse_args(argv)
    target = Path(args.out).expanduser().resolve()
    author_root = Path(args.author_root).expanduser().resolve()
    check_target(target, author_root)
    started = time.time()
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        stage = Path(tempfile.mkdtemp(prefix=f'.{target.name}.stage-', dir=str(target.parent)))
    except OSError as exc:
        die(3, f'无法建暂存目录：{exc}')

    try:
        core = lec11_core.run_core()
        write_json(stage / 'mlp_example.json', {'mlp': core['mlp'], 'finite_diff': core['finite_diff'],
                                                'update': core['update']})
        write_json(stage / 'autodiff.json', core['autodiff'])
        write_json(stage / 'cnn_example.json', core['cnn'])
        write_json(stage / 'gnn_example.json', core['gnn'])
        tr = core['train']
        with (stage / 'train_curve.csv').open('w', encoding='utf-8', newline='') as f:
            w = csv.writer(f)
            w.writerow(['epoch', 'train_loss', 'val_loss'])
            for r in tr['rows']:
                w.writerow([r['epoch'], repr(r['train']), repr(r['val'])])
        write_json(stage / 'train_summary.json', {k: v for k, v in tr.items() if k != 'rows'})

        report, common, missing = hw3_core.run(args.author_root)
        write_json(stage / 'hw3_report.json', report)
        with (stage / 'hw3_align.csv').open('w', encoding='utf-8', newline='') as f:
            w = csv.writer(f)
            w.writerow(['split', 'row', 'formula', 'target_GPa', 'actual_log', 'predicted_GPa'])
            for p in common:
                w.writerow(['test', p['row'], p['formula'], repr(p['target']),
                            repr(p['actual']), repr(p['mat2vec'])])
        with (stage / 'hw3_missing.csv').open('w', encoding='utf-8', newline='') as f:
            w = csv.writer(f)
            w.writerow(['split', 'row', 'formula', 'reason'])
            for m in missing:
                w.writerow([m['split'], m['row'], m['formula'], m['reason']])

        # workflow：真实环境、输入/代码/输出 SHA、时长、失败与人工修改
        inputs = []
        for rel in INPUT_FILES:
            p = CORE / rel[len('core/'):] if rel.startswith('core/') else HERE / rel
            inputs.append({'path': f'code_v5/{rel}',
                           'bytes': p.stat().st_size, 'sha256': sha(p)})
        internal_author = (CORE / 'data' / 'author').resolve()
        for q in sorted(author_root.rglob('*')):
            if q.is_file():
                rel = q.relative_to(author_root).as_posix()
                entry = {'bytes': q.stat().st_size, 'sha256': sha(q)}
                if author_root == internal_author:
                    entry['path'] = f'code_v5/core/data/author/{rel}'
                else:
                    entry['path'] = f'author-root/{rel}'
                    entry['external'] = True
                inputs.append(entry)
        codes = []
        for rel in ['run_v5.py', 'check_v5.py', 'graph_entry.py',
                    'core/lec11_core.py', 'core/hw3_core.py']:
            q = HERE / rel
            if q.is_file():
                codes.append({'path': f'code_v5/{rel}', 'bytes': q.stat().st_size, 'sha256': sha(q)})
        outs = []
        for name in DATA_FILES:
            q = stage / name
            outs.append({'name': name, 'bytes': q.stat().st_size, 'sha256': sha(q)})
        wf = {
            'schema': 'lec11-run/1.1', 'lecture': 11, 'task': 'core4+hw3_offline_log',
            'entry': 'run_v5.py', 'entry_version': '1.2.0',
            'python': sys.version.split()[0], 'numpy': np.__version__,
            'platform': sys.platform, 'cpu_only': True, 'torch_used': False,
            'network_used': False,
            'started_at_local': time.strftime('%Y-%m-%dT%H:%M:%S%z', time.localtime(started)),
            'finished_at_local': time.strftime('%Y-%m-%dT%H:%M:%S%z', time.localtime(time.time())),
            'elapsed_s': round(time.time() - started, 6),
            'hw3_cpu_s': round(report['cpu_seconds'], 6),
            'inputs': inputs, 'code': codes, 'outputs': outs,
            'counts': {'train_curve_rows': len(tr['rows']), 'gnn_edges': core['gnn']['n_edges'],
                       'hw3_test_aligned': report['coverage']['test_aligned'],
                       'data_files': len(DATA_FILES)},
            'acceptance': 'pending_independent_review',
            'manual_changes': ['日志按唯一 formula 映射回原始 0 基行号（行号硬配只对 339）',
                               '自动微分改为完整 9 参数图并修正 sub/neg',
                               'HW3 主均值改用 drop_unary 后 3390 训练对象',
                               '日志集合必须等于过滤后集合；缺多元素记录即 exit 2',
                               '图默认边由 lattice/cutoff/frac 真实枚举；显式原/新整数边索引',
                               '参数 Wm/Ws/u/b/readout/offset 严格数值/有限/形状校验'],
        }
        write_json(stage / 'workflow.json', wf)
        # 自检：数据文件集合与 workflow 记录精确一致
        names = sorted(x.name for x in stage.iterdir())
        if names != sorted(DATA_FILES + ['workflow.json']):
            raise RuntimeError(f'输出集合不符：{names}')
    except hw3_core.DataError as exc:
        shutil.rmtree(stage, ignore_errors=True)
        die(2, f'输入数据损坏（目标未生成）：{exc}')
    except SystemExit:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    except Exception as exc:  # noqa: BLE001
        shutil.rmtree(stage, ignore_errors=True)
        die(3, f'执行或写盘失败（目标未生成）：{type(exc).__name__}: {exc}')

    publish(stage, target)
    _out(f'[run_v5] 完成：{target.name}  files={len(list(target.iterdir()))}  '
         f'elapsed={time.time() - started:.2f}s')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
