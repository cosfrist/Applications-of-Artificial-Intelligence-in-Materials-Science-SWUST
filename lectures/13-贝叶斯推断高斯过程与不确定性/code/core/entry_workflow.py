# -*- coding: utf-8 -*-
"""update/sensitivity 共用的最小 workflow 记录与发布辅助。"""
from __future__ import annotations

import datetime
import platform
import sys
from pathlib import Path

import numpy as np

import lec13_core as core


def make_workflow(entry, code_dir, proto_path, meta_path, data_dir, out_dir,
                  started, elapsed, command, output_files, extra=None):
    code_dir = Path(code_dir)
    meta = core.load_meta(meta_path)
    code_names = [entry, 'core/lec13_core.py', 'core/lec13_data.py', 'core/plot_svg.py',
                  'core/entry_workflow.py', 'protocol.json', 'meta.json']
    wf = {
        'entry': entry,
        'lecture': 13,
        'protocol_version': core.load_protocol(proto_path)['protocol_version'],
        'protocol': {'path': str(proto_path), 'sha256': core.sha256(proto_path)},
        'meta': {'path': str(meta_path), 'sha256': core.sha256(meta_path)},
        'task': {'path': meta['task_path_original'], 'sha256': meta['task_sha256'],
                 'bytes': meta['task_bytes'], 'packaged': bool(meta.get('task_book_packaged', False)),
                 'meta_path': 'code/meta.json', 'note': '发布前冻结元数据；运行不依赖外部任务书'},
        'code': [{'path': str(code_dir / c), 'sha256': core.sha256(code_dir / c)}
                 for c in code_names if (code_dir / c).exists()],
        'data': [{'path': str(data_dir / n), 'sha256': core.sha256(data_dir / n)}
                 for n in ('training_initial.csv', 'new_observation.csv', 'diagnostic_grid.csv')],
        'outputs': [{'name': p.name, 'bytes': p.stat().st_size, 'sha256': core.sha256(p)}
                    for p in sorted(Path(out_dir).iterdir()) if p.is_file()],
        'environment': {'python': platform.python_version(), 'numpy': np.__version__,
                        'platform': platform.platform(), 'dtype': 'float64'},
        'command': command,
        'cwd': str(Path.cwd()),
        'started_at': started,
        'finished_at': datetime.datetime.now().astimezone().isoformat(),
        'elapsed_seconds': float(elapsed),
        'failures': [], 'manual_modifications': [],
        'isolation': '私有暂存后一次发布；目标必须不存在'
    }
    if extra:
        wf.update(extra)
    return wf
