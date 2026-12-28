# -*- coding: utf-8 -*-
"""第 11 讲图入口：读取显式图/模型 JSON，真实生成边并跑同一 forward。

用法（普通 python，CPU 离线，无 torch）：
    python code_v5/graph_entry.py --spec code_v5/core/data/gnn_spec.json --out "图运行/01"
    python code_v5/graph_entry.py --spec code_v5/core/data/gnn_spec.json --perm 1,0

约定：
  · 边由 lattice / cutoff / 节点 frac 真实枚举，不接受手写边表；
  · --out 必须是未存在的新目录；成功才发布；
  · 输出含解析后的 spec、几何一致检查、原/新整数边索引张量与前向结果；
  · 退出码 0 成功 / 2 参数或输入错误 / 3 写盘失败；错误信息可读、不 traceback。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from core import lec11_core as core  # noqa: E402


class ArgError(Exception):
    pass


def _say(text):
    try:
        sys.stdout.write(text + '\n')
        sys.stdout.flush()
    except UnicodeEncodeError:
        enc = getattr(sys.stdout, 'encoding', None) or 'utf-8'
        sys.stdout.write(text.encode(enc, 'replace').decode(enc, 'replace') + '\n')
        sys.stdout.flush()


def _parse_perm(text, n):
    if text is None:
        return None
    try:
        parts = [int(x) for x in text.split(',') if x.strip() != '']
    except ValueError as exc:
        raise ArgError('--perm 必须是逗号分隔的整数，如 1,0') from exc
    if len(parts) != n:
        raise ArgError(f'--perm 长度必须等于节点数 {n}')
    return parts


def _check_out(target, spec_path):
    """目标不得落在源码/既有输出树或本次输入文件所在目录内。"""
    if target.exists():
        raise ArgError(f'目标已存在，拒绝覆盖：{target.name}')
    roots = [HERE.resolve(), Path(spec_path).resolve().parent]
    for root in roots:
        try:
            target.relative_to(root)
        except ValueError:
            pass
        else:
            raise ArgError(f'目标不能写在受保护目录内：{root.name}')
        try:
            root.relative_to(target)
        except ValueError:
            pass
        else:
            raise ArgError(f'目标不能包含受保护目录：{root.name}')


def _equiv_by_id(base, ren):
    """每个节点必须两个分量都相等；不是只看最后一维。"""
    return {k: all(abs(base['h1'][k][j] - ren['h1'][k][j]) <= 1e-12 for j in (0, 1))
            for k in base['h1']}


def run(spec_path, out_dir, perm_text):
    target = Path(out_dir).expanduser().resolve() if out_dir is not None else None
    if target is not None:
        _check_out(target, spec_path)
    spec = core.load_spec_file(spec_path)
    base = core.graph_forward(spec)
    report = {'entry': 'graph_entry.py', 'spec_file': {'name': Path(spec_path).name,
                                                       'sha256': hashlib.sha256(Path(spec_path).read_bytes()).hexdigest()},
              'spec': spec, 'base': base,
              'geometry': {'lattice': spec['lattice'], 'cutoff': spec['cutoff'],
                           'n_edges': len(spec['edges'])}}
    perm = _parse_perm(perm_text, len(spec['nodes']))
    if perm is not None:
        ren_spec, index_map = core.permute_spec(spec, perm)
        ren = core.graph_forward(ren_spec)
        report['perm'] = perm
        report['renumber'] = ren
        report['index_tensors'] = {'old': {'edge_index': index_map['old_edge_index'],
                                           'shift': index_map['shift'],
                                           'distance': index_map['distance']},
                                   'new': {'edge_index': index_map['new_edge_index'],
                                           'shift': index_map['shift'],
                                           'distance': index_map['distance']},
                                   'perm_old_to_new': index_map['perm_old_to_new'],
                                   'inverse_new_to_old': index_map['inverse_new_to_old']}
        report['equiv_by_id'] = _equiv_by_id(base, ren)
    if target is None:
        _say(json.dumps(report, ensure_ascii=False, indent=1)[:2000])
        _say(f"[graph_entry] edges={len(spec['edges'])} scalar={base['scalar']!r}")
        return 0
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        stage = Path(tempfile.mkdtemp(prefix=f'.{target.name}.stage-', dir=str(target.parent)))
    except OSError as exc:
        raise OSError(f'无法建暂存目录：{exc}') from exc
    try:
        (stage / 'graph_run.json').write_text(json.dumps(report, ensure_ascii=False, indent=1),
                                              encoding='utf-8')
        os.rename(stage, target)
    finally:
        if stage.exists():
            shutil.rmtree(stage, ignore_errors=True)
    _say(f"[graph_entry] 完成：{target.name}  edges={len(spec['edges'])}  "
         f"scalar={base['scalar']!r}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description='第 11 讲图入口（显式 JSON + 几何生成边）')
    ap.add_argument('--spec', default=str(core.SPEC_PATH))
    ap.add_argument('--out', default=None, help='未存在的新目录；省略则打印摘要')
    ap.add_argument('--perm', default=None, help='旧行→新行的整数双射，如 1,0')
    args = ap.parse_args(argv)
    try:
        return run(args.spec, args.out, args.perm)
    except core.GraphError as exc:
        _say(f'[graph_entry] 输入错误：{exc}')
        return 2
    except ArgError as exc:
        _say(f'[graph_entry] 参数错误：{exc}')
        return 2
    except (TypeError, KeyError, AttributeError, IndexError, ValueError) as exc:
        _say(f'[graph_entry] 输入结构错误：{type(exc).__name__}: {exc}')
        return 2
    except OSError as exc:
        _say(f'[graph_entry] 写盘失败：{exc}')
        return 3
    except Exception as exc:  # noqa: BLE001
        _say(f'[graph_entry] 执行失败：{type(exc).__name__}: {exc}')
        return 3


if __name__ == '__main__':
    raise SystemExit(main())
