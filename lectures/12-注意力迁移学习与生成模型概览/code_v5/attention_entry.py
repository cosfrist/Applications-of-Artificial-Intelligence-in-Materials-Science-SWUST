# -*- coding: utf-8 -*-
"""第 12 讲可选注意力 JSON 入口：只读显式输入，不写核心数据。

用法：
    python code_v5/attention_entry.py --spec code_v5/core/data/attention_spec.json
    python code_v5/attention_entry.py --spec 输入/my.json --out 输出/attn01
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from core import lec12_core as core  # noqa: E402

MAX_BYTES = 1024 * 1024


class ArgError(ValueError):
    pass


def _say(text):
    text = str(text)
    enc = getattr(sys.stdout, 'encoding', None) or 'utf-8'
    try:
        text.encode(enc)
    except (UnicodeEncodeError, LookupError):
        text = text.encode(enc, 'replace').decode(enc, 'replace')
    print(text)


def _sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _check_out(target, spec_path):
    """目标不得落在源码树或本次输入所在目录内。"""
    if target.exists():
        raise ArgError(f'目标已存在，拒绝覆盖：{target.name}')
    roots = [HERE.resolve(), Path(spec_path).resolve().parent]
    for root in roots:
        for a, b in ((target, root), (root, target)):
            try:
                a.relative_to(b)
            except ValueError:
                continue
            raise ArgError(f'目标与受保护目录重叠：{root.name}')


def load_spec(path):
    p = Path(path)
    if not p.is_file():
        raise ArgError(f'输入文件不存在：{p.name}')
    if p.stat().st_size > MAX_BYTES:
        raise ArgError(f'输入超过 1 MiB 上限：{p.stat().st_size} B')
    try:
        raw = json.loads(p.read_text(encoding='utf-8'))
    except UnicodeDecodeError as exc:
        raise ArgError('输入不是 UTF-8 文本') from exc
    except json.JSONDecodeError as exc:
        raise ArgError(f'JSON 解析失败：第 {exc.lineno} 行 {exc.msg}') from exc
    if not isinstance(raw, dict):
        raise ArgError('顶层必须是对象')
    for k in ('X', 'WQ', 'WK', 'WV'):
        if k not in raw:
            raise ArgError(f'缺字段 {k}')
    if 'temperature' not in raw:
        raw['temperature'] = 1.0
    mask = raw.get('mask')
    if mask is not None:
        if not isinstance(mask, list) or not all(isinstance(r, list) for r in mask):
            raise ArgError('mask 必须是二维数组')
        for r in mask:
            for v in r:
                if not isinstance(v, bool):
                    raise ArgError('mask 元素必须是 true/false（不接受 0/1）')
    return raw


def run(spec_path, out_dir):
    target = Path(out_dir).expanduser().resolve() if out_dir else None
    if target is not None:
        _check_out(target, spec_path)
    spec = load_spec(spec_path)
    X = spec['X']
    n = len(X)
    if n > core.MAX_LEN:
        raise core.DataError(f'序列长度 {n} 超过教学上限 {core.MAX_LEN}')
    WQ, WK, WV = spec['WQ'], spec['WK'], spec['WV']
    if len(WQ[0]) > core.MAX_DIM or len(WK[0]) > core.MAX_DIM or len(WV[0]) > core.MAX_DIM:
        raise core.DataError(f'维度超过教学上限 {core.MAX_DIM}')
    raw_t = spec['temperature']
    if isinstance(raw_t, bool) or not isinstance(raw_t, (int, float)):
        raise core.DataError('temperature 必须是数值（不接受布尔或字符串）')
    T = float(raw_t)
    if not core.math.isfinite(T) or T <= 0:
        raise core.DataError('temperature 必须是有限正数')
    base = core.attention_forward(X, WQ, WK, WV, temperature=T)
    report = {
        'schema': 'lec12-attention/1',
        'spec': {'name': spec.get('name', 'custom'), 'n': n,
                 'dk': base['dk'], 'dv': base['dv'], 'temperature': T},
        'Q': [[float(x) for x in row] for row in base['Q']],
        'K': [[float(x) for x in row] for row in base['K']],
        'V': [[float(x) for x in row] for row in base['V']],
        'S': [[float(x) for x in row] for row in base['S']],
        'A': [[float(x) for x in row] for row in base['A']],
        'O': [[float(x) for x in row] for row in base['O']],
        'row_sums': [float(x) for x in base['A'].sum(axis=1)],
    }
    if spec.get('mask') is not None:
        m = core.attention_forward(X, WQ, WK, WV, mask=spec['mask'], temperature=T)
        report['masked'] = {'A': [[float(x) for x in row] for row in m['A']],
                            'O': [[float(x) for x in row] for row in m['O']],
                            'row_sums': [float(x) for x in m['A'].sum(axis=1)]}
    if spec.get('stability_scores') is not None:
        sc = spec['stability_scores']
        if not isinstance(sc, list) or not sc:
            raise core.DataError('stability_scores 必须是数值数组')
        for i, v in enumerate(sc):
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise core.DataError(f'stability_scores[{i}] 必须是数值')
            if not core.math.isfinite(float(v)):
                raise core.DataError(f'stability_scores[{i}] 必须是有限数')
        pr = core.softmax_rows(__import__('numpy').array([sc], dtype=float))
        report['stable'] = {'scores': spec['stability_scores'],
                            'probs': [float(x) for x in pr[0]]}

    if target is None:
        _say(json.dumps(report, ensure_ascii=False, indent=1)[:2000])
        _say(f"[attention_entry] n={n} dk={base['dk']} edges=— 行和="
             f"{[round(x, 6) for x in report['row_sums']]}")
        return 0
    parent = target.parent
    parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f'.{target.name}.stage-', dir=str(parent)))
    try:
        (stage / 'attention_run.json').write_text(
            json.dumps(report, ensure_ascii=False, indent=1), encoding='utf-8')
        for _ in range(6):
            try:
                os.rename(stage, target)
                break
            except OSError as exc:
                if getattr(exc, 'winerror', None) in (5, 32, 33):
                    continue
                raise
        else:
            raise OSError('目标目录未能原子重命名')
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    _say(f'[attention_entry] 写出 {target.name}/attention_run.json；n={n} dk={base["dk"]}；'
         f'spec_sha={_sha(spec_path)[:8]}')
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(add_help=True)
    ap.add_argument('--spec', required=True)
    ap.add_argument('--out', default=None)
    args = ap.parse_args(argv)
    try:
        return run(args.spec, args.out)
    except ArgError as exc:
        _say(f'[attention_entry] 参数错误：{exc}')
        return 2
    except core.DataError as exc:
        _say(f'[attention_entry] 输入错误：{exc}')
        return 2
    except (TypeError, ValueError, KeyError, IndexError, AttributeError) as exc:
        _say(f'[attention_entry] 输入结构错误：{type(exc).__name__}: {exc}')
        return 2
    except OSError as exc:
        _say(f'[attention_entry] 写盘失败：{exc}')
        return 3
    except Exception as exc:  # noqa: BLE001
        _say(f'[attention_entry] 执行失败：{type(exc).__name__}: {exc}')
        return 3


if __name__ == '__main__':
    raise SystemExit(main())
