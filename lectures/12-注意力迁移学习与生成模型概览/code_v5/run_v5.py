# -*- coding: utf-8 -*-
"""第 12 讲唯一正式入口：真实运行 A—D 四组协议并原子发布。

用法（普通 python 即可，无需 -X utf8）：
    python code_v5/run_v5.py --out 学生运行/第12讲01
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import shutil
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CORE = HERE / 'core'
sys.path.insert(0, str(HERE))

from core import lec12_core as core  # noqa: E402

SPECS = {
    'attention': CORE / 'data' / 'attention_spec.json',
    'transfer': CORE / 'data' / 'transfer_spec.json',
    'generation': CORE / 'data' / 'generation_eval.json',
}
DATA_FILES = ['info_vae.json', 'attention.json', 'attention_tables.csv',
              'transfer_report.json', 'transfer_curves.csv', 'transfer_predictions.csv',
              'transfer_params.json', 'generation_eval.json', 'run_summary.json']
MAX_SPEC_BYTES = 1024 * 1024
DATA_FILE = CORE / 'data' / 'transfer_data.csv'


def _say(text):
    """GBK 控制台安全输出：不因 ŷ/Å/≤ 等字符抛 UnicodeEncodeError。"""
    text = str(text)
    enc = getattr(sys.stdout, 'encoding', None) or 'utf-8'
    try:
        text.encode(enc)
    except (UnicodeEncodeError, LookupError):
        text = text.encode(enc, 'replace').decode(enc, 'replace')
    print(text)


def die(code, msg):
    _say(f'[run_v5] {msg}')
    raise SystemExit(code)


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def load_spec(path):
    p = Path(path)
    if not p.is_file():
        die(2, f'输入文件不存在：{p.name}')
    if p.stat().st_size > MAX_SPEC_BYTES:
        die(2, f'输入文件超过 1 MiB：{p.name}')
    try:
        return json.loads(p.read_text(encoding='utf-8'))
    except UnicodeDecodeError:
        die(2, f'输入不是 UTF-8：{p.name}')
    except json.JSONDecodeError as exc:
        die(2, f'输入 JSON 解析失败：{p.name} 第 {exc.lineno} 行')


def check_target(target, inputs):
    """目标不得已存在，不得落在源码/数据/正式输出/输入文件目录内。"""
    if target.exists():
        die(2, f'目标已存在，拒绝覆盖：{target.name}')
    protected = [HERE, CORE / 'data']
    for p in inputs:
        q = Path(p).resolve()
        if q.is_file():
            protected.append(q.parent)
    for root in protected:
        root = root.resolve()
        try:
            target.relative_to(root)
        except ValueError:
            pass
        else:
            die(2, f'目标不能写在受保护目录内：{root.name}')
        try:
            root.relative_to(target)
        except ValueError:
            pass
        else:
            die(2, f'目标不能包含受保护目录：{root.name}')


def _write(path, text):
    path.write_text(text, encoding='utf-8', newline='')


def _jsonable(obj):
    """把非有限浮点转成明确字符串，保证输出是标准 JSON（无 Infinity/NaN）。"""
    if isinstance(obj, float):
        if math.isnan(obj):
            return 'not-a-number'
        if obj == math.inf:
            return '+inf'
        if obj == -math.inf:
            return '-inf'
        return obj
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    return obj


def _dump(path, obj):
    # allow_nan=False 是第二道闸：即便 sanitize 漏项也直接报错，绝不写非标准 JSON。
    _write(path, json.dumps(_jsonable(obj), ensure_ascii=False, indent=1, allow_nan=False))


def write_attention_tables(path, attn):
    rows = []
    for name, M in (('Q', attn['base']['Q']), ('K', attn['base']['K']),
                    ('V', attn['base']['V']), ('S', attn['base']['S']),
                    ('A', attn['base']['A']), ('O', attn['base']['O']),
                    ('A_mask', attn['masked']['A']), ('O_mask', attn['masked']['O']),
                    ('A_causal', attn['causal']['A'])):
        for i, row in enumerate(M):
            for j, val in enumerate(row):
                rows.append([name, i, j, repr(float(val))])
    with path.open('w', encoding='utf-8', newline='') as f:
        w = csv.writer(f)
        w.writerow(['matrix', 'row', 'col', 'value'])
        w.writerows(rows)


def write_curves(path, transfer):
    with path.open('w', encoding='utf-8', newline='') as f:
        w = csv.writer(f)
        w.writerow(['scheme', 'step', 'loss', 'train_mae', 'val_mae',
                    'grad_encoder_norm', 'grad_head_norm', 'frozen_maxdelta'])
        for r in transfer['curves']:
            w.writerow([r['scheme'], r['step'], repr(r['loss']), repr(r['train_mae']),
                        repr(r['val_mae']), repr(r['grad_encoder_norm']),
                        repr(r['grad_head_norm']), repr(r['frozen_maxdelta'])])


def write_predictions(path, transfer):
    with path.open('w', encoding='utf-8', newline='') as f:
        w = csv.writer(f)
        w.writerow(['scheme', 'split', 'id', 'target', 'pred'])
        for r in transfer['predictions']:
            w.writerow([r['scheme'], r['split'], r['id'], repr(r['target']), repr(r['pred'])])


def _cleanup_owned_stage(stage):
    """有界清理本调用 mkdtemp 的所有权目录；不接触竞争者或预存 stage。"""
    if stage is None:
        return
    for attempt in range(20):
        try:
            if not stage.exists():
                return
            shutil.rmtree(stage)
            return
        except OSError:
            if attempt < 19:
                time.sleep(0.25)
    _say(f'[run_v5] 警告：自建暂存清理失败，保留现场：{stage.name}')


def main(argv=None):
    ap = argparse.ArgumentParser(add_help=True)
    ap.add_argument('--out', required=True, help='未存在的新目录')
    ap.add_argument('--attention-spec', default=str(SPECS['attention']))
    ap.add_argument('--transfer-spec', default=str(SPECS['transfer']))
    ap.add_argument('--generation-spec', default=str(SPECS['generation']))
    args = ap.parse_args(argv)

    target = Path(args.out).expanduser().resolve()
    inputs = [Path(args.attention_spec), Path(args.transfer_spec), Path(args.generation_spec),
              DATA_FILE]
    check_target(target, inputs)

    a_spec = load_spec(args.attention_spec)
    t_spec = load_spec(args.transfer_spec)
    g_spec = load_spec(args.generation_spec)

    start = time.perf_counter()
    started = time.strftime('%Y-%m-%d %H:%M:%S')
    parent = target.parent
    try:
        parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        die(3, f'无法创建目标父目录：{exc}')
    stage = None
    try:
        stage = Path(tempfile.mkdtemp(prefix=f'.{target.name}.stage-', dir=str(parent)))
        res = core.run_all(a_spec, t_spec, g_spec)
        info, vae = res['info_vae']['info'], res['info_vae']['vae']
        attn, transfer, gen = res['attention'], res['transfer'], res['generation']

        _dump(stage / 'info_vae.json', res['info_vae'])
        _dump(stage / 'attention.json', attn)
        write_attention_tables(stage / 'attention_tables.csv', attn)
        _dump(stage / 'transfer_report.json', {
            'protocol': transfer['protocol'], 'metrics': transfer['metrics'],
            'main_scheme': transfer['main_scheme'], 'deltas': transfer['deltas'],
            'identity': transfer['identity'], 'costs': transfer['costs'],
            'data_binding': transfer['data_binding'], 'grad_check': transfer['grad_check'],
            'source_curves': transfer['source_curves'],
            'first_target_rows': transfer['first_target_rows'],
        })
        write_curves(stage / 'transfer_curves.csv', transfer)
        write_predictions(stage / 'transfer_predictions.csv', transfer)
        _dump(stage / 'transfer_params.json', {
            'initial': transfer['initial'], 'source_final': transfer['source_final'],
            'target_start': transfer['target_start'], 'selected': transfer['selected'],
            'last': transfer['last'], 'selected_scheme': transfer['selected_scheme'],
            'data_binding': transfer['data_binding'], 'protocol': transfer['protocol'],
        })
        _dump(stage / 'generation_eval.json', gen)
        elapsed = time.perf_counter() - start
        _dump(stage / 'run_summary.json', {
            'schema': 'lec12-run/1', 'dimensionless': True,
            'versions': {'python': platform.python_version(), 'numpy': __import__('numpy').__version__},
            'elapsed_s': elapsed,
            'counts': {'source': t_spec['n']['source'], 'target': t_spec['n']['target'],
                       'target_train': t_spec['n']['target_train'],
                       'target_val': t_spec['n']['target_val'],
                       'target_test': t_spec['n']['target_test'],
                       'schemes': len(t_spec['schemes'])},
            'timings': {'source_A_seconds': transfer['costs']['source_A_seconds'],
                        'source_B_seconds': transfer['costs']['source_B_seconds'],
                        'source_total_seconds': transfer['costs']['source_total_seconds'],
                        'per_scheme_seconds': transfer['costs']['per_scheme_seconds']},
            'headline': {'H_bit': info['H_bit'], 'CE_bit': info['CE_bit'],
                         'KL_pq_bit': info['KL_pq_bit'], 'vae_total': vae['total_sum'],
                         'main_scheme': transfer['main_scheme'],
                         'gen_validity': gen['validity']['value']},
            'not_run': ['torch', 'CrabNet 权重', 'polyBERT 权重', 'GAN/VAE/扩散训练'],
        })

        outputs = []
        for name in DATA_FILES:
            p = stage / name
            outputs.append({'path': name, 'bytes': p.stat().st_size, 'sha256': sha(p)})
        codes = []
        for rel in ['run_v5.py', 'check_v5.py', 'attention_entry.py', 'make_data.py',
                    'core/lec12_core.py']:
            p = HERE / rel
            if p.is_file():
                codes.append({'path': f'code_v5/{rel}', 'bytes': p.stat().st_size,
                              'sha256': sha(p)})
        ins = []
        for key, p in (('attention', Path(args.attention_spec)),
                       ('transfer', Path(args.transfer_spec)),
                       ('generation', Path(args.generation_spec)),
                       ('data', DATA_FILE)):
            p = p.resolve()
            try:
                rel = p.relative_to(HERE.parent).as_posix()
            except ValueError:
                rel = f'external/{p.name}'
            ins.append({'role': key, 'path': rel, 'bytes': p.stat().st_size, 'sha256': sha(p)})
        wf = {
            'schema': 'lec12-workflow/2', 'entry_version': '1.1.0',
            'started_at_local': started,
            'finished_at_local': time.strftime('%Y-%m-%d %H:%M:%S'),
            'elapsed_s': elapsed, 'exit_code': 0,
            'command': 'python code_v5/run_v5.py --out <new-dir>',
            'environment': {'python': platform.python_version(),
                            'numpy': __import__('numpy').__version__,
                            'platform': platform.platform()},
            'inputs': ins, 'code': codes, 'outputs': outputs,
            'counts': {'outputs': len(outputs), 'code': len(codes), 'inputs': len(ins)},
            'failures': [],
            'manual_changes': [
                '教学合成数据与标签公式按任务书冻结，不按结果调整',
                '五个神经方案 W2/b2 重置为共同初始头，只迁移 W1/b1',
                '目标选型只用 val MAE，test 在选择冻结后一次性评价',
                '数据只读 transfer_data.csv（220 行）并逐行校验，不在 run 内重新生成',
                '源预训练每步 0—800 记 loss；A/B 分别计时；freeze 只计 7 参数更新',
                'best 快照与 last 参数分开保存；25 参数全梯度做一次中心差分小诊断',
            ],
            'notes': ['无 torch / 无外部权重 / 无网络', '全部无量纲教学合成'],
        }
        _dump(stage / 'workflow.json', wf)

        for _ in range(6):
            try:
                os.rename(stage, target)
                stage = None  # 所有权已转移为正式目标，finally 不得再清理。
                break
            except OSError as exc:
                if getattr(exc, 'winerror', None) in (5, 32, 33):
                    time.sleep(0.4)
                    continue
                raise
        else:
            die(3, '发布失败：目标目录未能原子重命名')
    except SystemExit:
        raise
    except OSError as exc:
        die(3, f'执行或写盘失败：{exc}')
    except core.DataError as exc:
        die(2, f'数据或协议错误：{exc}')
    except (KeyError, TypeError, IndexError) as exc:
        die(2, f'输入结构错误：{type(exc).__name__}: {exc}')
    except Exception as exc:  # noqa: BLE001
        die(3, f'执行失败：{type(exc).__name__}: {exc}')
    finally:
        _cleanup_owned_stage(stage)

    _say(f'[run_v5] 完成：{len(DATA_FILES)} 个输出 + workflow.json')
    _say(f'[run_v5] H={info["H_bit"]!r} CE={info["CE_bit"]!r} KL={info["KL_pq_bit"]!r} '
         f'VAE总={vae["total_sum"]!r}')
    _say(f'[run_v5] 主方案={transfer["main_scheme"]}；生成有效={gen["validity"]["num"]}/'
         f'{gen["validity"]["den"]}；耗时 {elapsed:.2f} s')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
