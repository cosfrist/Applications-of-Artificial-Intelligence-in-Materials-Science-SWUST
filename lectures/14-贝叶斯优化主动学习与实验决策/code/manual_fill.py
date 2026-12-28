# -*- coding: utf-8 -*-
"""人工回填 CSV 校验：合法样例通过；错误样例逐行给出可读原因。

只有 validated available 行可进入训练；pending/failed 不得带 y。
"""
from __future__ import annotations

import argparse
import datetime
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'core'))

import lec14_core as core     # noqa: E402
import lec14_data as data_io  # noqa: E402

PROTO = HERE / 'protocol.json'
DATA = HERE / 'data'
META = HERE / 'meta.json'
FIELDS = ['request_id', 'candidate_id', 'measurement_id', 'status',
          'request_tick', 'available_tick', 'value', 'unit', 'cost',
          'source', 'operator_verified', 'note']
UNIT = '无量纲代理'


def validate(rows, candidates):
    by_id = {c['id']: c for c in candidates}
    errors = []
    seen_req, seen_meas = set(), set()
    out = []
    for i, r in enumerate(rows, 2):
        miss = [k for k in FIELDS if k not in r]
        if miss:
            errors.append({'row': i, 'field': ','.join(miss), 'message': '缺列'})
            continue
        rid, cid, mid = r['request_id'].strip(), r['candidate_id'].strip(), r['measurement_id'].strip()
        if not rid:
            errors.append({'row': i, 'field': 'request_id', 'message': '为空'})
        elif rid in seen_req:
            errors.append({'row': i, 'field': 'request_id', 'message': '重复'})
        else:
            seen_req.add(rid)
        if not mid:
            errors.append({'row': i, 'field': 'measurement_id', 'message': '为空'})
        elif mid in seen_meas:
            errors.append({'row': i, 'field': 'measurement_id', 'message': '重复 measurement_id'})
        else:
            seen_meas.add(mid)
        if cid not in by_id:
            errors.append({'row': i, 'field': 'candidate_id', 'message': f'未知候选 {cid!r}'})
        elif not by_id[cid]['feasible']:
            errors.append({'row': i, 'field': 'candidate_id', 'message': f'{cid} 不在可行域'})
        status = r['status'].strip()
        if status not in ('pending', 'available', 'failed'):
            errors.append({'row': i, 'field': 'status', 'message': f'非法状态 {status!r}'})
        try:
            rt = int(r['request_tick'])
            at = int(r['available_tick'])
            if rt < 0 or at < 0:
                raise ValueError
        except (TypeError, ValueError):
            errors.append({'row': i, 'field': 'request_tick/available_tick', 'message': '必须是非负整数'})
            rt = at = None
        if rt is not None and at is not None and rt > at:
            errors.append({'row': i, 'field': 'request_tick', 'message': '请求时间晚于可用时间'})
        try:
            cost = float(r['cost'])
            if cost != 1.0:
                raise ValueError
        except (TypeError, ValueError):
            errors.append({'row': i, 'field': 'cost', 'message': '必须为 1 教学成本单位'})
        val = r['value'].strip()
        unit = r['unit'].strip()
        if status == 'available':
            if val == '':
                errors.append({'row': i, 'field': 'value', 'message': 'available 必须有值'})
            else:
                try:
                    v = float(val)
                    if not math.isfinite(v):
                        raise ValueError
                except (TypeError, ValueError):
                    errors.append({'row': i, 'field': 'value', 'message': f'非有限/非数值 {val!r}'})
            if unit != UNIT:
                errors.append({'row': i, 'field': 'unit', 'message': f'单位必须是 {UNIT}'})
        else:
            if val != '':
                errors.append({'row': i, 'field': 'value', 'message': f'{status} 不得带 y'})
            if unit != '':
                errors.append({'row': i, 'field': 'unit', 'message': f'{status} 不得带单位'})
        if status == 'failed' and not r['note'].strip():
            errors.append({'row': i, 'field': 'note', 'message': 'failed 必须保留原因'})
        if r['operator_verified'].strip() != 'yes':
            errors.append({'row': i, 'field': 'operator_verified', 'message': '未通过人工核验'})
        out.append({'_row': i, 'request_id': rid, 'candidate_id': cid, 'measurement_id': mid,
                    'status': status, 'request_tick': rt, 'available_tick': at,
                    'value': val, 'unit': unit, 'cost': 1,
                    'source': r['source'].strip(), 'operator_verified': 'yes',
                    'note': r['note'].strip()})
    err_rows = {e['row'] for e in errors}
    trainable = [r for r in out if r['status'] == 'available' and r['_row'] not in err_rows]
    clean = [{k: v for k, v in r.items() if k != '_row'} for r in out]
    return {'rows': clean, 'errors': errors, 'valid': not errors,
            'partial': bool(errors) and bool(trainable),
            'n_rows': len(rows), 'n_errors': len(errors),
            'valid_rows': [{'row': r['_row'], 'measurement_id': r['measurement_id'],
                            'candidate_id': r['candidate_id']} for r in trainable],
            'trainable_ids': [r['candidate_id'] for r in trainable]}


def main(argv=None):
    ap = argparse.ArgumentParser(add_help=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--input', required=True)
    ap.add_argument('--protocol', default=str(PROTO))
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    started = datetime.datetime.now().astimezone().isoformat()
    p = core.load_protocol(Path(args.protocol))
    d = data_io.load_all(DATA, p)
    rows = data_io.load_manual(Path(args.input), FIELDS)
    res = validate(rows, d['candidates'])
    res['input'] = str(Path(args.input).resolve())
    res['input_sha256'] = core.sha256(Path(args.input))
    res['note'] = '流程演示，不是新实验验证；只有 validated available 才训练'
    target = core.require_new_dir(Path(args.out), [HERE, DATA, Path(args.protocol).resolve(), META])

    def build(stage):
        stage = Path(stage)
        core.write_json(stage / 'manual_fill_validation.json', res)
        keep = {v['measurement_id'] for v in res['valid_rows']}
        core.write_csv(stage / 'manual_fill_validated.csv',
                       [r for r in res['rows'] if r['measurement_id'] in keep
                        and r['status'] == 'available'], FIELDS)
        wf = {'command': ' '.join([Path(sys.executable).name, str(sys.argv[0]),
                                   '--out', str(args.out), '--input', str(args.input)]),
              'cwd': str(HERE), 'started': started,
              'elapsed_s': time.perf_counter() - t0,
              'protocol': {'path': str(Path(args.protocol).resolve()),
                           'sha256': core.sha256(Path(args.protocol).resolve())},
              'inputs': [{'path': str(Path(args.input).resolve()),
                          'sha256': core.sha256(Path(args.input))}],
              'code': [{'path': str(HERE / 'manual_fill.py'),
                        'sha256': core.sha256(HERE / 'manual_fill.py')},
                       {'path': str(HERE / 'core' / 'lec14_data.py'),
                        'sha256': core.sha256(HERE / 'core' / 'lec14_data.py')}],
              'outputs': [{'name': q.name, 'bytes': q.stat().st_size,
                           'sha256': core.sha256(q)}
                          for q in sorted(stage.iterdir()) if q.is_file()],
              'failures': ([{'kind': 'invalid_rows', 'n_errors': res['n_errors'],
                             'partial': res['partial']}] if res['errors'] else []),
              'manual_changes': []}
        core.write_json(stage / 'workflow.json', wf)

    core.publish_dir(target, build)
    print(f'published {target}; valid={res["valid"]} rows={res["n_rows"]} '
          f'errors={res["n_errors"]} trainable={len(res["trainable_ids"])}')
    for e in res['errors']:
        print(f'  row {e["row"]} {e["field"]}: {e["message"]}')
    return 0 if res['valid'] else 1


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except core.DataError as exc:
        core.safe_print(f'数据或协议错误：{exc}', file=sys.stderr)
        raise SystemExit(2)
    except OSError as exc:
        core.safe_print(f'写盘失败：{exc}', file=sys.stderr)
        raise SystemExit(3)
