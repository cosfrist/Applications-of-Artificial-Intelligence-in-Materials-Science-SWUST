#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 3 讲 离线快照审计（仅标准库，无网络、无 API、无凭据）。

用法（PowerShell / cmd / bash 均可，路径含空格时加引号）：
    python audit_snapshot.py --input "data/mp_be_snapshot.csv" --output "输出/run01"
    python audit_snapshot.py --input "data/mp_be_snapshot.csv" --output "输出/run01" --projection "data/nomad_eg_gap.csv"

约束：只读输入；输出目录不得等于输入目录、不得覆盖已有结果；失败不留半套结果。
"""

from __future__ import annotations

import argparse
import csv
import datetime as _dt
import hashlib
import json
import math
import shutil
import statistics
import sys
import tempfile
import time
from pathlib import Path

VERSION = '1.2.0'
REQUIRED = ['formula', 'band_gap', 'density', 'energy_above_hull', 'symmetry', 'spg_number', 'entry_id']
NUMERIC = ['band_gap', 'density', 'energy_above_hull', 'spg_number']
MISNAMED = 'energy_above_hull'
PROJECTION_COLS = ['formula', 'band_gap', 'density', 'entry_id']
KEY_COLS = ['formula', 'entry_id']


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _cleanup_partial(path: Path):
    """只删本次 mkdtemp 出来的临时目录；Windows 上失败多为句柄未释放，重试几次。"""
    for _ in range(12):
        shutil.rmtree(path, ignore_errors=True)
        if not path.exists():
            return
        time.sleep(0.2)


def die(msg: str, code: int = 2):
    print(f'[错误] {msg}', file=sys.stderr)
    raise SystemExit(code)


def load_rows(path: Path):
    if not path.exists():
        die(f'输入文件不存在：{path}')
    if not path.is_file():
        die(f'输入不是文件：{path}')
    if path.stat().st_size == 0:
        die(f'输入文件为空：{path}')
    with path.open('r', encoding='utf-8-sig', newline='') as fh:
        reader = csv.DictReader(fh)
        header = reader.fieldnames or []
        rows = [dict(r) for r in reader]
    if not header:
        die('CSV 没有表头，无法审计。')
    if not rows:
        die('CSV 只有表头、没有数据行。')
    missing = [c for c in REQUIRED if c not in header]
    if missing:
        die('缺少必需列：' + '、'.join(missing) +
            f'（本工具审计 7 列 NOMAD 快照；实际表头：{header}）')
    return header, rows


def parse_numeric(rows):
    for col in NUMERIC:
        for i, r in enumerate(rows, start=2):
            raw = (r.get(col) or '').strip()
            if raw == '':
                continue
            try:
                val = float(raw)
            except ValueError:
                die(f'第 {i} 行 {col} 不是数值：{raw!r}（请修正原文件，工具不替你改数）')
            if not math.isfinite(val):
                die(f'第 {i} 行 {col} 是 NaN/Inf：{raw!r}（请修正原文件）')


def key_checks(rows, header):
    empty = {c: 0 for c in KEY_COLS}
    empty_rows = []
    for i, r in enumerate(rows, start=2):
        for c in KEY_COLS:
            if not (r.get(c) or '').strip():
                empty[c] += 1
                empty_rows.append({'row': i, 'column': c})
    seen, identical, conflicts = {}, 0, []
    for r in rows:
        eid = (r.get('entry_id') or '').strip()
        if not eid:
            continue
        payload = tuple((r.get(c) or '').strip() for c in REQUIRED if c != 'entry_id')
        if eid in seen:
            if seen[eid] == payload:
                identical += 1
            else:
                conflicts.append(eid)
        else:
            seen[eid] = payload
    full = {}
    for r in rows:
        key = tuple((r.get(c) or '').strip() for c in header)
        full[key] = full.get(key, 0) + 1
    return {'empty_required': empty, 'empty_rows_sample': empty_rows[:5], 'rows': len(rows),
            'unique_entry_id': len(seen), 'id_identical_duplicate_rows': identical,
            'id_conflict_ids': sorted(set(conflicts)),
            'full_row_duplicate_rows': sum(v - 1 for v in full.values() if v > 1),
            'full_row_distinct': len(full)}


def projection_checks(main_rows, proj_path: Path, explicit: bool):
    if not proj_path.exists():
        if explicit:
            die(f'指定的投影文件不存在：{proj_path}')
        return {'checked': False, 'status': 'not_checked', 'reason': '未提供投影文件'}
    if proj_path.stat().st_size == 0:
        die(f'投影文件为空：{proj_path}')
    with proj_path.open('r', encoding='utf-8-sig', newline='') as fh:
        reader = csv.DictReader(fh)
        header = reader.fieldnames or []
        proj = [dict(r) for r in reader]
    missing = [c for c in PROJECTION_COLS if c not in header]
    if missing:
        die(f'投影文件缺少列：{missing}（应有 {PROJECTION_COLS}）')
    result = {'checked': True, 'projection_path': str(proj_path), 'projection_sha256': sha256(proj_path),
              'columns': header, 'rows': len(proj), 'main_rows': len(main_rows), 'status': 'ok'}
    if len(proj) != len(main_rows):
        result.update({'status': 'needs_review', 'reason': '行数与主表不一致'})
        return result
    mismatches = []
    for i, (a, b) in enumerate(zip(main_rows, proj), start=2):
        for c in PROJECTION_COLS:
            if (a.get(c) or '').strip() != (b.get(c) or '').strip():
                mismatches.append({'row': i, 'column': c, 'main': a.get(c), 'projection': b.get(c)})
                break
    result['rowwise_equal'] = not mismatches
    result['mismatch_count'] = len(mismatches)
    result['mismatch_sample'] = mismatches[:5]
    if mismatches:
        result['status'] = 'needs_review'
    return result


def numeric_summary(rows, col):
    vals, missing = [], 0
    for r in rows:
        raw = (r.get(col) or '').strip()
        if raw == '':
            missing += 1
            continue
        vals.append(float(raw))
    out = {'missing': missing, 'present': len(vals), 'finite': sum(1 for v in vals if math.isfinite(v))}
    if vals:
        out.update({'min': round(min(vals), 10), 'max': round(max(vals), 10),
                    'mean': round(sum(vals) / len(vals), 10)})
    return out


def formula_stats(rows):
    groups = {}
    for r in rows:
        groups.setdefault(r['formula'], []).append(float(r['band_gap']))
    table = []
    for formula in sorted(groups, key=lambda f: (-len(groups[f]), f)):
        vals = groups[formula]
        mean = sum(vals) / len(vals)
        sd0 = statistics.pstdev(vals) if len(vals) > 1 else 0.0
        table.append({'formula': formula, 'n': len(vals), 'gap_min': round(min(vals), 6),
                      'gap_max': round(max(vals), 6), 'gap_mean': round(mean, 6),
                      'gap_sd_ddof0': round(sd0, 6),
                      'n_zero_lt_1e_6': sum(1 for v in vals if v < 1e-6)})
    return table


def duplicate_projection(rows):
    counter = {}
    for r in rows:
        key = ((r.get('formula') or '').strip(), (r.get('band_gap') or '').strip())
        counter.setdefault(key, []).append((r.get('entry_id') or '').strip())
    groups = {k: v for k, v in counter.items() if len(v) > 1}
    return {'same_formula_and_gap_groups': len(groups),
            'extra_rows_beyond_first': sum(len(v) - 1 for v in groups.values()),
            'note': '仅两列投影相同；entry_id 不同，不能判为重复导入，默认保留全部行'}


def write_csv(path: Path, header, rows):
    with path.open('w', encoding='utf-8', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(header)
        for r in rows:
            w.writerow([r.get(c, '') for c in header])


def main(argv=None):
    ap = argparse.ArgumentParser(description='第 3 讲：NOMAD 快照离线审计（仅标准库）')
    ap.add_argument('--input', required=True, help='7 列快照 CSV（默认 data/mp_be_snapshot.csv）')
    ap.add_argument('--output', required=True, help='输出目录（不得等于输入目录，不得覆盖已有结果）')
    ap.add_argument('--projection', default=None, help='可选：4 列投影 CSV；显式给出但无效会失败')
    args = ap.parse_args(argv)

    src = Path(args.input).expanduser().resolve()
    out = Path(args.output).expanduser().resolve()
    proj_arg = args.projection
    proj_path = Path(proj_arg).expanduser().resolve() if proj_arg else src.with_name('nomad_eg_gap.csv')

    if out == src.parent:
        die('输出目录不能等于输入文件所在目录（会覆盖原始数据）。')
    if out.exists():
        if not out.is_dir():
            die(f'输出路径已存在且不是目录：{out}')
        # 已存在的目录（哪怕是空目录）不接管：本脚本只在最后一步用 rename 发布自己的临时目录，
        # 任何情况下都不删除非本次创建的目录。
        die(f'输出目录已存在，拒绝覆盖：{out}（换一个目录名，如 run02）')

    header, rows = load_rows(src)
    parse_numeric(rows)
    keys = key_checks(rows, header)
    proj = projection_checks(rows, proj_path, explicit=bool(proj_arg))

    status = 'ok'
    if keys['id_conflict_ids'] or any(keys['empty_required'].values()) or proj.get('status') == 'needs_review':
        status = 'needs_review'

    out.parent.mkdir(parents=True, exist_ok=True)
    partial = Path(tempfile.mkdtemp(prefix=out.name + '.partial-', dir=str(out.parent)))
    try:
        gaps = [float(r['band_gap']) for r in rows]
        formulas = formula_stats(rows)
        spg_counts = {}
        for r in rows:
            key = (r.get('spg_number') or '').strip() or 'unknown'
            spg_counts[key] = spg_counts.get(key, 0) + 1
        eah_present = [r[MISNAMED].strip() for r in rows if (r.get(MISNAMED) or '').strip() != '']
        spg_missing = sum(1 for r in rows if not (r.get('spg_number') or '').strip())

        audit = {
            'contract': 'lec3-audit-v1',
            'tool_version': VERSION,
            'generated_at': _dt.datetime.now().astimezone().isoformat(timespec='seconds'),
            'python': sys.version.split()[0],
            'input': {'path': str(src), 'sha256': sha256(src), 'bytes': src.stat().st_size,
                      'rows': len(rows), 'columns': len(header), 'header': header},
            'checks': {'header_has_required': True, 'duplicate_conflicts': len(keys['id_conflict_ids']),
                       'empty_required_total': sum(keys['empty_required'].values()), 'status': status},
            'keys': keys,
            'duplicates': {'id_identical': keys['id_identical_duplicate_rows'],
                           'id_conflicts': keys['id_conflict_ids'],
                           'full_row_duplicates': keys['full_row_duplicate_rows'],
                           'projection_two_columns': duplicate_projection(rows)},
            'projection': proj,
            'formulas': {'count': len(formulas), 'top': formulas[:6]},
            'columns': {c: numeric_summary(rows, c) if c in NUMERIC else
                        {'missing': sum(1 for r in rows if not (r.get(c) or '').strip())}
                        for c in header},
            'band_gap_bins': {'note': '教学分箱，不是物相标签或官方标准',
                              'lt_1e_6': sum(1 for g in gaps if g < 1e-6),
                              'le_1_5': sum(1 for g in gaps if 1e-6 <= g <= 1.5),
                              'le_3_2': sum(1 for g in gaps if 1.5 < g <= 3.2),
                              'gt_3_2': sum(1 for g in gaps if g > 3.2)},
            'space_groups': {'distinct_non_empty': len([k for k in spg_counts if k != 'unknown']),
                             'counts': spg_counts},
            'misnamed_column': {
                'column': MISNAMED,
                'mapped_from': 'results.properties.geometry_optimization.final_energy_difference',
                'issue': '末两步总能差（J），且在单位换算前被归零；不是每原子凸包能，原值不可恢复',
                'status': 'excluded_from_stability_and_convergence',
                'present_values': len(eah_present),
                'all_present_zero': all(float(v) == 0.0 for v in eah_present) if eah_present else None},
            'warnings': [
                'band_gap 与 density 已按 eV / g·cm-3 给出，本工具不做二次换算。',
                f'{MISNAMED} 为历史误名列：保留原值，但不得用于稳定性、收敛或模型特征。',
                '同一 entry_id 只代表同一条存档记录；ID 不同也不证明样本相互独立。',
                '两列投影相同不等于重复导入；默认保留全部行。'],
        }
        if keys['empty_required']['formula'] or keys['empty_required']['entry_id']:
            audit['warnings'].append('存在空 formula/entry_id：身份核验未通过，原行保留并标记待核。')
        if proj.get('checked') and proj.get('status') != 'ok':
            audit['warnings'].append('投影核对未通过：见 projection.status 与 mismatch_sample。')

        (partial / 'audit.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

        out_header = header + ['source', 'gap_unit', 'density_unit', 'method_field', 'structure_field', 'status']
        conflict_ids = set(keys['id_conflict_ids'])
        out_rows = []
        for r in rows:
            row = dict(r)
            st = 'keep; energy_above_hull=excluded_misnamed'
            if not (r.get('formula') or '').strip() or not (r.get('entry_id') or '').strip():
                st += '; needs_review=empty_required'
            if (r.get('entry_id') or '').strip() in conflict_ids:
                st += '; needs_review=id_conflict'
            row.update({'source': 'NOMAD', 'gap_unit': 'eV', 'density_unit': 'g/cm3',
                        'method_field': 'unknown', 'structure_field': 'unknown', 'status': st})
            out_rows.append(row)
        write_csv(partial / 'data_with_ids.csv', out_header, out_rows)

        f_header = ['formula', 'n', 'gap_min', 'gap_max', 'gap_mean', 'gap_sd_ddof0', 'n_zero_lt_1e_6', 'note']
        write_csv(partial / 'formula_audit.csv', f_header,
                  [dict(x, note='描述统计；不是聚合后的训练输入') for x in formulas])

        (partial / 'data_card.md').write_text(DATA_CARD.format(
            rows=len(rows), cols=len(header), formulas=len(formulas), ids=keys['unique_entry_id'],
            sha=audit['input']['sha256'], path=src.name,
            gap_min=min(gaps), gap_max=max(gaps),
            eah_present=len(eah_present), eah_missing=len(rows) - len(eah_present),
            spg=audit['space_groups']['distinct_non_empty'],
            spg_note=(f'另 {spg_missing} 条缺失' if spg_missing else '无缺失')), encoding='utf-8')

        (partial / 'clean_log.md').write_text(CLEAN_LOG, encoding='utf-8')

        outputs = ['audit.json', 'data_with_ids.csv', 'formula_audit.csv', 'data_card.md', 'clean_log.md']
        out_hashes = [{'name': n, 'bytes': (partial / n).stat().st_size,
                       'sha256': sha256(partial / n)} for n in outputs]

        cmd_args = ['python', str(Path(__file__).resolve()), '--input', str(src), '--output', str(out)]
        if proj_arg:
            cmd_args += ['--projection', str(proj_path)]
        quoted = ' '.join(f'"{a}"' if (' ' in a or '\\' in a) else a for a in cmd_args)

        (partial / 'run.md').write_text(RUN_MD.format(
            when=audit['generated_at'], py=audit['python'], script=Path(__file__).resolve(),
            cwd=Path.cwd(), src=src, out=out, status=status, quoted=quoted,
            proj=(f'`{proj_path}`' if proj.get('checked') else '未提供（not_checked）'),
            rows=len(rows), ids=keys['unique_entry_id'], formulas=len(formulas)), encoding='utf-8')

        (partial / 'workflow.json').write_text(json.dumps({
            'task': '读快照 → 数据卡 → 同式记录判别 → 决策日志',
            'acceptance': ['7 列齐全且数值有限', '379 行全部保留、原始 ID 不丢',
                           '误名列不作稳定性/收敛使用', '投影核对通过或明确 not_checked',
                           '决策日志 ≥3 条且可复核'],
            'input': {'path': str(src), 'sha256': audit['input']['sha256'], 'rows': len(rows)},
            'code': {'file': str(Path(__file__).resolve()), 'version': VERSION,
                     'sha256': sha256(Path(__file__).resolve())},
            'environment': {'python': audit['python'], 'packages': 'standard library only'},
            'invocation': {'argv': cmd_args, 'cwd': str(Path.cwd()),
                           'projection': str(proj_path) if proj.get('checked') else None},
            'results': {'status': status, 'unique_entry_id': keys['unique_entry_id'],
                        'formulas': len(formulas),
                        'projection_status': proj.get('status', 'not_checked'),
                        'band_gap_bins': audit['band_gap_bins']},
            'outputs': out_hashes,
            'split': '本讲未执行数据划分；划分在第 8 讲',
            'independent_check': '待学生填写：核对了哪个数字、用什么方法、结论是否一致',
            'failures': [],
            'modified_versions': [],
        }, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

        moved = False
        for _ in range(12):
            try:
                partial.rename(out)
                moved = True
                break
            except OSError:
                time.sleep(0.4)
        if not moved:
            if out.exists():
                raise RuntimeError(
                    f'输出目标在运行期间出现：{out}。目标保持原样，本次不删除、不覆盖；请换一个输出目录。')
            raise RuntimeError(f'临时目录无法改名到输出位置：{out}')
    except SystemExit:
        _cleanup_partial(partial)
        raise
    except Exception as exc:
        # 只清理本次创建、确定归己的临时目录；绝不按 out 路径删除任何东西。
        _cleanup_partial(partial)
        die(f'审计失败：{exc}', code=3)

    print(f'完成：{out}')
    print(f'  记录 {len(rows)} 行 / {len(header)} 列 / {len(formulas)} 个化学式 / {keys["unique_entry_id"]} 个 entry_id')
    print(f'  ID 冲突：{len(keys["id_conflict_ids"])}；空必填键：{sum(keys["empty_required"].values())}；状态 {status}')
    print(f'  投影核对：{proj.get("status", "not_checked")}')
    return 0


DATA_CARD = """# 数据卡（学生填写 + 工具已核字段）

> 这份骨架由 `audit_snapshot.py` 生成：已核事实来自原文件；带「待填」的地方由你补。

## 1 来源与版本
- 仓库：NOMAD（文件名中的 mp 为历史命名，不是 MP 官方记录）
- 文件：`{path}`｜SHA256：`{sha}`｜{rows} 行 × {cols} 列
- 下载/生成时间：待填｜查询条件：待填｜接口或页面版本：待填

## 2 一行是什么
- 一行 = 一个 NOMAD entry（entry_id 唯一：{ids} 个）
- 化学式：{formulas} 个 reduced formula｜空间群：{spg} 个有效取值（{spg_note}）
- 方法/泛函：**待填（本快照没有该字段，写“不可区分”而不是猜）**
- 结构：**待填（只有 symmetry / spg_number，粒度不足）**

## 3 字段与单位
| 字段 | 含义 | 单位 | 备注 |
|---|---|---|---|
| band_gap | 带隙 | eV（已换算，勿再除 1.602e-19） | 范围 {gap_min:.3f}—{gap_max:.3f} |
| density | 密度 | g/cm³（已换算，勿再除 1000） | — |
| energy_above_hull | **历史误名列** | 不可用 | 末两步总能差且被归零；{eah_present} 条有值、{eah_missing} 条缺失 |
| symmetry / spg_number | 空间群符号 / 编号 | — | 同群不等于同一结构 |
| entry_id | 条目 ID | — | 可回溯；ID 不同不等于独立 |

## 4 能回答 / 不能回答
- 能：这份快照的分布、缺失、重复与身份判别（可复算）
- 不能：跨库等价、稳定性、收敛质量、任何需要泛函/批次字段的结论

## 5 许可与引用
- 许可：**待填（CSV 无许可字段，须回源核对；未核不写“已授权”）**
- 引用：NOMAD 数据论文 + DOI + 查询日期（待填）
"""

CLEAN_LOG = """# 清洗决策日志（至少 3 条，学生填写）

> 每条六列。判据：先判身份（ID → 完整结构 → 条件），再决定保留 / 分组 / 聚合。
> 只写“看起来应该”不算；要写依据字段与影响行数。字段不足时写“待核”是合法结论。

| 决策 ID | 现象 | 依据（哪一列、什么值） | 处置（保留/分组/聚合/待核） | 影响（行数→组数） | 复核（断言或抽查） |
|---|---|---|---|---|---|
| D01 |  |  |  |  |  |
| D02 |  |  |  |  |  |
| D03 |  |  |  |  |  |

## 自查
- [ ] 每个数值都有单位
- [ ] 每个处置都有依据字段
- [ ] 原始 entry_id 仍在表里，raw 未被修改
- [ ] 没有把字段不足的记录强行平均
- [ ] 换一个人按日志能复现同样的结论
"""

RUN_MD = """# 运行记录

- 时间：{when}
- Python：{py}（仅标准库；无网络、无 API、无凭据）
- 脚本：`{script}`
- 工作目录：`{cwd}`
- 输入：`{src}`
- 投影：{proj}
- 输出：`{out}`
- 行数：{rows}｜entry_id：{ids}｜化学式：{formulas}
- 状态：{status}

## 实际执行的命令（可直接复制）
```powershell
{quoted}
```

## 人工修改与失败记录
- 若改过任何输入或输出，在此写明改了什么、为什么。
- 若第一次运行失败（缺列 / 坏数值 / 输出目录已存在 / 投影不符），把报错原文贴在这里，再写修复动作。
"""


if __name__ == '__main__':
    raise SystemExit(main())
