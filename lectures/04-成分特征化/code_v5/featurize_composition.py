#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 4 讲：成分特征化最小核心（仅标准库、离线、CPU）。

把受支持的化学式解析成原子分数，再算四个固定顺序的成分特征：

    mean_Z   原子序数的分数加权均值（无量纲）
    var_Z    原子序数的分数加权总体方差（无量纲²，除以 1 而不是 n-1）
    mean_EN  电负性（Pauling 近似值）的分数加权均值
    range_EN 电负性极差 = max - min（同一张元素表内）

用法（任意工作目录均可；路径含空格时加引号）：

    python featurize_composition.py --input data/examples.csv \
        --elements data/element_properties.csv --out outputs/demo_run

    python featurize_composition.py --input data/examples.csv \
        --elements data/element_properties.csv --out outputs/demo_run \
        --snapshot "…/第3讲 数据获取处理与剖析/code_v5/data/mp_be_snapshot.csv"

约束：
- 只读输入；输出目录**不得已存在**；失败不留半套；不删除任何非本次创建的目录。
- 严格解析：空式、未知元素、性质缺失、0/负/无穷计数、非法片段一律显式失败，绝不填 0。
- 小数按**十进制语法**读：`Al1.5O2.25`、`Al2.0O3.0` 都是合法比例，归一化后与 `Al2O3` 同值。
  英文句点**不作水合点**：`CuSO4.5H2O` 有歧义，本工具按十进制读成 Cu1S1O4.5H2O，不按五水合物解读；
  要表达水合物必须用 U+00B7 中点（`CuSO4·5H2O`）。
- `NaN` 不是数值 NaN：解析器先按元素符号读成 Na + N；本讲元素表未收录 Na，因此报“未知元素”。
- 计数在每次乘加、总和中都做有限性与正值检查；溢出（如超长数字串或重复累加）显式失败，
  不靠过滤掉该项来“绕过”。
- 保留原始 ID：同一成分的多条记录输出相同四列，但不合并、不丢弃。
"""

from __future__ import annotations

import argparse
import csv
import datetime as _dt
import hashlib
import json
import math
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path

VERSION = '1.3.0'
FEATURES = ['mean_Z', 'var_Z', 'mean_EN', 'range_EN']
FEATURE_UNITS = {
    'mean_Z': '无量纲（原子序数加权均值）',
    'var_Z': '无量纲²（原子序数加权总体方差，除以 1）',
    'mean_EN': 'Pauling 标度（元素表近似值）',
    'range_EN': 'Pauling 标度（同表 max−min）',
}
SYMBOL = re.compile(r'[A-Z][a-z]?')
NUMBER = re.compile(r'[0-9]+(?:\.[0-9]+)?')
HYDRATE = '·'


class FormulaError(ValueError):
    """化学式不受支持或非法。"""


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def die(msg: str, code: int = 2):
    print(f'[错误] {msg}', file=sys.stderr)
    raise SystemExit(code)


def _cleanup_partial(path: Path):
    """只删本次 mkdtemp 出来的临时目录；Windows 上句柄未释放时重试。"""
    for _ in range(12):
        shutil.rmtree(path, ignore_errors=True)
        if not path.exists():
            return
        time.sleep(0.2)


def _positive(text: str, where: str) -> float:
    v = float(text)
    if not math.isfinite(v):
        raise FormulaError(f'{where}必须是有限数：{text!r}')
    if v <= 0:
        raise FormulaError(f'{where}必须为正数：{text!r}')
    return v


def load_elements(path: Path) -> dict[str, tuple[float, float]]:
    if not path.exists():
        die(f'元素表不存在：{path}')
    with path.open('r', encoding='utf-8-sig', newline='') as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        die(f'元素表为空：{path}')
    need = {'element', 'Z', 'electronegativity_pauling'}
    missing = need - set(rows[0].keys())
    if missing:
        die(f'元素表缺列：{sorted(missing)}')
    table: dict[str, tuple[float, float]] = {}
    for i, r in enumerate(rows, 2):
        sym = (r.get('element') or '').strip()
        if not sym or not SYMBOL.fullmatch(sym):
            die(f'元素表第 {i} 行元素符号非法：{sym!r}')
        if sym in table:
            die(f'元素表重复元素：{sym}')
        z_raw = (r.get('Z') or '').strip()
        en_raw = (r.get('electronegativity_pauling') or '').strip()
        if z_raw == '' or en_raw == '':
            die(f'元素表第 {i} 行性质缺失：{sym}（不填 0、不做静默插补）')
        try:
            z = float(z_raw)
            en = float(en_raw)
        except ValueError:
            die(f'元素表第 {i} 行不是数值：{sym} Z={z_raw!r} EN={en_raw!r}')
        if not math.isfinite(z) or not math.isfinite(en) or z <= 0 or en <= 0:
            die(f'元素表第 {i} 行取值非法：{sym} Z={z} EN={en}')
        table[sym] = (z, en)
    return table


def _accumulate(counts: dict[str, float], sym: str, addend: float):
    """计数累加点：核本次 addend 本身有限且 >0，再核“加上去却被浮点吞掉”。"""
    if not math.isfinite(addend):
        raise FormulaError(f'{sym} 的本次计数在乘加后溢出为非有限数，拒绝继续')
    if addend <= 0:
        raise FormulaError(
            f'{sym} 的本次计数在乘加后下溢为 {addend!r}（超出双精度可表示范围），拒绝继续')
    before = counts.get(sym, 0.0)
    val = before + addend
    if not math.isfinite(val) or val <= 0:
        raise FormulaError(
            f'{sym} 的累计原子个数非法（{val!r}）：乘加后必须为有限正数')
    if before > 0 and addend > 0 and val == before:
        # 量级差超过双精度：加数被舍入掉。不能静默忽略同一元素的第二次出现。
        raise FormulaError(
            f'{sym} 的第二次计数 {addend!r} 加到 {before!r} 后被浮点精度完全吞掉；'
            '请改写为等价但可表示的配比，或降低量级差')
    counts[sym] = val


def _parse_body(body: str, mult: float, counts: dict[str, float],
                table: dict[str, tuple[float, float]]):
    i, n = 0, len(body)
    while i < n:
        ch = body[i]
        if ch == '(':
            j = body.find(')', i + 1)
            if j < 0:
                raise FormulaError('括号未闭合')
            inner = body[i + 1:j]
            if not inner:
                raise FormulaError('空括号')
            if '(' in inner or ')' in inner:
                raise FormulaError('不支持嵌套括号（本核心只解析一层括号）')
            k, p = 1.0, j + 1
            m = NUMBER.match(body, p)
            if m and m.group(0):
                k = _positive(m.group(0), '括号倍数')
                p = m.end()
            inner_mult = mult * k
            if not math.isfinite(inner_mult) or inner_mult <= 0:
                raise FormulaError('括号倍数与段乘数相乘后溢出，拒绝继续')
            _parse_body(inner, inner_mult, counts, table)
            i = p
            continue
        if ch == ')':
            raise FormulaError(f'多余的右括号（位置 {i + 1}）')
        m = SYMBOL.match(body, i)
        if not m:
            raise FormulaError(f'非法片段：{body[i:i + 8]!r}（位置 {i + 1}）')
        sym = m.group(0)
        if sym not in table:
            raise FormulaError(f'未知元素：{sym}（不在元素表中）')
        p = m.end()
        cnt = 1.0
        m2 = NUMBER.match(body, p)
        if m2 and m2.group(0):
            # 英文句点按十进制读；水合物必须显式用 U+00B7。不按数值大小猜化学意图。
            cnt = _positive(m2.group(0), f'{sym} 的计数')
            p = m2.end()
        addend = cnt * mult
        if not math.isfinite(addend):
            raise FormulaError(
                f'{sym} 的计数 {cnt!r} × 段乘数 {mult!r} 溢出为非有限数，拒绝继续')
        if addend <= 0:
            raise FormulaError(
                f'{sym} 的计数 {cnt!r} × 段乘数 {mult!r} 下溢为 0（超出双精度可表示范围），'
                '拒绝继续；不把这一项丢掉或填 0')
        _accumulate(counts, sym, addend)
        i = p


def parse_formula(text: str, table: dict[str, tuple[float, float]]) -> dict[str, float]:
    """严格解析化学式，返回 {元素: 原子个数}。不受支持就抛出 FormulaError。"""
    if not isinstance(text, str):
        raise FormulaError('化学式必须是字符串')
    s = text.strip()
    if not s:
        raise FormulaError('空化学式')
    if any(c in s for c in ' \t\r\n\u3000'):
        raise FormulaError('化学式内部含空白')
    for bad in ('[', ']', '{', '}'):
        if bad in s:
            raise FormulaError(f'不支持方括号/花括号：{bad}')
    for bad in ('+', '-', '^', '_', '*'):
        if bad in s:
            raise FormulaError(f'不支持电荷、变量或通配写法：{bad}')
    if s.startswith(HYDRATE) or s.endswith(HYDRATE) or HYDRATE * 2 in s:
        raise FormulaError('水合段为空')
    counts: dict[str, float] = {}
    for seg in s.split(HYDRATE):
        mult, body = 1.0, seg
        m = NUMBER.match(seg)
        if m and m.group(0):
            if m.end() == len(seg):
                raise FormulaError(f'片段只有数字：{seg!r}')
            mult = _positive(m.group(0), '水合段乘数')
            body = seg[m.end():]
        _parse_body(body, mult, counts, table)
    if not counts:
        raise FormulaError('化学式里没有可识别的元素')
    # 不做“过滤掉非法项”的兜底：溢出项必须让整条记录失败。
    for sym, v in counts.items():
        if not math.isfinite(v) or v <= 0:
            raise FormulaError(f'{sym} 的原子个数非法（{v!r}）：必须为有限正数')
    return counts


def composition_features(formula: str, table: dict[str, tuple[float, float]]):
    """返回 (原子分数 dict, 四特征 dict)。数值非有限即失败，绝不输出 nan。"""
    counts = parse_formula(formula, table)
    total = sum(counts.values())
    if not math.isfinite(total) or total <= 0:
        raise FormulaError(f'原子个数总和非法（{total!r}）：必须为有限正数')
    frac = {k: v / total for k, v in counts.items()}
    for k, v in counts.items():
        if v > 0 and (not math.isfinite(frac[k]) or frac[k] <= 0):
            raise FormulaError(
                f'{k} 的原子个数 {v!r} 相对总量 {total!r} 低于双精度可表示的最小分数，'
                '归一化后会变成 0；拒绝输出（否则均值忽略它、极差却包含它）')
    frac_sum = sum(frac.values())
    if not math.isfinite(frac_sum) or abs(frac_sum - 1.0) > 1e-9:
        raise FormulaError(f'原子分数之和不为 1（{frac_sum!r}）：归一化失败')
    mean_z = sum(x * table[k][0] for k, x in frac.items())
    var_z = sum(x * (table[k][0] - mean_z) ** 2 for k, x in frac.items())
    mean_en = sum(x * table[k][1] for k, x in frac.items())
    ens = [table[k][1] for k in frac]
    range_en = max(ens) - min(ens)
    feats = {'mean_Z': mean_z, 'var_Z': var_z,
             'mean_EN': mean_en, 'range_EN': range_en}
    for k, v in feats.items():
        if not math.isfinite(v):
            raise FormulaError(f'特征 {k} 不是有限数（{v!r}）：拒绝写出')
    if feats['var_Z'] < 0 or feats['range_EN'] < 0:
        raise FormulaError('方差或极差为负，数值异常，拒绝写出')
    # 单元素式的 var_Z 与 range_EN 都为 0，是合法边界，不当作错误
    return frac, feats


def write_csv(path: Path, header, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(header)
        for r in rows:
            w.writerow(r)


def _fmt(v: float) -> str:
    return f'{v:.6f}'


def load_input(path: Path):
    if not path.exists():
        die(f'输入文件不存在：{path}')
    if path.stat().st_size == 0:
        die(f'输入文件为空：{path}')
    with path.open('r', encoding='utf-8-sig', newline='') as fh:
        reader = csv.DictReader(fh)
        header = reader.fieldnames or []
        rows = list(reader)
    if 'id' not in header or 'formula' not in header:
        die(f'输入 CSV 需要 id 与 formula 两列，实际：{header}')
    if not rows:
        die('输入 CSV 只有表头、没有数据行')
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description='第 4 讲：成分特征化最小核心（仅标准库）')
    ap.add_argument('--input', required=True, help='CSV，至少含 id,formula 两列')
    ap.add_argument('--elements', default=None,
                    help='元素表 CSV（默认脚本目录下 data/element_properties.csv）')
    ap.add_argument('--out', required=True, help='输出目录（不得已存在）')
    ap.add_argument('--snapshot', default=None,
                    help='可选：379 行快照 CSV（含 entry_id,formula），生成 379×4 逐 ID 证据')
    args = ap.parse_args(argv)

    here = Path(__file__).resolve().parent
    src = Path(args.input).expanduser()
    if not src.is_absolute():
        src = (Path.cwd() / src) if (Path.cwd() / src).exists() else (here / src)
    src = src.resolve()
    elems = Path(args.elements).expanduser() if args.elements else here / 'data/element_properties.csv'
    if not elems.is_absolute():
        elems = (Path.cwd() / elems) if (Path.cwd() / elems).exists() else (here / elems)
    elems = elems.resolve()
    out = Path(args.out).expanduser().resolve()
    snap = None
    if args.snapshot:
        snap = Path(args.snapshot).expanduser()
        if not snap.is_absolute():
            snap = (Path.cwd() / snap) if (Path.cwd() / snap).exists() else (here / snap)
        snap = snap.resolve()

    if out == src.parent:
        die('输出目录不能等于输入文件所在目录（会覆盖原始数据）')
    if out.exists():
        die(f'输出目录已存在，拒绝覆盖：{out}（换一个目录名，如 run02）')

    table = load_elements(elems)
    rows = load_input(src)

    out.parent.mkdir(parents=True, exist_ok=True)
    partial = Path(tempfile.mkdtemp(prefix=out.name + '.partial-', dir=str(out.parent)))
    errors = []
    try:
        results = []
        feature_rows = []
        seen_ids = {}
        for idx, r in enumerate(rows, 2):
            rid = (r.get('id') or '').strip()
            formula = (r.get('formula') or '').strip()
            if not rid:
                raise FormulaError(f'输入第 {idx} 行 id 为空')
            seen_ids[rid] = seen_ids.get(rid, 0) + 1
            frac, feat = composition_features(formula, table)  # 失败即抛出
            results.append({'id': rid, 'formula': formula, 'frac': frac, 'feat': feat})
            feature_rows.append([rid, formula] + [_fmt(feat[k]) for k in FEATURES])

        write_csv(partial / 'features.csv', ['id', 'formula'] + FEATURES, feature_rows)

        # ---- 手算样例：Al2O3 ----
        frac, feat = composition_features('Al2O3', table)
        expected = {'mean_Z': 10.0, 'var_Z': 6.0, 'mean_EN': 2.708, 'range_EN': 1.83}
        for k, v in expected.items():
            if abs(feat[k] - v) > 1e-9:
                raise RuntimeError(f'Al2O3 自检失败：{k}={feat[k]}，期望 {v}')
        hand = HANDCHECK.format(
            x_al=frac['Al'], x_o=frac['O'],
            mean_z=feat['mean_Z'], var_z=feat['var_Z'],
            mean_en=feat['mean_EN'], range_en=feat['range_EN'])

        # ---- 379×4 逐 ID 证据（可选）----
        snapshot_info = None
        if snap is not None:
            snapshot_info = build_snapshot(snap, table, partial)

        (partial / 'column_definitions.md').write_text(
            COLUMNS.format(n=len(table)), encoding='utf-8')
        (partial / 'handcheck.md').write_text(hand, encoding='utf-8')

        outputs = ['features.csv', 'column_definitions.md', 'handcheck.md']
        if snapshot_info:
            outputs += ['snapshot_379x4.csv', 'snapshot_check.md']
        out_hashes = [{'name': n, 'bytes': (partial / n).stat().st_size,
                       'sha256': sha256(partial / n)} for n in outputs]

        cmd_args = ['python', str(Path(__file__).resolve()), '--input', str(src),
                    '--elements', str(elems), '--out', str(out)]
        if snap:
            cmd_args += ['--snapshot', str(snap)]
        quoted = ' '.join(f'"{a}"' if (' ' in a or '\\' in a) else a for a in cmd_args)

        (partial / 'run.md').write_text(RUN_MD.format(
            when=_dt.datetime.now().astimezone().isoformat(timespec='seconds'),
            py=sys.version.split()[0], script=Path(__file__).resolve(), cwd=Path.cwd(),
            src=src, elems=elems, out=out, n=len(results),
            snap=(snap if snap else '未提供'), quoted=quoted,
            src_sha=sha256(src), elems_sha=sha256(elems)), encoding='utf-8')

        snapshot_record = snapshot_info or {
            'provided': False,
            'note': '未提供 --snapshot；本目录不含 379×4 证据',
        }
        (partial / 'workflow.json').write_text(json.dumps({
            'task': '化学式 → 原子分数 → 四列成分特征（mean_Z, var_Z, mean_EN, range_EN）',
            'acceptance': [
                '受支持的化学式全部解析成功，未知元素/非法片段/空式显式失败',
                '四个特征列顺序固定：mean_Z, var_Z, mean_EN, range_EN',
                'Al2O3 = 10 / 6 / 2.708 / 1.83（总体方差，除以 1）',
                '同一成分的多条记录输出相同四列，但全部保留、不合并',
                '输出目录不得已存在；失败不留半套结果',
            ],
            'input': {'path': str(src), 'sha256': sha256(src), 'rows': len(results)},
            'elements': {'path': str(elems), 'sha256': sha256(elems), 'count': len(table)},
            'code': {'file': str(Path(__file__).resolve()), 'version': VERSION,
                     'sha256': sha256(Path(__file__).resolve())},
            'environment': {'python': sys.version.split()[0], 'packages': 'standard library only'},
            'invocation': {'argv': cmd_args, 'cwd': str(Path.cwd())},
            'results': {
                'rows': len(results),
                'duplicate_ids': sorted([k for k, v in seen_ids.items() if v > 1]),
                'features': FEATURES,
                'al2o3': {k: round(feat[k], 6) for k in FEATURES},
            },
            'outputs': out_hashes,
            'snapshot': snapshot_record,
            'independent_check': '待学生填写：核对了哪个数字、用什么方法、结论是否一致',
            'failures': errors,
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
                raise RuntimeError(f'输出目标在运行期间出现：{out}。目标保持原样，本次不删除、不覆盖；请换一个输出目录。')
            raise RuntimeError(f'临时目录无法改名到输出位置：{out}')
    except SystemExit:
        _cleanup_partial(partial)
        raise
    except Exception as exc:
        _cleanup_partial(partial)
        die(f'特征化失败：{exc}', code=3)

    print(f'完成：{out}')
    print(f'  {len(results)} 条记录 → 四列：{", ".join(FEATURES)}')
    print(f'  Al2O3 = {feat["mean_Z"]:.3f} / {feat["var_Z"]:.3f} / '
          f'{feat["mean_EN"]:.3f} / {feat["range_EN"]:.3f}')
    if snapshot_info:
        print(f'  快照：{snapshot_info["rows"]} 行 / {snapshot_info["unique_ids"]} 个 ID / '
              f'{snapshot_info["formulas"]} 个化学式')
    return 0


def build_snapshot(path: Path, table, partial: Path):
    """对 379 行快照逐 ID 计算四特征，供后续讲次核对（不替换后续数据）。"""
    if not path.exists():
        raise RuntimeError(f'快照文件不存在：{path}')
    with path.open('r', encoding='utf-8-sig', newline='') as fh:
        rows = list(csv.DictReader(fh))
    if 'entry_id' not in (rows[0].keys() if rows else []) or 'formula' not in (rows[0].keys() if rows else []):
        raise RuntimeError('快照需要 entry_id 与 formula 两列')
    out_rows = []
    by_formula = {}
    for r in rows:
        rid = (r.get('entry_id') or '').strip()
        formula = (r.get('formula') or '').strip()
        if not rid:
            raise RuntimeError('快照中存在空 entry_id')
        _, feat = composition_features(formula, table)
        out_rows.append([rid] + [_fmt(feat[k]) for k in FEATURES])
        by_formula.setdefault(formula, []).append(tuple(round(feat[k], 9) for k in FEATURES))
    write_csv(partial / 'snapshot_379x4.csv', ['entry_id'] + FEATURES, out_rows)

    inconsistent = [f for f, v in by_formula.items() if len(set(v)) > 1]
    if inconsistent:
        raise RuntimeError(f'同一化学式出现不同特征：{inconsistent[:3]}')
    stats = []
    for k in FEATURES:
        vals = [float(r[1 + FEATURES.index(k)]) for r in out_rows]
        stats.append((k, min(vals), max(vals)))
    (partial / 'snapshot_check.md').write_text(SNAPSHOT_MD.format(
        n=len(out_rows), ids=len({r[0] for r in out_rows}), formulas=len(by_formula),
        table='\n'.join(f'| {k} | {lo:.6f} | {hi:.6f} |' for k, lo, hi in stats)),
        encoding='utf-8')
    return {'provided': True, 'path': str(path), 'sha256': sha256(path),
            'rows': len(out_rows), 'unique_ids': len({r[0] for r in out_rows}),
            'formulas': len(by_formula), 'same_formula_same_features': True}


COLUMNS = """# 四列定义（固定顺序）

| 列 | 含义 | 单位 | 备注 |
|---|---|---|---|
| mean_Z | 原子序数的分数加权均值 | 无量纲 | Σ x_i·Z_i |
| var_Z | 原子序数的分数加权**总体**方差 | 无量纲² | Σ x_i·(Z_i−mean_Z)²，除以 1 而非 n−1 |
| mean_EN | 电负性的分数加权均值 | Pauling 标度 | 元素表为教学近似值，非权威数据源 |
| range_EN | 电负性极差 max−min | Pauling 标度 | 单元素式恒为 0 |

- 原子分数 x_i = n_i / Σn（不是质量分数；质量分数要先除原子量再归一）。
- 小数按十进制语法：`Al1.5O2.25`、`Al2.0O3.0` 都合法，归一化后与 `Al2O3` 同值。
  英文句点**不作水合点**：`CuSO4.5H2O` 有歧义，按十进制读成 Cu1S1O4.5H2O，不按五水合物解读；
  水合物必须用 U+00B7（`CuSO4·5H2O`）。
- `NaN` 不是数值 NaN：先按元素符号读成 Na + N；本表未收 Na，因此报“未知元素”。
- 计数在每次乘加、总和中都核有限性与正值；溢出即整条失败，不靠过滤掉该项绕过。
- 本表共 {n} 个元素：16 个与第 6/8/9/10 讲 `element_properties.csv` 逐项对齐（Z 与 Pauling 近似值相同），
  另补 H / Ca / Cu 以支持 Ca(OH)₂ 与 CuSO₄·5H₂O，来源标为 `lec4-core-v1-extra`。
- 同一成分的多条记录输出相同四列，但每条记录单独一行，不合并、不去重。
"""

HANDCHECK = """# 手算核对：Al₂O₃

- 原子个数：Al 2、O 3，总数 5
- 原子分数：x(Al) = 0.400000，x(O) = 0.600000（和 = 1）

| 量 | 计算式 | 结果 |
|---|---|---|
| mean_Z | 0.4×13 + 0.6×8 | {mean_z:.6f} |
| var_Z | 0.4×(13−10)² + 0.6×(8−10)² | {var_z:.6f} |
| mean_EN | 0.4×1.61 + 0.6×3.44 | {mean_en:.6f} |
| range_EN | 3.44 − 1.61 | {range_en:.6f} |

- var_Z 用总体方差（除以 1），不是样本无偏方差（除以 n−1），也不是标准差。
- 脚本对以上四个值与 10 / 6 / 2.708 / 1.83 做 1e-9 级自检，不一致就直接失败。
"""

SNAPSHOT_MD = """# 快照 379×4 逐 ID 核对

- 行数 {n}，entry_id {ids} 个，化学式 {formulas} 个
- 同一化学式的四列逐位一致（脚本已检查，不一致会失败）
- 该证据只用于核对后续讲次的成分特征，不替换后续划分/数据

| 特征 | 最小 | 最大 |
|---|---|---|
{table}
"""

RUN_MD = """# 运行记录

- 时间：{when}
- Python：{py}（仅标准库；无网络、无 API、无凭据）
- 脚本：`{script}`
- 工作目录：`{cwd}`
- 输入：`{src}`（SHA256 `{src_sha}`）
- 元素表：`{elems}`（SHA256 `{elems_sha}`）
- 输出：`{out}`
- 记录数：{n}
- 快照：`{snap}`
- 可复制命令：

```text
{quoted}
```

失败与人工修改：无（如出现，在此追加并说明原因与影响范围）。
"""

if __name__ == '__main__':
    main()
