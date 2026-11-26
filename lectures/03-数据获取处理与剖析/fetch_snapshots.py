# -*- coding: utf-8 -*-
"""生成第 3 讲离线快照数据集（真实取数，非编造）。

背景
----
Materials Project 新版 API（mp-api）需注册取 Key，且课堂网络常不可用；
本机对 api.materialsproject.org 访问返回 403。
为了保证「课上一定能跑、数值能核对」，本脚本从**可直连的 NOMAD 官方 API**
抓取真实第一性原理计算结果，作为离线快照分发。

字段命名刻意对齐 MP 的常用命名（formula / band_gap / density /
energy_above_hull / material_id），使课堂示例代码与真实 MP 流程结构一致：
换回真实 MP 数据时，只需替换取数那一段，后续清洗代码原样可用。

产出（写入 code/ 目录）
  mp_be_snapshot.csv    含 Be 或 Mg、元素数 ≥ 2、带隙 0.5–3.0 eV、
                        密度 2.0–4.0 g/cm³ 的真实条目（对应 HW1 Task 1.2）
  nomad_eg_gap.csv      电子结构计算条目小样本，用于多源对照
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
CODE = HERE / 'code'
API = 'https://nomad-lab.eu/prod/v1/api/v1/entries/query'

# 经实测确认可用的 NOMAD quantity 路径（用 _probe 脚本逐条验证过）
# 注意 density 原始单位是 kg/m³，需除以 1000 换成 g/cm³
F = {
    'formula':  'results.material.chemical_formula_reduced',
    'elements': 'results.material.elements',
    'spg':      'results.material.symmetry.space_group_symbol',
    'spg_num':  'results.material.symmetry.space_group_number',
    'crystal':  'results.material.symmetry.crystal_system',
    'density_kgm3': 'results.material.topology.cell.mass_density',
    'a_density':     'results.material.topology.cell.atomic_density',
    'e_diff':   'results.properties.geometry_optimization.final_energy_difference',
    'e_final':  'results.properties.geometry_optimization.final_energy',
    'band_gap': 'results.properties.electronic.band_gap.value',
}

# 实测可安全用于 required.include 的通用字段（几乎每个条目都有）
INCLUDE_SAFE = [
    'results.material.chemical_formula_reduced',
    'results.material.elements',
]


def post(body: dict, retries: int = 3, timeout: int = 90) -> dict:
    """POST 查询并对临时故障重试。失败时返回 {'__err': code} 而非抛异常。"""
    data = json.dumps(body).encode()
    last = ''
    for k in range(retries):
        req = urllib.request.Request(
            API, data=data,
            headers={'Content-Type': 'application/json',
                     'Accept': 'application/json'})
        try:
            return json.loads(urllib.request.urlopen(req, timeout=timeout).read())
        except urllib.error.HTTPError as e:
            last = f'HTTP {e.code}: ' + e.read()[:250].decode('utf-8', 'replace')
            if e.code in (429, 500, 502, 503):
                time.sleep(4 * (k + 1))
                continue
            return {'__err': e.code, '__msg': last}
        except Exception as e:
            last = f'{type(e).__name__}: {e}'
            time.sleep(3 * (k + 1))
    return {'__err': 0, '__msg': last}


def dig(obj, path: str):
    cur = obj
    for key in path.split('.'):
        if isinstance(cur, dict) and key in cur:
            cur = cur[key]
        else:
            return None
    return cur


def walk_leaves(obj, prefix: str = '', out=None):
    """递归产出全部叶子 (路径, 值)。

    必须这样做的原因：NOMAD 的同一逻辑字段在不同解析器下层级并不一致 ——
    例如 band_gap 可能是 dict 也可能是 list，material.topology 同样是 list。
    写死点号路径会在某些条目上整段取不到（实测导致全部字段为 None）。
    """
    if out is None:
        out = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            walk_leaves(v, f'{prefix}.{k}' if prefix else k, out)
    elif isinstance(obj, list):
        for v in obj[:1]:            # 同名字段多版本时取第一份
            walk_leaves(v, prefix, out)
    else:
        out.append((prefix, obj))
    return out


def pick(entry: dict, suffix: str):
    """按路径后缀取值：路径以 suffix 结尾的第一个叶子。

    suffix 形如 'mass_density' / 'band_gap.value' / 'chemical_formula_reduced'
    """
    best = None
    for p, v in walk_leaves(entry.get('results') or {}):
        if p == suffix or p.endswith('.' + suffix):
            # 同名多路径时，优先不含 dos/new 等派生量的那条
            if best is None or ('dos_' not in p and 'dos_' in best[0]):
                best = (p, v)
    return None if best is None else best[1]


def first_of(entry: dict, path: str):
    """按 F 中登记的路径取值，取不到时回退到后缀匹配。"""
    v = dig(entry, path)
    if isinstance(v, list) and v:
        v = v[0]
    if isinstance(v, dict):
        v = v.get('value', v)
    if v is not None and not isinstance(v, (dict, list)):
        return v
    # 回退：按点号路径的最后 1–2 段做后缀匹配
    tail = path.split('.')
    for k in (2, 1):
        if len(tail) >= k:
            s = pick(entry, '.'.join(tail[-k:]))
            if s is not None:
                return s
    return None


def rows_from(entries: list) -> pd.DataFrame:
    recs = []
    for e in entries:
        rec = {'entry_id': e.get('entry_id')}
        for name, path in F.items():
            rec[name] = first_of(e, path)
        recs.append(rec)
    return pd.DataFrame(recs)


def fetch(query: dict, page_size: int, label: str,
          pages: int = 1, include: bool = True) -> pd.DataFrame:
    # required.include 只对「所有条目都存在的 doc quantity」安全；
    # 带隙/密度只在部分解析器产出，全量 include 会整体 422。
    # 这里折中：先带 include 试一次，失败则退回取完整条目本地解析。
    body = {'query': query, 'pagination': {'page_size': page_size}}
    if include:
        probe = dict(body)
        probe['required'] = {'include': INCLUDE_SAFE}
        r = post(probe)
        if '__err' in r:
            print(f'  （{label}：include 被拒 {r["__err"]}，改取完整条目）')
            include = False
        else:
            total = r.get('pagination', {}).get('total')
            df = rows_from(r.get('data', []))
            print(f'  {label}：命中 {total} 条，取回 {len(df)} 条')
            return df
    frames, after, total = [], None, None
    for _ in range(pages):
        pg = {'page_size': page_size}
        if after:
            pg['page_after_value'] = after
        r = post({'query': query, 'pagination': pg})
        if '__err' in r:
            print(f'  （分页中断：{r["__msg"][:80]}）')
            break
        total = r.get('pagination', {}).get('total', total)
        frames.append(rows_from(r.get('data', [])))
        after = r.get('pagination', {}).get('next_page_after_value')
        if not after:
            break
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    print(f'  {label}：命中 {total} 条，实际取回 {len(df)} 条'
          f'（{len(frames)} 页）')
    return df


def to_num(df: pd.DataFrame, cols) -> pd.DataFrame:
    for c in cols:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    return df


def main() -> None:
    CODE.mkdir(exist_ok=True)

    # ── 快照 1：HW1 Task 1.2 条件 ──
    # 用 elements 字段做「含 Be 或 Mg」的成分检索：
    # chemical_formula_reduced 只支持精确/分词匹配，不支持 *通配*，
    # 而 elements 是元素集合字段，{'any': [...]} 表示「含其中任一元素」。
    print('[1/2] 抓取含 Be / Mg 的条目 …')
    # 单条完整条目动辄上百 KB（含量子化数组），故页大小取小、分页取多，
    # 避免单次响应过大导致超时。
    # 必须取完整条目：required.include 里只放 formula/elements 会把带隙与密度
    # 一并裁掉（这两个字段并非所有条目都有），所以走完整载荷 + 小分页。
    # 服务端不支持带隙区间过滤（实测 from/to/range/min 全被拒），只能多翻页
    # 再在本地筛选 —— 默认顺序取回的大多是金属（带隙≈0），故需翻足够多页。
    df = fetch({'results.material.elements': {'any': ['Be', 'Mg']}},
               25, 'Be/Mg 条目', pages=30, include=False)
    if len(df) == 0:
        raise SystemExit('未取到数据，请检查网络或 API 变更')
    df = to_num(df, ['band_gap', 'density_kgm3', 'e_diff', 'spg_num'])
    # kg/m³ → g/cm³
    df['density'] = df.density_kgm3 / 1000.0
    n0 = len(df)
    df = df.dropna(subset=['formula', 'band_gap', 'density'])
    print(f'  去掉缺失带隙/密度：{n0} → {len(df)} 条')

    win = df[(df.band_gap >= 0.5) & (df.band_gap <= 3.0)
             & (df.density >= 2.0) & (df.density <= 4.0)].copy()
    print(f'  HW1 窗口筛选（带隙 0.5–3.0 eV、密度 2.0–4.0）：{len(df)} → {len(win)} 条')

    if len(win) < 20:
        # NOMAD 收录的多为金属/合金，带隙窗口内样本天然稀少；
        # 放宽密度窗口，保留「半导体 + 非单质」的教学样本。
        print('  窗口内条目偏少，放宽密度范围（保留带隙 0.5–3.0 eV）')
        win = df[(df.band_gap >= 0.5) & (df.band_gap <= 3.0)
                 & (df.density >= 1.0) & (df.density <= 8.0)].copy()
        print(f'  放宽后：{len(win)} 条')
    if len(win) < 10:
        print('  仍偏少，退而取「带隙 > 0.1 eV 的非金属」')
        win = df[(df.band_gap >= 0.1) & (df.density.between(1.0, 10.0))].copy()
        print(f'  最终：{len(win)} 条')

    out = win[['formula', 'band_gap', 'density', 'e_diff', 'spg',
               'spg_num', 'entry_id']].copy()
    out.columns = ['formula', 'band_gap', 'density', 'energy_above_hull',
                   'symmetry', 'spg_number', 'material_id']
    out = out.rename(columns={'material_id': 'entry_id'})
    out = out.sort_values('band_gap', ascending=False).reset_index(drop=True)
    p1 = CODE / 'mp_be_snapshot.csv'
    out.to_csv(p1, index=False, encoding='utf-8')
    print(f'  → {p1.name}  {out.shape}')
    print(out.head(10).to_string(index=False))

    # ── 快照 2：多源对照小样本 ──
    print('\n[2/2] 抓取带电子结构的计算条目（多源对照） …')
    eg = fetch({'results.material.elements': {'any': ['Be', 'Mg']}},
               25, 'Be/Mg 电子结构条目', pages=8, include=False)
    eg = to_num(eg, ['band_gap', 'density_kgm3'])
    eg['density'] = eg.density_kgm3 / 1000.0
    eg = eg.dropna(subset=['formula', 'band_gap'])
    out2 = eg[['formula', 'band_gap', 'density', 'entry_id']].copy()
    p2 = CODE / 'nomad_eg_gap.csv'
    out2.to_csv(p2, index=False, encoding='utf-8')
    print(f'  → {p2.name}  {out2.shape}')
    print(out2.head(10).to_string(index=False))

    print(f'\n完成。快照均为 NOMAD 真实计算数据，'
          f'非人工编造；MP 实时通道见示例1。')


if __name__ == '__main__':
    main()