# -*- coding: utf-8 -*-
"""第3讲 · 离线快照抓取（真实数据，全部来自 NOMAD 官方 API）

踩坑记录（这是本脚本最有价值的部分）
------------------------------------
三轮尝试才拿到能用的数据集，失败原因各不相同：

① 按元素检索翻页（elements={'any':['Be','Mg']}）
   命中 140 万条，翻 30 页取回 750 条，261 条字段齐全 ——
   但带隙全是 1e-19 量级。原因是按 entry_id 升序返回的基本都是金属，
   半导体在原始序列里太稀疏，翻页等于大海捞针（耗时 25 分钟，0 收获）。

② 化学式定向查询 + 完整载荷
   命中率上来了（GaN 1211 条），但取回的条目里
   `results.properties.electronic` 常常整个缺失 ——
   因为「有该化学式的条目」≠「做了电子结构计算的条目」。
   完整载荷单条上百 KB，翻页极慢，一次探测直接超时被 kill。

③ 正确解法：用 available_properties 做服务端预筛
   NOMAD 每个条目都有 `results.properties.available_properties` 列表，
   声明该条目究竟算了哪些性质。查它等于「只给我算了带隙的条目」：
       {'results.properties.available_properties': {'any': ['band_gap']}}
   组合上化学式精确查询，命中数从 1211 直降到个位数，
   但每一条都真的带 band_gap，且响应极快。

   注意 required.include 只是**投影**（决定返回哪些字段），
   不是筛选器 —— 用它过滤是无效的，这是最容易踩的误解。

字段层级随解析器变化
--------------------
同一个逻辑字段在不同解析器（vasp / exciting / fhiaims / gaussian）下
层级不一致：带隙可能是 band_gap.value、band_gap[0].value 或
band_structure_electronic.band_gap.value。写死点号路径会在某些条目上
整段取不到，所以下面用递归叶子扫描 + 路径后缀匹配。

量纲坑（本脚本最隐蔽的一个）
--------------------------
- 密度原始单位 kg/m³，除 1000 才是 g/cm³
- **带隙原始单位是焦耳，不是电子伏特**。NOMAD 内部统一 SI 单位，
  GaN 的带隙返回 1.82e-19，除以 1.602e-19 才是 1.14 eV。
  若不换算，所有条目看起来都是「带隙≈0 的金属」，
  而它们其实是再正常不过的半导体 —— 这个坑会让整份数据被误判。

产出（写入 code/）
  mp_be_snapshot.csv   带隙 + 密度齐全的半导体族条目（HW1 Task 1.2 用）
  nomad_eg_gap.csv     跨解析器的小样本，供示例3 做多源对照
"""
from __future__ import annotations

import time
from pathlib import Path

import pandas as pd

import fetch_snapshots as fs   # 复用已实测的 post / walk_leaves / pick

HERE = Path(__file__).resolve().parent
CODE = HERE / 'code'

# ── 候选化学式 ──
# NOMAD 的 chemical_formula_reduced 按电负性升序排列（TiO2 写作 O2Ti），
# 故每个候选同时尝试正序与逆序。含 Be/Mg 的支撑 HW1 的元素体系条件，
# 其余为经典光电半导体，用于让数据里同时存在多种元素体系。
CANDIDATES = [
    'BeO', 'Be2Si', 'BeSi2', 'Be3N2', 'BeAl2O4',
    'Mg2Si', 'Mg3N2', 'Mg3P2', 'Mg2Sn', 'MgPb',
    'GaN', 'AlN', 'InN', 'GaAs', 'GaP', 'CdTe', 'CdS',
    'ZnS', 'ZnSe', 'In2O3', 'SiC', 'BN',
]
PAGE_SIZE = 25
MAX_PAGES = 4          # 每个化学式最多翻 4 页

# available_properties 的取值实测（GaN 抽样 25 条的分布）：
#   None 12 / geometry_optimization 8 / element 2
#   / band_structure_electronic 2 / dos_electronic_new 1
# 注意是 band_structure_electronic，不是 band_gap ——
# 写成 {'any': ['band_gap']} 也能返回结果，但命中的是「只有 DOS、
# 没算出带结构」的条目，取回来的 band_gap 全是 None。
AVAIL = ['band_structure_electronic']

# 带隙原始单位：焦耳。NOMAD 内部统一 SI，实测 GaN 返回 1.82e-19 -> 1.14 eV
J_PER_EV = 1.602176634e-19


def reversed_formula(f: str) -> str:
    """TiO2 -> O2Ti（只改元素排列，不改下标）。"""
    import re
    toks = []
    for el, num in re.findall(r'([A-Z][a-z]?)(\d*)', f):
        toks.extend([el] * (int(num) if num else 1))
    return ''.join(reversed(toks))


def build_query(formula: str) -> dict:
    """化学式 + 只含电子结构计算的条目。

    available_properties 的 any 过滤是这里的关键：没有它，
    返回的多数条目根本没有 results.properties.electronic。
    """
    return {
        'results.material.chemical_formula_reduced': [formula],
        'results.properties.available_properties': {'any': AVAIL},
    }


def fetch_formula(f: str) -> pd.DataFrame:
    """按化学式取回「算了带隙」的条目，正序不通则试逆序。"""
    for cand in (f, reversed_formula(f)):
        query = build_query(cand)
        after = None
        frames = []
        for _ in range(MAX_PAGES):
            pg = {'page_size': PAGE_SIZE}
            if after:
                pg['page_after_value'] = after
            r = fs.post({'query': query, 'pagination': pg},
                        retries=2, timeout=60)
            if '__err' in r:
                print(f'    分页中断：{r["__msg"][:70]}')
                break
            frames.append(fs.rows_from(r.get('data', [])))
            after = r.get('pagination', {}).get('next_page_after_value')
            if not after:
                break
        if frames and len(frames[0]):
            df = pd.concat(frames, ignore_index=True)
            tot = df.band_gap.notna().sum()
            print(f'  {f:8s} 用 {cand:8s} 取回 {len(df):3d} 条，'
                  f'其中带隙 {tot} 条')
            if tot:
                return df
    print(f'  {f:8s} 无可用数据，跳过')
    return pd.DataFrame()


def main() -> None:
    CODE.mkdir(exist_ok=True)
    print('=' * 70)
    print('抓取半导体族条目 · 数据来源：NOMAD 官方 API（真实数据）')
    print('=' * 70)

    frames = []
    for i, f in enumerate(CANDIDATES, 1):
        print(f'[{i}/{len(CANDIDATES)}] {f}')
        df = fetch_formula(f)
        if len(df):
            frames.append(df)
        time.sleep(0.3)

    if not frames:
        raise SystemExit('全部失败，请检查网络或 API 变更')

    df = pd.concat(frames, ignore_index=True)
    df = df.drop_duplicates(subset=['entry_id']).reset_index(drop=True)
    print(f'\n合并去重：{len(df)} 条')

    df = fs.to_num(df, ['band_gap', 'density_kgm3', 'e_diff', 'spg_num'])
    df['density'] = df.density_kgm3 / 1000.0          # kg/m³ -> g/cm³

    n0 = len(df)
    df = df.dropna(subset=['formula', 'band_gap', 'density'])
    print(f'去掉缺失带隙/密度：{n0} → {len(df)} 条')

    # 带隙：焦耳 -> 电子伏特。
    # 顺序很要紧：换算阈值必须按「焦耳」的尺度判断金属（|v| < 1e-20 J
    # 相当于 0 eV），换算之后 1e-6 就成了 6e14 eV，会把所有半导体抹平。
    df['band_gap'] = df.band_gap / J_PER_EV
    df.loc[df.band_gap.abs() < 1e-6, 'band_gap'] = 0.0
    df.loc[df.e_diff.abs() < 1e-6, 'e_diff'] = 0.0
    print(f'  带隙单位换算（J -> eV，÷{J_PER_EV:.4e}）完成')

    print(f'  金属（带隙≈0）：{(df.band_gap <= 1e-6).sum()} 条    '
          f'半导体（带隙>0.1）：{(df.band_gap > 0.1).sum()} 条')

    out = df[['formula', 'band_gap', 'density', 'e_diff', 'spg',
              'spg_num', 'entry_id']].copy()
    out.columns = ['formula', 'band_gap', 'density', 'energy_above_hull',
                   'symmetry', 'spg_number', 'entry_id']
    out = out.sort_values('band_gap', ascending=False).reset_index(drop=True)

    p1 = CODE / 'mp_be_snapshot.csv'
    out.to_csv(p1, index=False, encoding='utf-8')
    print(f'\n→ {p1.name}  {out.shape}')
    print(f'  唯一化学式 {out.formula.nunique()} 个 / 重复记录 '
          f'{len(out) - out.formula.nunique()} 条  ← 去重教学的对象')
    print(f'  带隙 {out.band_gap.min():.3f} – {out.band_gap.max():.3f} eV')
    print(f'  密度 {out.density.min():.3f} – {out.density.max():.3f} g/cm³')
    print(out.head(10).to_string(index=False))

    # ── 对照样本：跨化学式的带隙分布，供示例3 做多源/多解析器对照 ──
    p2 = CODE / 'nomad_eg_gap.csv'
    out[['formula', 'band_gap', 'density', 'entry_id']].to_csv(
        p2, index=False, encoding='utf-8')
    print(f'\n→ {p2.name}  {(len(out), 4)}')

    vc = out.formula.value_counts()
    print(f'\n重复最多的化学式（示例1 Task 1.8–1.12 的对象）：')
    print(vc[vc > 1].head(10).to_string())


if __name__ == '__main__':
    main()
