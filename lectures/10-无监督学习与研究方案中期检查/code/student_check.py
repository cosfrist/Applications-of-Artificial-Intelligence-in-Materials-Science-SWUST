#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第10讲 结果自检器：独立复核 PCA / K-means / ARI（不 import 主脚本）

用途
----
学生按 README 跑完两个尺度后，用本脚本核对结果内部是否自洽、是否与冻结协议一致。
本脚本**独立重新实现**化学式解析、四维特征、标准化、SVD-PCA、K-means 重放与 ARI，
不读取主脚本的任何代码。

只读保证
--------
- 本脚本从不写入被查结果目录，也不改动数据/元素表。
- `--report` 只允许写到**独立路径**：解析后若落在任一被查结果目录内、等于数据或元素表、
  或指向已存在的文件（含代码/结果/任何已有文件），一律在**任何写入之前**拒绝并退出。
- `--compare` 的另一目录同样做完整检查；任何一侧无效都非零退出，不让「比较通过」掩盖一侧损坏。

用法
----
    python student_check.py --results student_runs/raw --data data/nomad_snapshot.csv \
        --elements data/element_properties.csv
    python student_check.py --results student_runs/standardized --compare student_runs/raw \
        --data data/nomad_snapshot.csv --elements data/element_properties.csv --report 比较.txt

退出码
------
0 = 全部检查通过；1 = 有检查失败；2 = 输入结构缺失/参数非法，拒绝继续。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

FEATURE_NAMES = ['mean_Z', 'var_Z', 'mean_EN', 'range_EN']
FORMULA_TOKEN = re.compile(r'([A-Z][a-z]?)(\d*)')
SEED_BASE = 10010
TIE_TOL = 1e-10
# 机器文件保存完整 float64，故复核可用很紧的阈值；被查结果若做过可读性舍入会立即暴露。
TOL_FEAT = 1e-11        # 四特征重算（绝对）
TOL_SCALE = 1e-11       # μ / σ 重算（绝对）
TOL_MODEL = 1e-11       # V / S / PVE 等模型量（绝对）
TOL_REL = 1e-12         # 由公布模型重算 score / 中心（相对）
TOL_SEL = 1e-12         # 起点目标值（相对）
TOL_TAB = 1e-11         # 展示底表与 score 的一致性（相对）

REQUIRED = ['run_metadata.json', 'features.csv', 'scores.csv', 'pca_model.json',
            'pca_summary.csv', 'reconstruction_summary.json', 'kmeans_model.json',
            'assignments.csv', 'centroids.csv', 'starts.csv', 'iterations.jsonl',
            'formula_counts.csv', 'formula_projection.csv', 'pca_figure_points.csv',
            'pca_scatter.svg', 'pve_bar.svg']

VALID_STATUS = {'converged', 'failed_empty', 'failed_max_iter'}


class Fail(Exception):
    pass


# ── 通用：有限性与形状 ────────────────────────────────────────────────
def fin(v, where) -> float:
    """显式有限性检查：NaN/Inf 一律拒绝，不能靠 abs() 比较（NaN 比较恒为 False）。"""
    if isinstance(v, bool) or v is None:
        raise Fail(f'{where} 不是数值：{v!r}')
    try:
        x = float(v)
    except (TypeError, ValueError):
        raise Fail(f'{where} 不是数值：{v!r}')
    if not math.isfinite(x):
        raise Fail(f'{where} 为非有限值：{v!r}（NaN/Inf 一律拒绝）')
    return x


def fin_arr(a, where):
    arr = np.asarray(a, dtype=float)
    if arr.size == 0:
        raise Fail(f'{where} 为空')
    if not np.all(np.isfinite(arr)):
        raise Fail(f'{where} 含非有限值（NaN/Inf）')
    if arr.ndim != 2:
        raise Fail(f'{where} 维度异常：{arr.shape}')
    return arr


def cell(row, key, where) -> float:
    if key not in row:
        raise Fail(f'{where} 缺少列 {key}')
    return fin(row[key], f'{where}[{key}]')


def rd(path: Path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def load_json(path: Path):
    """标准库 json 默认接受 NaN/Infinity 字面量，故解析后必须逐项做有限性检查。"""
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


# ── 独立重实现：元素 / 化学式 / 特征 ──────────────────────────────────
def load_elements(path: Path) -> dict:
    out = {}
    for r in rd(path):
        sym = (r.get('element') or '').strip()
        if not sym:
            continue
        out[sym] = (fin(r.get('Z'), f'元素表 {sym}.Z'),
                    fin(r.get('electronegativity_pauling'), f'元素表 {sym}.EN'))
    if not out:
        raise Fail(f'元素表为空或无法解析：{path}')
    return out


def parse_formula(formula: str, elements: dict) -> dict:
    counts, pos = {}, 0
    if not formula:
        raise Fail('化学式为空')
    while pos < len(formula):
        m = FORMULA_TOKEN.match(formula, pos)
        if not m:
            raise Fail(f'化学式无法解析：{formula!r}')
        sym, num = m.group(1), m.group(2)
        if sym not in elements:
            raise Fail(f'未知元素 {sym}（{formula!r}）')
        n = int(num) if num else 1
        if n <= 0:
            raise Fail(f'非正计数（{formula!r}）')
        counts[sym] = counts.get(sym, 0) + n
        pos = m.end()
    if not counts:
        raise Fail(f'空化学式：{formula!r}')
    return counts


def features_of(formula: str, elements: dict) -> list:
    c = parse_formula(formula, elements)
    syms = list(c)
    n = np.array([c[s] for s in syms], float)
    frac = n / n.sum()
    z = np.array([elements[s][0] for s in syms], float)
    en = np.array([elements[s][1] for s in syms], float)
    mz = float((frac * z).sum())
    return [mz, float((frac * (z - mz) ** 2).sum()),
            float((frac * en).sum()), float(en.max() - en.min())]


# ── 独立重实现：标准化 / SVD-PCA ──────────────────────────────────────
def fit_scale(X: np.ndarray, scale: str):
    mu = X.mean(axis=0)
    if scale == 'raw':
        return X - mu, mu, np.ones(X.shape[1])
    sigma = np.sqrt(((X - mu) ** 2).mean(axis=0)).copy()
    for j in range(len(sigma)):
        if sigma[j] == 0:
            sigma[j] = 1.0
    return (X - mu) / sigma, mu, sigma


def pca_of(A: np.ndarray):
    """返回 (S, V, T, U)，U 与 V/T 同列同步翻号，满足 T = U·diag(S)。"""
    U, S, Vt = np.linalg.svd(A, full_matrices=False)
    V = Vt.T.copy()
    T = A @ V
    for j in range(V.shape[1]):
        k = int(np.argmax(np.abs(V[:, j])))
        if V[k, j] < 0:
            V[:, j] = -V[:, j]
            T[:, j] = -T[:, j]
            U[:, j] = -U[:, j]
    return S, V, T, U


# ── 独立重实现：K-means 重放与 ARI ────────────────────────────────────
def replay(A, init_centers, k, max_iter):
    centers = init_centers.copy()
    prev = None
    history = []
    for it in range(1, max_iter + 1):
        diff = A[:, None, :] - centers[None, :, :]
        d2 = np.einsum('ijk,ijk->ij', diff, diff)
        labels = np.argmin(d2, axis=1)
        new = np.empty_like(centers)
        for j in range(k):
            m = labels == j
            if not m.any():
                history.append((it, 'failed_empty', None, labels))
                return 'failed_empty', labels, centers, it, None, history
            new[j] = A[m].mean(axis=0)
        inertia = float(((A - new[labels]) ** 2).sum())
        history.append((it, 'ok', inertia, labels))
        conv = prev is not None and np.array_equal(labels, prev)
        centers, prev = new, labels.copy()
        if conv:
            return 'converged', labels, centers, it, inertia, history
    return 'failed_max_iter', labels, centers, max_iter, inertia, history


def comb2(x):
    return x * (x - 1) // 2


def ari(a, b):
    n = len(a)
    if n < 2:
        raise Fail('n<2 时 ARI 无定义')
    if len(a) != len(b):
        raise Fail('两分区长度不一致')
    tab, ra, rb = {}, {}, {}
    for x, y in zip(a, b):
        tab[(x, y)] = tab.get((x, y), 0) + 1
        ra[x] = ra.get(x, 0) + 1
        rb[y] = rb.get(y, 0) + 1
    sij = sum(comb2(v) for v in tab.values())
    sa = sum(comb2(v) for v in ra.values())
    sb = sum(comb2(v) for v in rb.values())
    tot = comb2(n)
    exp = sa * sb / tot
    den = 0.5 * (sa + sb) - exp
    if abs(den) < 1e-15:
        raise Fail('ARI 分母为 0，该情形无定义')
    return (sij - exp) / den


def cross_table(a, b):
    ra, rb = sorted(set(a)), sorted(set(b))
    m = np.zeros((len(ra), len(rb)), int)
    ia = {v: i for i, v in enumerate(ra)}
    ib = {v: i for i, v in enumerate(rb)}
    for x, y in zip(a, b):
        m[ia[x], ib[y]] += 1
    return m, ra, rb


# ── 检查器 ────────────────────────────────────────────────────────────
class Checker:
    def __init__(self, results: Path, data: Path, elements: Path, tag: str = 'primary'):
        self.dir = Path(results)
        self.data_path = Path(data)
        self.elem_path = Path(elements)
        self.tag = tag
        self.passed, self.failed = [], []

    def ok(self, name, detail=''):
        self.passed.append((name, detail))
        print(f'  [PASS] {name}' + (f' — {detail}' if detail else ''))

    def fail(self, name, detail):
        self.failed.append((name, detail))
        print(f'  [FAIL] {name} — {detail}')

    def run_check(self, name, fn):
        try:
            detail = fn()
            self.ok(name, detail or '')
        except Fail as exc:
            self.fail(name, str(exc))
        except Exception as exc:                       # 结构损坏也算失败
            self.fail(name, f'{type(exc).__name__}: {exc}')

    def run(self):
        print(f'== 检查 [{self.tag}] {self.dir}')
        self.run_check('必需文件与结构', self.check_files)
        if self.failed and self.failed[-1][0] == '必需文件与结构':
            return self.passed, self.failed
        self.run_check('数据指纹与记录覆盖', self.check_data)
        self.run_check('四特征独立重算', self.check_features)
        self.run_check('标准化/中心化范围', self.check_scaler)
        self.run_check('PCA 正交与 SVD', self.check_pca)
        self.run_check('PVE 与重建分解', self.check_variance)
        self.run_check('K-means 起点/停止/选择', self.check_kmeans)
        self.run_check('簇分配/中心/目标', self.check_assignment)
        self.run_check('中心表与逆变换', self.check_centroids)
        self.run_check('展示底表与 score 一致', self.check_projection)
        self.run_check('元数据与无标签边界', self.check_metadata)
        return self.passed, self.failed

    # 1 必需文件
    def check_files(self):
        miss = [f for f in REQUIRED if not (self.dir / f).exists()]
        if miss:
            raise Fail(f'缺少必需文件：{miss}')
        return f'{len(REQUIRED)} 个必需文件齐备'

    # 2 数据指纹与覆盖
    def check_data(self):
        if not self.data_path.exists():
            raise Fail(f'数据文件不存在：{self.data_path}')
        if not self.elem_path.exists():
            raise Fail(f'元素表不存在：{self.elem_path}')
        md = load_json(self.dir / 'run_metadata.json')
        got = sha256_file(self.data_path)
        stored = md.get('data', {}).get('nomad_snapshot.csv')
        if got != stored:
            raise Fail(f'数据 SHA 不符：run_metadata 记 {str(stored)[:16]}…，实算 {got[:16]}…')
        ge = sha256_file(self.elem_path)
        if ge != md.get('data', {}).get('element_properties.csv'):
            raise Fail('元素表 SHA 不符')
        rows = rd(self.data_path)
        if not rows:
            raise Fail('数据为空')
        ids = [(r.get('entry_id') or '').strip() for r in rows]
        if any(not i for i in ids):
            raise Fail('数据中存在空 entry_id')
        if len(set(ids)) != len(ids):
            raise Fail('数据中存在重复 entry_id')
        n_rec = int(fin(md.get('n_records_total'), 'metadata.n_records_total'))
        if len(ids) != n_rec:
            raise Fail(f'记录数不符：数据 {len(ids)}，metadata {n_rec}')
        self._rows = rows
        self._elements = load_elements(self.elem_path)
        return f'{len(ids)} 条记录 / {len({r["formula"] for r in rows})} 个 formula，SHA 一致'

    # 3 特征重算
    def check_features(self):
        md = load_json(self.dir / 'run_metadata.json')
        if list(md.get('feature_names', [])) != FEATURE_NAMES:
            raise Fail('metadata 特征名与冻结顺序不符')
        feats = rd(self.dir / 'features.csv')
        cols = list(feats[0].keys()) if feats else []
        if cols[2:] != FEATURE_NAMES:
            raise Fail(f'features.csv 列顺序不符：{cols}')
        n_fit = int(fin(md.get('n_fit'), 'metadata.n_fit'))
        if len(feats) != n_fit:
            raise Fail(f'features 行数 {len(feats)} ≠ metadata n_fit {n_fit}')
        mode = md.get('mode')
        if mode == 'records':
            expect = [(r['entry_id'].strip(), r['formula'].strip()) for r in self._rows]
        elif mode == 'formula_equal':
            first = {}
            for r in self._rows:
                first.setdefault(r['formula'].strip(), r)
            expect = [(first[f]['entry_id'].strip(), f) for f in sorted(first)]
            if len(expect) != 14:
                raise Fail(f'数据中化学式数为 {len(expect)}，应为 14')
        else:
            raise Fail(f'metadata.mode 非法：{mode!r}')
        got = [(f['entry_id'].strip(), f['formula'].strip()) for f in feats]
        if got != expect:
            raise Fail('features.csv 的 ID/化学式或行序与 fit 范围不符')
        worst, at = 0.0, ''
        for f, (eid, formula) in zip(feats, expect):
            ref = features_of(formula, self._elements)
            for k, name in enumerate(FEATURE_NAMES):
                d = abs(cell(f, name, f'features[{eid}]') - ref[k])
                if d > worst:
                    worst, at = d, f'{eid}:{name}'
        if worst > TOL_FEAT:
            raise Fail(f'特征重算不一致，最大差 {worst:.3e}（{at}）')
        self._X = np.array([[cell(f, k, f'features[{f["entry_id"]}]')
                             for k in FEATURE_NAMES] for f in feats])
        if not np.all(np.isfinite(self._X)):
            raise Fail('features.csv 含非有限值')
        self._ids = [g[0] for g in got]
        return f'n_fit={n_fit}，四特征最大重算差 {worst:.2e}'

    # 4 标准化范围
    def check_scaler(self):
        md = load_json(self.dir / 'run_metadata.json')
        n_feat = len(FEATURE_NAMES)
        mu = md.get('mu')
        if not isinstance(mu, list) or len(mu) != n_feat:
            raise Fail(f'metadata.mu 维度异常：{mu!r}')
        mu = np.array([fin(v, f'metadata.mu[{i}]') for i, v in enumerate(mu)])
        sigma_raw = md.get('sigma')
        if not isinstance(sigma_raw, list) or len(sigma_raw) != n_feat:
            raise Fail(f'metadata.sigma 维度异常：{sigma_raw!r}')
        sigma_md = np.array([fin(v, f'metadata.sigma[{i}]')
                             for i, v in enumerate(sigma_raw)])
        A, mu_ref, sigma_ref = fit_scale(self._X, md.get('scale'))
        dmu = float(np.abs(mu - mu_ref).max())
        if dmu > TOL_SCALE:
            raise Fail(f'μ 与按 fit 行重算不符（max 差 {dmu:.3e}）')
        if md.get('scale') == 'standardized':
            ds = float(np.abs(sigma_md - sigma_ref).max())
            if ds > TOL_SCALE:
                raise Fail(f'σ 与 ddof=0 重算不符（max 差 {ds:.3e}）')
            if np.any(sigma_md <= 0):
                raise Fail('σ 存在非正值')
            zero = set(md.get('zero_sigma_columns', []))
            colstd = A.std(axis=0, ddof=0)
            for j in range(n_feat):
                if j in zero:
                    continue
                if abs(colstd[j] - 1.0) > 1e-10:
                    raise Fail(f'标准化后第 {j + 1} 列标准差 {colstd[j]:.12f} ≠ 1')
            return f'μ/σ 重算一致；列标准差=1；零 σ 列 {sorted(zero) or "无"}'
        if np.any(np.abs(sigma_md - 1.0) > 0):
            raise Fail('raw 分支的 metadata.sigma 应全为 1')
        return f'仅中心化：μ 重算一致（max 差 {dmu:.2e}），σ 全为 1'

    # 5 PCA 正交 / SVD / score
    def check_pca(self):
        md = load_json(self.dir / 'run_metadata.json')
        pm = load_json(self.dir / 'pca_model.json')
        n_feat = len(FEATURE_NAMES)
        A, _, _ = fit_scale(self._X, md.get('scale'))
        S, V, T, U = pca_of(A)
        Vf = fin_arr(pm.get('loadings_V_rows_features_cols_pc'),
                     'pca_model.loadings')
        if Vf.shape != V.shape:
            raise Fail(f'loadings 形状 {Vf.shape} ≠ 期望 {V.shape}')
        Sf_raw = pm.get('singular_values')
        if not isinstance(Sf_raw, list) or len(Sf_raw) != n_feat:
            raise Fail(f'singular_values 维度异常：{Sf_raw!r}')
        Sf = np.array([fin(v, f'pca_model.S[{i}]') for i, v in enumerate(Sf_raw)])
        gram = Vf.T @ Vf
        off = float(np.abs(gram - np.eye(gram.shape[0])).max())
        if off > 1e-10:
            raise Fail(f'loadings 列非正交单位：|VᵀV−I|max={off:.3e}')
        if np.any(np.diff(Sf) > 0):
            raise Fail('奇异值非增序')
        if np.any(Sf < 0):
            raise Fail('奇异值出现负值')
        dS = float(np.abs(Sf - S).max())
        if dS > TOL_MODEL * max(1.0, float(S.max())):
            raise Fail(f'奇异值不符：最大差 {dS:.3e}')
        dV = float(np.abs(Vf - V).max())
        if dV > TOL_MODEL:
            raise Fail(f'loadings 与独立 SVD 不符（max 差 {dV:.3e}），符号规则不同或数值被舍入')
        for j in range(Vf.shape[1]):
            k = int(np.argmax(np.abs(Vf[:, j])))
            if Vf[k, j] < 0:
                raise Fail(f'PC{j + 1} 未按符号规则取正（最大绝对元素为负）')
        dUS = float(np.abs(T - U * S).max()) / max(1.0, float(np.abs(T).max()))
        if dUS > TOL_REL:
            raise Fail(f'T 与 U·diag(S) 不符（相对 {dUS:.3e}）')
        if 't_us_maxdiff' in pm:
            tu = fin(pm['t_us_maxdiff'], 'pca_model.t_us_maxdiff')
            if tu > 1e-9 * max(1.0, float(np.abs(T).max())):
                raise Fail('pca_model 自报 T−U·S 偏差过大，U 未与 V/T 同步翻号')
        sc = rd(self.dir / 'scores.csv')
        if len(sc) != A.shape[0]:
            raise Fail('scores.csv 行数与 fit 行数不符')
        if [r['entry_id'].strip() for r in sc] != self._ids:
            raise Fail('scores.csv 的 ID 或行序与 features.csv 不符')
        pc_cols = [f'PC{j + 1}' for j in range(n_feat)]
        for c in pc_cols:
            if c not in sc[0]:
                raise Fail(f'scores.csv 缺少列 {c}')
        T_file = np.array([[cell(r, c, f'scores[{r["entry_id"]}]') for c in pc_cols]
                           for r in sc])
        if not np.all(np.isfinite(T_file)):
            raise Fail('scores.csv 含非有限值')
        d_pub = float(np.abs(T_file - A @ Vf).max()) / max(1.0, float(np.abs(T_file).max()))
        if d_pub > TOL_REL:
            raise Fail(f'用公布的 V 重算 score 与 scores.csv 不符（相对 {d_pub:.3e}）：'
                       f'模型量可能被舍入，不能据以复算')
        self._A, self._V, self._T, self._S = A, Vf, T_file, Sf
        return (f'VᵀV−I {off:.1e}；S 非增；T−U·S 相对 {dUS:.1e}；'
                f'公布 V 复算 score 相对 {d_pub:.1e}')

    # 6 PVE 与重建分解
    def check_variance(self):
        md = load_json(self.dir / 'run_metadata.json')
        pm = load_json(self.dir / 'pca_model.json')
        rs = load_json(self.dir / 'reconstruction_summary.json')
        n_fit = int(fin(md.get('n_fit'), 'metadata.n_fit'))
        S = self._S
        s2 = S ** 2
        pve_ref = s2 / s2.sum()
        exp_ref = s2 / (n_fit - 1)
        pve_f = np.array([fin(v, f'pca_model.pve[{i}]')
                          for i, v in enumerate(pm.get('pve') or [])])
        exp_f = np.array([fin(v, f'pca_model.explained_variance[{i}]')
                          for i, v in enumerate(pm.get('explained_variance') or [])])
        if pve_f.shape != pve_ref.shape or exp_f.shape != exp_ref.shape:
            raise Fail('pve / explained_variance 维度异常')
        if np.any(pve_f < 0) or np.any(pve_f > 1 + 1e-12):
            raise Fail('pve 超出 [0,1]')
        if float(np.abs(pve_f - pve_ref).max()) > TOL_MODEL:
            raise Fail('PVE 与 S²/ΣS² 重算不符')
        if float(np.abs(exp_f - exp_ref).max()) > TOL_MODEL * max(1.0, float(exp_ref.max())):
            raise Fail('explained_variance 与 S²/(n_fit−1) 重算不符')
        cum_md = np.array([fin(v, f'pca_model.cumulative_pve[{i}]')
                           for i, v in enumerate(pm.get('cumulative_pve') or [])])
        cum_ref = np.array([float(sum(pve_ref[:j + 1])) for j in range(len(pve_ref))])
        if cum_md.shape != cum_ref.shape:
            raise Fail('cumulative_pve 维度异常')
        if float(np.abs(cum_md - cum_ref).max()) > TOL_MODEL:
            raise Fail('cumulative_pve 与 PVE 累加不符')
        if abs(cum_ref[-1] - 1.0) > 1e-9:
            raise Fail(f'累计 PVE 终值 {cum_ref[-1]} ≠ 1')
        summ = rd(self.dir / 'pca_summary.csv')
        if len(summ) != len(S):
            raise Fail('pca_summary.csv 行数与主成分数不符')
        for j, row in enumerate(summ):
            if abs(cell(row, 'pve', f'pca_summary[{j}]') - pve_f[j]) > TOL_MODEL:
                raise Fail(f'pca_summary 第 {j + 1} 行 PVE 与 pca_model 不一致')
            if abs(cell(row, 'singular_value', f'pca_summary[{j}]') - S[j]) > \
                    TOL_MODEL * max(1.0, float(S[j])):
                raise Fail(f'pca_summary 第 {j + 1} 行奇异值与 pca_model 不一致')
            if abs(cell(row, 'cumulative_pve', f'pca_summary[{j}]') - cum_ref[j]) > TOL_MODEL:
                raise Fail(f'pca_summary 第 {j + 1} 行累计 PVE 不一致')
        T, V, A = self._T, self._V, self._A
        Ahat = T[:, :2] @ V[:, :2].T
        rss2 = float(((A - Ahat) ** 2).sum())
        tss = float((A ** 2).sum())
        ratio = rss2 / tss
        for key in ('rss2', 'tss', 'rss2_over_tss', 'one_minus_pve12'):
            if key in rs:
                fin(rs[key], f'reconstruction_summary.{key}')
        if abs(ratio - fin(rs['rss2_over_tss'], 'reconstruction_summary.rss2_over_tss')) > \
                TOL_SEL * max(1.0, abs(ratio)):
            raise Fail(f'RSS2/TSS 不符：文件 {rs["rss2_over_tss"]!r}，重算 {ratio!r}')
        ident = abs(ratio - (1 - pve_ref[0] - pve_ref[1]))
        if ident > 1e-12:
            raise Fail(f'残差分解不闭合：RSS2/TSS 与 1−PVE1−PVE2 差 {ident:.3e}')
        return (f'PVE={pve_ref[0] * 100:.4f}% / {pve_ref[1] * 100:.4f}%，'
                f'累计 {100 * (pve_ref[0] + pve_ref[1]):.4f}%；RSS2/TSS={ratio:.6f}，'
                f'闭合差 {ident:.1e}')

    # 7 K-means 起点、停止、选择、轨迹
    def check_kmeans(self):
        md = load_json(self.dir / 'run_metadata.json')
        km = load_json(self.dir / 'kmeans_model.json')
        k = int(fin(km.get('k'), 'kmeans_model.k'))
        n_init = int(fin(km.get('n_init'), 'kmeans_model.n_init'))
        max_iter = int(fin(km.get('max_iter'), 'kmeans_model.max_iter'))
        if k != 3:
            raise Fail(f'正式结果 K 必须为 3，实为 {k}')
        if n_init != 20 or max_iter != 300:
            raise Fail('n_init/max_iter 与冻结值不符')
        A = self._A
        uniq, first = np.unique(A, axis=0, return_index=True)
        if k > uniq.shape[0]:
            raise Fail(f'K={k} 超过唯一坐标数 {uniq.shape[0]}')
        if int(fin(km.get('n_unique_coords'), 'n_unique_coords')) != uniq.shape[0]:
            raise Fail('metadata 唯一坐标数不符')
        starts = rd(self.dir / 'starts.csv')
        if len(starts) != n_init:
            raise Fail(f'starts.csv 行数 {len(starts)} ≠ n_init')
        if sorted(int(fin(s['start'], 'starts.start')) for s in starts) != list(range(n_init)):
            raise Fail('起点编号不完整（应为 0..n_init−1 各一次）')
        rounds = {}
        for line in (self.dir / 'iterations.jsonl').read_text(encoding='utf-8').splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            rounds.setdefault(int(fin(r.get('start'), 'iterations.start')), []).append(r)
        results = []
        for s in starts:
            r = int(fin(s['start'], 'starts.start'))
            status = s.get('status')
            if status not in VALID_STATUS:
                raise Fail(f'起点 r={r} 状态非法：{status!r}')
            ss = np.random.SeedSequence([SEED_BASE, int(fin(md['mode_code'], 'mode_code')),
                                         int(fin(md['scale_code'], 'scale_code')), r])
            rng = np.random.default_rng(ss)
            picked = rng.choice(uniq.shape[0], size=k, replace=False)
            rec_idx = [int(v) for v in (s.get('init_unique_idx') or '').split('|')]
            if rec_idx != [int(v) for v in picked]:
                raise Fail(f'起点 r={r} 的初中心下标与冻结种子重推不符')
            if [int(first[j]) for j in picked] != \
                    [int(v) for v in (s.get('init_row_index') or '').split('|')]:
                raise Fail(f'起点 r={r} 的初中心原行号不符')
            st, labels, centers, iters, inertia, hist = replay(A, uniq[picked], k, max_iter)
            if st != status:
                raise Fail(f'起点 r={r} 状态不符：文件 {status}，重放 {st}')
            if int(fin(s['iterations'], f'starts[{r}].iterations')) != iters:
                raise Fail(f'起点 r={r} 迭代数不符：文件 {s["iterations"]}，重放 {iters}')
            if inertia is not None:
                fi = fin(s['inertia'], f'starts[{r}].inertia')
                if abs(fi - inertia) > TOL_SEL * max(1.0, abs(inertia)):
                    raise Fail(f'起点 r={r} inertia 不符：文件 {fi!r}，重放 {inertia!r}')
            if status == 'converged':
                ci = int(fin(s.get('converged_iteration'), f'starts[{r}].converged_iteration'))
                if ci != iters:
                    raise Fail(f'起点 r={r} 收敛轮次 {ci} ≠ 迭代数 {iters}')
            rec = rounds.get(r, [])
            ok_rounds = [x for x in rec if x.get('status') == 'ok']
            prev_inertia = None
            for it, h in enumerate(hist, start=1):
                if h[1] != 'ok':
                    continue
                if it > len(ok_rounds):
                    raise Fail(f'起点 r={r} 缺少第 {it} 轮 label 记录')
                rd_it = ok_rounds[it - 1]
                fl = [int(v) for v in str(rd_it.get('labels', '')).split(',')]
                if len(fl) != A.shape[0]:
                    raise Fail(f'起点 r={r} 第 {it} 轮 label 数量 {len(fl)} ≠ n_fit')
                if fl != [int(v) for v in h[3]]:
                    raise Fail(f'起点 r={r} 第 {it} 轮 label 与重放不符')
                if set(fl) - set(range(k)):
                    raise Fail(f'起点 r={r} 第 {it} 轮 label 超出 0..{k - 1}')
                cur = fin(rd_it.get('inertia'), f'iterations[{r}#{it}].inertia')
                if abs(cur - h[2]) > TOL_SEL * max(1.0, abs(h[2])):
                    raise Fail(f'起点 r={r} 第 {it} 轮 inertia 与重放不符')
                if prev_inertia is not None and cur > prev_inertia + 1e-9 * max(1.0, cur):
                    raise Fail(f'起点 r={r} 第 {it} 轮目标值上升，Lloyd 轨迹不合法')
                prev_inertia = cur
                cen = rd_it.get('centers')
                if cen is None or len(cen) != k:
                    raise Fail(f'起点 r={r} 第 {it} 轮中心数量异常')
                fin_arr(cen, f'iterations[{r}#{it}].centers')
            results.append((r, status, inertia, labels, centers, iters))
        valid = [x for x in results if x[1] == 'converged']
        if not valid:
            raise Fail('没有任何收敛起点')
        best = min(x[2] for x in valid)
        chosen = min([x for x in valid if abs(x[2] - best) <= TIE_TOL], key=lambda x: x[0])
        sel_start = int(fin(km.get('selected_start'), 'selected_start'))
        if sel_start != chosen[0]:
            raise Fail(f'选中起点不符：文件 r={sel_start}，按最小 inertia（并列取最小 r）'
                       f'应为 r={chosen[0]}')
        sel_in = fin(km.get('selected_inertia'), 'selected_inertia')
        if abs(sel_in - chosen[2]) > TOL_SEL * max(1.0, abs(chosen[2])):
            raise Fail(f'选中起点 inertia 记录不符：文件 {sel_in!r}，重放 {chosen[2]!r}')
        vs = [int(v) for v in km.get('valid_starts') or []]
        if vs != [x[0] for x in valid]:
            raise Fail('valid_starts 与逐起点状态不一致')
        sc = km.get('status_counts') or {}
        if sum(int(fin(v, 'status_counts')) for v in sc.values()) != n_init:
            raise Fail('status_counts 之和 ≠ n_init')
        if int(fin(sc.get('converged', 0), 'status_counts.converged')) != len(valid):
            raise Fail('status_counts.converged 与收敛起点数不一致')
        self._chosen = chosen
        self._labels = chosen[3]
        self._centers = chosen[4]
        return (f'20 起点 {dict(sc)}；选中 r={chosen[0]}'
                f'（inertia={chosen[2]:.6f}，{chosen[5]} 轮收敛）；逐轮 label/目标/中心全核')

    # 8 分配 / 中心 / 目标
    def check_assignment(self):
        km = load_json(self.dir / 'kmeans_model.json')
        k = int(fin(km.get('k'), 'kmeans_model.k'))
        asg = rd(self.dir / 'assignments.csv')
        if [a['entry_id'].strip() for a in asg] != self._ids:
            raise Fail('assignments.csv 的 ID 或行序与 features.csv 不符')
        labels = np.array([int(fin(a['label'], f'assignments[{a["entry_id"]}].label'))
                           for a in asg])
        if not np.array_equal(labels, self._labels):
            raise Fail('assignments 的 label 与选中起点重放不符')
        if set(np.unique(labels).tolist()) != set(range(k)):
            raise Fail(f'簇号不完整：实际 {sorted(set(np.unique(labels).tolist()))}，应为 0..{k - 1}')
        A, centers = self._A, self._centers
        for j in range(k):
            m = labels == j
            if not m.any():
                raise Fail(f'簇 {j} 为空')
            if float(np.abs(A[m].mean(axis=0) - centers[j]).max()) > 1e-11:
                raise Fail(f'簇 {j} 的中心不是成员均值')
        d2 = ((A[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        bad = int((np.argmin(d2, axis=1) != labels).sum())
        if bad:
            raise Fail(f'{bad} 条记录不是分配到自己最近的中心（并列规则下应 0）')
        inertia = float(((A - centers[labels]) ** 2).sum())
        if abs(inertia - fin(km.get('selected_inertia'), 'selected_inertia')) > \
                TOL_SEL * max(1.0, abs(inertia)):
            raise Fail('inertia 重算不符')
        self._sizes = {int(j): int((labels == j).sum()) for j in range(k)}
        return (f'label 与重放一致；中心=成员均值；每条指向最近中心；'
                f'inertia={inertia:.6f}；簇大小 {self._sizes}')

    # 9 中心表（变换空间与逆变换）
    def check_centroids(self):
        md = load_json(self.dir / 'run_metadata.json')
        rows = rd(self.dir / 'centroids.csv')
        tr = [r for r in rows if r.get('space') == 'transformed']
        og = [r for r in rows if r.get('space') == 'original']
        k = int(fin(load_json(self.dir / 'kmeans_model.json').get('k'), 'kmeans_model.k'))
        if len(tr) != k or len(og) != k:
            raise Fail('centroids.csv 变换/原空间行数不符')
        if any(not r.get('unit_note') for r in rows):
            raise Fail('centroids.csv 缺少单位说明')
        mu = np.array([fin(v, 'metadata.mu') for v in md['mu']])
        sigma = np.array([fin(v, 'metadata.sigma') for v in md['sigma']])
        for j in range(k):
            c = np.array([cell(tr[j], f'dim{i + 1}', f'centroids.transformed[{j}]')
                          for i in range(4)])
            if float(np.abs(c - self._centers[j]).max()) > TOL_REL * max(
                    1.0, float(np.abs(self._centers[j]).max())):
                raise Fail(f'簇 {j} 的变换空间中心与重放不符（可能被舍入）')
            o = np.array([cell(og[j], f'dim{i + 1}', f'centroids.original[{j}]')
                          for i in range(4)])
            ref = c * sigma + mu if md.get('scale') == 'standardized' else c + mu
            if float(np.abs(o - ref).max()) > TOL_REL * max(1.0, float(np.abs(ref).max())):
                raise Fail(f'簇 {j} 的逆变换中心不符')
        return '变换空间中心与重放一致；逆变换回四特征原单位（1e-12 相对）'

    # 10 展示底表必须由 score 独立复算
    def check_projection(self):
        md = load_json(self.dir / 'run_metadata.json')
        proj = rd(self.dir / 'formula_projection.csv')
        fig = rd(self.dir / 'pca_figure_points.csv')
        cnt = {r['formula']: int(fin(r['count'], f'formula_counts[{r["formula"]}]'))
               for r in rd(self.dir / 'formula_counts.csv')}
        if len(cnt) != 14:
            raise Fail(f'formula_counts.csv 有 {len(cnt)} 个化学式，应为 14')
        if sum(cnt.values()) != int(fin(md['n_records_total'], 'n_records_total')):
            raise Fail(f'各化学式记录数之和 {sum(cnt.values())} ≠ n_records_total')
        # 由 assignments 的 fit 行 + scores 复算：每个 formula 取首条
        asg = rd(self.dir / 'assignments.csv')
        sc = rd(self.dir / 'scores.csv')
        if len(asg) != len(sc):
            raise Fail('assignments.csv 与 scores.csv 行数不一致')
        first = {}
        for a, s in zip(asg, sc):
            f = a['formula'].strip()
            first.setdefault(f, (int(fin(a['label'], 'label')), s))
        if len(first) != len(cnt):
            raise Fail(f'fit 行覆盖 {len(first)} 个化学式，与 formula_counts {len(cnt)} 不一致')
        cmax = max(cnt.values())
        for name, rows, pc_keys in [('formula_projection.csv', proj, ('PC1', 'PC2')),
                                    ('pca_figure_points.csv', fig, ('PC1', 'PC2'))]:
            if len(rows) != 14:
                raise Fail(f'{name} 有 {len(rows)} 行，展示坐标应为 14 个化学式（不是 379 行）')
            forms = [r['formula'] for r in rows]
            if len(set(forms)) != 14:
                raise Fail(f'{name} 的化学式有重复，未按 formula 去重')
            if sorted(forms) != sorted(cnt):
                raise Fail(f'{name} 的化学式集合与 formula_counts.csv 不一致')
            for r in rows:
                f = r['formula']
                if int(fin(r['count'], f'{name}[{f}].count')) != cnt[f]:
                    raise Fail(f'{name} 中 {f} 的 count 与记录数不符')
                lab = int(fin(r['label'], f'{name}[{f}].label'))
                if lab != first[f][0]:
                    raise Fail(f'{name} 中 {f} 的 label 与该式首条记录分配不符')
                for pc in pc_keys:
                    got = cell(r, pc, f'{name}[{f}]')
                    ref = fin(first[f][1][pc], f'scores[{f}].{pc}')
                    if abs(got - ref) > TOL_TAB * max(1.0, abs(ref)):
                        raise Fail(f'{name} 中 {f} 的 {pc}={got!r} 与 score {ref!r} 不符'
                                   f'（底表必须由 fit 结果复算）')
        # marker 半径严格 ∝ sqrt(count)
        ks = []
        for r in proj:
            rr = cell(r, 'marker_radius_px', f'projection[{r["formula"]}]')
            ks.append(rr / math.sqrt(cnt[r['formula']]))
        if max(ks) - min(ks) > 1e-11 * max(ks):
            raise Fail('marker_radius_px 与 sqrt(count) 不成比例，不能声称面积正比记录数')
        # 两张表必须互相一致
        pmap = {r['formula']: (cell(r, 'PC1', 'proj'), cell(r, 'PC2', 'proj')) for r in proj}
        for r in fig:
            p1, p2 = cell(r, 'PC1', 'fig'), cell(r, 'PC2', 'fig')
            if abs(p1 - pmap[r['formula']][0]) > 1e-12 * max(1.0, abs(p1)) or \
                    abs(p2 - pmap[r['formula']][1]) > 1e-12 * max(1.0, abs(p2)):
                raise Fail(f'两张展示表在 {r["formula"]} 上坐标不一致')
        sizes = {int(cell(r, 'label', 'proj')) for r in proj}
        if sizes != set(range(int(fin(md['k'], 'metadata.k')))):
            raise Fail(f'展示坐标的簇号集合 {sorted(sizes)} 不覆盖全部簇')
        return (f'两表 14 行；count 之和 {sum(cnt.values())}；PC1/PC2/label/count 与 score '
                f'独立复算一致；r/√n 波动 < 1e-11')

    # 11 元数据与泄漏边界
    def check_metadata(self):
        md = load_json(self.dir / 'run_metadata.json')
        pm = load_json(self.dir / 'pca_model.json')
        if md.get('protocol_version') != 'v1':
            raise Fail('协议版本不是 v1')
        bg = md.get('band_gap') or {}
        for key in ('used_for_fit', 'used_for_column_selection', 'used_for_k', 'used_for_seed'):
            if bg.get(key) is not False:
                raise Fail(f'metadata.band_gap.{key} 未声明为 False，违反无标签边界')
        if pm.get('whiten') is not False:
            raise Fail('禁止 whiten，但 pca_model 未声明 whiten=False')
        if list(md.get('feature_names', [])) != FEATURE_NAMES:
            raise Fail('特征名与冻结顺序不符')
        if int(fin(md.get('n_formula'), 'n_formula')) != 14:
            raise Fail(f'formula 数 {md["n_formula"]} ≠ 14')
        mode = md.get('mode')
        n_fit = int(fin(md['n_fit'], 'n_fit'))
        if mode == 'records' and n_fit != int(fin(md['n_records_total'], 'n_records_total')):
            raise Fail('records 模式 n_fit 应等于记录总数')
        if mode == 'formula_equal' and n_fit != 14:
            raise Fail('formula_equal 模式 n_fit 应为 14')
        if int(fin(md.get('k'), 'metadata.k')) != 3:
            raise Fail('metadata.k 必须为 3')
        return (f'{mode}/{md.get("scale")}，n_fit={n_fit}，'
                f'band_gap 未参与 fit/选列/K/seed')


# ── 比较（双侧都要先各自有效） ────────────────────────────────────────
def compare_dirs(a: Checker, b: Checker, report: Path | None):
    a_asg = rd(a.dir / 'assignments.csv')
    b_asg = rd(b.dir / 'assignments.csv')
    ai = [r['entry_id'].strip() for r in a_asg]
    bi = [r['entry_id'].strip() for r in b_asg]
    if ai != bi:
        raise Fail(f'两个结果目录的 fit 成员不一致（{len(ai)} vs {len(bi)} 条），'
                   f'不能直接比较；请确认两边是同一 mode')
    ma = load_json(a.dir / 'run_metadata.json')
    mb = load_json(b.dir / 'run_metadata.json')
    if ma.get('mode') != mb.get('mode'):
        raise Fail(f'两目录 mode 不同（{ma.get("mode")} vs {mb.get("mode")}），不可比')
    if ma.get('scale') == mb.get('scale'):
        raise Fail('两目录 scale 相同，没有跨尺度可比较的内容')
    la = [int(fin(r['label'], 'assignments.label')) for r in a_asg]
    lb = [int(fin(r['label'], 'assignments.label')) for r in b_asg]
    n = len(la)
    scope = 'ARI(14 式，fit14 真实成员)' if n == 14 else f'ARI({n} 成员，records)'
    m, ra, rb = cross_table(la, lb)
    value = ari(la, lb)
    lines = [f'比较：{a.dir.name}  vs  {b.dir.name}（n={n} 条成员）',
             f'指标：{scope} = {value!r}', '交叉计数（行=前者 label，列=后者 label）：',
             '        ' + ''.join(f'{f"c{c}":>8}' for c in rb) + f'{"合计":>8}']
    for i, r in enumerate(ra):
        lines.append(f'c{r:<6}' + ''.join(f'{int(m[i, j]):>8}' for j in range(len(rb)))
                     + f'{int(m[i].sum()):>8}')
    lines.append('簇号置换不改变 ARI；ARI 只表示两分区一致程度，无物理真值；')
    lines.append('两尺度 inertia 单位不同，不能据其大小判定哪种分组更好。')
    print('\n'.join(lines))

    # 核对上层正式比较表登记的 ARI（若存在）
    parent = a.dir.parent
    checked = []
    p = parent / 'formula_equal_comparison.csv'
    if n == 14 and p.exists():
        vals = {fin(r.get('ari_14_between_scales'), 'formula_equal_comparison.ari_14')
                for r in rd(p) if r.get('ari_14_between_scales')}
        if len(vals) != 1:
            raise Fail('formula_equal_comparison.csv 中 ari_14 记录不一致或缺失')
        if abs(vals.pop() - value) > 1e-12:
            raise Fail('formula_equal_comparison.csv 记的 ARI 与真实成员复算不符')
        checked.append('formula_equal_comparison.csv')
    idx_p = parent / 'run_index.json'
    if idx_p.exists():
        idx = load_json(idx_p)
        key = ('ari_379_records_raw_vs_standardized' if n == 379
               else 'ari_14_formula_equal_raw_vs_standardized')
        if idx.get(key) is not None:
            if abs(fin(idx[key], f'run_index.{key}') - value) > 1e-12:
                raise Fail(f'run_index.json 的 {key} 与真实成员复算不符')
            checked.append('run_index.json')
    if checked:
        print(f'[已核对正式比较表] {sorted(set(checked))}')

    if report is not None:
        # 独占创建：即便路径检查有竞态，也绝不覆盖任何已有文件
        with report.open('x', encoding='utf-8') as f:
            f.write('\n'.join(lines) + '\n')
        print(f'[报告已写入] {report}')
    return value


# ── 报告路径保护（任何写入之前） ──────────────────────────────────────
def guard_report_path(report: Path, dirs, files):
    rp = Path(report).expanduser().resolve()
    for d in dirs:
        d = Path(d).expanduser().resolve()
        if rp == d or d in rp.parents:
            raise SystemExit(f'[FAIL] 拒绝写入 --report：{rp}\n'
                             f'       该路径位于被查结果目录内（{d}）。'
                             f'checker 只读，报告必须写到独立位置。')
    for f in files:
        if rp == Path(f).expanduser().resolve():
            raise SystemExit(f'[FAIL] 拒绝写入 --report：{rp}\n'
                             f'       该路径就是数据/元素表本身，写入会破坏输入。')
    if rp.exists():
        raise SystemExit(f'[FAIL] 拒绝写入 --report：{rp}\n'
                         f'       目标已存在；本脚本不覆盖任何已有文件（含结果/代码/数据）。')
    if not rp.parent.exists():
        raise SystemExit(f'[FAIL] 拒绝写入 --report：{rp}\n'
                         f'       父目录不存在，请先确认输出位置。')
    return rp


def main(argv=None):
    ap = argparse.ArgumentParser(
        description='第10讲 结果独立自检（PCA / K-means / ARI），只读，不修改被查结果',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='示例：\n'
               '  python student_check.py --results student_runs/raw '
               '--data data/nomad_snapshot.csv --elements data/element_properties.csv\n'
               '  python student_check.py --results student_runs/standardized '
               '--compare student_runs/raw --data data/nomad_snapshot.csv '
               '--elements data/element_properties.csv\n')
    ap.add_argument('--results', required=True, help='待检查的结果目录（只读）')
    ap.add_argument('--compare', default=None, help='另一尺度结果目录（只读，两侧都完整核验）')
    ap.add_argument('--data', required=True, help='nomad_snapshot.csv 路径')
    ap.add_argument('--elements', required=True, help='element_properties.csv 路径')
    ap.add_argument('--report', default=None,
                    help='可选：把比较摘要写到独立新文件（不得落在结果目录内、不得覆盖已有文件）')
    args = ap.parse_args(argv)

    results = Path(args.results).expanduser().resolve()
    compare = Path(args.compare).expanduser().resolve() if args.compare else None
    data = Path(args.data).expanduser().resolve()
    elements = Path(args.elements).expanduser().resolve()

    if not results.is_dir():
        print(f'[FAIL] 结果目录不存在：{results}', file=sys.stderr)
        return 2
    if compare is not None and not compare.is_dir():
        print(f'[FAIL] --compare 目录不存在：{compare}', file=sys.stderr)
        return 2
    for d in [results, compare]:
        if d is None:
            continue
        miss = [f for f in REQUIRED if not (d / f).exists()]
        if miss:
            print(f'[FAIL] {d.name} 结构不完整，缺少 {miss}', file=sys.stderr)
            print('       拒绝在缺 manifest/模型/成员/底表的情况下放行。', file=sys.stderr)
            return 2

    # 报告路径必须在任何写入之前确定，且只写独立新文件
    report = None
    if args.report:
        report = guard_report_path(Path(args.report), [results, compare], [data, elements])

    ck = Checker(results, data, elements, tag='primary')
    p1, f1 = ck.run()
    p2, f2 = [], []
    ck2 = None
    if compare is not None:
        ck2 = Checker(compare, data, elements, tag='compare')
        p2, f2 = ck2.run()

    if compare is not None and not f1 and not f2:
        try:
            compare_dirs(ck2, ck, report)   # 左侧=compare 目录，右侧=primary，与打印口径一致
            ck.ok('两尺度成员比较', '两侧各自完整核验后，交叉表与 ARI 已独立复算')
        except Fail as exc:
            ck.fail('两尺度成员比较', str(exc))
        except OSError as exc:
            ck.fail('两尺度成员比较', f'报告写入失败：{exc}')

    total_pass = len(p1) + len(p2) + (1 if any(n == '两尺度成员比较' for n, _ in ck.passed) else 0)
    total_fail = len(f1) + len(f2) + len(ck.failed) - len(f1)
    print(f'\n== 汇总：primary 通过 {len(p1)} / 失败 {len(f1)}'
          + (f'；compare 通过 {len(p2)} / 失败 {len(f2)}' if compare else ''))
    if f1 or f2 or ck.failed:
        for name, detail in (f1 + f2 + ck.failed):
            print(f'   - {name}: {detail}')
        print('结论：结果不可信或比较对象无效，请按失败项修正后重跑（本脚本不会改你的结果文件）。')
        if report is not None:
            print('[注意] 因检查未全部通过，未写入 --report（避免留下误导性汇总）。')
        return 1
    print('结论：全部检查通过（仅表示结果自洽且符合冻结协议，不代表任何物理结论）。')
    return 0


if __name__ == '__main__':
    sys.exit(main())
