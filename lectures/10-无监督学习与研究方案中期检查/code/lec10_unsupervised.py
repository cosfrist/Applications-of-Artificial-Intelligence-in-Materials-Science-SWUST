#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第10讲 无监督学习：成分描述符的 PCA 与 K-means（冻结协议 v1）

本节实现严格对应《第10讲-Codex设计与WorkBuddy制作任务书.md》的
「冻结数据、探索对象与缩放协议 v1」「SVD-PCA 冻结实现」「K-means 与成员比较冻结实现」。

设计边界（必须遵守）
--------------------
* 输入只有四维成分描述符 X = [mean_Z, var_Z, mean_EN, range_EN]，顺序固定。
* PCA 与 K-means 使用**同一个** 4 维无标签变换空间 A；2 维只是投影，不在 2PC 上重聚类。
* band_gap 不参与列选择、K、轴、样本或 seed；它只在事后可选着色中使用，且核函数不收 y。
* 本讲的 fit 范围是描述性探索（全快照 / 14 式等权），**不产生监督性能结论**。
* 依赖仅 NumPy 与标准库；图输出自包含 SVG。

CLI
---
    python lec10_unsupervised.py --mode records --scale raw --output-dir student_runs/raw
    python lec10_unsupervised.py --mode records --scale standardized --output-dir student_runs/standardized
    python lec10_unsupervised.py --mode all --scale all --output-dir outputs

mode
    records        379 条记录等权（n_fit=379），描述这批输入
    formula_equal  14 个 formula 各取首条向量、每式等权（n_fit=14），只作权重敏感性对照
    all            两者都算
scale
    raw            仅中心化 A = X - mu
    standardized   标准化 A = (X - mu) / sigma（sigma 为 ddof=0 的总体标准差）
    all            两者都算
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

# ── 冻结常量 ──────────────────────────────────────────────────────────────
PROTOCOL_VERSION = 'v1'
FEATURE_NAMES = ['mean_Z', 'var_Z', 'mean_EN', 'range_EN']
FEATURE_ZH = ['平均原子序数 mean_Z', '原子序数加权方差 var_Z',
              '平均电负性 mean_EN', '电负性极差 range_EN']
FORMULA_TOKEN = re.compile(r'([A-Z][a-z]?)(\d*)')

MODE_CODE = {'records': 0, 'formula_equal': 1}
SCALE_CODE = {'raw': 0, 'standardized': 1}
SEED_BASE = 10010          # 起点种子基：SeedSequence([10010, mode_code, scale_code, r])
K_DEFAULT = 3              # 固定 K，仅教学分区
N_INIT_DEFAULT = 20        # 固定 20 个起点 r = 0..19
MAX_ITER_DEFAULT = 300
TIE_TOL = 1e-10            # 最小 inertia 并列容差（绝对差）
GAP_TOL = 1e-9             # 数值比对容差（仅用于报告一致性，不参与算法）

CLUSTER_COLORS = ['#0E3F8C', '#B26A00', '#2E7D32', '#B3261E', '#6B4FA0', '#0F7B8A']


# ── 基础工具 ──────────────────────────────────────────────────────────────
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def fnum(v, nd=10):
    """报告用数值：去掉 -0.0，保留可复核位数。"""
    if v is None:
        return None
    v = float(v)
    if abs(v) < 5e-16:
        return 0.0
    return float(f'{v:.{nd}f}')


def write_csv(path: Path, header, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in rows:
            w.writerow(r)


def write_json(path: Path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')


def write_jsonl(path: Path, records):
    with path.open('w', encoding='utf-8', newline='\n') as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')


# ── 数据：元素表、化学式解析、四维成分特征 ────────────────────────────────
def load_elements(path: Path) -> dict:
    """element_properties.csv：元素符号 → (Z, Pauling 电负性)。

    EN 为继承第 4 讲的教学近似值，不是权威数据源；本讲沿用同一张表。
    """
    if not path.exists():
        raise SystemExit(f'元素表不存在：{path}')
    out = {}
    with path.open(encoding='utf-8-sig', newline='') as f:
        for r in csv.DictReader(f):
            sym = (r.get('element') or '').strip()
            if not sym:
                continue
            z = float(r['Z'])
            en = float(r['electronegativity_pauling'])
            if not (math.isfinite(z) and math.isfinite(en)):
                raise SystemExit(f'元素表含非有限数：{sym}')
            out[sym] = (z, en)
    if not out:
        raise SystemExit(f'元素表为空：{path}')
    return out


def parse_formula(formula: str, elements: dict) -> dict:
    """整串必须被完全消费；未知元素、零/负计数、空式一律拒绝。"""
    if not formula:
        raise ValueError('空化学式')
    counts, pos = {}, 0
    while pos < len(formula):
        m = FORMULA_TOKEN.match(formula, pos)
        if not m:
            raise ValueError(f'化学式无法解析：{formula!r}（位置 {pos}）')
        sym, num = m.group(1), m.group(2)
        if sym not in elements:
            raise ValueError(f'未知元素 {sym}（化学式 {formula!r}）')
        n = int(num) if num else 1
        if n <= 0:
            raise ValueError(f'非正计数 {n}（化学式 {formula!r}）')
        counts[sym] = counts.get(sym, 0) + n
        pos = m.end()
    if not counts:
        raise ValueError(f'空化学式：{formula!r}')
    return counts


def features_from_counts(counts: dict, elements: dict) -> list:
    """四维成分特征，顺序 fixed。var_Z 为加权总体方差（不除 n-1）。"""
    syms = list(counts)
    n = np.array([counts[s] for s in syms], dtype=np.float64)
    frac = n / n.sum()
    z = np.array([elements[s][0] for s in syms], dtype=np.float64)
    en = np.array([elements[s][1] for s in syms], dtype=np.float64)
    mean_z = float((frac * z).sum())
    var_z = float((frac * (z - mean_z) ** 2).sum())        # 加权总体方差
    mean_en = float((frac * en).sum())
    range_en = float(en.max() - en.min())                  # 单元素式自然为 0
    return [mean_z, var_z, mean_en, range_en]


def load_records(data_path: Path, elements: dict) -> list:
    """按原行序读取；保留身份（entry_id、formula）。band_gap 仅作事后描述，不入 X。"""
    if not data_path.exists():
        raise SystemExit(f'数据文件不存在：{data_path}')
    rows, seen = [], set()
    with data_path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        need = {'formula', 'entry_id'}
        if not need.issubset({k.strip() for k in (reader.fieldnames or [])}):
            raise SystemExit(f'数据列不足，需要 {sorted(need)}，实际 {reader.fieldnames}')
        for i, r in enumerate(reader):
            eid = (r.get('entry_id') or '').strip()
            formula = (r.get('formula') or '').strip()
            if not eid:
                raise SystemExit(f'第 {i} 行 entry_id 为空')
            if eid in seen:
                raise SystemExit(f'重复 entry_id：{eid}（第 {i} 行）')
            seen.add(eid)
            try:
                feat = features_from_counts(parse_formula(formula, elements), elements)
            except ValueError as exc:
                raise SystemExit(f'第 {i} 行（entry_id={eid}）{exc}')
            if not all(math.isfinite(v) for v in feat):
                raise SystemExit(f'第 {i} 行特征出现非有限数：{feat}')
            gap_raw = (r.get('band_gap') or '').strip()
            try:
                gap = float(gap_raw) if gap_raw else None
                if gap is not None and not math.isfinite(gap):
                    gap = None
            except ValueError:
                gap = None
            rows.append({'row': i, 'entry_id': eid, 'formula': formula,
                         'band_gap': gap, 'x': feat})
    if not rows:
        raise SystemExit('数据为空')
    return rows


# ── 变换空间：raw / standardized ──────────────────────────────────────────
def fit_transform(X: np.ndarray, scale: str):
    """返回 (A, mu, sigma, zero_sigma_idx)。

    mu 为 fit 行各列均值；standardized 的 sigma 用 ddof=0 的总体标准差，
    零 sigma 列置 1 并记录标志（避免除零，且不改变该列数值）。
    """
    mu = X.mean(axis=0)
    if scale == 'raw':
        A = X - mu
        sigma = np.ones(X.shape[1], dtype=np.float64)
        zero_idx = []
    elif scale == 'standardized':
        sigma = np.sqrt(((X - mu) ** 2).mean(axis=0))     # ddof=0
        zero_idx = [int(j) for j, s in enumerate(sigma) if s == 0.0]
        sigma = sigma.copy()
        for j in zero_idx:
            sigma[j] = 1.0
        A = (X - mu) / sigma
    else:
        raise ValueError(scale)
    return A.astype(np.float64), mu, sigma, zero_idx


# ── SVD-PCA 冻结实现 ──────────────────────────────────────────────────────
def svd_pca(A: np.ndarray, n_fit: int):
    """float64 SVD；loadings=V=Vt.T；scores=T=A@V；符号规则固定；禁止 whiten。"""
    U, S, Vt = np.linalg.svd(A, full_matrices=False)
    V = Vt.T.copy()                       # 行=特征，列=PC
    T = A @ V                             # 等于 U * S
    # 符号规则：每列 V 的最大绝对元素（首个下标），若为负则该列 V 与 T 同乘 -1；
    # U 必须同列同步翻号，才能保证 A = U·diag(S)·Vᵀ 且 T = U·diag(S) 同时成立。
    for j in range(V.shape[1]):
        col = V[:, j]
        k = int(np.argmax(np.abs(col)))   # 首个最大绝对元素
        if col[k] < 0:
            V[:, j] = -col
            T[:, j] = -T[:, j]
            U[:, j] = -U[:, j]
    s2 = S ** 2
    tss = float(s2.sum())
    total_var = tss / (n_fit - 1) if n_fit > 1 else float('nan')
    explained = s2 / (n_fit - 1) if n_fit > 1 else np.full_like(s2, np.nan)
    if tss <= 0.0:
        pve = np.full_like(s2, np.nan)    # 全零 A：PVE 不定义，明确置 null
        pve_note = '全零变换空间 A：PVE 不定义（TSS=0），不做除零，返回 null。'
    else:
        pve = s2 / tss
        pve_note = ('PVE_j = S_j^2 / sum_k S_k^2；explained_variance_j = S_j^2/(n_fit-1)；'
                    'n_fit-1 为样本方差约定（ISLP 式12.8—12.11 用 1/n，PVE 相同）。')
    t_us = float(np.abs(T - U * S).max()) if S.size else 0.0
    return {'U': U, 'S': S, 'V': V, 'T': T, 's2': s2, 'tss': tss,
            'explained': explained, 'pve': pve, 'pve_note': pve_note,
            'total_variance': total_var, 't_us_maxdiff': t_us}


def reconstruct(A: np.ndarray, T: np.ndarray, V: np.ndarray, n_pc: int = 2):
    """A_hat = T[:, :2] @ V[:, :2].T；RSS2/TSS 应等于 1 - PVE1 - PVE2。"""
    Ahat = T[:, :n_pc] @ V[:, :n_pc].T
    resid = A - Ahat
    rss2 = float((resid ** 2).sum())
    tss = float((A ** 2).sum())
    ratio = rss2 / tss if tss > 0 else float('nan')
    return Ahat, rss2, tss, ratio


# ── K-means 冻结实现 ──────────────────────────────────────────────────────
def kmeans(A: np.ndarray, k: int, n_init: int, max_iter: int,
           mode_code: int, scale_code: int):
    """单一起点失败即标 failed_empty 并继续；全部失败则明确报错。

    分配用直接差分平方和，argmin 取最小中心下标（精确并列规则）；
    中心为所分配记录的全部均值；只有本轮 label 与上轮完全相同才算收敛。
    """
    n = A.shape[0]
    uniq, first_idx = np.unique(A, axis=0, return_index=True)
    n_unique = uniq.shape[0]
    if k < 1:
        raise ValueError('K 必须 >= 1')
    if k > n_unique:
        raise ValueError(f'K={k} 超过唯一坐标数 {n_unique}，会必然产生空簇，拒绝')
    starts, rounds = [], []
    for r in range(n_init):
        ss = np.random.SeedSequence([SEED_BASE, mode_code, scale_code, r])
        rng = np.random.default_rng(ss)
        picked = rng.choice(n_unique, size=k, replace=False)     # 按抽出顺序作初中心
        centers = uniq[picked].copy()
        init_rows = [int(first_idx[j]) for j in picked]
        entry = {'start': r, 'mode_code': mode_code, 'scale_code': scale_code,
                 'status': 'running', 'iterations': 0,
                 'init_unique_idx': [int(v) for v in picked],
                 'init_row_index': init_rows,
                 'inertia': None, 'converged_iteration': None}
        prev_labels = None
        for it in range(1, max_iter + 1):
            diff = A[:, None, :] - centers[None, :, :]
            dist2 = np.einsum('ijk,ijk->ij', diff, diff)         # 直接差分平方和
            labels = np.argmin(dist2, axis=1)                    # 并列取最小下标
            new_centers = np.empty_like(centers)
            empty = []
            for j in range(k):
                mask = labels == j
                if not mask.any():
                    empty.append(j)
                    continue
                new_centers[j] = A[mask].mean(axis=0)
            if empty:
                entry.update(status='failed_empty', iterations=it,
                             empty_clusters=empty)
                rounds.append({'start': r, 'iter': it, 'status': 'failed_empty',
                               'empty_clusters': empty,
                               'labels': _labels_str(labels)})
                break
            # 目标值按「本轮 label + 更新后中心」计算，即最终解的目标。
            # 完整 float64 保留，不做任何四舍五入：选解必须用真实最小值 + 绝对容差。
            inertia = float(((A - new_centers[labels]) ** 2).sum())
            rounds.append({'start': r, 'iter': it, 'status': 'ok',
                           'inertia': inertia,
                           'center_shift': float(np.abs(new_centers - centers).max()),
                           'labels': _labels_str(labels),
                           'centers': [[float(v) for v in row] for row in new_centers]})
            entry['inertia'] = inertia
            entry['iterations'] = it
            converged = prev_labels is not None and np.array_equal(labels, prev_labels)
            centers = new_centers
            prev_labels = labels.copy()
            if converged:
                entry.update(status='converged', converged_iteration=it)
                break
        else:
            entry.update(status='failed_max_iter', iterations=max_iter)
            rounds.append({'start': r, 'iter': max_iter,
                           'status': 'failed_max_iter', 'labels': _labels_str(labels)})
        starts.append(entry)
    valid = [s for s in starts if s['status'] == 'converged']
    if not valid:
        raise RuntimeError('全部起点均未得到有效解（空簇或未收敛），拒绝输出')
    best = min(s['inertia'] for s in valid)
    # 先取真实最小值，绝对差 ≤ 1e-10 者取最小 r（避免链式容差漂移）
    cands = [s for s in valid if abs(s['inertia'] - best) <= TIE_TOL]
    chosen = min(cands, key=lambda s: s['start'])
    return {'starts': starts, 'rounds': rounds, 'selected': chosen,
            'n_unique': int(n_unique), 'valid_count': len(valid)}


def _labels_str(labels: np.ndarray) -> str:
    return ','.join(str(int(v)) for v in labels)


def replay_start(A: np.ndarray, init_centers: np.ndarray, max_iter: int, k: int):
    """按冻结规则重放单一起点（供自检/教学演示），返回 (status, labels, centers, iters, rounds)。"""
    centers = init_centers.copy()
    prev = None
    last_labels = None
    for it in range(1, max_iter + 1):
        diff = A[:, None, :] - centers[None, :, :]
        dist2 = np.einsum('ijk,ijk->ij', diff, diff)
        labels = np.argmin(dist2, axis=1)
        new_centers = np.empty_like(centers)
        for j in range(k):
            mask = labels == j
            if not mask.any():
                return 'failed_empty', labels, centers, it, None
            new_centers[j] = A[mask].mean(axis=0)
        inertia = float(((A - new_centers[labels]) ** 2).sum())
        converged = prev is not None and np.array_equal(labels, prev)
        centers, prev, last_labels = new_centers, labels.copy(), labels.copy()
        if converged:
            return 'converged', labels, centers, it, inertia
    return 'failed_max_iter', last_labels, centers, max_iter, \
        float(((A - centers[last_labels]) ** 2).sum())


# ── ARI ───────────────────────────────────────────────────────────────────
def _comb2(x: int) -> int:
    return x * (x - 1) // 2


def adjusted_rand(a, b) -> float:
    """调整兰德指数（Σcomb(n_ij,2) 形式）。

    分母为 0 时：两分区等价（仅编号置换）返回 1；否则该情形下 ARI 无定义，报错；
    n<2 直接拒绝。ARI 只表示两个分区的一致程度，没有物理真值含义。
    """
    a = list(a)
    b = list(b)
    if len(a) != len(b):
        raise ValueError('两个分区的长度不一致')
    n = len(a)
    if n < 2:
        raise ValueError('n<2 时 ARI 无定义，拒绝计算')
    table = {}
    ra, rb = {}, {}
    for x, y in zip(a, b):
        table[(x, y)] = table.get((x, y), 0) + 1
        ra[x] = ra.get(x, 0) + 1
        rb[y] = rb.get(y, 0) + 1
    sum_ij = sum(_comb2(v) for v in table.values())
    sum_a = sum(_comb2(v) for v in ra.values())
    sum_b = sum(_comb2(v) for v in rb.values())
    total = _comb2(n)
    expected = sum_a * sum_b / total if total else 0.0
    max_index = 0.5 * (sum_a + sum_b)
    denom = max_index - expected
    if abs(denom) < 1e-15:
        if _same_partition(a, b):
            return 1.0
        raise ValueError('ARI 分母为 0（两分区退化），且分区不等价：该情形下 ARI 无定义')
    return float((sum_ij - expected) / denom)


def _same_partition(a, b) -> bool:
    """仅编号置换意义下的等价判定。"""
    fwd, back = {}, {}
    for x, y in zip(a, b):
        if x in fwd and fwd[x] != y:
            return False
        if y in back and back[y] != x:
            return False
        fwd[x] = y
        back[y] = x
    return True


def contingency_matrix(a, b):
    """返回 (矩阵, 行标签(升序), 列标标(升序))。"""
    ra = sorted(set(a))
    rb = sorted(set(b))
    m = np.zeros((len(ra), len(rb)), dtype=int)
    ia = {v: i for i, v in enumerate(ra)}
    ib = {v: i for i, v in enumerate(rb)}
    for x, y in zip(a, b):
        m[ia[x], ib[y]] += 1
    return m, ra, rb


# ── 自包含 SVG ────────────────────────────────────────────────────────────
def _svg_scatter(points, counts, labels, k, pve1, pve2, title, out_path: Path):
    """14 个展示坐标的 PCA 散点；面积编码记录数，颜色编码簇号。不抖动。"""
    W, H = 760, 470
    L, R, T, B = 78, 210, 46, 62
    pw, ph = W - L - R, H - T - B
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)
    px = (x1 - x0) * 0.10 or 1.0
    py = (y1 - y0) * 0.10 or 1.0
    x0, x1, y0, y1 = x0 - px, x1 + px, y0 - py, y1 + py

    def sx(v):
        return L + (v - x0) / (x1 - x0) * pw

    def sy(v):
        return T + ph - (v - y0) / (y1 - y0) * ph

    cmax = max(counts) if counts else 1
    rmax = 12.0   # r = rmax*sqrt(n/n_max) ⇒ 面积严格正比于记录数

    def radius(n):
        return rmax * math.sqrt(n / cmax)
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
             f'viewBox="0 0 {W} {H}" font-family="Microsoft YaHei, PingFang SC, sans-serif">',
             f'<rect width="{W}" height="{H}" fill="#FFFFFF"/>',
             f'<text x="{L}" y="28" font-size="16" fill="#0E3F8C" font-weight="bold">{title}</text>']
    # 网格与刻度
    for i in range(6):
        gx = x0 + (x1 - x0) * i / 5
        gyv = y0 + (y1 - y0) * i / 5
        parts.append(f'<line x1="{sx(gx):.1f}" y1="{T}" x2="{sx(gx):.1f}" y2="{T + ph}" '
                     f'stroke="#E6EBF2" stroke-width="1"/>')
        parts.append(f'<line x1="{L}" y1="{sy(gyv):.1f}" x2="{L + pw}" y2="{sy(gyv):.1f}" '
                     f'stroke="#E6EBF2" stroke-width="1"/>')
        parts.append(f'<text x="{sx(gx):.1f}" y="{T + ph + 18}" font-size="11" '
                     f'fill="#6B7889" text-anchor="middle">{gx:.2f}</text>')
        parts.append(f'<text x="{L - 8}" y="{sy(gyv) + 4:.1f}" font-size="11" '
                     f'fill="#6B7889" text-anchor="end">{gyv:.2f}</text>')
    parts.append(f'<line x1="{L}" y1="{T + ph}" x2="{L + pw}" y2="{T + ph}" stroke="#B8C2D0"/>')
    parts.append(f'<line x1="{L}" y1="{T}" x2="{L}" y2="{T + ph}" stroke="#B8C2D0"/>')
    if x0 < 0 < x1:
        parts.append(f'<line x1="{sx(0):.1f}" y1="{T}" x2="{sx(0):.1f}" y2="{T + ph}" '
                     f'stroke="#C9D2E0" stroke-dasharray="4 4"/>')
    if y0 < 0 < y1:
        parts.append(f'<line x1="{L}" y1="{sy(0):.1f}" x2="{L + pw}" y2="{sy(0):.1f}" '
                     f'stroke="#C9D2E0" stroke-dasharray="4 4"/>')
    # 点（面积 ∝ 记录数）
    for (xv, yv), c, lb in zip(points, counts, labels):
        r = radius(c)
        color = CLUSTER_COLORS[lb % len(CLUSTER_COLORS)]
        parts.append(f'<circle cx="{sx(xv):.1f}" cy="{sy(yv):.1f}" r="{r:.2f}" '
                     f'fill="{color}" fill-opacity="0.55" stroke="{color}" stroke-width="1.4"/>')
    # 图例
    lx = L + pw + 26
    parts.append(f'<text x="{lx}" y="{T + 6}" font-size="12" fill="#3A4759" '
                 f'font-weight="bold">颜色=簇号（无物理语义）</text>')
    for j in range(k):
        yy = T + 28 + j * 22
        parts.append(f'<rect x="{lx}" y="{yy - 9}" width="12" height="12" rx="2" '
                     f'fill="{CLUSTER_COLORS[j % len(CLUSTER_COLORS)]}" fill-opacity="0.65" '
                     f'stroke="{CLUSTER_COLORS[j % len(CLUSTER_COLORS)]}"/>')
        parts.append(f'<text x="{lx + 20}" y="{yy}" font-size="12" fill="#3A4759">簇 {j}</text>')
    ly = T + 28 + k * 22 + 12
    parts.append(f'<text x="{lx}" y="{ly}" font-size="12" fill="#3A4759" '
                 f'font-weight="bold">面积 ∝ 记录数</text>')
    parts.append(f'<text x="{lx}" y="{ly + 16}" font-size="10" fill="#6B7889">'
                 f'r = 12·√(n/n_max)</text>')
    for i, c in enumerate([1, cmax // 4 or 1, cmax // 2 or 1, cmax]):
        yy = ly + 38 + i * 20
        r = radius(c)
        parts.append(f'<circle cx="{lx + 8}" cy="{yy - 4}" r="{r:.2f}" fill="#6B7889" '
                     f'fill-opacity="0.45" stroke="#6B7889"/>')
        parts.append(f'<text x="{lx + 24}" y="{yy}" font-size="11" fill="#6B7889">{c}</text>')
    base = ly + 38 + 4 * 20 + 12
    parts.append(f'<text x="{lx}" y="{base}" font-size="11" fill="#B26A00">'
                 f'显示 14 个化学式坐标；</text>')
    parts.append(f'<text x="{lx}" y="{base + 16}" font-size="11" fill="#B26A00">'
                 f'底层拟合 n 为记录数，</text>')
    parts.append(f'<text x="{lx}" y="{base + 32}" font-size="11" fill="#B26A00">'
                 f'图上 14 点不等于 14 个样本。</text>')
    parts.append(f'<text x="{L + pw / 2:.1f}" y="{H - 16}" font-size="13" fill="#3A4759" '
                 f'text-anchor="middle">PC1（PVE {pve1 * 100:.1f}%）</text>')
    parts.append(f'<text x="18" y="{T + ph / 2:.1f}" font-size="13" fill="#3A4759" '
                 f'text-anchor="middle" transform="rotate(-90 18 {T + ph / 2:.1f})">'
                 f'PC2（PVE {pve2 * 100:.1f}%）</text>')
    parts.append('</svg>')
    out_path.write_text('\n'.join(parts), encoding='utf-8')


def _svg_pve_bar(pve, cumulative, title, out_path: Path):
    W, H = 760, 380
    L, R, T, B = 78, 40, 46, 66
    pw, ph = W - L - R, H - T - B
    n = len(pve)
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
             f'viewBox="0 0 {W} {H}" font-family="Microsoft YaHei, PingFang SC, sans-serif">',
             f'<rect width="{W}" height="{H}" fill="#FFFFFF"/>',
             f'<text x="{L}" y="28" font-size="16" fill="#0E3F8C" font-weight="bold">{title}</text>']
    for i in range(5):
        v = i / 4
        yy = T + ph - v * ph
        parts.append(f'<line x1="{L}" y1="{yy:.1f}" x2="{L + pw}" y2="{yy:.1f}" '
                     f'stroke="#E6EBF2"/>')
        parts.append(f'<text x="{L - 8}" y="{yy + 4:.1f}" font-size="11" fill="#6B7889" '
                     f'text-anchor="end">{v * 100:.0f}%</text>')
    bw = pw / n * 0.5
    for i, v in enumerate(pve):
        cx = L + pw / n * (i + 0.5)
        h = max(0.0, v) * ph
        parts.append(f'<rect x="{cx - bw / 2:.1f}" y="{T + ph - h:.1f}" width="{bw:.1f}" '
                     f'height="{h:.1f}" fill="#0E3F8C" fill-opacity="0.85"/>')
        parts.append(f'<text x="{cx:.1f}" y="{T + ph - h - 6:.1f}" font-size="11" '
                     f'fill="#1F2937" text-anchor="middle">{v * 100:.1f}%</text>')
        parts.append(f'<text x="{cx:.1f}" y="{T + ph + 18}" font-size="12" fill="#3A4759" '
                     f'text-anchor="middle">PC{i + 1}</text>')
        parts.append(f'<text x="{cx:.1f}" y="{T + ph + 34}" font-size="11" fill="#6B7889" '
                     f'text-anchor="middle">累计 {cumulative[i] * 100:.1f}%</text>')
    parts.append(f'<line x1="{L}" y1="{T + ph}" x2="{L + pw}" y2="{T + ph}" stroke="#B8C2D0"/>')
    parts.append(f'<text x="{L + pw / 2:.1f}" y="{H - 12}" font-size="12" fill="#3A4759" '
                 f'text-anchor="middle">单成分解释方差占比 PVE（S²/ΣS²）</text>')
    parts.append('</svg>')
    out_path.write_text('\n'.join(parts), encoding='utf-8')


# ── 分支计算 ──────────────────────────────────────────────────────────────
def fit_rows_for(records, mode):
    """返回 fit 用的行集合：records=全部；formula_equal=14 式字典序首条。"""
    if mode == 'records':
        return list(records)
    if mode == 'formula_equal':
        chosen = {}
        for r in records:                                  # 保留原行序，取每式首条
            chosen.setdefault(r['formula'], r)
        return [chosen[f] for f in sorted(chosen)]          # 14 式字典序
    raise ValueError(mode)


def run_branch(records, mode, scale, k, n_init, max_iter):
    fit_rows = fit_rows_for(records, mode)
    X = np.array([r['x'] for r in fit_rows], dtype=np.float64)
    n_fit = X.shape[0]
    A, mu, sigma, zero_idx = fit_transform(X, scale)
    pca = svd_pca(A, n_fit)
    if not np.all(np.isfinite(pca['pve'])):
        raise RuntimeError('变换空间全零，PVE 不定义：请检查输入，不做除零')
    km = kmeans(A, k, n_init, max_iter, MODE_CODE[mode], SCALE_CODE[scale])
    sel = km['selected']
    # 重放选中起点，取最终中心与标签（同时校验与搜索一致）
    ss = np.random.SeedSequence([SEED_BASE, MODE_CODE[mode], SCALE_CODE[scale], sel['start']])
    rng = np.random.default_rng(ss)
    uniq, first_idx = np.unique(A, axis=0, return_index=True)
    picked = rng.choice(uniq.shape[0], size=k, replace=False)
    init_centers = uniq[picked]
    status, labels, centers, iters, inertia = replay_start(A, init_centers, max_iter, k)
    if status != 'converged' or abs(inertia - sel['inertia']) > 1e-9:
        raise RuntimeError('选中起点重放与搜索结果不一致，拒绝输出')
    Ahat, rss2, tss, ratio = reconstruct(A, pca['T'], pca['V'], 2)
    return {'fit_rows': fit_rows, 'X': X, 'A': A, 'mu': mu, 'sigma': sigma,
            'zero_idx': zero_idx, 'pca': pca, 'km': km, 'labels': labels,
            'centers': centers, 'iters': iters, 'inertia': inertia,
            'Ahat': Ahat, 'rss2': rss2, 'tss': tss, 'ratio': ratio,
            'n_fit': n_fit, 'n_unique': km['n_unique']}


def map_labels(records, branch, mode):
    """把分支标签映射到全部 379 行（成员比较用；fit 范围单独标注）。"""
    if mode == 'records':
        return {r['entry_id']: int(lb) for r, lb in zip(branch['fit_rows'], branch['labels'])}
    # formula_equal：按化学式把 14 行标签展开到同式的所有记录
    per_formula = {r['formula']: int(lb)
                   for r, lb in zip(branch['fit_rows'], branch['labels'])}
    return {r['entry_id']: per_formula.get(r['formula'], -1) for r in records}


# ── 输出 ──────────────────────────────────────────────────────────────────
def _rf(v):
    """机器可读数值：Python float（JSON 写全精度，不截断）。"""
    return float(v)


def _rp(v):
    """CSV 单元格：repr(float) 往返无损，保留完整可复算精度。"""
    return repr(float(v))


def emit_branch(out: Path, records, mode, scale, br, k, n_init, max_iter,
                shas, timings):
    """单分支输出。机器文件保留完整 float64 精度；可读位数只在 PPT/讲义里做。"""
    out.mkdir(parents=True, exist_ok=True)
    pca, km, X, A = br['pca'], br['km'], br['X'], br['A']
    n_pc = A.shape[1]
    sel = km['selected']
    lab_by_id = map_labels(records, br, mode)
    fit_ids = {r['entry_id'] for r in br['fit_rows']}

    # features.csv（fit 行的四特征，保持 fit 行序）
    write_csv(out / 'features.csv', ['entry_id', 'formula'] + FEATURE_NAMES,
              [[r['entry_id'], r['formula']] + [_rp(v) for v in r['x']]
               for r in br['fit_rows']])
    # scores.csv（全部 4 个 score，不截断）
    write_csv(out / 'scores.csv', ['entry_id'] + [f'PC{i + 1}' for i in range(n_pc)],
              [[r['entry_id']] + [_rp(v) for v in row]
               for r, row in zip(br['fit_rows'], pca['T'])])
    # pca_summary.csv
    rows = []
    cum = 0.0
    for j in range(n_pc):
        cum += float(pca['pve'][j])
        rows.append([j + 1, _rp(pca['S'][j]), _rp(pca['explained'][j]),
                     _rp(pca['pve'][j]), _rp(cum)])
    write_csv(out / 'pca_summary.csv',
              ['component', 'singular_value', 'explained_variance', 'pve', 'cumulative_pve'],
              rows)
    # pca_model.json
    write_json(out / 'pca_model.json', {
        'method': 'numpy.linalg.svd(A, full_matrices=False)',
        'dtype': 'float64',
        'precision_note': '模型文件保存完整 Python float（JSON 全精度），不做可读性舍入；'
                          'PPT/讲义才按可读位数格式化',
        'n_fit': br['n_fit'],
        'n_features': n_pc,
        'singular_values': [_rf(v) for v in pca['S']],
        'loadings_V_rows_features_cols_pc': [[_rf(v) for v in row] for row in pca['V']],
        'explained_variance': [_rf(v) for v in pca['explained']],
        'pve': [_rf(v) for v in pca['pve']],
        'cumulative_pve': [_rf(sum(pca['pve'][:j + 1])) for j in range(n_pc)],
        'total_variance': _rf(pca['total_variance']),
        'sign_rule': '每列 V 取最大绝对元素的首个下标；其值为负则该列 V、T、U 同步乘 -1',
        'u_policy': 'U 已按同一规则同步翻号，满足 A = U·diag(S)·Vᵀ 且 T = U·diag(S)；'
                    'U 不落盘（仅内部使用），其一致性在本文件 t_us_maxdiff 中给出',
        't_us_maxdiff': _rf(pca['t_us_maxdiff']),
        'whiten': False,
        'definitions': {
            'loadings': 'V（行=特征，列=主成分）= Vt.T，单位向量',
            'scores': 'T = A @ V = U·diag(S)',
            'explained_variance': 'S^2 / (n_fit - 1)（样本方差约定；ISLP 式12.8—12.11 用 1/n，PVE 相同）',
            'pve': 'S^2 / sum(S^2)',
            'reconstruction': 'A_hat2 = T[:, :2] @ V[:, :2].T',
        },
        'pve_definition_note': pca['pve_note'],
        'degenerate_note': '相同奇异值的子空间允许不同正交基；验收比投影/重建，不逐元素比零空间方向。',
    })
    # reconstruction_summary.json
    write_json(out / 'reconstruction_summary.json', {
        'n_pc_used': 2,
        'rss2': _rf(br['rss2']),
        'tss': _rf(br['tss']),
        'rss2_over_tss': _rf(br['ratio']),
        'one_minus_pve12': _rf(1.0 - float(pca['pve'][0]) - float(pca['pve'][1])),
        'identity_abs_diff': _rf(abs(br['ratio'] - (1.0 - float(pca['pve'][0])
                                                   - float(pca['pve'][1])))),
        'original_space_note': ('raw：A 的原坐标 = 重建坐标 + mu（混合量纲，不标 eV）；'
                                'standardized：还需乘 sigma 还原'),
        'n_fit': br['n_fit'],
    })
    # kmeans_model.json
    status_count = {}
    for s in km['starts']:
        status_count[s['status']] = status_count.get(s['status'], 0) + 1
    write_json(out / 'kmeans_model.json', {
        'k': k, 'n_init': n_init, 'max_iter': max_iter,
        'seed_scheme': f'default_rng(SeedSequence([{SEED_BASE}, mode_code, scale_code, r]))，'
                       f'r=0..{n_init - 1}',
        'mode_code': MODE_CODE[mode], 'scale_code': SCALE_CODE[scale],
        'n_fit': br['n_fit'], 'n_unique_coords': km['n_unique'],
        'space': f'4 维变换空间 A（{scale}，与 PCA 同一 A，不在 2PC 上重聚类）',
        'objective': 'inertia = sum_i || A_i - center[label_i] ||^2',
        'tie_rule': 'argmin 取最小中心下标；精确并列不随机化',
        'empty_cluster_rule': '任一轮出现空簇 → 该起点 failed_empty 并停止，不填虚构中心',
        'stop_rule': f'本轮 label 与上轮完全相同才 converged；达到 {max_iter} 轮未稳定标 failed_max_iter',
        'selection': f'仅在 converged 起点中取真实最小 inertia（float64 全精度，不先舍入）；'
                     f'绝对差 <= {TIE_TOL} 时取最小 r；选后不重排中心/标签',
        'precision_note': '目标值/中心/轨迹均以 float64 全精度保存；舍入只在展示层',
        'selected_start': sel['start'],
        'selected_inertia': _rf(sel['inertia']),
        'selected_iterations': sel['converged_iteration'],
        'status_counts': status_count,
        'valid_starts': [s['start'] for s in km['starts'] if s['status'] == 'converged'],
        'center_order_preserved': True,
        'cluster_id_note': '簇号无物理语义；编号置换不改变分区',
        'is_inertia_note': 'ISLP 式12.17 的成对目标 = 2 × 本讲 inertia，数值不可混用',
    })
    # assignments.csv（fit 行）
    write_csv(out / 'assignments.csv', ['entry_id', 'formula', 'label'],
              [[r['entry_id'], r['formula'], int(lb)]
               for r, lb in zip(br['fit_rows'], br['labels'])])
    # centroids.csv（变换空间 + 逆变换）
    unit_t = ('转换后为标准化单位（标准差）' if scale == 'standardized'
              else 'raw 分支 A = X - mu，混合量纲：Z, Z^2, Pauling, Pauling')
    unit_o = '逆变换回四特征原单位：mean_Z(Z), var_Z(Z^2), mean_EN(Pauling), range_EN(Pauling)'
    cent_rows = []
    for j in range(k):
        c = br['centers'][j]
        orig = c * br['sigma'] + br['mu'] if scale == 'standardized' else c + br['mu']
        cent_rows.append(['transformed', j] + [_rp(v) for v in c] + [unit_t])
    for j in range(k):
        c = br['centers'][j]
        orig = c * br['sigma'] + br['mu'] if scale == 'standardized' else c + br['mu']
        cent_rows.append(['original', j] + [_rp(v) for v in orig] + [unit_o])
    write_csv(out / 'centroids.csv',
              ['space', 'label', 'dim1', 'dim2', 'dim3', 'dim4', 'unit_note'],
              cent_rows)
    # starts.csv（inertia 全精度；选择已用 float64 完成）
    write_csv(out / 'starts.csv',
              ['start', 'status', 'iterations', 'inertia', 'converged_iteration',
               'init_unique_idx', 'init_row_index', 'selected'],
              [[s['start'], s['status'], s['iterations'],
                _rp(s['inertia']) if s['inertia'] is not None else '',
                s['converged_iteration'] if s['converged_iteration'] else '',
                '|'.join(str(v) for v in s['init_unique_idx']),
                '|'.join(str(v) for v in s['init_row_index']),
                'yes' if s['start'] == sel['start'] else '']
               for s in km['starts']])
    # iterations.jsonl（每轮 label、更新后中心、目标，全精度）
    write_jsonl(out / 'iterations.jsonl', [
        {'start': rd['start'], 'iter': rd['iter'], 'status': rd['status'],
         'inertia': rd.get('inertia'),
         'center_shift': rd.get('center_shift'),
         'centers': rd.get('centers'), 'labels': rd.get('labels')}
        for rd in km['rounds']])
    # formula_counts.csv
    counts = {}
    for r in records:
        counts.setdefault(r['formula'], []).append(r['entry_id'])
    write_csv(out / 'formula_counts.csv', ['formula', 'count', 'first_entry_id', 'label'],
              [[f, len(v), v[0], lab_by_id.get(v[0], -1)] for f, v in sorted(counts.items())])
    # 展示坐标：每个 formula 一个坐标（同式记录四特征完全相同，取原行序首条），
    # 面积 ∝ 记录数。全部 379 条 score/assignment 已保存在 scores.csv / assignments.csv。
    per_formula, seen_f = [], set()
    for r, row in zip(br['fit_rows'], pca['T']):
        f = r['formula']
        if f in seen_f:
            continue
        seen_f.add(f)
        per_formula.append((f, len(counts[f]), row))
    per_formula.sort(key=lambda t: t[0])
    cmax = max(c for _, c, _ in per_formula)
    write_csv(out / 'formula_projection.csv',
              ['formula', 'count', 'PC1', 'PC2', 'label', 'marker_radius_px', 'area_note'],
              [[f, c, _rp(v[0]), _rp(v[1]), lab_by_id.get(counts[f][0], -1),
                repr(12.0 * math.sqrt(c / cmax)),
                'r = 12*sqrt(n/n_max)，面积严格正比于记录数；同式记录四特征相同故坐标重合']
               for f, c, v in per_formula])
    # 图与图底表
    pts = [(float(v[0]), float(v[1])) for _, _, v in per_formula]
    cnts = [c for _, c, _ in per_formula]
    labs = [lab_by_id.get(counts[f][0], -1) for f, _, _ in per_formula]
    _svg_scatter(pts, cnts, labs, k, float(pca['pve'][0]), float(pca['pve'][1]),
                 f'{mode} / {scale}：PC1—PC2（显示 {len(pts)} 个化学式坐标，拟合 n={br["n_fit"]}）',
                 out / 'pca_scatter.svg')
    cum = [float(sum(pca['pve'][:j + 1])) for j in range(n_pc)]
    _svg_pve_bar([float(v) for v in pca['pve']], cum,
                 f'{mode} / {scale}：四主成分 PVE', out / 'pve_bar.svg')
    write_csv(out / 'pca_figure_points.csv',
              ['formula', 'count', 'PC1', 'PC2', 'label', 'pve1', 'pve2', 'source'],
              [[f, c, _rp(v[0]), _rp(v[1]), lab_by_id.get(counts[f][0], -1),
                _rp(pca['pve'][0]), _rp(pca['pve'][1]),
                f'scores.csv（fit n={br["n_fit"]}）；同式取首条坐标、count 为该式记录数']
               for f, c, v in per_formula])

    # run_metadata.json
    write_json(out / 'run_metadata.json', {
        'lecture': '第10讲 无监督学习与研究方案中期检查',
        'protocol_version': PROTOCOL_VERSION,
        'generated_at_utc': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'generated_at_beijing': datetime.now().astimezone().strftime('%Y-%m-%d %H:%M:%S %z'),
        'mode': mode, 'mode_code': MODE_CODE[mode],
        'scale': scale, 'scale_code': SCALE_CODE[scale],
        'versions': {'python': platform.python_version(),
                     'numpy': np.__version__,
                     'platform': platform.platform()},
        'versions_note': 'NumPy 跨版本只承诺数值容差与分区等价，不承诺逐字节一致',
        'data': shas,
        'n_records_total': len(records),
        'n_formula': len({r['formula'] for r in records}),
        'n_fit': br['n_fit'],
        'fit_scope': ('全部 379 条记录等权（描述性探索，不是封存验证）' if mode == 'records'
                      else '14 个 formula 字典序首条、每式等权（仅作输入权重敏感性对照）'),
        'fit_entry_ids_head': [r['entry_id'] for r in br['fit_rows'][:5]],
        'fit_entry_ids_count': len(fit_ids),
        'display_projection_note': 'formula_projection.csv / pca_figure_points.csv 为 14 个化学式展示坐标；'
                                   '全部 fit 行的 score 在 scores.csv，全部成员 label 在 assignments.csv',
        'feature_names': FEATURE_NAMES,
        'feature_names_zh': FEATURE_ZH,
        'feature_order': '固定，不因数据或标签调整',
        'mu': [_rf(v) for v in br['mu']],
        'sigma': [_rf(v) for v in br['sigma']],
        'sigma_ddof': 0 if scale == 'standardized' else None,
        'zero_sigma_columns': br['zero_idx'],
        'transform': ('A = X - mu（仅中心化）' if scale == 'raw'
                      else 'A = (X - mu) / sigma，sigma 为 ddof=0 总体标准差；零 sigma 置 1'),
        'precision_note': 'μ/σ 等模型量保存完整 float；展示位数在 PPT/讲义中另行格式化',
        'band_gap': {'used_for_fit': False, 'used_for_column_selection': False,
                     'used_for_k': False, 'used_for_seed': False,
                     'note': 'band_gap 已是 eV 计算带隙，本讲不参与任何 fit/选择；'
                             '如需着色仅为事后描述'},
        'k': k, 'n_init': n_init, 'max_iter': max_iter,
        'seed': {'base': SEED_BASE, 'scheme': 'SeedSequence([10010, mode_code, scale_code, r])'},
        'timings_sec': timings,
        'cost_note': '单分支 CPU 离线运行，耗时见 timings_sec；无网络调用',
    })
    return lab_by_id


# ── 主流程 ────────────────────────────────────────────────────────────────
def _formula_partition(labels_by_id, records, branch_key):
    """14 式分区：按字典序 formula 各取首条记录的真实 label（fit14 的成员本身）。

    这是 formula_equal 分支的**真实成员**，不是把 379 映射后再算；
    与「records vs formula_equal 映射到 379」的 ARI 是不同样本范围，必须分开报。
    """
    first = {}
    for r in records:
        first.setdefault(r['formula'], r['entry_id'])
    formulas = sorted(first)
    return formulas, [labels_by_id[branch_key][first[f]] for f in formulas]


def emit_comparisons(out_root: Path, info, labels_by_branch, records):
    """按实际存在的分支写比较表；缺哪一支就只写能写的，绝不无条件索引 records。"""
    ids = [r['entry_id'] for r in records]
    rec_pair = [k for k in [('records', 'raw'), ('records', 'standardized')]
                if k in labels_by_branch]
    fe_pair = [k for k in [('formula_equal', 'raw'), ('formula_equal', 'standardized')]
               if k in labels_by_branch]
    res = {'ari_379': None, 'ari_14': None, 'ari_cross': {}, 'files': []}

    # A. records 两尺度：3×3 交叉计数 + ARI(379 成员)
    if len(rec_pair) == 2:
        la = [labels_by_branch[rec_pair[0]][i] for i in ids]
        lb = [labels_by_branch[rec_pair[1]][i] for i in ids]
        m, ra, rb = contingency_matrix(la, lb)
        write_csv(out_root / 'contingency.csv',
                  ['raw_label\\standardized_label'] + [f'std_{c}' for c in rb] + ['row_total'],
                  [[f'raw_{r}'] + [int(v) for v in m[i]] + [int(m[i].sum())]
                   for i, r in enumerate(ra)] +
                  [['col_total'] + [int(m[:, j].sum()) for j in range(m.shape[1])]
                   + [int(m.sum())]])
        res['ari_379'] = adjusted_rand(la, lb)
        res['files'].append('contingency.csv')

    # B. formula_equal 两尺度：真实 14 式成员 ARI(14)
    if len(fe_pair) == 2:
        f1, la = _formula_partition(labels_by_branch, records, fe_pair[0])
        f2, lb = _formula_partition(labels_by_branch, records, fe_pair[1])
        if f1 != f2:
            raise RuntimeError('两 formula_equal 分支的化学式序列不一致，拒绝计算 ARI(14)')
        m, ra, rb = contingency_matrix(la, lb)
        write_csv(out_root / 'contingency_formula_equal.csv',
                  ['raw_label\\standardized_label'] + [f'std_{c}' for c in rb] + ['row_total'],
                  [[f'raw_{r}'] + [int(v) for v in m[i]] + [int(m[i].sum())]
                   for i, r in enumerate(ra)] +
                  [['col_total'] + [int(m[:, j].sum()) for j in range(m.shape[1])]
                   + [int(m.sum())]])
        res['ari_14'] = adjusted_rand(la, lb)
        res['files'].append('contingency_formula_equal.csv')

    # C. 同尺度下 records vs formula_equal（映射回 379 后的成员比较，compare379）
    for scale in ('raw', 'standardized'):
        a, b = ('records', scale), ('formula_equal', scale)
        if a in labels_by_branch and b in labels_by_branch:
            res['ari_cross'][scale] = adjusted_rand(
                [labels_by_branch[a][i] for i in ids],
                [labels_by_branch[b][i] for i in ids])

    # D. scale_comparison.csv：优先 records 两尺度；否则用 formula_equal 两尺度
    pair = rec_pair if len(rec_pair) == 2 else fe_pair
    if len(pair) == 2:
        is_rec = pair[0][0] == 'records'
        scope = ('records 模式，n=379 全部记录；raw 与 standardized 单位不同，只并列不判优'
                 if is_rec else
                 'formula_equal 模式，n_fit=14 每式等权；inertia 不可与 fit379 直接比')
        rows = []
        for metric, label in [('pve1', 'PC1 PVE'), ('pve2', 'PC2 PVE'),
                              ('cum2', 'PC1+PC2 累计 PVE'), ('rss2_over_tss', 'RSS2/TSS'),
                              ('inertia', 'inertia（不可跨尺度比优劣）'),
                              ('selected_start', '选中起点 r'),
                              ('valid_starts', '有效起点数'), ('n_fit', 'n_fit')]:
            rows.append([label,
                         _rp(info[f'{pair[0][0]}_{pair[0][1]}'][metric]),
                         _rp(info[f'{pair[1][0]}_{pair[1][1]}'][metric]), scope])
        if is_rec and res['ari_379'] is not None:
            rows.append(['ARI(379 成员, raw vs standardized)', _rp(res['ari_379']), '',
                         'n=379 全部记录成员；簇号置换不变；无物理真值'])
        if (not is_rec) and res['ari_14'] is not None:
            rows.append(['ARI(14 式, raw vs standardized)', _rp(res['ari_14']), '',
                         'n=14 个化学式各一次（fit14 真实成员）；与 379 映射 ARI 样本不同'])
        write_csv(out_root / 'scale_comparison.csv',
                  ['metric', 'raw', 'standardized', 'scope_and_note'], rows)
        res['files'].append('scale_comparison.csv')

    # E. formula_equal_comparison.csv（只要有 formula_equal 分支就写，另表不覆盖主结果）
    fe_rows = []
    for scale in ('raw', 'standardized'):
        kk = f'formula_equal_{scale}'
        if kk not in info:
            continue
        fe_rows.append([
            scale, info[kk]['n_fit'],
            _rp(info[kk]['pve'][0]), _rp(info[kk]['pve'][1]),
            _rp(info[kk]['cum2']), _rp(info[kk]['rss2_over_tss']),
            _rp(info[kk]['inertia']), info[kk]['selected_start'],
            'fit14 每式等权；inertia 单位与 fit379 不同，不可直接比优劣',
            _rp(res['ari_14']) if res['ari_14'] is not None else '',
            _rp(res['ari_cross'].get(scale)) if scale in res['ari_cross'] else '',
            '第10列 n=14（两 14 式分区）；第11列 n=379（fit14 标签映射回记录后与 records 比）',
        ])
    if fe_rows:
        write_csv(out_root / 'formula_equal_comparison.csv',
                  ['scale', 'n_fit', 'pve1', 'pve2', 'cum2', 'rss2_over_tss',
                   'inertia', 'selected_start', 'note',
                   'ari_14_between_scales', 'ari_379_records_vs_formula_equal',
                   'ari_note'], fe_rows)
        res['files'].append('formula_equal_comparison.csv')

    # F. 图底表：所有已算分支的 PVE
    pve_rows = []
    for key, v in info.items():
        if isinstance(v, dict) and 'pve' in v:
            for j, p in enumerate(v['pve']):
                pve_rows.append([key, j + 1, _rp(p), _rp(sum(v['pve'][:j + 1]))])
    if pve_rows:
        write_csv(out_root / 'pve_comparison.csv',
                  ['branch', 'component', 'pve', 'cumulative_pve'], pve_rows)
        res['files'].append('pve_comparison.csv')

    # G. run_index.json
    write_json(out_root / 'run_index.json', {
        'protocol_version': PROTOCOL_VERSION,
        'generated_at_beijing': datetime.now().astimezone().strftime('%Y-%m-%d %H:%M:%S %z'),
        'branches': info,
        'branch_dirs': {k: k for k in info},
        'ari_379_records_raw_vs_standardized': res['ari_379'],
        'ari_14_formula_equal_raw_vs_standardized': res['ari_14'],
        'ari_379_records_vs_formula_equal': res['ari_cross'],
        'comparison_files': res['files'],
        'notes': [
            'fit 对象是这批输入（描述性探索），不是封存验证，不产生监督性能结论。',
            'PCA 与 K-means 使用同一个 4 维 A；2 维仅投影，不在 2PC 上重聚类。',
            'inertia 单位随尺度改变，不能跨尺度比较优劣。',
            'ARI(14) 用 14 个化学式的真实分区；ARI(379) 用全部记录成员，两者样本数不同。',
            'formula_equal 为 fit14 等权对照，不与 379 主结果混用。',
        ],
    })
    res['files'].append('run_index.json')
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(
        description='第10讲 无监督学习：四维成分描述符的 PCA 与 K-means（冻结协议 v1）',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''mode：
  records        379 条记录等权（n_fit=379）
  formula_equal  14 个 formula 各取首条、每式等权（n_fit=14），仅权重敏感性
  all            两者都算
scale：
  raw            仅中心化 A = X - mu
  standardized   标准化 A = (X - mu)/sigma（ddof=0）
  all            两者都算
（mode×scale 的 9 种组合均受支持：多分支时另写比较表，单分支只写该分支。）

学生主命令（在 code 目录执行，不改 K/n_init/seed）：
  python lec10_unsupervised.py --mode records --scale raw --output-dir student_runs/raw
  python lec10_unsupervised.py --mode records --scale standardized --output-dir student_runs/standardized

课前完整（输出目录必须为空）：
  python lec10_unsupervised.py --mode all --scale all --output-dir outputs
''')
    here = Path(__file__).resolve().parent
    ap.add_argument('--data', default=str(here / 'data'), help='数据目录（默认本包 data/）')
    ap.add_argument('--elements', default=None,
                    help='元素表路径（默认 <data>/element_properties.csv）')
    ap.add_argument('--mode', default='records', choices=['records', 'formula_equal', 'all'])
    ap.add_argument('--scale', default='raw', choices=['raw', 'standardized', 'all'])
    ap.add_argument('--output-dir', default=None, help='输出目录（必须为空或不存在）')
    ap.add_argument('--k', type=int, default=K_DEFAULT,
                    help=f'簇数，默认 {K_DEFAULT}（仅教学分区）')
    ap.add_argument('--n-init', type=int, default=N_INIT_DEFAULT,
                    help=f'起点数，默认 {N_INIT_DEFAULT}')
    ap.add_argument('--max-iter', type=int, default=MAX_ITER_DEFAULT,
                    help=f'单起点最大轮数，默认 {MAX_ITER_DEFAULT}')
    args = ap.parse_args(argv)

    data_dir = Path(args.data).expanduser().resolve()
    data_path = data_dir / 'nomad_snapshot.csv'
    elem_path = Path(args.elements).expanduser().resolve() if args.elements \
        else data_dir / 'element_properties.csv'
    out_root = Path(args.output_dir).expanduser().resolve() if args.output_dir \
        else (here / 'outputs')
    if out_root.exists() and any(out_root.iterdir()):
        raise SystemExit(f'输出目录非空：{out_root}\n'
                         f'本脚本不提供 --force 覆盖；请换新目录（重复运行请另开目录）。')

    t0 = time.perf_counter()
    elements = load_elements(elem_path)
    records = load_records(data_path, elements)
    t_load = time.perf_counter() - t0
    shas = {'nomad_snapshot.csv': sha256_file(data_path),
            'element_properties.csv': sha256_file(elem_path),
            'data_dir': str(data_dir)}
    if len({r['entry_id'] for r in records}) != len(records):
        raise SystemExit('entry_id 不唯一，拒绝输出')

    modes = ['records', 'formula_equal'] if args.mode == 'all' else [args.mode]
    scales = ['raw', 'standardized'] if args.scale == 'all' else [args.scale]
    single = (len(modes) == 1 and len(scales) == 1)
    out_root.mkdir(parents=True, exist_ok=True)

    print(f'[lec10] 数据 {len(records)} 条记录 / '
          f'{len({r["formula"] for r in records})} 个 formula；'
          f'K={args.k} n_init={args.n_init} max_iter={args.max_iter}')
    print(f'[lec10] mode={modes} scale={scales} → {out_root}')

    labels_by_branch, info = {}, {}
    for mode in modes:
        for scale in scales:
            t1 = time.perf_counter()
            br = run_branch(records, mode, scale, args.k, args.n_init, args.max_iter)
            lab = emit_branch(out_root if single else out_root / f'{mode}_{scale}',
                              records, mode, scale, br, args.k, args.n_init,
                              args.max_iter, shas,
                              {'load_data_sec': round(t_load, 3),
                               'branch_total_sec': round(time.perf_counter() - t1, 3)})
            labels_by_branch[(mode, scale)] = lab
            pve = [float(v) for v in br['pca']['pve']]
            info[f'{mode}_{scale}'] = {
                'n_fit': br['n_fit'], 'pve': pve, 'pve1': pve[0], 'pve2': pve[1],
                'cum2': pve[0] + pve[1],
                'rss2_over_tss': br['ratio'], 'inertia': br['inertia'],
                'selected_start': br['km']['selected']['start'],
                'selected_iterations': br['iters'],
                'valid_starts': br['km']['valid_count'],
                'n_unique': br['n_unique'],
            }
            print(f'  [{mode}/{scale}] n_fit={br["n_fit"]} '
                  f'PVE1={pve[0] * 100:.4f}% PVE2={pve[1] * 100:.4f}% '
                  f'累计={100 * (pve[0] + pve[1]):.4f}% '
                  f'RSS/TSS={br["ratio"]:.6f} '
                  f'选中起点 r={br["km"]["selected"]["start"]} '
                  f'inertia={br["inertia"]:.6f} 有效起点={br["km"]["valid_count"]}'
                  f' | T−U·S maxdiff={br["pca"]["t_us_maxdiff"]:.3e}')

    if not single:
        res = emit_comparisons(out_root, info, labels_by_branch, records)
        if res['ari_379'] is not None:
            print(f'  [records] ARI(raw, standardized) = {res["ari_379"]!r}（n=379 记录成员）')
        if res['ari_14'] is not None:
            print(f'  [formula_equal] ARI(raw, standardized) = {res["ari_14"]!r}'
                  f'（n=14 化学式真实成员）')
        for scale, v in res['ari_cross'].items():
            print(f'  [{scale}] ARI(records vs formula_equal→379) = {v!r}（n=379，compare379）')
        print(f'  [比较表] {res["files"]}')
    print(f'[lec10] 完成，总耗时 {time.perf_counter() - t0:.2f} s')
    return 0


if __name__ == '__main__':
    sys.exit(main())
