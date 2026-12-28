#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 5 讲 code_v5 核心一：一维周期结构的图构造（仅标准库）。

输入是一份**明确写出**的 JSON 教学结构，不是 CIF/POSCAR 解析器：
  晶格长度 a（Å）、节点 id 与分数坐标、节点特征、严格截断 r_cut（Å）。

输出（写到 --out 指定的新目录）：
  nodes.csv      节点表：id, frac, x_angstrom, feature
  edges.csv      有向边表：src, dst, shift_n, distance_angstrom
  edges_undirected.csv  无向去重表：i, j, canonical_n, directed_count
  renumber.md    重编号：边多重集合 + 节点特征映射 + 一层消息等变 + 图级读出
  messages.csv   一层共享求和消息（h' = h + Σ h_j）与图级读出
  failures.md    两个错误做法的对照（漏 PBC、按 (i,j) 去重）
  run.md         人读的运行记录（含资源界限与单位口径）
  workflow.json  版本、输入/代码/输出 SHA、结果计数

约定（写进输出，不靠口头）：
  · 坐标单位固定 Å。`unit` 只接受 angstrom / Å / A 等写法；**nm 不静默换算**，请先乘 10。
  · 节点分数坐标 frac ∈ [0, 1)，笛卡尔坐标 x = frac · a。
  · 有向边 (i, j, n) 表示 j 的第 n 个周期像：d = |x_j + n·a − x_i|。
  · 严格 0 < d < r_cut；只排除 i == j 且 n == 0 的零距离自环。
  · 同一节点的非零像（n ≠ 0）在该像落入截断内时是不同几何邻居；只有 (i, j, n) 完全相同才是重复。
  · n 的搜索范围由 r_cut 与 a 推出，不允许手写 [-1, 0, 1]。

数值与资源界限（教学规模，不是生产规模）：
  · 每个乘法、累加、求和、平均都必须保持有限；出现 inf/NaN 直接失败，不发布半套结果。
  · 枚举前先按「节点对 × 平移候选」估算工作量；超过 MAX_CANDIDATE_CHECKS 直接拒绝，
    不会先跑几亿次再报错。
  · 教学上限：节点 ≤ 2000、有向边 ≤ 200000、候选检查 ≤ 2000000、r_cut ≤ 100 Å。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
import sys
import tempfile
import time
from pathlib import Path

VERSION = "1.1.0"

MAX_NODES = 2000
MAX_EDGES = 200000
MAX_CANDIDATE_CHECKS = 2000000
MAX_CUTOFF = 100.0
MAX_LATTICE = 1.0e6
MAX_SHIFT = 200000
MIN_LATTICE = 1e-6

UNIT_OK = {
    "angstrom": "angstrom",
    "ångström": "angstrom",
    "ang": "angstrom",
    "å": "angstrom",
    "a": "angstrom",
}


class SpecError(Exception):
    """输入规格不合法。"""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _finite(value, what: str) -> float:
    """转 float 并核有限。超大整数转 float 会 OverflowError，必须显式报 SpecError。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SpecError(f"{what} 必须是数值，收到 {value!r}")
    try:
        f = float(value)
    except OverflowError as exc:
        raise SpecError(f"{what} 超出双精度可表示范围（收到超大整数 {value!r}）") from exc
    if not math.isfinite(f):
        raise SpecError(f"{what} 必须是有限数，收到 {value!r}")
    return f


def _unit(raw) -> str:
    """只接受 Å 的写法；不接受时给明确错误，不做静默换算。"""
    if not isinstance(raw, str):
        raise SpecError(f"unit 必须是字符串（如 'angstrom'），收到 {raw!r}")
    key = raw.strip().lower()
    if key in UNIT_OK:
        return "angstrom"
    if key == "nm" or key == "nanometer":
        raise SpecError(
            "unit='nm' 不被静默接受：本核心按 Å 计算并按 Å 输出。"
            "请先把晶格与截断数值乘 10 换成 Å，或删掉 unit 使用默认 angstrom")
    raise SpecError(
        f"未知单位 {raw!r}：只支持 angstrom / Å / A（本核心不换算其它单位）")


def load_spec(path: Path) -> dict:
    try:
        text = path.read_text(encoding="utf-8-sig")
    except FileNotFoundError as exc:
        raise SpecError(f"结构输入文件不存在：{path}") from exc
    except IsADirectoryError as exc:
        raise SpecError(f"结构输入路径是目录，不是文件：{path}") from exc
    try:
        raw = json.loads(text)
    except json.JSONDecodeError as exc:
        raise SpecError(f"JSON 解析失败（第 {exc.lineno} 行）：{exc.msg}") from exc
    if not isinstance(raw, dict):
        raise SpecError("顶层必须是对象")

    dim = raw.get("dim", 1)
    if isinstance(dim, bool) or not isinstance(dim, int):
        raise SpecError(f"dim 必须是整数 1（布尔值不算整数），收到 {dim!r}")
    if dim != 1:
        raise SpecError(f"本核心只处理一维周期结构，收到 dim={dim!r}")

    lattice = raw.get("lattice")
    if not isinstance(lattice, list) or len(lattice) != 1:
        raise SpecError("一维结构的 lattice 必须是长度为 1 的数组，例如 [2.0]")
    a = _finite(lattice[0], "lattice[0]")
    if a < MIN_LATTICE:
        raise SpecError(f"晶格长度必须 ≥ {MIN_LATTICE} Å，收到 {a!r}")
    if a > MAX_LATTICE:
        raise SpecError(f"晶格长度 {a} Å 超出本核心上限 {MAX_LATTICE} Å")

    cutoff = _finite(raw.get("cutoff"), "cutoff")
    if cutoff <= 0:
        raise SpecError(f"截断半径必须为正，收到 {cutoff!r}")
    if cutoff > MAX_CUTOFF:
        raise SpecError(f"截断半径 {cutoff} Å 超出本核心上限 {MAX_CUTOFF} Å")

    raw_nodes = raw.get("nodes")
    if not isinstance(raw_nodes, list) or not raw_nodes:
        raise SpecError("nodes 必须是非空数组")
    if len(raw_nodes) > MAX_NODES:
        raise SpecError(f"节点数 {len(raw_nodes)} 超过教学上限 {MAX_NODES}")

    nodes = []
    seen = set()
    for idx, item in enumerate(raw_nodes):
        if not isinstance(item, dict):
            raise SpecError(f"nodes[{idx}] 必须是对象")
        nid = item.get("id")
        if not isinstance(nid, str) or not nid.strip():
            raise SpecError(f"nodes[{idx}].id 必须是非空字符串")
        nid = nid.strip()
        if nid in seen:
            raise SpecError(f"节点 id 重复：{nid!r}")
        seen.add(nid)
        frac = item.get("frac")
        if not isinstance(frac, list) or len(frac) != 1:
            raise SpecError(f"节点 {nid} 的 frac 必须是长度为 1 的数组")
        f = _finite(frac[0], f"节点 {nid} 的 frac")
        if not (0.0 <= f < 1.0):
            raise SpecError(f"节点 {nid} 的分数坐标必须落在 [0, 1)，收到 {f!r}")
        feat = _finite(item.get("feature", 1.0), f"节点 {nid} 的 feature")
        nodes.append({"id": nid, "frac": f, "feature": feat})

    return {
        "name": str(raw.get("name") or path.stem),
        "unit": _unit(raw.get("unit", "angstrom")),
        "a": a,
        "cutoff": cutoff,
        "nodes": nodes,
        "source_note": str(raw.get("note") or ""),
    }


def _mul(x: float, y: float, what: str) -> float:
    v = x * y
    if not math.isfinite(v):
        raise SpecError(f"{what} 溢出为非有限数（{x!r} × {y!r}）")
    return v


def _add(x: float, y: float, what: str) -> float:
    v = x + y
    if not math.isfinite(v):
        raise SpecError(f"{what} 溢出为非有限数（{x!r} + {y!r}）；请降低特征量级")
    return v


def shift_range(a: float, cutoff: float) -> int:
    """充分覆盖所需的整数像范围：|n| ≤ ceil(r_cut / a) + 1。"""
    return int(math.ceil(cutoff / a)) + 1


def build_edges(spec: dict):
    a = spec["a"]
    cutoff = spec["cutoff"]
    nodes = spec["nodes"]
    nmax = shift_range(a, cutoff)

    # 先按「节点对 × 平移候选」估工作量，再决定是否枚举；不先跑几亿次再报错。
    n = len(nodes)
    checks = n * n * (2 * nmax + 1)
    if checks > MAX_CANDIDATE_CHECKS:
        raise SpecError(
            f"枚举规模过大：{n} 个节点 × {2 * nmax + 1} 个像 ≈ {checks} 次候选检查，"
            f"超过教学上限 {MAX_CANDIDATE_CHECKS}。请缩小截断或节点数。"
            "（本核心不做生产规模的邻居搜索）")
    if nmax > MAX_SHIFT:
        raise SpecError(
            f"由 r_cut / a 推出的像范围 |n| ≤ {nmax} 超过上限 {MAX_SHIFT}；"
            "请增大晶格或减小截断")

    xs = [_mul(node["frac"], a, f"节点 {node['id']} 的笛卡尔坐标") for node in nodes]
    edges = []
    for i, ni in enumerate(nodes):
        xi = xs[i]
        for j, nj in enumerate(nodes):
            xj = xs[j]
            for shift in range(-nmax, nmax + 1):
                if i == j and shift == 0:
                    continue
                off = _mul(shift, a, "像位移 n·a")
                delta = xj + off - xi
                if not math.isfinite(delta):
                    raise SpecError("距离计算溢出为非有限数")
                d = abs(delta)
                if 0.0 < d < cutoff:
                    edges.append({"src": ni["id"], "dst": nj["id"], "n": shift, "d": d})
                    if len(edges) > MAX_EDGES:
                        raise SpecError(
                            f"有向边数超过教学上限 {MAX_EDGES}，请缩小截断或节点数")
    edges.sort(key=lambda e: (e["src"], e["dst"], e["n"]))
    return edges, nmax


def undirected_pairs(edges):
    """按 min((i,j,n),(j,i,−n)) 规范方向。

    `directed_count` = 归一到这条无向周期边的有向边条数（正常为 2：两个方向各一条）。
    它**不是**说同一条无向边又额外有多重性。
    """
    counts = {}
    for e in edges:
        i, j, n = e["src"], e["dst"], e["n"]
        key = (i, j, n) if (i, j, n) <= (j, i, -n) else (j, i, -n)
        counts[key] = counts.get(key, 0) + 1
    out = [{"i": k[0], "j": k[1], "n": k[2], "directed_count": v}
           for k, v in counts.items()]
    out.sort(key=lambda e: (e["i"], e["j"], e["n"]))
    return out


def message_pass(spec: dict, edges):
    h = {n["id"]: n["feature"] for n in spec["nodes"]}
    agg = {nid: 0.0 for nid in h}
    for e in edges:
        agg[e["src"]] = _add(agg[e["src"]], h[e["dst"]], f"节点 {e['src']} 的邻居消息聚合")
    new = {nid: _add(h[nid], agg[nid], f"节点 {nid} 的更新") for nid in h}
    total = 0.0
    for nid in [n["id"] for n in spec["nodes"]]:
        total = _add(total, new[nid], "图级读出 sum")
    return h, agg, new, total


def parse_perm(text: str | None, ids: list) -> tuple:
    """解析 --perm。要求是 ids 上的双射：每个旧 id 恰好出现一次，值集合等于 ids。"""
    if text is None:
        return {ids[i]: ids[(i + 1) % len(ids)] for i in range(len(ids))}, "默认循环置换"
    mapping = {}
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" not in part:
            raise SpecError(f"--perm 片段 {part!r} 缺少冒号，格式如 A:B,B:A")
        old, new = (s.strip() for s in part.split(":", 1))
        if not old or not new:
            raise SpecError(f"--perm 片段 {part!r} 有空 id")
        if old not in ids:
            raise SpecError(f"--perm 的键 {old!r} 不在节点表中")
        if old in mapping:
            raise SpecError(f"--perm 的键 {old!r} 重复")
        mapping[old] = new
    missing = [i for i in ids if i not in mapping]
    if missing:
        raise SpecError(f"--perm 缺少节点：{', '.join(missing)}（必须是完整双射）")
    values = list(mapping.values())
    unknown = [v for v in values if v not in ids]
    if unknown:
        raise SpecError(f"--perm 的值 {unknown!r} 不在节点表中")
    if len(set(values)) != len(ids):
        raise SpecError("--perm 的值有重复，不是双射")
    return mapping, "命令行 --perm"


def renumber(spec: dict, edges, perm_map: dict, h1: dict, total: float):
    """按 perm_map: 旧 id → 新 id 重排，核对边、节点特征与一层消息的完整等变。"""
    new_nodes = []
    for node in spec["nodes"]:
        new_nodes.append({"id": perm_map[node["id"]], "frac": node["frac"],
                          "feature": node["feature"]})
    new_spec = dict(spec)
    new_spec["nodes"] = sorted(new_nodes, key=lambda x: x["id"])
    new_edges, _ = build_edges(new_spec)

    mapped = sorted(((perm_map[e["src"]], perm_map[e["dst"]], e["n"], round(e["d"], 12))
                     for e in edges))
    got = sorted(((e["src"], e["dst"], e["n"], round(e["d"], 12)) for e in new_edges))
    edges_equal = mapped == got

    feat_old = {n["id"]: n["feature"] for n in spec["nodes"]}
    feat_new = {n["id"]: n["feature"] for n in new_spec["nodes"]}
    feat_equal = all(feat_new[perm_map[i]] == feat_old[i] for i in feat_old)

    # 重新在新图上跑一次消息传递，才是独立核对（而不是把旧 h′ 按名字抄一遍）
    _, _, h1_recomputed, total_new = message_pass(new_spec, new_edges)
    msg_equal = all(abs(h1_recomputed[perm_map[i]] - h1[i]) <= 1e-12 for i in h1)
    readout_equal = abs(total_new - total) <= 1e-12
    return {
        "spec": new_spec,
        "edges": new_edges,
        "edges_equal": edges_equal,
        "feat_equal": feat_equal,
        "msg_equal": msg_equal,
        "readout_equal": readout_equal,
        "mapped": mapped,
        "got": got,
        "h1_old": h1,
        "h1_new": h1_recomputed,
        "total_old": total,
        "total_new": total_new,
    }


def failure_modes(spec: dict, edges):
    a = spec["a"]
    cutoff = spec["cutoff"]
    nodes = spec["nodes"]
    # 错误做法一：只读中心晶胞（漏 PBC）
    no_pbc = []
    for i, ni in enumerate(nodes):
        xi = ni["frac"] * a
        for j, nj in enumerate(nodes):
            if i == j:
                continue
            d = abs(nj["frac"] * a - xi)
            if 0.0 < d < cutoff:
                no_pbc.append((ni["id"], nj["id"], 0, d))
    # 错误做法二：按 (i, j) 去重（把不同像当成重复）
    dedup = {}
    for e in edges:
        dedup.setdefault((e["src"], e["dst"]), e)
    dedup_edges = list(dedup.values())
    return no_pbc, dedup_edges


def write_csv(path: Path, header, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def run(input_path: Path, out_dir: Path, perm: str | None, keep_temp: bool) -> int:
    spec = load_spec(input_path)
    if out_dir.exists():
        raise SpecError(f"输出目录已存在，拒绝覆盖：{out_dir}（换一个目录名，如 run02）")
    if out_dir.resolve() == input_path.parent.resolve():
        raise SpecError("输出目录不能等于输入文件所在目录")

    edges, nmax = build_edges(spec)
    und = undirected_pairs(edges)
    h0, agg, h1, total = message_pass(spec, edges)
    no_pbc, dedup_edges = failure_modes(spec, edges)

    ids = [n["id"] for n in spec["nodes"]]
    perm_map, perm_source = parse_perm(perm, ids)
    ren = renumber(spec, edges, perm_map, h1, total)

    out_dir.parent.mkdir(parents=True, exist_ok=True)
    partial = Path(tempfile.mkdtemp(prefix=".partial-", dir=str(out_dir.parent)))
    try:
        write_csv(partial / "nodes.csv",
                  ["id", "frac", "x_angstrom", "feature"],
                  [[n["id"], f"{n['frac']:.12g}", f"{n['frac'] * spec['a']:.12g}",
                    f"{n['feature']:.12g}"] for n in spec["nodes"]])
        write_csv(partial / "edges.csv",
                  ["src", "dst", "shift_n", "distance_angstrom"],
                  [[e["src"], e["dst"], e["n"], f"{e['d']:.12g}"] for e in edges])
        write_csv(partial / "edges_undirected.csv",
                  ["i", "j", "canonical_n", "directed_count"],
                  [[e["i"], e["j"], e["n"], e["directed_count"]] for e in und])
        write_csv(partial / "messages.csv", ["id", "h0", "sum_neighbor_h", "h1"],
                  [[nid, f"{h0[nid]:.12g}", f"{agg[nid]:.12g}", f"{h1[nid]:.12g}"]
                   for nid in ids])

        lines = ["# 重编号：完整等变核对", "",
                 f"- 原始节点顺序：{', '.join(ids)}",
                 f"- 映射来源：{perm_source}",
                 f"- 映射（旧 → 新）：" + "，".join(f"{k}→{v}" for k, v in perm_map.items()),
                 f"- 节点数：{len(ids)} → {len(ren['spec']['nodes'])}",
                 f"- 有向边数：{len(edges)} → {len(ren['edges'])}",
                 "",
                 "## 1 边多重集合（映射后）",
                 "",
                 f"- 相等：{'是' if ren['edges_equal'] else '否'}",
                 "- 比较的是 (src, dst, n, d) 四元组的多重集合，不是只看边数或平均距离。",
                 "",
                 "## 2 节点特征按映射一致",
                 "",
                 "| 旧 id | 新 id | feature |",
                 "|---|---|---|",
                 ]
        for node in spec["nodes"]:
            lines.append(f"| {node['id']} | {perm_map[node['id']]} | "
                         f"{node['feature']:.12g} |")
        lines += ["", f"- 一致：{'是' if ren['feat_equal'] else '否'}（节点特征随节点走，不是按位置照抄）",
                  "",
                  "## 3 一层消息 h′ 的等变",
                  "",
                  "| 旧 id | h′（旧图） | 新 id | h′（新图重算） | 相等 |",
                  "|---|---|---|---|---|"]
        for node in spec["nodes"]:
            old = ren["h1_old"][node["id"]]
            new = ren["h1_new"][perm_map[node["id"]]]
            lines.append(f"| {node['id']} | {old:.12g} | {perm_map[node['id']]} | "
                         f"{new:.12g} | {'是' if abs(old - new) <= 1e-12 else '否'} |")
        lines += ["",
                  f"- 逐节点相等：{'是' if ren['msg_equal'] else '否'}",
                  f"- 图级读出 sum：旧 {ren['total_old']:.12g}、新 {ren['total_new']:.12g}、"
                  f"相等：{'是' if ren['readout_equal'] else '否'}",
                  "",
                  "> 只核「边数 / 平均距离」不足以说明等价：错误构造也可能巧合相同。",
                  "> 这里同时核边多重集合、节点特征映射与一层消息读出。",
                  ""]
        if not ren["edges_equal"]:
            lines.append("未匹配项（旧映射后）：")
            lines += [f"  {x}" for x in ren["mapped"][:10]]
            lines.append("未匹配项（重编号后）：")
            lines += [f"  {x}" for x in ren["got"][:10]]
        (partial / "renumber.md").write_text("\n".join(lines), encoding="utf-8")

        mean_d = None
        if edges:
            acc = 0.0
            for e in edges:
                acc = _add(acc, e["d"], "平均距离累加")
            mean_d = acc / len(edges)
            if not math.isfinite(mean_d):
                raise SpecError("平均距离为非有限数")

        f_lines = ["# 两个错误做法的对照（教学反例）", "",
                   "本文件不是另一种正确结果，而是**故意做错**后的计数，用来说明差别在哪。", "",
                   "## 错误一：只读中心晶胞，漏掉周期像", "",
                   f"- 边数：{len(no_pbc)}（正确：{len(edges)}）",
                   "- 丢的是跨晶胞的邻居；配位数会系统性偏低。", ""]
        if no_pbc:
            f_lines.append("| src | dst | n | d (Å) |")
            f_lines.append("|---|---|---|---|")
            for e in no_pbc:
                f_lines.append(f"| {e[0]} | {e[1]} | {e[2]} | {e[3]:.3f} |")
        f_lines += ["", "## 错误二：按 (src, dst) 去重，把不同像当成重复", "",
                    f"- 边数：{len(dedup_edges)}（正确：{len(edges)}）",
                    "- 同一对原子可以经不同周期像相连；只保留一条会丢掉平行边，",
                    "  边特征里的距离与像位移也随之丢失。", ""]
        f_lines += ["## 为什么不能只看图级汇总", "",
                    "在这份对称的教学模型里，错误做法也可能给出接近的图级求和；",
                    "**图级输出接近不等于图构造正确**。核对必须落到边多重集合、节点特征映射与消息读出。", ""]
        (partial / "failures.md").write_text("\n".join(f_lines), encoding="utf-8")

        run_md = [
            "# 运行记录：一维周期图构造",
            "",
            f"- 输入：`{input_path.name}`（{spec['name']}）",
            f"- 单位：{spec['unit']}（本核心只按 Å 计算与输出，不做单位换算）",
            f"- 晶格长度 a = {spec['a']} Å；截断 r_cut = {spec['cutoff']} Å",
            f"- 像位移搜索范围：n ∈ [-{nmax}, {nmax}]（由 r_cut / a 推出，非手写）",
            f"- 节点 {len(spec['nodes'])} 个；有向边 {len(edges)} 条；"
            f"无向周期边 {len(und)} 条（每条对应 {und[0]['directed_count'] if und else 0} 条有向消息边）",
            f"- 平均距离：{'null（无邻居）' if mean_d is None else f'{mean_d:.6f} Å'}",
            f"- 一层共享求和消息后：图级读出 sum = {total:.12g}",
            f"- 重编号（{perm_source}）：边相等 {ren['edges_equal']}、"
            f"特征映射 {ren['feat_equal']}、消息等变 {ren['msg_equal']}、"
            f"读出相同 {ren['readout_equal']}",
            "",
            "## 资源界限（教学规模）",
            "",
            f"- 节点 ≤ {MAX_NODES}；有向边 ≤ {MAX_EDGES}；"
            f"候选检查（节点对 × 像）≤ {MAX_CANDIDATE_CHECKS}；r_cut ≤ {MAX_CUTOFF} Å。",
            "- 枚举前先估算候选检查数，超限直接报错；不会先跑完再检查。",
            "- 有限输入不代表可承受：这些是课堂规模的上限，不是生产规模。",
            "",
            "## 复现命令",
            "",
            "```bash",
            f"python graph_core.py --input {input_path.name} --out run01",
            "```",
            "",
            "标准库即可运行（Python 3.11+）；不需要 pymatgen / torch。",
            "",
        ]
        (partial / "run.md").write_text("\n".join(run_md), encoding="utf-8")

        outputs = []
        for name in ("nodes.csv", "edges.csv", "edges_undirected.csv",
                     "messages.csv", "renumber.md", "failures.md", "run.md"):
            p = partial / name
            outputs.append({"name": name, "bytes": p.stat().st_size,
                            "sha256": sha256_file(p)})
        workflow = {
            "code": {"name": "graph_core.py", "version": VERSION,
                     "sha256": sha256_file(Path(__file__).resolve())},
            "input": {"name": input_path.name, "bytes": input_path.stat().st_size,
                      "sha256": sha256_file(input_path)},
            "parameters": {
                "dim": 1,
                "unit": spec["unit"],
                "lattice_angstrom": spec["a"],
                "cutoff_angstrom": spec["cutoff"],
                "shift_range": nmax,
                "self_image_policy": ("只排除 i == j 且 n == 0 的零距离自环；"
                                      "n == 0 的 i≠j 边与 n≠0 的边都保留"),
                "edge_rule": "0 < d < r_cut, directed (center, neighbor, n)",
                "perm": {"source": perm_source, "map": perm_map},
                "limits": {"max_nodes": MAX_NODES, "max_edges": MAX_EDGES,
                           "max_candidate_checks": MAX_CANDIDATE_CHECKS,
                           "max_cutoff_angstrom": MAX_CUTOFF},
            },
            "results": {
                "nodes": len(spec["nodes"]),
                "directed_edges": len(edges),
                "undirected_edges": len(und),
                "mean_distance_angstrom": (None if mean_d is None else round(mean_d, 12)),
                "degrees": {n["id"]: sum(1 for e in edges if e["src"] == n["id"])
                            for n in spec["nodes"]},
                "message_sum_readout": round(total, 12),
                "renumber_equivalent": (ren["edges_equal"] and ren["feat_equal"]
                                        and ren["msg_equal"] and ren["readout_equal"]),
                "renumber_edges_equal": ren["edges_equal"],
                "renumber_feature_map_equal": ren["feat_equal"],
                "renumber_message_equivariant": ren["msg_equal"],
                "renumber_readout_equal": ren["readout_equal"],
            },
            "failure_modes": {"no_pbc_edges": len(no_pbc),
                              "dedup_ij_edges": len(dedup_edges)},
            "outputs": outputs,
        }
        (partial / "workflow.json").write_text(
            json.dumps(workflow, ensure_ascii=False, indent=2), encoding="utf-8")

        if out_dir.exists():
            raise SpecError(f"输出目录在发布前被其它进程创建，保留其内容：{out_dir}")
        moved = False
        last_exc = None
        for _ in range(12):
            try:
                partial.rename(out_dir)
                moved = True
                break
            except OSError as exc:      # 目标被占用/权限/跨卷等
                last_exc = exc
                time.sleep(0.2)
        if not moved:
            if out_dir.exists():
                raise SpecError(
                    f"输出目录在发布时被其它进程创建，保留其内容，不覆盖：{out_dir}")
            # 绝不 copytree 兜底：那会留下“看起来成功”的半成品正式目录。
            raise OSError(
                f"无法把暂存目录发布为 {out_dir}：{last_exc}。"
                "未创建正式输出目录，请检查占用/权限后重试")
    finally:
        if partial.exists() and not keep_temp:
            shutil.rmtree(partial, ignore_errors=True)

    print(f"[graph_core {VERSION}] {spec['name']}: "
          f"{len(spec['nodes'])} nodes, {len(edges)} directed edges, "
          f"mean_d={'null' if mean_d is None else f'{mean_d:.3f}'} Å → {out_dir}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="一维周期结构的图构造（第 5 讲 code_v5 核心一）")
    ap.add_argument("--input", required=True, help="结构 JSON 路径")
    ap.add_argument("--out", required=True, help="输出目录（必须不存在）")
    ap.add_argument("--perm", default=None,
                    help="可选：完整双射，如 A:B,B:A；缺省为循环置换（n=2 时为交换）")
    ap.add_argument("--keep-temp", action="store_true", help="失败时保留暂存目录供排查")
    args = ap.parse_args(argv)
    try:
        return run(Path(args.input), Path(args.out), args.perm, args.keep_temp)
    except SpecError as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"错误：读写失败：{exc}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
