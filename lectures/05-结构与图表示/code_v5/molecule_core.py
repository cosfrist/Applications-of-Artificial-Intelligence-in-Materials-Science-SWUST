#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 5 讲 code_v5 核心二：给定分子图的描述符与层壳摘要教学指纹（仅标准库）。

**输入是给定的人工小分子图（原子表 + 键表），不是通用 SMILES 解析器。**
本脚本不解析 SMILES / SDF，也不计算 RDKit 的 Morgan 指纹、TPSA 或任何药物性质。
它只做两件可手工核对的事：

  1. 图论描述符：重原子数、元素计数、重原子度、O 的重原子度、环秩。
  2. 层壳摘要教学指纹：从每个原子出发按 BFS 分层，把「本层原子符号 + 与上一层相连的
     符号/键级」拼成规范串，FNV-1a 哈希到 128 位中的一位。

层壳摘要的已知损失（写进输出，不当成 Morgan / ECFP，也不叫完整子结构）：
  · 只保留「层内原子符号 + 到上一层的连接与键级」，**不含同层原子之间的边**，
    也不保证还原半径为 r 的完整诱导子图；不同图可能得到同一摘要串。
  · 含元素、连接与键级（order ∈ {1,2,3}）；不含电荷、手性、同位素、芳香性标记。
  · 半径外的环境完全不可见；哈希到 128 位必然碰撞，位不再对应单一子结构。
  · 仅按 BFS 层序与字典序规范化，不做完整的图同构判定。

输入示例见 `data/molecules.json`。输出写到 --out 指定的新目录。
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

FP_BITS = 128
MAX_ATOMS = 500
MAX_BONDS = 2000
MAX_MOLECULES = 200
ELEMENTS = {
    "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si",
    "P", "S", "Cl", "Ar", "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni",
    "Cu", "Zn", "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr", "Nb", "Mo",
    "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Sb", "Te", "I", "Xe", "Cs", "Ba",
    "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb",
    "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Po",
    "At", "Rn",
}

HILL_ORDER = ["C", "H"]


class SpecError(Exception):
    pass


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def hill_formula(counts: dict) -> str:
    parts = []
    for sym in HILL_ORDER:
        if counts.get(sym):
            parts.append(sym + ("" if counts[sym] == 1 else str(counts[sym])))
    for sym in sorted(k for k in counts if k not in HILL_ORDER):
        parts.append(sym + ("" if counts[sym] == 1 else str(counts[sym])))
    return "".join(parts)


def load_molecules(path: Path) -> list:
    try:
        text = path.read_text(encoding="utf-8-sig")
    except FileNotFoundError as exc:
        raise SpecError(f"分子图输入文件不存在：{path}") from exc
    except IsADirectoryError as exc:
        raise SpecError(f"分子图输入路径是目录，不是文件：{path}") from exc
    try:
        raw = json.loads(text)
    except json.JSONDecodeError as exc:
        raise SpecError(f"JSON 解析失败（第 {exc.lineno} 行）：{exc.msg}") from exc
    if not isinstance(raw, dict) or not isinstance(raw.get("molecules"), list):
        raise SpecError("顶层必须是含 molecules 数组的对象")
    if not raw["molecules"]:
        raise SpecError("molecules 不能为空：至少需要一个分子图")
    if len(raw["molecules"]) > MAX_MOLECULES:
        raise SpecError(f"分子数 {len(raw['molecules'])} 超过教学上限 {MAX_MOLECULES}")

    out = []
    seen_mols = set()
    for mi, mol in enumerate(raw["molecules"]):
        if not isinstance(mol, dict):
            raise SpecError(f"molecules[{mi}] 必须是对象")
        mid = mol.get("id")
        if not isinstance(mid, str) or not mid.strip():
            raise SpecError(f"molecules[{mi}].id 必须是非空字符串")
        mid = mid.strip()
        if mid in seen_mols:
            raise SpecError(f"分子 id 重复：{mid!r}（去空白后仍相同）")
        seen_mols.add(mid)

        atoms = mol.get("atoms")
        if not isinstance(atoms, list) or not atoms:
            raise SpecError(f"分子 {mid} 的 atoms 必须是非空数组")
        if len(atoms) > MAX_ATOMS:
            raise SpecError(f"分子 {mid} 原子数超过上限 {MAX_ATOMS}")
        parsed_atoms = []
        seen = set()
        for ai, atom in enumerate(atoms):
            if not isinstance(atom, dict):
                raise SpecError(f"分子 {mid} 的 atoms[{ai}] 必须是对象")
            aid = atom.get("id")
            if isinstance(aid, bool) or not isinstance(aid, int):
                raise SpecError(f"分子 {mid} 的 atoms[{ai}].id 必须是整数（布尔值不算）")
            if aid in seen:
                raise SpecError(f"分子 {mid} 的原子 id 重复：{aid}")
            seen.add(aid)
            sym = atom.get("element")
            if not isinstance(sym, str) or sym not in ELEMENTS:
                raise SpecError(f"分子 {mid} 的原子 {aid} 元素不合法：{sym!r}")
            parsed_atoms.append({"id": aid, "element": sym})

        bonds = mol.get("bonds")
        if not isinstance(bonds, list):
            raise SpecError(f"分子 {mid} 的 bonds 必须是数组")
        if len(bonds) > MAX_BONDS:
            raise SpecError(f"分子 {mid} 键数超过上限 {MAX_BONDS}")
        parsed_bonds = []
        pair_seen = set()
        for bi, bond in enumerate(bonds):
            if not isinstance(bond, dict):
                raise SpecError(f"分子 {mid} 的 bonds[{bi}] 必须是对象")
            a, b = bond.get("a"), bond.get("b")
            for end in (a, b):
                if isinstance(end, bool) or not isinstance(end, int):
                    raise SpecError(
                        f"分子 {mid} 的键 {bi} 端点必须是整数原子 id（布尔值/浮点不算），"
                        f"收到 {end!r}")
            if a not in seen or b not in seen:
                raise SpecError(f"分子 {mid} 的键 {bi} 引用了不存在的原子：{a!r}-{b!r}")
            if a == b:
                raise SpecError(f"分子 {mid} 的键 {bi} 是自环：{a}")
            key = (min(a, b), max(a, b))
            if key in pair_seen:
                raise SpecError(f"分子 {mid} 的原子对 {key} 出现重复键；多重键请用 order")
            pair_seen.add(key)
            order = bond.get("order", 1)
            if isinstance(order, bool) or not isinstance(order, int):
                raise SpecError(
                    f"分子 {mid} 的键 {key} 键级必须是整数 1/2/3（布尔值/浮点不算），"
                    f"收到 {order!r}")
            if order not in (1, 2, 3):
                raise SpecError(f"分子 {mid} 的键 {key} 键级必须是 1/2/3，收到 {order!r}")
            parsed_bonds.append({"a": a, "b": b, "order": order})
        out.append({"id": mid,
                    "name": str(mol.get("name") or mid),
                    "notation": str(mol.get("notation") or ""),
                    "atoms": parsed_atoms, "bonds": parsed_bonds})
    return out


def mol_index(mol: dict) -> dict:
    """每个分子自己的索引：符号表、邻接表、键级表。不依赖任何全局缓存。"""
    symbols = {a["id"]: a["element"] for a in mol["atoms"]}
    adj = {a["id"]: [] for a in mol["atoms"]}
    orders = {}
    for b in mol["bonds"]:
        adj[b["a"]].append(b["b"])
        adj[b["b"]].append(b["a"])
        orders[(min(b["a"], b["b"]), max(b["a"], b["b"]))] = b["order"]
    return {"symbols": symbols, "adj": adj, "orders": orders}


def degrees(mol: dict) -> dict:
    deg = {a["id"]: 0 for a in mol["atoms"]}
    for b in mol["bonds"]:
        deg[b["a"]] += 1
        deg[b["b"]] += 1
    return deg


def heavy_degree(mol: dict) -> dict:
    heavy = {a["id"] for a in mol["atoms"] if a["element"] != "H"}
    deg = {a["id"]: 0 for a in mol["atoms"]}
    for b in mol["bonds"]:
        if b["a"] in heavy and b["b"] in heavy:
            deg[b["a"]] += 1
            deg[b["b"]] += 1
    return {k: v for k, v in deg.items() if k in heavy}


def ring_rank(mol: dict) -> int:
    """环秩（独立环数）= E − V + C；对给定图精确，不猜环的大小。"""
    n = len(mol["atoms"])
    adj = {a["id"]: [] for a in mol["atoms"]}
    for b in mol["bonds"]:
        adj[b["a"]].append(b["b"])
        adj[b["b"]].append(b["a"])
    seen = set()
    comps = 0
    for start in adj:
        if start in seen:
            continue
        comps += 1
        stack = [start]
        seen.add(start)
        while stack:
            cur = stack.pop()
            for nxt in adj[cur]:
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
    return len(mol["bonds"]) - n + comps


def fnv1a64(text: str) -> int:
    h = 0xCBF29CE484222325
    for byte in text.encode("utf-8"):
        h ^= byte
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def shell_summary(center: int, radius: int, index: dict) -> str:
    """层壳摘要串：本层符号 + 与上一层相连的符号与键级。

    明确不保留同层内部的边，因此不是完整的半径 r 诱导子图，也不做同构判定。
    """
    symbols = index["symbols"]
    adj = index["adj"]
    orders = index["orders"]

    depth_of = {center: 0}
    layers = {0: [center]}
    for depth in range(1, radius + 1):
        nxt = []
        for node in sorted(layers[depth - 1]):
            for nb in adj[node]:
                if nb not in depth_of:
                    depth_of[nb] = depth
                    nxt.append(nb)
        layers[depth] = sorted(set(nxt))

    parts = [symbols[center]]
    for depth in range(1, radius + 1):
        shell = []
        for node in layers[depth]:
            links = []
            for nb in adj[node]:
                if depth_of.get(nb) == depth - 1:
                    order = orders[(min(nb, node), max(nb, node))]
                    links.append(f"{symbols[nb]}{order}")
            shell.append(f"{symbols[node]}({','.join(sorted(links))})")
        parts.append("|".join(sorted(shell)))
    return "/".join(parts)


def fingerprint(mol: dict, radius: int) -> set:
    """自建局部索引，直接调用与批处理结果一致（不依赖调用顺序）。"""
    index = mol_index(mol)
    bits = set()
    for atom in mol["atoms"]:
        sub = shell_summary(atom["id"], radius, index)
        bits.add(fnv1a64(sub) % FP_BITS)
    return bits


def write_csv(path: Path, header, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def run(input_path: Path, out_dir: Path) -> int:
    mols = load_molecules(input_path)
    if out_dir.exists():
        raise SpecError(f"输出目录已存在，拒绝覆盖：{out_dir}")
    if out_dir.resolve() == input_path.parent.resolve():
        raise SpecError("输出目录不能等于输入文件所在目录")

    rows = []
    atom_rows = []
    bond_rows = []
    fp_rows = []
    detail = []
    for mol in mols:
        index = mol_index(mol)
        counts = {}
        for a in mol["atoms"]:
            counts[a["element"]] = counts.get(a["element"], 0) + 1
        hdeg = heavy_degree(mol)
        o_ids = [a["id"] for a in mol["atoms"] if a["element"] == "O"]
        o_deg = [hdeg.get(i, 0) for i in o_ids]
        fp1 = fingerprint(mol, 1)
        fp2 = fingerprint(mol, 2)
        fp_sha = hashlib.sha256(
            ",".join(str(b) for b in sorted(fp2)).encode("ascii")).hexdigest()
        rows.append([mol["id"], mol["name"], mol["notation"], hill_formula(counts),
                     sum(1 for a in mol["atoms"] if a["element"] != "H"),
                     len(mol["atoms"]), ring_rank(mol),
                     "/".join(str(x) for x in o_deg) if o_deg else "",
                     max(hdeg.values()) if hdeg else 0,
                     len(fp1), len(fp2), fp_sha[:16]])
        for a in mol["atoms"]:
            atom_rows.append([mol["id"], a["id"], a["element"], hdeg.get(a["id"], "")])
        for b in mol["bonds"]:
            bond_rows.append([mol["id"], b["a"], b["b"], b["order"]])
        for atom in mol["atoms"]:
            sub = shell_summary(atom["id"], 2, index)
            fp_rows.append([mol["id"], atom["id"], atom["element"], sub,
                            fnv1a64(sub) % FP_BITS])
        detail.append({"id": mol["id"], "name": mol["name"],
                       "formula": hill_formula(counts),
                       "heavy_atoms": sum(1 for a in mol["atoms"] if a["element"] != "H"),
                       "o_heavy_degree": o_deg,
                       "ring_rank": ring_rank(mol),
                       "fp_radius1_bits": sorted(fp1),
                       "fp_radius2_bits": sorted(fp2)})

    # 同分子式的对照（乙醇 vs 二甲醚）
    compare_lines = ["# 同分子式、不同连接：描述符与指纹的差别", ""]
    groups = {}
    for item in detail:
        groups.setdefault(item["formula"], []).append(item)
    for formula, items in sorted(groups.items()):
        if len(items) < 2:
            continue
        compare_lines.append(f"## {formula}")
        compare_lines.append("")
        compare_lines.append("| 分子 | 重原子数 | O 的重原子度 | 环秩 | 半径2 置1位数 |")
        compare_lines.append("|---|---|---|---|---|")
        for it in items:
            compare_lines.append(
                f"| {it['name']}（`{it['id']}`） | {it['heavy_atoms']} | "
                f"{'/'.join(str(x) for x in it['o_heavy_degree']) or '—'} | "
                f"{it['ring_rank']} | {len(it['fp_radius2_bits'])} |")
        a, b = items[0], items[1]
        same_heavy = a["heavy_atoms"] == b["heavy_atoms"]
        same_o = a["o_heavy_degree"] == b["o_heavy_degree"]
        same_fp = a["fp_radius2_bits"] == b["fp_radius2_bits"]
        compare_lines += ["",
                          f"- 重原子数相同：{'是' if same_heavy else '否'}（{a['heavy_atoms']}）",
                          f"- O 的重原子度相同：{'是' if same_o else '否'}"
                          f"（{a['o_heavy_degree']} vs {b['o_heavy_degree']}）",
                          f"- 半径 2 指纹位集合相同：{'是' if same_fp else '否'}"
                          f"（{len(a['fp_radius2_bits'])} vs {len(b['fp_radius2_bits'])} 位）",
                          "",
                          "> 分子式相同并不意味着图相同；描述符能不能区分它们，取决于描述符是否",
                          "> 记录了连接关系。本页的 O 度就是一个能区分的量，而重原子数不能。",
                          ""]
    if len(compare_lines) == 2:
        compare_lines.append("（输入里没有同分子式的分子对，未生成对照。）")

    info_lines = [
        "# 表示与信息损失（本核心实际能算的）",
        "",
        "| 输入 | 保留 | 本核心能否使用 |",
        "|---|---|---|",
        "| 原子表 + 键表（本文件） | 元素、连接、键级 | 能 |",
        "| SMILES 字符串 | 连接与部分立体信息，但写法不唯一 | **不能**（不是通用解析器） |",
        "| 3D 坐标（XYZ/SDF） | 几何 | **不能**（本核心不读坐标文件） |",
        "| CIF / POSCAR | 晶胞与对称性 | **不能**（另一核心只读给定 JSON） |",
        "",
        "层壳摘要教学指纹 vs Morgan/ECFP：",
        "",
        f"- 本核心：半径 1、2，元素 + 连接 + 键级，FNV-1a 哈希到 {FP_BITS} 位中的一位；",
        "  不含电荷 / 手性 / 同位素 / 芳香性标记。",
        "- 层壳摘要只记「本层符号 + 到上一层的连接」，**不含同层原子之间的边**，",
        "  不保证还原完整诱导子图，也不做图同构判定。",
        "- RDKit Morgan：半径与位数可配，含手性选项，哈希实现不同；**本讲未安装、未调用**。",
        "- 共同点：都是有限半径 + 哈希 → 都有碰撞、都不能反推唯一子结构。",
        "",
        f"- 位数口径：{FP_BITS} 位是位向量长度；`fp2_bits` 是其中置 1 的位数（popcount），",
        "  不是把分子压成 128 维实数。",
        "",
    ]

    out_dir.parent.mkdir(parents=True, exist_ok=True)
    partial = Path(tempfile.mkdtemp(prefix=".partial-", dir=str(out_dir.parent)))
    try:
        write_csv(partial / "molecules.csv",
                  ["id", "name", "notation", "formula", "heavy_atoms", "all_atoms",
                   "ring_rank", "o_heavy_degree", "max_heavy_degree",
                   "fp1_bits", "fp2_bits", "fp2_sha16"], rows)
        write_csv(partial / "atoms.csv", ["molecule", "atom_id", "element", "heavy_degree"],
                  atom_rows)
        write_csv(partial / "bonds.csv", ["molecule", "a", "b", "order"], bond_rows)
        write_csv(partial / "fingerprint_bits.csv",
                  ["molecule", "atom_id", "element", "shell_summary_r2", "bit"], fp_rows)
        (partial / "compare.md").write_text("\n".join(compare_lines), encoding="utf-8")
        (partial / "representations.md").write_text("\n".join(info_lines), encoding="utf-8")

        run_md = [
            "# 运行记录：给定分子图的描述符与层壳摘要教学指纹",
            "",
            f"- 输入：`{input_path.name}`；分子 {len(mols)} 个",
            f"- 指纹：自定义教学实现，半径 1/2，FNV-1a → {FP_BITS} 位中的一位"
            "（**不是** Morgan/ECFP）",
            "- 只处理给定原子表与键表；不解析 SMILES、SDF、CIF",
            "- 指纹按分子自建索引，单次调用与批处理结果一致（不依赖处理顺序）",
            "",
            "## 结果",
            "",
            "| id | 名称 | 分子式 | 重原子 | 环秩 | O 的重原子度 |",
            "|---|---|---|---|---|---|",
        ]
        for row in rows:
            run_md.append(f"| {row[0]} | {row[1]} | {row[3]} | {row[4]} | {row[6]} | "
                          f"{row[7] or '—'} |")
        run_md += ["", "## 资源界限（教学规模）", "",
                   f"- 分子 ≤ {MAX_MOLECULES}；每分子原子 ≤ {MAX_ATOMS}；键 ≤ {MAX_BONDS}。",
                   "- 分子 id 去空白后必须唯一；键端点与键级必须是整数（布尔/浮点不算）。",
                   "", "## 复现命令", "", "```bash",
                   f"python molecule_core.py --input {input_path.name} --out run01",
                   "```", "", "标准库即可运行（Python 3.11+）。", ""]
        (partial / "run.md").write_text("\n".join(run_md), encoding="utf-8")

        outputs = []
        for name in ("molecules.csv", "atoms.csv", "bonds.csv", "fingerprint_bits.csv",
                     "compare.md", "representations.md", "run.md"):
            p = partial / name
            outputs.append({"name": name, "bytes": p.stat().st_size,
                            "sha256": sha256_file(p)})
        workflow = {
            "code": {"name": "molecule_core.py", "version": VERSION,
                     "sha256": sha256_file(Path(__file__).resolve())},
            "input": {"name": input_path.name, "bytes": input_path.stat().st_size,
                      "sha256": sha256_file(input_path)},
            "parameters": {"fingerprint": "teaching-layer-shell-fnv1a",
                           "radius": [1, 2], "bits": FP_BITS,
                           "bit_definition": "位向量长度；fp2_bits 为置 1 位数",
                           "not_morgan": True, "smiles_parser": False,
                           "excludes": ["charge", "chirality", "isotope", "aromaticity"],
                           "shell_summary_limit": "不含同层内部边，非完整诱导子图"},
            "results": {"molecules": len(mols),
                        "heavy_atoms": {r[0]: r[4] for r in rows},
                        "formulas": {r[0]: r[3] for r in rows},
                        "fp2_popcount": {r[0]: r[10] for r in rows}},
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
            except OSError as exc:
                last_exc = exc
                time.sleep(0.2)
        if not moved:
            if out_dir.exists():
                raise SpecError(
                    f"输出目录在发布时被其它进程创建，保留其内容，不覆盖：{out_dir}")
            raise OSError(
                f"无法把暂存目录发布为 {out_dir}：{last_exc}。"
                "未创建正式输出目录，请检查占用/权限后重试")
    finally:
        if partial.exists():
            shutil.rmtree(partial, ignore_errors=True)

    print(f"[molecule_core {VERSION}] {len(mols)} molecules → {out_dir}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="给定分子图的描述符与层壳摘要教学指纹（第 5 讲 code_v5 核心二）")
    ap.add_argument("--input", required=True, help="分子图 JSON 路径")
    ap.add_argument("--out", required=True, help="输出目录（必须不存在）")
    args = ap.parse_args(argv)
    try:
        return run(Path(args.input), Path(args.out))
    except SpecError as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"错误：读写失败：{exc}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
