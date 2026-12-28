# -*- coding: utf-8 -*-
"""第 8 讲 V5 独立复算与完整性检查（只用标准库，不调用核心的拟合/汇总函数）。

检查对象
--------
``run_v5.py --mode full`` 产生的完整运行目录（random/group × mean/ridge 四组合、
379 条 × 4 = 1516 条 OOF）。**固定 21 个文件**（20 个输出 + workflow.json），
多一个或少一个都按输入错误拒绝；单折（single）运行**不**接受：它没有完整 OOF，
只能用于观察一个外层折，不能拿来复算四行指标。

检查什么
--------
1. 必需文件、workflow 绑定（入口/模式/种子/网格/核心与数据 SHA/逐输出 SHA）；
2. OOF 表：4 组合 × 379 条、每条每协议恰好一次、ID/formula/y 与源 CSV 一致、
   折号与 fold_manifest 的评价成员一致、abs_error 与 |y−ŷ| 自洽、距离有限非负；
3. group 协议训练/评价按 entry_id 与 formula 双重互斥；random 的重叠式数符合冻结设计；
4. fold_manifest / inner_fold_manifest 的成员、折规模、内外层覆盖；
5. inner_cv_scores 的 6 个 λ、选中 λ（≤1e-12 平分取小）、每折 MAE；
6. 四行 pooled MAE/RMSE/R²（全 OOF SST）与 14 式等权 macro，逐格核对
   protocol_comparison.csv 与 formula_metrics.csv；
7. bootstrap_macro.csv 2000 份、summary 的分位数/均值/观测值，及直方图存在。

退出码：0 全部通过；1 有检查不通过（仍写报告）；2 输入/用法/目标保护错误（不写报告）；
3 写报告或发布失败（含 OSError，给出可读诊断，不抛 traceback）。

目标保护：报告目录不得落在 ``code_v5``（含尚不存在的子孙与大小写别名）、``core/data``、
随包 ``outputs``/``demo_run``、原 ``code``（存在时）、以及本次输入 run 目录及其子孙/祖先；
已有目标、空串、根目录一律拒绝。

用法（Windows PowerShell，单行）：
    python "code_v5/check_v5.py" --run-dir "学生运行/完整01" --output-dir "学生运行/复算01"
"""
from __future__ import annotations

import argparse
import csv
import datetime as _dt
import hashlib
import json
import math
import os
import re
import shutil
import sys
import tempfile
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
CORE = HERE / "core" / "lec8_nested_cv.py"
DATA = HERE / "core" / "data" / "nomad_snapshot.csv"
ELEM = HERE / "core" / "data" / "element_properties.csv"

CORE_SHA = "bf9da938176b8a773ce69105feba7edb89a5eedc47b413d4bf2eb920c997911d"
DATA_SHA = "166edc1597faa6aa2bd4d4f7011a07e7a406cd61d41aad2a7e60e59bf152cfb3"
ELEM_SHA = "35d43a8c7f3263364a893b0ebbb50da6f31a5514a8d658d3fec1a4d7413fe3ce"

COMBOS = [("random", "mean"), ("random", "ridge"), ("group", "mean"), ("group", "ridge")]
N_RECORDS = 379
N_FORMULA = 14
FOLDS = [0, 1, 2, 3, 4]
LAMBDA_GRID = [0.0001, 0.001, 0.01, 0.1, 1.0, 10.0]
SEEDS = {"outer_random": 2029, "outer_group": 2030, "inner_base": 2031, "bootstrap": 2032}

EVAL_N = {"random": [76, 76, 76, 76, 75], "group": [95, 76, 37, 68, 103]}
# 完整运行的固定文件集（20 个输出 + workflow.json）
FULL_FILES = [
    "bootstrap_hist.svg", "bootstrap_macro.csv", "bootstrap_summary.json",
    "data_card.json", "distance_error.svg", "fold_manifest.csv", "fold_metrics.csv",
    "fold_models.json", "formula_mae_group_ridge.svg", "formula_metrics.csv",
    "inner_cv_scores.csv", "inner_fold_manifest.csv", "oof_predictions.csv",
    "oof_scatter_group_mean.svg", "oof_scatter_group_ridge.svg",
    "oof_scatter_random_mean.svg", "oof_scatter_random_ridge.svg",
    "protocol_comparison.csv", "run_log.txt", "versions.json",
]
# 冻结教学协议的成员清单：外层/内层 manifest 的不可变期望字节
MAN_OUTER_SHA = "af67dcd16bc6ec6a89a27afc5ef395f79f932c09eb674a787312e867e41dfc07"
MAN_INNER_SHA = "b94fc43531af2c52de2d2942edd10aa27c02dfc9f1bc9b498902b78ce972a4a2"
EVAL_FORMULAS = {"random": [13, 12, 11, 11, 12], "group": [3, 3, 3, 3, 2]}
OVERLAP = {"random": [13, 12, 10, 11, 12], "group": [0, 0, 0, 0, 0]}

FROZEN_ROWS = {
    ("random", "mean"): ("1.3318", "1.7260", "-0.0099", "1.8162"),
    ("random", "ridge"): ("0.7580", "0.9605", "0.6872", "0.9348"),
    ("group", "mean"): ("1.3661", "1.7926", "-0.0894", "1.8782"),
    ("group", "ridge"): ("1.2768", "1.5259", "0.2107", "1.3021"),
}
FROZEN_FOLD_MAE = {
    "random": ["0.7527", "0.6797", "0.7432", "0.7803", "0.8351"],
    "group": ["1.4064", "1.2521", "0.3982", "0.8998", "1.7399"],
}
FROZEN_BOOT = (1.3020771943257272, 0.8368791435826302, 1.8125039359267616)

REQ_OOF = ["protocol", "model", "entry_id", "formula", "outer_fold",
           "y", "yhat", "abs_error", "nearest_train_distance"]
REQ_CMP = ["protocol", "model", "n", "pooled_mae", "rmse", "r2",
           "macro_formula_mae", "n_formula"]
REQ_FM = ["protocol", "model", "formula", "n", "mae"]
REQ_FOLDM = ["protocol", "outer_fold", "n_train", "n_eval", "n_train_formula",
             "n_eval_formula", "overlap_formula", "chosen_lambda", "mae_mean",
             "mae_ridge", "rmse_ridge"]
REQ_INNER = ["protocol", "outer_fold", "lam", "n_oof", "pooled_mae"]
REQ_MAN = ["protocol", "outer_fold", "role", "entry_id", "formula", "y"]
REQ_INNER_MAN = ["protocol", "outer_fold", "inner_fold", "role", "entry_id", "formula"]


class InputError(Exception):
    pass


def die2(msg: str) -> "None":
    print(f"[check_v5] 输入错误：{msg}", file=sys.stderr)
    raise SystemExit(2)


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def norm(path: Path) -> str:
    """大小写无关的绝对路径串，用于 Windows 别名比较。"""
    try:
        p = path.resolve(strict=False)
    except OSError:
        p = path.absolute()
    return os.path.normcase(str(p))


def guard_output(out: Path, run: Path) -> None:
    """报告目录保护：代码/数据/示例/输入运行目录及其子孙、输入目录的祖先都拒绝。"""
    if os.path.lexists(out):
        die2(f"--output-dir 已存在，拒绝覆盖：{out}")
    if out.parent == out:
        die2("拒绝把磁盘根目录当作输出")
    protected = [HERE, CORE.parent, DATA.parent, HERE / "outputs", HERE / "outputs" / "demo_run"]
    old_code = HERE.parent / "code"
    if old_code.exists():
        protected.append(old_code)
    target = norm(out)
    for root in protected:
        r = norm(root)
        if target == r or target.startswith(r + os.sep):
            die2(f"报告目录位于受保护目录内，拒绝写入：{root}")
    rrun = norm(run)
    if target == rrun or target.startswith(rrun + os.sep):
        die2(f"报告目录位于输入 run 目录内，拒绝写入：{run}")
    if rrun.startswith(target + os.sep):
        die2(f"报告目录是输入 run 目录的祖先，拒绝写入：{out}")


def read_table(path: Path, required: list, optional: list = (), allow_empty: set = frozenset()):
    if not path.is_file():
        die2(f"缺少必需文件：{path}")
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        try:
            header = next(reader)
        except StopIteration:
            die2(f"空文件：{path.name}")
        if any(not h.strip() for h in header):
            die2(f"{path.name} 存在空列名：{header}")
        if len(set(header)) != len(header):
            die2(f"{path.name} 存在重复列名：{header}")
        missing = [c for c in required if c not in header]
        if missing:
            die2(f"{path.name} 缺少必需列：{missing}")
        optional_empty = []
        rows = []
        for line_no, rec in enumerate(reader, 2):
            if len(rec) != len(header):
                die2(f"{path.name} 第 {line_no} 行列数 {len(rec)} != {len(header)}")
            d = dict(zip(header, rec))
            for c in required:
                if d[c].strip() == "" and c not in allow_empty:
                    die2(f"{path.name} 第 {line_no} 行必需列 {c} 为空")
            for c in optional:
                if c in d and d[c].strip() == "" and c not in allow_empty:
                    optional_empty.append((line_no, c))
            rows.append(d)
        return header, rows, optional_empty


def fnum(text: str, tag: str) -> float:
    try:
        v = float(text)
    except Exception:
        die2(f"{tag} 不是合法数字：{text!r}")
    if not math.isfinite(v):
        die2(f"{tag} 不是有限数：{text!r}")
    return v


def inum(text: str, tag: str) -> int:
    if not isinstance(text, str) or not text.strip().isdigit():
        die2(f"{tag} 不是非负整数：{text!r}")
    return int(text.strip())


def mean(v):
    return sum(v) / len(v)


def r2_score(y, yh):
    ym = mean(y)
    sst = sum((a - ym) ** 2 for a in y)
    sse = sum((a - b) ** 2 for a, b in zip(y, yh))
    if sst == 0:
        die2("评价 y 的 SST 为 0，R² 不可定义")
    return 1.0 - sse / sst


def pct_linear(values, q):
    vals = sorted(values)
    if not vals:
        die2("分位数样本为空")
    k = (len(vals) - 1) * q / 100.0
    lo, hi = math.floor(k), math.ceil(k)
    if lo == hi:
        return float(vals[int(k)])
    return float(vals[lo] + (vals[hi] - vals[lo]) * (k - lo))


def load_source():
    _, rows, _ = read_table(DATA, ["entry_id", "formula", "band_gap"])
    src = {}
    for i, r in enumerate(rows, 2):
        eid = r["entry_id"].strip()
        if eid in src:
            die2(f"源 CSV 第 {i} 行 entry_id 重复：{eid}")
        gap = r["band_gap"].strip()
        if not gap:
            die2(f"源 CSV 第 {i} 行 band_gap 为空")
        src[eid] = {"formula": r["formula"].strip(), "y": fnum(gap, f"源 CSV 第 {i} 行 band_gap")}
    if len(src) != N_RECORDS:
        die2(f"源 CSV entry_id 数 {len(src)} != {N_RECORDS}")
    if len({v["formula"] for v in src.values()}) != N_FORMULA:
        die2("源 CSV formula 数 != 14")
    return src


def main() -> int:
    ap = argparse.ArgumentParser(description="第 8 讲 V5 独立复算与完整性检查")
    ap.add_argument("--run-dir", required=True, help="run_v5.py --mode full 的输出目录")
    ap.add_argument("--output-dir", required=True, help="复算报告的新目录（必须不存在）")
    args = ap.parse_args()

    run = Path(args.run_dir).expanduser()
    if not run.is_absolute():
        run = Path.cwd() / run
    run = run.resolve()
    if not run.is_dir():
        die2(f"--run-dir 不是目录：{run}")
    out = Path(args.output_dir).expanduser()
    if not out.is_absolute():
        out = Path.cwd() / out
    out = out.resolve()
    guard_output(out, run)

    if not (run / "workflow.json").is_file():
        die2("运行目录缺少 workflow.json；无法确认是否为完整运行")
    workflow = json.loads((run / "workflow.json").read_text(encoding="utf-8"))
    if workflow.get("mode") != "full":
        die2("check_v5 只接受完整 OOF（--mode full）；single 单折运行不提供四行完整结果")
    if workflow.get("protocol") != "all" or workflow.get("outer_fold") is not None:
        die2("workflow 不是 full/all 模式；拒绝把单折或单协议结果当完整 OOF")
    if workflow.get("exit_code") != 0:
        die2("workflow.exit_code != 0，运行并未成功")

    required_files = [
        "oof_predictions.csv", "protocol_comparison.csv", "formula_metrics.csv",
        "fold_metrics.csv", "inner_cv_scores.csv", "fold_manifest.csv",
        "inner_fold_manifest.csv", "bootstrap_macro.csv", "bootstrap_summary.json",
        "bootstrap_hist.svg", "data_card.json", "versions.json",
    ]
    missing = [n for n in required_files if not (run / n).is_file()]
    if missing:
        die2(f"运行目录缺少必需文件：{missing}")
    seeds = workflow.get("seeds") or {}
    if seeds != SEEDS:
        die2(f"workflow 种子与冻结协议不一致：{seeds}")
    if [float(x) for x in workflow.get("lambda_grid", [])] != LAMBDA_GRID:
        die2("workflow λ 网格与冻结协议不一致")

    checks = []

    def add(name, ok, detail=""):
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    # ── 入口/代码/数据绑定
    add("workflow.entry", workflow.get("entry") == "code_v5/run_v5.py",
        str(workflow.get("entry")))
    add("workflow.inner_folds", workflow.get("inner_folds") == 3,
        str(workflow.get("inner_folds")))
    for p, expect, tag in ((CORE, CORE_SHA, "core"), (DATA, DATA_SHA, "snapshot"), (ELEM, ELEM_SHA, "elements")):
        actual = sha256(p) if p.is_file() else "缺文件"
        add(f"输入.{tag}.sha256", actual == expect, actual)
    code = workflow.get("code") or {}
    add("workflow.code.core_sha", (code.get("core") or {}).get("sha256") == CORE_SHA,
        str((code.get("core") or {}).get("sha256")))
    add("workflow.code.wrapper_sha",
        (code.get("wrapper") or {}).get("sha256") == (sha256(HERE / "run_v5.py")
                                                       if (HERE / "run_v5.py").is_file() else "缺文件"),
        str((code.get("wrapper") or {}).get("sha256")))
    inp = workflow.get("inputs") or {}
    add("workflow.inputs.snapshot_sha", (inp.get("snapshot") or {}).get("sha256") == DATA_SHA)
    add("workflow.inputs.elements_sha", (inp.get("elements") or {}).get("sha256") == ELEM_SHA)

    # ── versions / data_card 绑定
    versions = json.loads((run / "versions.json").read_text(encoding="utf-8"))
    add("versions.n_records", versions.get("n_records") == N_RECORDS, str(versions.get("n_records")))
    add("versions.n_formula", versions.get("n_formula") == N_FORMULA, str(versions.get("n_formula")))
    add("versions.data_sha256", versions.get("data_sha256") == DATA_SHA, str(versions.get("data_sha256")))
    add("versions.elements_sha256", versions.get("element_properties_sha256") == ELEM_SHA)
    add("versions.seeds", versions.get("seeds") == SEEDS, str(versions.get("seeds")))
    add("versions.lambda_grid", [float(x) for x in versions.get("lambda_grid", [])] == LAMBDA_GRID)
    add("versions.n_outer", versions.get("n_outer") == 5, str(versions.get("n_outer")))
    add("versions.n_inner", versions.get("n_inner") == 3, str(versions.get("n_inner")))

    card = json.loads((run / "data_card.json").read_text(encoding="utf-8"))
    add("data_card.n_records", card.get("n_records") == N_RECORDS)
    add("data_card.n_formula", card.get("n_formula") == N_FORMULA)
    add("data_card.label.unit", (card.get("label") or {}).get("unit") == "eV")
    add("data_card.source.input_sha", (card.get("source") or {}).get("input_sha256") == DATA_SHA)
    add("data_card.source.ref_sha", (card.get("source") or {}).get("reference_snapshot_sha256") == DATA_SHA)
    add("data_card.source.element_sha",
        (card.get("source") or {}).get("element_properties_sha256") == ELEM_SHA)
    add("data_card.protocol.random_seed",
        ((card.get("protocols") or {}).get("random") or {}).get("seed") == 2029)
    add("data_card.protocol.group_seed",
        ((card.get("protocols") or {}).get("group") or {}).get("seed") == 2030)

    # ── 固定文件集（21 = 20 输出 + workflow），多/少/未知都拒绝
    listed = workflow.get("outputs") or {}
    entries = sorted(p.name for p in run.iterdir())
    want = sorted(FULL_FILES + ["workflow.json"])
    add("run.file_set", entries == want,
        f"实际 {len(entries)} / 期望 {len(want)}；多 {sorted(set(entries) - set(want))[:3]}；"
        f"缺 {sorted(set(want) - set(entries))[:3]}")
    add("workflow.outputs.set", sorted(listed) == sorted(FULL_FILES),
        f"workflow {len(listed)} / 期望 {len(FULL_FILES)}")
    for name in FULL_FILES:
        meta = listed.get(name) or {}
        fp = run / name
        ok_file = fp.is_file()
        add(f"workflow.output.{name}",
            ok_file and meta.get("sha256") == (sha256(fp) if ok_file else None)
            and meta.get("bytes") == (fp.stat().st_size if ok_file else -1),
            f"{meta.get('bytes')}/{fp.stat().st_size if ok_file else '缺文件'}")

    src = load_source()
    src_ids = set(src)

    # ── OOF
    _, oof, opt_empty = read_table(run / "oof_predictions.csv", REQ_OOF)
    add("oof.rows", len(oof) == 4 * N_RECORDS, str(len(oof)))
    add("oof.optional_empty", not opt_empty)

    combo_rows = {c: [] for c in COMBOS}
    seen_key = set()
    dup = []
    for i, r in enumerate(oof, 2):
        key = (r["protocol"], r["model"], r["entry_id"].strip())
        if key in seen_key:
            dup.append(key)
        seen_key.add(key)
        c = (r["protocol"], r["model"])
        if c not in combo_rows:
            add("oof.unknown_combo", False, f"第 {i} 行 {c}")
            continue
        combo_rows[c].append(r)
    add("oof.duplicate_key", not dup, str(dup[:3]))
    add("oof.combo_set", all(combo_rows[c] for c in COMBOS),
        str({f"{p}×{m}": len(combo_rows[(p, m)]) for p, m in COMBOS}))

    table = []
    formula_by_combo = {}
    fold_of = {}
    for c in COMBOS:
        rows = combo_rows[c]
        tag = f"{c[0]}×{c[1]}"
        add(f"oof.{tag}.count", len(rows) == N_RECORDS, str(len(rows)))
        ids = [r["entry_id"].strip() for r in rows]
        add(f"oof.{tag}.id_set", set(ids) == src_ids and len(set(ids)) == len(ids),
            f"{len(set(ids))} ids")
        y, yh, err, folds = [], [], [], []
        fmap = {}
        for i, r in enumerate(rows, 2):
            eid = r["entry_id"].strip()
            f = r["formula"].strip()
            if eid not in src:
                add(f"oof.{tag}.unknown_id", False, eid)
                continue
            if f != src[eid]["formula"]:
                add(f"oof.{tag}.formula", False, f"{eid}: {f} vs {src[eid]['formula']}")
            yy = fnum(r["y"], f"{tag} y")
            yh_ = fnum(r["yhat"], f"{tag} yhat")
            ae = fnum(r["abs_error"], f"{tag} abs_error")
            dist = fnum(r["nearest_train_distance"], f"{tag} distance")
            if abs(yy - src[eid]["y"]) > 1e-12:
                add(f"oof.{tag}.y_mismatch", False, f"{eid}: {yy} vs {src[eid]['y']}")
            if abs(ae - abs(yy - yh_)) > 1e-12:
                add(f"oof.{tag}.abs_error", False, f"{eid}: {ae} vs {abs(yy - yh_)}")
            if dist < 0:
                add(f"oof.{tag}.distance_negative", False, f"{eid}: {dist}")
            fold = inum(r["outer_fold"], f"{tag} outer_fold")
            if fold not in FOLDS:
                add(f"oof.{tag}.bad_fold", False, f"{eid}: {fold}")
            y.append(yy)
            yh.append(yh_)
            err.append(ae)
            folds.append(fold)
            fmap.setdefault(f, []).append(r)
            fold_of[(c[0], c[1], eid)] = fold
        if len(y) != N_RECORDS:
            continue
        pooled_mae = mean(err)
        rmse = math.sqrt(mean([e * e for e in err]))
        r2v = r2_score(y, yh)
        macro = mean([mean([fnum(r["abs_error"], "abs_error") for r in rs])
                      for rs in fmap.values()])
        add(f"oof.{tag}.formula_set", set(fmap) == {v["formula"] for v in src.values()},
            f"{len(fmap)} formulas")
        add(f"oof.{tag}.folds_present", set(folds) == set(FOLDS), str(sorted(set(folds))))
        table.append({"protocol": c[0], "model": c[1], "n": len(rows),
                      "pooled_mae": pooled_mae, "rmse": rmse, "r2": r2v,
                      "macro_formula_mae": macro, "n_formula": len(fmap)})
        formula_by_combo[c] = fmap

    # ── group 每 formula 只在一折
    for model in ("mean", "ridge"):
        cross = [f for f, rs in (formula_by_combo.get(("group", model)) or {}).items()
                 if len({r["outer_fold"] for r in rs}) != 1]
        add(f"oof.group.{model}.formula_cross_fold", not cross, str(cross[:3]))

    # ── 与 protocol_comparison.csv 逐格比对
    _, cmp_rows, cmp_empty = read_table(run / "protocol_comparison.csv", REQ_CMP,
                                        optional=["n_formula"])
    add("comparison.optional_empty", not cmp_empty, str(cmp_empty[:5]))
    add("comparison.rows", len(cmp_rows) == 4, str(len(cmp_rows)))
    cmp_keys = [(r["protocol"], r["model"]) for r in cmp_rows]
    add("comparison.combo_set", sorted(cmp_keys) == sorted(COMBOS), str(cmp_keys))
    ref = {(r["protocol"], r["model"]): r for r in cmp_rows}
    for t in table:
        c = (t["protocol"], t["model"])
        r = ref.get(c)
        if not r:
            add("comparison.missing", False, str(c))
            continue
        tag = f"{c[0]}×{c[1]}"
        add(f"comparison.{tag}.n", inum(r["n"], "n") == t["n"], r["n"])
        for key in ("pooled_mae", "rmse", "r2", "macro_formula_mae"):
            add(f"comparison.{tag}.{key}", f"{t[key]:.4f}" == r[key],
                f"{t[key]:.4f} vs {r[key]}")
        if "n_formula" in r:
            add(f"comparison.{tag}.n_formula", inum(r["n_formula"], "n_formula") == t["n_formula"])
        frozen = FROZEN_ROWS.get(c)
        if frozen:
            add(f"comparison.{tag}.frozen",
                (f"{t['pooled_mae']:.4f}", f"{t['rmse']:.4f}", f"{t['r2']:.4f}",
                 f"{t['macro_formula_mae']:.4f}") == frozen)

    # ── formula_metrics 精确集合
    _, fm_rows, fm_empty = read_table(run / "formula_metrics.csv", REQ_FM)
    add("formula_metrics.optional_empty", not fm_empty, str(fm_empty[:5]))
    add("formula_metrics.rows", len(fm_rows) == 56, str(len(fm_rows)))
    fm_ref = {}
    for r in fm_rows:
        key = (r["protocol"], r["model"], r["formula"].strip())
        if key in fm_ref:
            add("formula_metrics.duplicate", False, str(key))
        fm_ref[key] = r
    add("formula_metrics.key_set", len(fm_ref) == 56, str(len(fm_ref)))
    for c, fmap in formula_by_combo.items():
        for f, rs in fmap.items():
            key = (c[0], c[1], f)
            r = fm_ref.get(key)
            if not r:
                add("formula_metrics.missing", False, str(key))
                continue
            my = mean([fnum(x["abs_error"], "abs_error") for x in rs])
            add(f"formula_metrics.{c[0]}.{c[1]}.{f}",
                f"{my:.4f}" == r["mae"] and inum(r["n"], "n") == len(rs),
                f"{my:.4f}/{len(rs)} vs {r['mae']}/{r['n']}")

    # ── fold_manifest
    _, man, man_empty = read_table(run / "fold_manifest.csv", REQ_MAN)
    add("fold_manifest.optional_empty", not man_empty)
    add("fold_manifest.rows", len(man) == 2 * N_RECORDS * 5, str(len(man)))
    add("fold_manifest.sha", sha256(run / "fold_manifest.csv") == MAN_OUTER_SHA,
        sha256(run / "fold_manifest.csv")[:16])
    man_map = {}
    man_list = {}
    for r in man:
        p = r["protocol"]
        f = inum(r["outer_fold"], "outer_fold")
        role = r["role"].strip()
        eid = r["entry_id"].strip()
        if p not in ("random", "group") or f not in FOLDS or role not in ("train", "eval"):
            add("fold_manifest.bad_key", False, f"{p}/{f}/{role}")
            continue
        if eid not in src:
            add("fold_manifest.unknown_id", False, eid)
            continue
        if r["formula"].strip() != src[eid]["formula"]:
            add("fold_manifest.formula", False, f"{eid}: {r['formula']} vs {src[eid]['formula']}")
        if abs(fnum(r["y"], "manifest y") - src[eid]["y"]) > 1e-4:
            add("fold_manifest.y", False, eid)
        man_map.setdefault((p, f, role), set()).add(eid)
        man_list.setdefault((p, f, role), []).append(eid)

    for p in ("random", "group"):
        for f in FOLDS:
            tr = man_map.get((p, f, "train"), set())
            ev = man_map.get((p, f, "eval"), set())
            add(f"fold_manifest.{p}.F{f}.train_unique",
                len(man_list.get((p, f, "train"), [])) == len(tr),
                f"{len(man_list.get((p, f, 'train'), []))} vs {len(tr)}")
            add(f"fold_manifest.{p}.F{f}.eval_unique",
                len(man_list.get((p, f, "eval"), [])) == len(ev),
                f"{len(man_list.get((p, f, 'eval'), []))} vs {len(ev)}")
            add(f"fold_manifest.{p}.F{f}.disjoint", not (tr & ev), f"{len(tr & ev)}")
            add(f"fold_manifest.{p}.F{f}.union", tr | ev == src_ids, f"{len(tr | ev)}")
            add(f"fold_manifest.{p}.F{f}.eval_n", len(ev) == EVAL_N[p][f],
                f"{len(ev)} vs {EVAL_N[p][f]}")
            ev_f = {src[i]["formula"] for i in ev}
            tr_f = {src[i]["formula"] for i in tr}
            add(f"fold_manifest.{p}.F{f}.eval_formulas", len(ev_f) == EVAL_FORMULAS[p][f],
                f"{len(ev_f)} vs {EVAL_FORMULAS[p][f]}")
            add(f"fold_manifest.{p}.F{f}.overlap", len(ev_f & tr_f) == OVERLAP[p][f],
                f"{len(ev_f & tr_f)} vs {OVERLAP[p][f]}")
            if p == "group":
                add(f"fold_manifest.group.F{f}.no_formula_overlap", not (ev_f & tr_f))

    # OOF 折号必须与 manifest 的评价折一致
    for p, m in COMBOS:
        bad_fold = 0
        for (pp, mm, eid), f in fold_of.items():
            if (pp, mm) != (p, m):
                continue
            if eid not in man_map.get((p, f, "eval"), set()):
                bad_fold += 1
        add(f"oof.{p}.{m}.fold_matches_manifest", bad_fold == 0, f"{bad_fold} 条不一致")

    # ── inner_fold_manifest：三内折必须精确划分每个外层训练集
    _, inm, inm_empty = read_table(run / "inner_fold_manifest.csv", REQ_INNER_MAN)
    add("inner_manifest.optional_empty", not inm_empty)
    add("inner_manifest.sha", sha256(run / "inner_fold_manifest.csv") == MAN_INNER_SHA,
        sha256(run / "inner_fold_manifest.csv")[:16])
    inner_map = {}
    inner_list = {}
    seen_inner = set()
    for r in inm:
        p = r["protocol"].strip()
        f = inum(r["outer_fold"], "outer_fold")
        k = inum(r["inner_fold"], "inner_fold")
        role = r["role"].strip()
        eid = r["entry_id"].strip()
        if p not in ("random", "group") or f not in FOLDS or k not in (0, 1, 2) \
                or role not in ("train", "eval"):
            add("inner_manifest.bad_key", False, f"{p}/{f}/{k}/{role}")
            continue
        if eid not in src:
            add("inner_manifest.unknown_id", False, eid)
            continue
        if r["formula"].strip() != src[eid]["formula"]:
            add("inner_manifest.formula", False,
                f"{eid}: {r['formula']} vs {src[eid]['formula']}")
        row_key = (p, f, k, role, eid)
        if row_key in seen_inner:
            add("inner_manifest.duplicate_row", False, str(row_key))
        seen_inner.add(row_key)
        inner_map.setdefault((p, f, k, role), set()).add(eid)
        inner_list.setdefault((p, f, k, role), []).append(eid)

    want_inner = {(p, f, k, role) for p in ("random", "group") for f in FOLDS
                  for k in (0, 1, 2) for role in ("train", "eval")}
    add("inner_manifest.key_set", set(inner_map) == want_inner,
        f"{len(inner_map)} 键 / 期望 {len(want_inner)}")
    expect_inner_rows = 3 * sum(len(man_map.get((p, f, "train"), set()))
                               for p in ("random", "group") for f in FOLDS)
    add("inner_manifest.rows", len(inm) == expect_inner_rows,
        f"{len(inm)} vs {expect_inner_rows}")

    for p in ("random", "group"):
        for f in FOLDS:
            outer_tr = man_map.get((p, f, "train"), set())
            n_tr = len(outer_tr)
            base, rem = divmod(n_tr, 3)
            ev_union = set()
            overlap_total = 0
            for k in (0, 1, 2):
                tr = inner_map.get((p, f, k, "train"), set())
                ev = inner_map.get((p, f, k, "eval"), set())
                add(f"inner_manifest.{p}.F{f}.{k}.train_unique",
                    len(inner_list.get((p, f, k, "train"), [])) == len(tr))
                add(f"inner_manifest.{p}.F{f}.{k}.eval_unique",
                    len(inner_list.get((p, f, k, "eval"), [])) == len(ev))
                add(f"inner_manifest.{p}.F{f}.{k}.disjoint", not (tr & ev), f"{len(tr & ev)}")
                add(f"inner_manifest.{p}.F{f}.{k}.partition",
                    not (tr & ev) and (tr | ev) == outer_tr,
                    f"{len(tr)}/{len(ev)} vs {n_tr}")
                if p == "random":
                    exp_ev = base + (1 if k < rem else 0)
                    add(f"inner_manifest.{p}.F{f}.{k}.eval_n", len(ev) == exp_ev,
                        f"{len(ev)} vs {exp_ev}")
                else:
                    # group 内层按 formula 分组切：先核整式进出，再核每折式数
                    tr_f_set = {src[i]["formula"] for i in outer_tr}
                    nf = len(tr_f_set)
                    fb, fr = divmod(nf, 3)
                    evf = {src[i]["formula"] for i in ev}
                    add(f"inner_manifest.group.F{f}.{k}.eval_formula_n",
                        len(evf) == fb + (1 if k < fr else 0),
                        f"{len(evf)} vs {fb + (1 if k < fr else 0)}")
                    add(f"inner_manifest.group.F{f}.{k}.formula_whole",
                        ev == {i for i in outer_tr if src[i]["formula"] in evf},
                        f"{len(ev)} 条 / {len(evf)} 式")
                    add(f"inner_manifest.group.F{f}.{k}.formula_disjoint",
                        not ({src[i]["formula"] for i in tr} & evf))
                overlap_total += len(ev & ev_union)
                ev_union |= ev
            add(f"inner_manifest.{p}.F{f}.eval_partition",
                ev_union == outer_tr and overlap_total == 0,
                f"覆盖 {len(ev_union)}/{n_tr}，重叠 {overlap_total}")

    # ── inner_cv_scores 与选中 λ
    _, inner, inner_empty = read_table(run / "inner_cv_scores.csv", REQ_INNER)
    add("inner_cv.optional_empty", not inner_empty, str(inner_empty[:5]))
    add("inner_cv.rows", len(inner) == 60, str(len(inner)))
    scores = {}
    seen_sc = set()
    for r in inner:
        p = r["protocol"].strip()
        f = inum(r["outer_fold"], "outer_fold")
        lam = fnum(r["lam"], "lam")
        key = (p, f, lam)
        if key in seen_sc:
            add("inner_cv.duplicate_key", False, str(key))
        seen_sc.add(key)
        if p not in ("random", "group") or f not in FOLDS or lam not in LAMBDA_GRID:
            add("inner_cv.bad_key", False, str(key))
            continue
        scores.setdefault((p, f), {})[lam] = fnum(r["pooled_mae"], "pooled_mae")
        if "n_oof" in r:
            add(f"inner_cv.{p}.F{f}.n_oof_{lam}",
                inum(r["n_oof"], "n_oof") == len(man_map.get((p, f, "train"), set())))
    want_sc = {(p, f, lam) for p in ("random", "group") for f in FOLDS for lam in LAMBDA_GRID}
    add("inner_cv.key_set", seen_sc == want_sc and len(inner) == 60,
        f"{len(seen_sc)} 键 / 期望 {len(want_sc)}")
    add("inner_cv.lambda_set",
        all(sorted(v) == sorted(LAMBDA_GRID) for v in scores.values()),
        str(len(scores)))
    add("inner_cv.fold_set", set(scores) == {(p, f) for p in ("random", "group") for f in FOLDS},
        str(sorted(scores)))

    _, foldm, foldm_empty = read_table(run / "fold_metrics.csv", REQ_FOLDM,
                                       optional=["eval_groups"],
                                       allow_empty={"overlap_formula"})
    add("fold_metrics.optional_empty", not foldm_empty, str(foldm_empty[:5]))
    add("fold_metrics.rows", len(foldm) == 10, str(len(foldm)))
    fm_by_key = {}
    fm_keys = []
    for r in foldm:
        p = r["protocol"].strip()
        f = inum(r["outer_fold"], "outer_fold")
        key = (p, f)
        if key in fm_by_key:
            add("fold_metrics.duplicate_key", False, str(key))
        fm_by_key[key] = r
        fm_keys.append(key)
    want_fm = {(p, f) for p in ("random", "group") for f in FOLDS}
    add("fold_metrics.key_set", set(fm_keys) == want_fm and len(fm_keys) == 10,
        f"{len(set(fm_keys))} 键 / 期望 10")
    for p in ("random", "group"):
        for f in FOLDS:
            r = fm_by_key.get((p, f))
            tag = f"{p}.F{f}"
            if r is None:
                add(f"fold_metrics.{tag}.missing", False, tag)
                continue
            add(f"fold_metrics.{tag}.n_train", inum(r["n_train"], "n_train") == len(man_map[(p, f, "train")]))
            add(f"fold_metrics.{tag}.n_eval", inum(r["n_eval"], "n_eval") == len(man_map[(p, f, "eval")]))
            ev_f = {src[i]["formula"] for i in man_map[(p, f, "eval")]}
            tr_f = {src[i]["formula"] for i in man_map[(p, f, "train")]}
            add(f"fold_metrics.{tag}.eval_formula", inum(r["n_eval_formula"], "n_eval_formula") == len(ev_f))
            add(f"fold_metrics.{tag}.train_formula", inum(r["n_train_formula"], "n_train_formula") == len(tr_f))
            if "overlap_formula" in r:
                got = {x for x in r["overlap_formula"].split(";") if x}
                add(f"fold_metrics.{tag}.overlap", got == (ev_f & tr_f), str(sorted(got)))
            lam = fnum(r["chosen_lambda"], "chosen_lambda")
            sc = scores.get((p, f), {})
            if sc:
                best = min(sc.values())
                pick = min([l for l, v in sc.items() if v - best <= 1e-12])
                add(f"fold_metrics.{tag}.lambda", abs(lam - pick) <= 1e-15,
                    f"{lam} vs {pick}")
            # 该折指标由 OOF 行独立复算
            rows = [x for x in (combo_rows[("random", "ridge")] if p == "random"
                                else combo_rows[("group", "ridge")])
                    if inum(x["outer_fold"], "outer_fold") == f]
            mae_r = mean([fnum(x["abs_error"], "abs_error") for x in rows])
            rmse_r = math.sqrt(mean([fnum(x["abs_error"], "abs_error") ** 2 for x in rows]))
            rows_m = [x for x in (combo_rows[("random", "mean")] if p == "random"
                                  else combo_rows[("group", "mean")])
                      if inum(x["outer_fold"], "outer_fold") == f]
            mae_m = mean([fnum(x["abs_error"], "abs_error") for x in rows_m])
            add(f"fold_metrics.{tag}.mae_ridge", f"{mae_r:.4f}" == r["mae_ridge"], r["mae_ridge"])
            add(f"fold_metrics.{tag}.rmse_ridge", f"{rmse_r:.4f}" == r["rmse_ridge"], r["rmse_ridge"])
            add(f"fold_metrics.{tag}.mae_mean", f"{mae_m:.4f}" == r["mae_mean"], r["mae_mean"])
            add(f"fold_metrics.{tag}.frozen_mae", f"{mae_r:.4f}" == FROZEN_FOLD_MAE[p][f],
                f"{mae_r:.4f} vs {FROZEN_FOLD_MAE[p][f]}")

    # ── bootstrap
    boot_path = run / "bootstrap_macro.csv"
    _, boot, boot_empty = read_table(boot_path, ["b", "macro_formula_mae"])
    add("bootstrap.optional_empty", not boot_empty)
    add("bootstrap.rows", len(boot) == 2000, str(len(boot)))
    bseen = set()
    bvals = []
    for i, r in enumerate(boot, 2):
        b = inum(r["b"], "b")
        if b in bseen:
            add("bootstrap.b_duplicate", False, str(b))
        bseen.add(b)
        bvals.append(fnum(r["macro_formula_mae"], "bootstrap value"))
    add("bootstrap.b_set", bseen == set(range(2000)), str(len(bseen)))
    add("bootstrap.value_range",
        min(bvals) <= max(bvals) and all(math.isfinite(v) for v in bvals))
    summary = json.loads((run / "bootstrap_summary.json").read_text(encoding="utf-8"))
    add("bootstrap.unit", summary.get("unit") == "formula" and summary.get("n_units") == 14)
    add("bootstrap.B", summary.get("B") == 2000 and summary.get("seed") == 2032)
    add("bootstrap.method", "linear" in str(summary.get("percentile_method", "")))
    add("bootstrap.note", "不保证总体 95% 覆盖" in str(summary.get("note", "")))
    gr = formula_by_combo.get(("group", "ridge")) or {}
    maes = [mean([fnum(x["abs_error"], "abs_error") for x in rs]) for rs in gr.values()]
    observed = mean(maes) if len(maes) == 14 else float("nan")
    add("bootstrap.observed",
        math.isfinite(summary.get("observed_macro_formula_mae", float("nan")))
        and abs(summary["observed_macro_formula_mae"] - observed) <= 1e-9,
        f"{summary.get('observed_macro_formula_mae')} vs {observed}")
    add("bootstrap.boot_mean", abs(summary.get("boot_mean", float("nan")) - mean(bvals)) <= 1e-9,
        f"{summary.get('boot_mean')} vs {mean(bvals)}")
    lo = pct_linear(bvals, 2.5)
    hi = pct_linear(bvals, 97.5)
    add("bootstrap.ci_low", abs(summary.get("ci_low_2.5", float("nan")) - lo) <= 1e-9,
        f"{summary.get('ci_low_2.5')} vs {lo}")
    add("bootstrap.ci_high", abs(summary.get("ci_high_97.5", float("nan")) - hi) <= 1e-9,
        f"{summary.get('ci_high_97.5')} vs {hi}")
    add("bootstrap.frozen_observed", abs(observed - FROZEN_BOOT[0]) <= 1e-6,
        f"{observed} vs {FROZEN_BOOT[0]}")
    add("bootstrap.frozen_ci",
        abs(lo - FROZEN_BOOT[1]) <= 1e-6 and abs(hi - FROZEN_BOOT[2]) <= 1e-6,
        f"{lo:.6f}/{hi:.6f}")
    bmeta = workflow.get("bootstrap") or {}
    add("bootstrap.status", bmeta.get("status") == "wrapper_export", str(bmeta.get("status")))
    add("bootstrap.hist_meta",
        (bmeta.get("hist") or {}).get("renderer") == "core.svg_hist"
        and (bmeta.get("hist") or {}).get("bins") == 40,
        str(bmeta.get("hist")))
    add("bootstrap.export_by",
        str((summary.get("export") or {}).get("by", "")).endswith("run_v5.py"),
        str((summary.get("export") or {}).get("by")))
    svg = (run / "bootstrap_hist.svg")
    text = svg.read_text(encoding="utf-8", errors="replace")
    add("bootstrap.hist_exists", svg.stat().st_size > 800 and "<svg" in text and "macro-formula MAE" in text,
        str(svg.stat().st_size))
    add("bootstrap.hist_bins", text.count('fill="#1E4FA8"') == 40,
        f"{text.count('fill=\"#1E4FA8\"')} 个柱")
    # 直方图必须与本次 CSV 对应：5 个刻度 = min/max；40 个柱高反推计数，合计 2000
    ticks = re.findall(r'<text x="[\d.-]+" y="\d+" font-size="11" fill="#6B7889" '
                       r'text-anchor="middle">([\d.]+)</text>', text)
    vmin, vmax = min(bvals), max(bvals)
    add("bootstrap.hist_range",
        len(ticks) == 5 and ticks[0] == f"{vmin:.3f}" and ticks[-1] == f"{vmax:.3f}",
        f"{ticks[:1]}..{ticks[-1:]} vs {vmin:.3f}/{vmax:.3f}")
    hs = [float(x) for x in re.findall(r'<rect x="[\d.-]+" y="[\d.-]+" width="[\d.-]+" '
                                       r'height="([\d.-]+)" fill="#1E4FA8"', text)]
    hist_ok = False
    if len(hs) == 40 and sum(hs) > 0:
        cmax = 280.0 * 2000 / sum(hs)
        counts = [h * cmax / 280.0 for h in hs]
        exp = [0] * 40
        for v in bvals:
            k = int((v - vmin) / (vmax - vmin) * 40)
            exp[min(max(k, 0), 39)] += 1
        hist_ok = (all(abs(c - round(c)) <= 0.51 for c in counts)
                   and [round(c) for c in counts] == exp
                   and sum(round(c) for c in counts) == 2000)
    add("bootstrap.hist_counts", hist_ok, f"sum_h={sum(hs):.1f}" if hs else "no bars")

    failures = [c for c in checks if not c["ok"]]
    report = {
        "schema": "lec8-v5-check/1",
        "lecture": 8,
        "generated_at_local": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "run_dir": str(run),
        "code_dir": str(HERE),
        "mode": workflow.get("mode"),
        "checks_total": len(checks),
        "checks_passed": len(checks) - len(failures),
        "failures": failures[:80],
        "all_match": not failures,
        "table": [{**t, "pooled_mae": round(t["pooled_mae"], 4), "rmse": round(t["rmse"], 4),
                   "r2": round(t["r2"], 4), "macro_formula_mae": round(t["macro_formula_mae"], 4)}
                  for t in table],
        "workflow": {"entry": workflow.get("entry"), "entry_version": workflow.get("entry_version"),
                     "mode": workflow.get("mode"), "exit_code": workflow.get("exit_code"),
                     "elapsed_s": workflow.get("elapsed_s")},
        "bootstrap_display": {
            "source": "bootstrap_macro.csv（2000 份成分重采样）",
            "ppt_native_bins": 30,
            "svg_export_bins": 40,
            "note": "P42 课件原生图为 30 箱；代码导出的 bootstrap_hist.svg 由核心 svg_hist 渲染为 40 箱；"
                    "同一 CSV、同一组统计量，箱数不同，不是同一张图。",
        },
        "boundary": [
            "检查只读运行 OOF、源 CSV、manifest 与汇总表；不调用核心拟合，也不重新训练模型。",
            "全部通过表示该运行与冻结协议、源数据、成员清单和指标定义自洽；不等于模型可外推到新家族。",
            "single 单折运行不提供完整 OOF，本脚本按输入错误拒绝（exit 2）。",
        ],
    }

    # 发布报告到全新目录（失败也写报告；目标已存在则拒绝）
    try:
        probe = out.parent
        while not probe.exists():
            probe = probe.parent
        stage = Path(tempfile.mkdtemp(prefix=f".check_v5_{uuid.uuid4().hex[:8]}_", dir=str(probe)))
    except OSError as exc:
        print(f"[check_v5] 无法创建暂存目录（{exc}）；未写报告：{out}", file=sys.stderr)
        return 3
    try:
        try:
            (stage / "check_report.json").write_text(
                json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            with (stage / "check_table.csv").open("w", encoding="utf-8-sig", newline="") as f:
                w = csv.writer(f)
                w.writerow(["protocol", "model", "n", "pooled_mae", "rmse", "r2",
                            "macro_formula_mae", "n_formula"])
                for t in report["table"]:
                    w.writerow([t["protocol"], t["model"], t["n"], f"{t['pooled_mae']:.4f}",
                                f"{t['rmse']:.4f}", f"{t['r2']:.4f}",
                                f"{t['macro_formula_mae']:.4f}", t["n_formula"]])
            out.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            print(f"[check_v5] 写报告失败（{exc}）；目标未创建：{out}", file=sys.stderr)
            return 3
        try:
            os.rename(stage, out)
        except FileExistsError:
            die2(f"发布时目标被并发创建，已保留既有目标：{out}")
        except OSError as exc:
            print(f"[check_v5] 报告发布失败（{exc}）；既有目标未被修改：{out}", file=sys.stderr)
            return 3
    finally:
        shutil.rmtree(stage, ignore_errors=True)

    print(f"[check_v5] checks={len(checks)} passed={len(checks) - len(failures)} failures={len(failures)}")
    print(f"[check_v5] report -> {out}")
    if failures:
        for x in failures[:12]:
            print(f"  - {x['name']}: {x['detail']}")
        return 1
    print("[check_v5] 全部通过：四行指标、14 式 macro、成员/折号、bootstrap 与 workflow 绑定一致")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
