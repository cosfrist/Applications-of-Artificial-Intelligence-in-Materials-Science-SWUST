# -*- coding: utf-8 -*-
"""第 9 讲 V5 独立复算与完整性检查（只读；不训练任何模型）。

检查对象：``run_v5.py --mode full`` 的完整运行目录
（24 个输出 + 4 个审计文件 + workflow.json，顶层 26 项）。

本脚本做四类事：
1. **workflow 绑定**：schema/版本/任务/模式（只收 full-all-foldnull）/exit_code/
   两组输入 SHA 与路径/四个代码 SHA（核心、冻结检查器、运行入口、**本检查入口自身**）/
   七组种子与规则/覆盖 379 条 14 式 2274 行 OOF/includes_development/固定输出集合；
   并与 versions.json、data_card.json、实际数据交叉核对。
2. **从冻结成员与数据重建**：379 条四特征、外层/内层折；逐折 scaler、均值模型、
   Ridge 系数与 OOF 预测；6 个 λ 与 8 组 RF 候选的内层全精度 pooled MAE（RF 用审计
   森林前向预测，不重训）；λ 与 RF 的选型按原并列规则复核；外层森林 meta
   （params/stage/fit_indices/seed）与实际折成员一致。
3. **开发解释**：group 外层 0 → inner0 的 194/90 成员、7 式/4 式、开发森林 meta、
   基准 MAE、40 次置换（逐次与摘要）、4 点 PDP、相关矩阵。
4. 调冻结的 ``core/student_check.py`` 做其既有科学检查（不 import 核心）。

会话口径：``inner_cv_scores.csv`` 是四位显示，比较按 ``f"{x:.4f}"``；选型用本脚本
重算的全精度值，不用四位 CSV 重新判并列。单折/开发运行没有完整 OOF，按输入错误拒绝。

退出码：0 全过；1 有检查不通过（仍写报告）；2 输入/保护错误（不写报告）；
3 写报告或发布失败（含 OSError，可读诊断，不抛 traceback）。
"""
from __future__ import annotations

import argparse
import csv
import datetime as _dt
import gzip
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CORE = HERE / "core" / "lec9_models.py"
CHECKER = HERE / "core" / "student_check.py"
DATA = HERE / "core" / "data" / "nomad_snapshot.csv"
ELEM = HERE / "core" / "data" / "element_properties.csv"
DEMO = HERE / "outputs"

CORE_SHA = "f0c0714d2471cf4f81c67d3b0c8831cbb5521c1a646698c254efc4f608c86f3d"
CHECK_SHA = "ef549bdedd71b392a3c964a51a06f397594cefe950eaab8347b6226984378d0d"
DATA_SHA = "166edc1597faa6aa2bd4d4f7011a07e7a406cd61d41aad2a7e60e59bf152cfb3"
ELEM_SHA = "35d43a8c7f3263364a893b0ebbb50da6f31a5514a8d658d3fec1a4d7413fe3ce"

SEEDS = {
    "outer_random": 2029, "outer_group": 2030, "inner_base": 2031,
    "cart": 9040, "refit": 9041,
    "permutation": 9042, "development": 9043,
}
LAMBDA_GRID = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]
RF_GRID = [(d, l, m) for d in (2, 4) for l in (10, 3) for m in (2, 4)]
FEATURES = ["mean_Z", "var_Z", "mean_EN", "range_EN"]
TIE_TOL = 1e-12
DEV_OUTER, DEV_INNER = 0, 0
N_TREES = 32

AUDIT = ["rf_audit/README.txt", "rf_audit/bootstrap_members.csv.gz",
         "rf_audit/entry_index.csv", "rf_audit/trees.jsonl.gz"]
FULL_FILES = [
    "data_card.json", "development_manifest.csv", "development_model.json",
    "feature_correlation.csv", "fold_manifest.csv", "fold_metrics.csv", "fold_models.json",
    "formula_metrics.csv", "inner_cv_scores.csv", "inner_fold_manifest.csv",
    "oof_group_rf.svg", "oof_predictions.csv", "pdp.csv", "pdp_mean_Z.svg",
    "permutation_importance.csv", "permutation_importance.svg", "permutation_summary.json",
    "protocol_comparison.csv", "protocol_macro.svg", "protocol_mae.svg",
    "run_log.txt", "support_meanZ_varZ.svg", "versions.json",
]

CHECKS = []


def add(name, ok, detail=""):
    CHECKS.append({"name": name, "ok": bool(ok), "detail": str(detail)})


def section(name, exc):
    add(f"{name}.parse", False, f"{type(exc).__name__}: {exc}")


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


SYMBOLS = {"ŷ": "yhat", "→": "->", "←": "<-", "≥": ">=", "≤": "<=",
           "×": "x", "…": "...", "\u2011": "-", "\u2013": "-", "\u2014": "-"}


def _console(text) -> str:
    """把控制台不可编码的字符降到 ASCII/替换符，避免默认 GBK 控制台抛 traceback。"""
    text = str(text)
    for k, v in SYMBOLS.items():
        text = text.replace(k, v)
    enc = getattr(sys.stderr, "encoding", None) or "utf-8"
    try:
        text.encode(enc)
        return text
    except (UnicodeEncodeError, LookupError):
        return text.encode(enc, "replace").decode(enc, "replace")


def _say(text, err=False) -> None:
    print(_console(text), file=sys.stderr if err else sys.stdout)


def _norm(p: Path) -> str:
    try:
        q = p.resolve(strict=False)
    except OSError:
        q = p.absolute()
    return os.path.normcase(str(q))


def die2(msg: str) -> "None":
    _say(f"[check_v5] 输入错误：{msg}", err=True)
    raise SystemExit(2)


def guard_output(out: Path, run: Path) -> None:
    if os.path.lexists(out):
        die2(f"--output-dir 已存在，拒绝覆盖：{out}")
    if out.parent == out:
        die2("拒绝把磁盘根目录当作输出")
    protected = [HERE, HERE / "core", DATA.parent, DEMO, HERE / "outputs"]
    old_code = HERE.parent / "code"
    if old_code.exists():
        protected.append(old_code)
    t = _norm(out)
    for root in protected:
        r = _norm(root)
        if t == r or t.startswith(r + os.sep):
            die2(f"报告目录位于受保护目录内：{root}")
    rr = _norm(run)
    if t == rr or t.startswith(rr + os.sep):
        die2(f"报告目录位于输入 run 目录内：{run}")
    if rr.startswith(t + os.sep):
        die2(f"报告目录是输入 run 目录的祖先：{out}")


def close_abs(a, b, atol=1e-9) -> bool:
    try:
        a, b = float(a), float(b)
    except (TypeError, ValueError):
        return False
    if not (math.isfinite(a) and math.isfinite(b)):
        return False
    return abs(a - b) <= atol


def close(a, b, tol=1e-9) -> bool:
    try:
        a, b = float(a), float(b)
    except (TypeError, ValueError):
        return False
    if not (math.isfinite(a) and math.isfinite(b)):
        return False
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def fmt4(v) -> str:
    return f"{float(v):.4f}"


TOKEN = re.compile(r"([A-Z][a-z]?)(\d*)")


def parse_counts(formula: str, elements: dict) -> dict:
    counts, pos = {}, 0
    while pos < len(formula):
        m = TOKEN.match(formula, pos)
        if not m:
            raise ValueError(f"化学式无法解析：{formula!r}（位置 {pos}）")
        sym, num = m.group(1), m.group(2)
        if sym not in elements:
            raise ValueError(f"未知元素 {sym}（{formula!r}）")
        n = int(num) if num else 1
        if n <= 0:
            raise ValueError(f"非正计数 {n}（{formula!r}）")
        counts[sym] = counts.get(sym, 0) + n
        pos = m.end()
    if not counts:
        raise ValueError(f"空化学式：{formula!r}")
    return counts


def features(counts: dict, elements: dict) -> np.ndarray:
    syms = list(counts)
    n = np.array([counts[s] for s in syms], dtype=float)
    frac = n / n.sum()
    z = np.array([elements[s][0] for s in syms], dtype=float)
    en = np.array([elements[s][1] for s in syms], dtype=float)
    mean_z = float((frac * z).sum())
    var_z = float((frac * (z - mean_z) ** 2).sum())
    mean_en = float((frac * en).sum())
    range_en = float(en.max() - en.min())
    return np.array([mean_z, var_z, mean_en, range_en])


def load_elements(path: Path) -> dict:
    rows = list(csv.DictReader(path.open(encoding="utf-8-sig")))
    return {r["element"]: (float(r["Z"]), float(r["electronegativity_pauling"]))
            for r in rows}


def load_rows(path: Path, elements: dict) -> list:
    rows = []
    with path.open(encoding="utf-8-sig") as f:
        for i, r in enumerate(csv.DictReader(f)):
            gap = (r.get("band_gap") or "").strip()
            if not gap:
                continue
            formula = r["formula"].strip()
            rows.append({"idx": i, "entry_id": r["entry_id"].strip(), "formula": formula,
                         "y": float(gap), "x": features(parse_counts(formula, elements), elements)})
    return rows


def outer_folds(rows: list, protocol: str) -> list:
    n = len(rows)
    if protocol == "random":
        perm = np.random.default_rng(SEEDS["outer_random"]).permutation(n)
        out = []
        for k, ev in enumerate(np.array_split(perm, 5)):
            ev = np.sort(ev)
            tr = np.sort(np.setdiff1d(np.arange(n), ev))
            out.append({"fold": k, "eval_idx": ev, "train_idx": tr,
                        "eval_groups": sorted({rows[i]["formula"] for i in ev})})
        return out
    formulas = sorted({r["formula"] for r in rows})
    perm = np.random.default_rng(SEEDS["outer_group"]).permutation(len(formulas))
    shuffled = [formulas[i] for i in perm]
    out = []
    for k, gi in enumerate(np.array_split(np.arange(len(formulas)), 5)):
        evg = sorted(shuffled[i] for i in gi)
        trg = sorted(set(formulas) - set(evg))
        ev = np.array([r["idx"] for r in rows if r["formula"] in evg])
        tr = np.array([r["idx"] for r in rows if r["formula"] in trg])
        out.append({"fold": k, "eval_idx": ev, "train_idx": tr, "eval_groups": evg})
    return out


def inner_folds(rows: list, protocol: str, train_idx: np.ndarray, outer: int) -> list:
    seed = SEEDS["inner_base"] + outer
    if protocol == "random":
        idx = np.sort(train_idx)
        perm = np.random.default_rng(seed).permutation(len(idx))
        out = []
        for j, p in enumerate(np.array_split(perm, 3)):
            ev = np.sort(idx[p])
            tr = np.sort(np.setdiff1d(idx, ev))
            out.append({"inner": j, "train_idx": tr, "eval_idx": ev,
                        "eval_groups": sorted({rows[i]["formula"] for i in ev})})
        return out
    formulas = sorted({rows[i]["formula"] for i in train_idx})
    perm = np.random.default_rng(seed).permutation(len(formulas))
    shuffled = [formulas[i] for i in perm]
    out = []
    for j, gi in enumerate(np.array_split(np.arange(len(formulas)), 3)):
        evg = sorted(shuffled[i] for i in gi)
        trg = sorted(set(formulas) - set(evg))
        ev = np.array([rows[i]["idx"] for i in train_idx if rows[i]["formula"] in evg])
        tr = np.array([rows[i]["idx"] for i in train_idx if rows[i]["formula"] in trg])
        out.append({"inner": j, "train_idx": tr, "eval_idx": ev, "eval_groups": evg})
    return out


def std_fit(X):
    mu = X.mean(axis=0)
    sd = X.std(axis=0, ddof=0)
    sd[sd == 0] = 1.0
    return mu, sd


def fit_mean(y):
    return {"intercept": float(y.mean()), "coef": [0.0] * len(FEATURES)}


def fit_ridge(Z, y, lam):
    n = len(y)
    zm, ym = Z.mean(axis=0), y.mean()
    Zc, yc = Z - zm, y - ym
    A = Zc.T @ Zc + n * lam * np.eye(Z.shape[1])
    b = np.linalg.solve(A, Zc.T @ yc)
    return {"intercept": float(ym - zm @ b), "coef": b.tolist(), "lam": float(lam)}


def pred_lin(m, Z):
    return m["intercept"] + Z @ np.asarray(m["coef"], dtype=float)


def mae(y, yh):
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(yh))))


def rmse(y, yh):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(yh)) ** 2)))


def r2(y, yh):
    y = np.asarray(y, dtype=float)
    sst = float(np.sum((y - y.mean()) ** 2))
    return float("nan") if sst == 0 else float(1.0 - np.sum((y - yh) ** 2) / sst)


def rf_label(params):
    return f"d{params['max_depth']}-l{params['min_leaf']}-m{params['mtry']}"


def label_params(label):
    m = re.fullmatch(r"d(\d+)-l(\d+)-m(\d+)", label or "")
    if not m:
        return None
    return {"max_depth": int(m.group(1)), "min_leaf": int(m.group(2)),
            "mtry": int(m.group(3))}


def conv_tree(n):
    if n.get("leaf"):
        return (None, None, None, None, float(n["value"]))
    return (int(n["feature"]), float(n["threshold"]),
            conv_tree(n["left"]), conv_tree(n["right"]), float(n["mean"]))


def tree_pred(tree, x):
    while tree[0] is not None:
        tree = tree[2] if x[tree[0]] <= tree[1] else tree[3]
    return tree[4]


def forest_pred(trees, x):
    return float(np.mean([tree_pred(t, x) for t in trees]))


def read_csv(path: Path) -> list:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass
    ap = argparse.ArgumentParser(description="第 9 讲 V5 独立复算与完整性检查")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--output-dir", required=True)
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

    for p, want, tag in ((CHECKER, CHECK_SHA, "独立检查器"), (DATA, DATA_SHA, "快照"),
                         (ELEM, ELEM_SHA, "元素表")):
        if not p.is_file():
            die2(f"缺少{tag}：{p}")
        if sha256(p) != want:
            die2(f"{tag} SHA 不符：{sha256(p)}")

    wf_path = run / "workflow.json"
    if not wf_path.is_file():
        die2("运行目录缺少 workflow.json；无法确认是否为完整运行")
    try:
        wf = load_json(wf_path)
    except (OSError, json.JSONDecodeError) as exc:
        die2(f"workflow.json 无法解析：{exc}")

    if not isinstance(wf, dict):
        die2("workflow.json 顶层不是对象")
    if wf.get("mode") != "full" or wf.get("protocol") != "all" or wf.get("outer_fold") is not None:
        die2("check_v5 只接受 full/all 完整运行；single 与 development 不提供完整 OOF")
    if wf.get("exit_code") != 0:
        die2("workflow.exit_code != 0，运行并未成功")

    # ── 1. workflow 身份与绑定
    add("workflow.schema", wf.get("schema") == "lec9-v5-workflow/1", wf.get("schema"))
    add("workflow.identity",
        wf.get("lecture") == 9 and wf.get("entry") == "code_v5/run_v5.py"
        and isinstance(wf.get("entry_version"), str) and bool(wf.get("entry_version"))
        and isinstance(wf.get("task"), str) and bool(wf.get("task")),
        f"{wf.get('lecture')}/{wf.get('entry')}/{wf.get('entry_version')}")
    add("workflow.exit_code", wf.get("exit_code") == 0, wf.get("exit_code"))

    wf_seeds = wf.get("seeds")
    add("workflow.seeds", isinstance(wf_seeds, dict) and wf_seeds == SEEDS, str(wf_seeds))
    rules = wf.get("seed_rules")
    add("workflow.seed_rules",
        isinstance(rules, dict) and set(rules) == set(SEEDS)
        and all(isinstance(v, str) and len(v) >= 8 for v in rules.values()),
        f"{len(rules) if isinstance(rules, dict) else 0} 条")

    inputs = wf.get("inputs") if isinstance(wf.get("inputs"), dict) else {}
    snap = inputs.get("snapshot") if isinstance(inputs.get("snapshot"), dict) else {}
    elem = inputs.get("elements") if isinstance(inputs.get("elements"), dict) else {}
    add("workflow.input.snapshot",
        snap.get("path") == "code_v5/core/data/nomad_snapshot.csv" and snap.get("sha256") == DATA_SHA,
        f"{snap.get('path')}/{str(snap.get('sha256'))[:12]}")
    add("workflow.input.elements",
        elem.get("path") == "code_v5/core/data/element_properties.csv"
        and elem.get("sha256") == ELEM_SHA,
        f"{elem.get('path')}/{str(elem.get('sha256'))[:12]}")

    code = wf.get("code") if isinstance(wf.get("code"), dict) else {}
    add("workflow.code.core", (code.get("core") or {}).get("sha256") == CORE_SHA,
        str((code.get("core") or {}).get("sha256"))[:12])
    add("workflow.code.checker", (code.get("checker") or {}).get("sha256") == CHECK_SHA,
        str((code.get("checker") or {}).get("sha256"))[:12])
    wrapper_path = HERE / "run_v5.py"
    add("workflow.code.wrapper",
        wrapper_path.is_file()
        and (code.get("wrapper") or {}).get("sha256") == sha256(wrapper_path),
        str((code.get("wrapper") or {}).get("sha256"))[:12])
    add("workflow.code.check_entry",
        (code.get("check_entry") or {}).get("sha256") == sha256(Path(__file__).resolve()),
        str((code.get("check_entry") or {}).get("sha256"))[:12])

    cov = wf.get("coverage") if isinstance(wf.get("coverage"), dict) else {}
    add("workflow.coverage",
        cov.get("n_records") == 379 and cov.get("n_formula") == 14
        and cov.get("oof_rows") == 2274 and cov.get("complete_oof") is True
        and cov.get("includes_development") is True,
        f"{cov.get('n_records')}/{cov.get('n_formula')}/{cov.get('oof_rows')}/"
        f"{cov.get('complete_oof')}/{cov.get('includes_development')}")
    add("workflow.acceptance_status",
        (wf.get("acceptance") or {}).get("status") == "pending_independent_review",
        (wf.get("acceptance") or {}).get("status"))
    try:
        t0 = _dt.datetime.fromisoformat(wf["started_at_local"])
        t1 = _dt.datetime.fromisoformat(wf["finished_at_local"])
        add("workflow.timestamps", t0 <= t1 and t0.year >= 2025,
            f"{wf['started_at_local']} → {wf['finished_at_local']}")
    except (KeyError, TypeError, ValueError) as exc:
        add("workflow.timestamps", False, exc)

    # ── 2. 文件集与逐输出 SHA
    try:
        entries = sorted(p.name for p in run.iterdir())
        want_entries = sorted(FULL_FILES + ["rf_audit", "workflow.json"])
        add("run.file_set", entries == want_entries,
            f"实际 {len(entries)} / 期望 {len(want_entries)}；"
            f"多 {sorted(set(entries) - set(want_entries))[:3]}；"
            f"缺 {sorted(set(want_entries) - set(entries))[:3]}")
        listed = wf.get("outputs") if isinstance(wf.get("outputs"), dict) else {}
        want_keys = sorted(FULL_FILES + AUDIT)
        add("workflow.outputs.set", sorted(listed) == want_keys,
            f"{len(listed)} / {len(want_keys)}")
        bad = []
        for rel in FULL_FILES + AUDIT:
            p = run / rel
            meta = listed.get(rel) or {}
            if not p.is_file():
                bad.append(f"{rel}:缺")
                continue
            if meta.get("sha256") != sha256(p) or meta.get("bytes") != p.stat().st_size:
                bad.append(f"{rel}:{meta.get('bytes')}/{p.stat().st_size}")
        add("output.hashes", not bad, f"{len(bad)} 项不符：{bad[:3]}")
    except OSError as exc:
        section("run", exc)

    # ── 3. 审计清单与森林 meta
    trees = {}
    try:
        with gzip.open(run / "rf_audit" / "trees.jsonl.gz", "rt", encoding="utf-8") as f:
            records = [json.loads(line) for line in f]
        with gzip.open(run / "rf_audit" / "bootstrap_members.csv.gz", "rt",
                       encoding="utf-8") as f:
            n_boot = sum(1 for _ in f) - 1
        add("audit.records", len(records) == 275, len(records))
        add("audit.bootstrap_rows", n_boot == 8800, n_boot)
        for rec in records:
            meta = rec.get("meta") or {}
            key = (meta.get("protocol"), meta.get("outer_fold"), meta.get("stage"),
                   meta.get("candidate"))
            if key in trees:
                add("audit.duplicate_meta", False, str(key))
            trees[key] = [conv_tree(t) for t in rec.get("trees") or []]
        add("audit.duplicate_meta", True)
        add("audit.forest_sizes",
            all(len(v) == N_TREES for v in trees.values()),
            f"{min(len(v) for v in trees.values())}—{max(len(v) for v in trees.values())}")
    except (OSError, json.JSONDecodeError, KeyError, TypeError, AttributeError) as exc:
        section("audit", exc)
        records = []

    # ── 4. 重建数据与折
    elements = load_elements(ELEM)
    rows = load_rows(DATA, elements)
    X = np.array([r["x"] for r in rows], dtype=float)
    y = np.array([r["y"] for r in rows], dtype=float)
    ids = [r["entry_id"] for r in rows]
    idx_of = {r["entry_id"]: r["idx"] for r in rows}
    formulas = {r["formula"] for r in rows}
    add("data.rows", len(rows) == 379, len(rows))
    add("data.formula", len(formulas) == 14, len(formulas))
    add("data.unique_ids", len(set(ids)) == len(ids), len(set(ids)))

    try:
        eidx = read_csv(run / "rf_audit" / "entry_index.csv")
        ok = len(eidx) == 379
        if ok:
            for k, r in enumerate(eidx):
                i = int(r["global_idx"])
                if i != k or r["entry_id"] != ids[i] or r["formula"] != rows[i]["formula"] \
                        or not close(r["y"], rows[i]["y"], 1e-12):
                    ok = False
                    break
        add("data.entry_index", ok, f"{len(eidx)} 行")
    except (OSError, KeyError, ValueError, AttributeError) as exc:
        section("entry_index", exc)

    folds = {p: outer_folds(rows, p) for p in ("random", "group")}
    inners = {(p, f["fold"]): inner_folds(rows, p, f["train_idx"], f["fold"])
              for p in ("random", "group") for f in folds[p]}
    by_fold_eval = {(p, f["fold"]): set(f["eval_idx"].tolist())
                    for p in folds for f in folds[p]}
    by_fold_train = {(p, f["fold"]): set(f["train_idx"].tolist())
                     for p in folds for f in folds[p]}

    # ── 5. 版本与数据卡
    try:
        versions = load_json(run / "versions.json")
        if not isinstance(versions, dict):
            add("versions.root", False, type(versions).__name__)
            versions = {}
        add("versions.seeds", versions.get("seeds") == SEEDS, str(versions.get("seeds")))
        add("versions.grids",
            [float(x) for x in versions.get("lambda_grid", [])] == LAMBDA_GRID
            and versions.get("rf_grid") == [rf_label({"max_depth": d, "min_leaf": l, "mtry": m})
                                            for d, l, m in RF_GRID],
            f"λ {len(versions.get('lambda_grid', []))} / RF {len(versions.get('rf_grid', []))}")
        add("versions.shape",
            versions.get("n_outer") == 5 and versions.get("n_inner") == 3
            and versions.get("n_trees") == N_TREES and versions.get("n_records") == 379
            and versions.get("n_formula") == 14,
            f"{versions.get('n_outer')}/{versions.get('n_inner')}/{versions.get('n_trees')}")
        add("versions.data_sha",
            versions.get("data_sha256") == DATA_SHA
            and versions.get("element_properties_sha256") == ELEM_SHA,
            str(versions.get("data_sha256"))[:12])
        add("versions.runtime",
            isinstance(versions.get("python"), str) and isinstance(versions.get("numpy"), str)
            and isinstance(versions.get("elapsed_s"), (int, float)),
            f"{versions.get('python')}/{versions.get('numpy')}/{versions.get('elapsed_s')}")
        add("versions.runtime_match",
            (wf.get("versions") or {}).get("numpy") == versions.get("numpy")
            and (wf.get("versions") or {}).get("python") == versions.get("python"),
            f"{wf.get('versions')}")

        card = load_json(run / "data_card.json")
        if not isinstance(card, dict):
            add("data_card.root", False, type(card).__name__)
            card = {}
        add("data_card.shape",
            card.get("n_records") == 379 and card.get("n_formula") == 14,
            f"{card.get('n_records')}/{card.get('n_formula')}")
        add("data_card.features",
            (card.get("features") or {}).get("names") == FEATURES,
            str((card.get("features") or {}).get("names")))
        add("data_card.source",
            (card.get("source") or {}).get("input_sha256") == DATA_SHA
            and (card.get("source") or {}).get("reference_snapshot_sha256") == DATA_SHA
            and (card.get("source") or {}).get("element_properties_sha256") == ELEM_SHA,
            str((card.get("source") or {}).get("input_sha256"))[:12])
        add("data_card.protocols",
            ((card.get("protocols") or {}).get("random") or {}).get("seed") == SEEDS["outer_random"]
            and ((card.get("protocols") or {}).get("group") or {}).get("seed") == SEEDS["outer_group"]
            and ((card.get("inner") or {}).get("seed_base") == SEEDS["inner_base"])
            and ((card.get("inner") or {}).get("rf_trees") == N_TREES),
            str((card.get("protocols") or {}).get("random")))
    except (OSError, json.JSONDecodeError, KeyError, TypeError, AttributeError) as exc:
        section("versions_card", exc)
        versions, card = {}, {}

    # ── 6. manifest 与折成员
    try:
        man = read_csv(run / "fold_manifest.csv")
        want_rows = 2 * 379 * 5
        add("fold_manifest.rows", len(man) == want_rows, f"{len(man)} / {want_rows}")
        seen = set()
        bad = 0
        for r in man:
            p = r.get("protocol")
            f = int(r.get("outer_fold", -1))
            role = r.get("role")
            eid = r.get("entry_id")
            if p not in ("random", "group") or f not in range(5) or role not in ("train", "eval") \
                    or eid not in idx_of:
                bad += 1
                continue
            key = (p, f, role)
            want = by_fold_train.get((p, f)) if role == "train" else by_fold_eval.get((p, f))
            if idx_of[eid] not in (want or set()):
                bad += 1
            if not close_abs(r.get("y"), rows[idx_of[eid]]["y"], 1e-4) \
                    or r.get("formula") != rows[idx_of[eid]]["formula"]:
                bad += 1
            seen.add((p, f, role, eid))
        add("fold_manifest.members", bad == 0 and len(seen) == want_rows,
            f"bad={bad} unique={len(seen)}")
        add("fold_manifest.disjoint",
            all(not (by_fold_train[(p, f["fold"])] & by_fold_eval[(p, f["fold"])])
                for p in folds for f in folds[p]))
    except (OSError, KeyError, ValueError, AttributeError) as exc:
        section("fold_manifest", exc)

    try:
        inm = read_csv(run / "inner_fold_manifest.csv")
        want = 3 * sum(len(f["train_idx"]) for p in folds for f in folds[p])
        add("inner_manifest.rows", len(inm) == want, f"{len(inm)} / {want}")
        key_map = {}
        bad = 0
        for r in inm:
            p = r.get("protocol")
            f = int(r.get("outer_fold", -1))
            k = int(r.get("inner_fold", -1))
            role = r.get("role")
            eid = r.get("entry_id")
            if p not in ("random", "group") or f not in range(5) or k not in range(3) \
                    or role not in ("train", "eval") or eid not in idx_of:
                bad += 1
                continue
            key_map.setdefault((p, f, k, role), set()).add(idx_of[eid])
        add("inner_manifest.keys", len(key_map) == 2 * 5 * 3 * 2, len(key_map))
        for p in ("random", "group"):
            for f in range(5):
                for k in range(3):
                    itr = inners[(p, f)][k]["train_idx"].tolist()
                    iev = inners[(p, f)][k]["eval_idx"].tolist()
                    if key_map.get((p, f, k, "train")) != set(itr) \
                            or key_map.get((p, f, k, "eval")) != set(iev):
                        bad += 1
        add("inner_manifest.members", bad == 0, f"bad={bad}")
        add("inner_manifest.partition",
            all(set(inners[(p, f)][k]["train_idx"]) | set(inners[(p, f)][k]["eval_idx"])
                == set(folds[p][f]["train_idx"])
                for p in folds for f in range(5) for k in range(3)))
    except (OSError, KeyError, ValueError, AttributeError) as exc:
        section("inner_manifest", exc)

    # ── 7. fold_metrics
    try:
        fmet = read_csv(run / "fold_metrics.csv")
        add("fold_metrics.rows", len(fmet) == 10, len(fmet))
        byk = {(r["protocol"], int(r["outer_fold"])): r for r in fmet}
        add("fold_metrics.keys", set(byk) == {(p, f) for p in folds for f in range(5)},
            len(byk))
        bad = []
        for p in ("random", "group"):
            for f in range(5):
                r = byk.get((p, f))
                if r is None:
                    bad.append(f"{p}{f}:缺")
                    continue
                tr, ev = folds[p][f]["train_idx"], folds[p][f]["eval_idx"]
                if int(r["n_train"]) != len(tr) or int(r["n_eval"]) != len(ev):
                    bad.append(f"{p}{f}:n")
                if int(r["n_train_formula"]) != len({rows[i]["formula"] for i in tr}) \
                        or int(r["n_eval_formula"]) != len({rows[i]["formula"] for i in ev}):
                    bad.append(f"{p}{f}:formula")
                if r.get("eval_groups") != ";".join(folds[p][f]["eval_groups"]):
                    bad.append(f"{p}{f}:groups")
        add("fold_metrics.members", not bad, str(bad[:3]))
    except (OSError, KeyError, ValueError, AttributeError) as exc:
        section("fold_metrics", exc)

    # ── 8. fold_models：scaler / 均值 / Ridge / 选型
    try:
        fmod = load_json(run / "fold_models.json")
        if not isinstance(fmod, dict):
            add("fold_models.root", False, type(fmod).__name__)
            fmod = {}
        add("fold_models.keys", set(fmod) == {"random", "group"}, str(list(fmod)))
        scaler_bad, mean_bad, ridge_bad, lam_bad = [], [], [], []
        models = {}
        for p in ("random", "group"):
            entries = fmod.get(p) or []
            if len(entries) != 5:
                adder = True
                add("fold_models.length", False, f"{p}:{len(entries)}")
            for r in entries:
                f = int(r.get("outer_fold", -1))
                if f not in range(5):
                    scaler_bad.append(f"{p}:fold{f}")
                    continue
                tr = folds[p][f]["train_idx"]
                mu, sd = std_fit(X[tr])
                if not (np.allclose(mu, r["scaler"]["mean"], rtol=0, atol=1e-12)
                        and np.allclose(sd, r["scaler"]["scale"], rtol=0, atol=1e-12)):
                    scaler_bad.append(f"{p}{f}")
                Ztr = (X[tr] - mu) / sd
                m_mean = fit_mean(y[tr])
                if not close(r["mean"]["intercept"], m_mean["intercept"], 1e-12) \
                        or any(abs(c) > 0 for c in r["mean"]["coef"]):
                    mean_bad.append(f"{p}{f}")
                lam = float(r.get("chosen_lambda", "nan"))
                m_r = fit_ridge(Ztr, y[tr], lam)
                if not (close(r["ridge"]["intercept"], m_r["intercept"], 1e-10)
                        and all(close(a, b, 1e-10)
                                for a, b in zip(r["ridge"]["coef"], m_r["coef"]))):
                    ridge_bad.append(f"{p}{f}")
                if not close(r["ridge"].get("lam"), lam, 1e-15):
                    lam_bad.append(f"{p}{f}")
                if int(r.get("n_train", -1)) != len(tr):
                    scaler_bad.append(f"{p}{f}:n")
                models[(p, f)] = r
        add("fold_models.scaler", not scaler_bad, str(scaler_bad[:3]))
        add("fold_models.mean", not mean_bad, str(mean_bad[:3]))
        add("fold_models.ridge", not ridge_bad, str(ridge_bad[:3]))
        add("fold_models.ridge_lam", not lam_bad, str(lam_bad[:3]))
    except (OSError, json.JSONDecodeError, KeyError, TypeError, AttributeError) as exc:
        section("fold_models", exc)
        models = {}

    # ── 9. inner_cv_scores：λ 与 RF 的全精度重算
    ridge_sel, rf_sel = {}, {}
    score = {}
    try:
        inner_rows = read_csv(run / "inner_cv_scores.csv")
        add("inner_cv.rows", len(inner_rows) == 150, len(inner_rows))
        score = {}
        for r in inner_rows:
            key = (r["protocol"], int(r["outer_fold"]), r["model"], r["param"])
            if key in score:
                add("inner_cv.duplicate", False, str(key))
            score[key] = r
        add("inner_cv.duplicate", True)

        bad_fmt, bad_sel, bad_mean = [], [], []
        for p in ("random", "group"):
            for f in range(5):
                outs = inners[(p, f)]
                res = {lam: [] for lam in LAMBDA_GRID}
                mean_res = []
                for inn in outs:
                    itr, iev = inn["train_idx"], inn["eval_idx"]
                    mu, sd = std_fit(X[itr])
                    Ztr, Zev = (X[itr] - mu) / sd, (X[iev] - mu) / sd
                    mean_res.extend((y[iev] - pred_lin(fit_mean(y[itr]), Zev)).tolist())
                    for lam in LAMBDA_GRID:
                        res[lam].extend((y[iev] - pred_lin(fit_ridge(Ztr, y[itr], lam), Zev)).tolist())
                vals = {lam: mae([0.0] * len(res[lam]), res[lam]) for lam in LAMBDA_GRID}
                for lam in LAMBDA_GRID:
                    r = score.get((p, f, "ridge", f"lambda={lam}"))
                    if r is None or r["pooled_mae"] != fmt4(vals[lam]):
                        bad_fmt.append(f"{p}{f}λ{lam}")
                best = min(vals.values())
                pick = min([lam for lam in LAMBDA_GRID if vals[lam] - best <= TIE_TOL])
                ridge_sel[(p, f)] = pick
                m = models.get((p, f))
                if m is None or not close(m.get("chosen_lambda"), pick, 1e-15):
                    bad_sel.append(f"{p}{f}:{pick}")
                r = score.get((p, f, "mean", "train-mean"))
                if r is None or r["pooled_mae"] != fmt4(mae([0.0] * len(mean_res), mean_res)):
                    bad_mean.append(f"{p}{f}")
        add("inner_cv.ridge_scores", not bad_fmt, f"{len(bad_fmt)} 项：{bad_fmt[:3]}")
        add("inner_cv.lambda_choice", not bad_sel, f"{len(bad_sel)} 项：{bad_sel[:3]}")
        add("inner_cv.mean_scores", not bad_mean, f"{len(bad_mean)} 项：{bad_mean[:3]}")
    except (OSError, KeyError, ValueError, AttributeError) as exc:
        section("inner_cv", exc)

    # ── 10. RF 内层全精度（读审计森林，不重训）与选型
    rf_bad_fmt, rf_bad_sel, rf_bad_meta = [], [], []
    try:
        order = {rf_label({"max_depth": d, "min_leaf": l, "mtry": m}): i
                 for i, (d, l, m) in enumerate(RF_GRID)}
        for p in ("random", "group"):
            for f in range(5):
                full = {}
                for k in range(3):
                    iev = inners[(p, f)][k]["eval_idx"]
                    for d, l, m in RF_GRID:
                        lab = rf_label({"max_depth": d, "min_leaf": l, "mtry": m})
                        trees_k = trees.get((p, f, f"inner{k}", lab))
                        if trees_k is None:
                            rf_bad_meta.append(f"{p}{f}k{k}:{lab}")
                            continue
                        full.setdefault(lab, []).extend(
                            (y[iev] - np.array([forest_pred(trees_k, X[i]) for i in iev])).tolist())
                vals = {lab: mae([0.0] * len(v), v) for lab, v in full.items()}
                for lab, v in vals.items():
                    row = score.get((p, f, "rf", lab)) if isinstance(score, dict) else None
                    if row is None or row["pooled_mae"] != fmt4(v):
                        rf_bad_fmt.append(f"{p}{f}:{lab}")
                if len(vals) == len(RF_GRID):
                    best = min(vals.values())
                    lab = min([k for k, v in vals.items() if v - best <= TIE_TOL],
                              key=lambda k: order[k])
                    rf_sel[(p, f)] = lab
                    m = models.get((p, f))
                    if m is None or m.get("chosen_rf") != lab \
                            or m.get("rf_params") != label_params(lab):
                        rf_bad_sel.append(f"{p}{f}:{lab}")
        add("inner_cv.rf_scores", not rf_bad_fmt, f"{len(rf_bad_fmt)} 项：{rf_bad_fmt[:3]}")
        add("inner_cv.rf_choice", not rf_bad_sel, f"{len(rf_bad_sel)} 项：{rf_bad_sel[:3]}")
        add("audit.inner_forests", not rf_bad_meta, f"{len(rf_bad_meta)} 项：{rf_bad_meta[:3]}")
    except (KeyError, ValueError, TypeError, AttributeError) as exc:
        section("rf_inner", exc)

    # ── 11. 审计森林 meta 与实际折成员
    try:
        meta_bad = []
        stage_count = {}
        for (p, f, stage, cand), tr in trees.items():
            stage_count[stage] = stage_count.get(stage, 0) + 1
            if len(tr) != N_TREES:
                meta_bad.append(f"{p}{f}{stage}:trees")
        add("audit.stage_counts",
            stage_count.get("outer") == 10 and stage_count.get("dev") == 1
            and sum(v for k, v in stage_count.items() if k.startswith("inner")) == 240
            and sum(v for k, v in stage_count.items() if k.startswith("dev-inner")) == 24,
            str(stage_count))
        # 用记录里的 meta 再核一遍（trees 字典的 key 来自 meta，需回读 fit_indices）
        for rec in records:
            meta = rec.get("meta") or {}
            p, f = meta.get("protocol"), meta.get("outer_fold")
            stage, cand = meta.get("stage"), meta.get("candidate")
            fit = meta.get("fit_global_indices")
            params = meta.get("params") or {}
            if meta.get("n_trees") != N_TREES or meta.get("n_fit") != len(fit or []):
                meta_bad.append(f"{p}{f}{stage}:size")
                continue
            if cand != rf_label(params):
                meta_bad.append(f"{p}{f}{stage}:label")
            if stage == "outer":
                want = by_fold_train.get((p, f))
                if meta.get("seed_base") != SEEDS["refit"] or meta.get("inner_slot") != 3 \
                        or (fit and set(fit) != want) or cand != rf_sel.get((p, f)):
                    meta_bad.append(f"{p}{f}:outer")
            elif isinstance(stage, str) and stage.startswith("inner"):
                k = int(stage[-1])
                if p not in ("random", "group") or f not in range(5) or k not in range(3):
                    meta_bad.append(f"{p}{f}{stage}:key")
                    continue
                want = set(inners[(p, f)][k]["train_idx"].tolist())
                if meta.get("seed_base") != SEEDS["cart"] \
                        or meta.get("inner_slot") != k or set(fit or []) != want:
                    meta_bad.append(f"{p}{f}{stage}:fit")
            elif stage == "dev":
                want = set(inners[("group", DEV_OUTER)][DEV_INNER]["train_idx"].tolist())
                if meta.get("seed_base") != SEEDS["development"] or meta.get("inner_slot") != 0 \
                        or set(fit or []) != want or p != "group" or f != DEV_OUTER:
                    meta_bad.append("dev:meta")
            elif isinstance(stage, str) and stage.startswith("dev-inner"):
                k = int(stage[-1])
                want = set(inners[("group", DEV_OUTER)][k]["train_idx"].tolist())
                if meta.get("seed_base") != SEEDS["cart"] \
                        or meta.get("inner_slot") != k or set(fit or []) != want:
                    meta_bad.append(f"dev-inner{k}:fit")
            else:
                meta_bad.append(f"unknown stage {stage}")
        add("audit.meta", not meta_bad, f"{len(meta_bad)} 项：{meta_bad[:3]}")
    except (KeyError, ValueError, TypeError, AttributeError) as exc:
        section("audit_meta", exc)

    # ── 12. OOF：三模型逐条重算（RF 用外层审计森林）
    try:
        oof = read_csv(run / "oof_predictions.csv")
        add("oof.rows", len(oof) == 2274, len(oof))
        seen = set()
        bad = []
        for r in oof:
            key = (r["protocol"], r["model"], r["entry_id"])
            if key in seen:
                bad.append(f"dup {key}")
            seen.add(key)
            i = idx_of.get(r["entry_id"])
            p, m = r["protocol"], r["model"]
            f = int(r["outer_fold"])
            if i is None or p not in ("random", "group") or m not in ("mean", "ridge", "rf"):
                bad.append(f"key {key}")
                continue
            if i not in by_fold_eval.get((p, f), set()):
                bad.append(f"fold {key}")
            if not close(r["y"], y[i], 1e-12):
                bad.append(f"y {key}")
            mod = models.get((p, f))
            if mod is None:
                bad.append(f"model {key}")
                continue
            mu = np.array(mod["scaler"]["mean"], dtype=float)
            sd = np.array(mod["scaler"]["scale"], dtype=float)
            z = (X[i] - mu) / sd
            if m == "mean":
                want = mod["mean"]["intercept"]
            elif m == "ridge":
                want = pred_lin(mod["ridge"], z[None, :])[0]
            else:
                trees_o = trees.get((p, f, "outer", mod["chosen_rf"]))
                if trees_o is None:
                    bad.append(f"forest {key}")
                    continue
                want = forest_pred(trees_o, X[i])
            if not close(r["yhat"], want, 1e-10):
                bad.append(f"yhat {key} {r['yhat']}/{want}")
            if not close(r["abs_error"], abs(y[i] - want), 1e-10):
                bad.append(f"err {key}")
        add("oof.values", not bad, f"{len(bad)} 项：{bad[:3]}")
        add("oof.unique", len(seen) == 2274, len(seen))
    except (OSError, KeyError, ValueError, TypeError, AttributeError) as exc:
        section("oof", exc)

    # ── 13. 六行比较与按式指标
    try:
        comp = read_csv(run / "protocol_comparison.csv")
        add("comparison.rows", len(comp) == 6, len(comp))
        bad = []
        for r in comp:
            p, m = r["protocol"], r["model"]
            vals = [(float(o["yhat"]), float(o["y"]))
                    for o in oof if o["protocol"] == p and o["model"] == m]
            if len(vals) != 379:
                bad.append(f"{p}{m}:n")
                continue
            yh = np.array([a for a, _ in vals])
            yy = np.array([b for _, b in vals])
            per = {}
            for o in oof:
                if o["protocol"] == p and o["model"] == m:
                    per.setdefault(o["formula"], []).append(float(o["abs_error"]))
            macro = float(np.mean([float(np.mean(v)) for v in per.values()]))
            got = (int(r["n"]), float(r["pooled_mae"]), float(r["rmse"]), float(r["r2"]),
                   float(r["macro_formula_mae"]), int(r["n_formula"]))
            want = (len(yy), mae(yy, yh), rmse(yy, yh), r2(yy, yh), macro, len(per))
            if got[0] != want[0] or got[5] != want[5] \
                    or not all(close(a, b, 1e-10) for a, b in zip(got[1:5], want[1:5])):
                bad.append(f"{p}{m}")
        add("comparison.values", not bad, str(bad[:3]))

        fmet_rows = read_csv(run / "formula_metrics.csv")
        add("formula_metrics.rows", len(fmet_rows) == 84, len(fmet_rows))
        bad = []
        for r in fmet_rows:
            p, m, fo = r["protocol"], r["model"], r["formula"]
            errs = [float(o["abs_error"]) for o in oof
                    if o["protocol"] == p and o["model"] == m and o["formula"] == fo]
            if not errs or int(r["n"]) != len(errs) \
                    or not close(r["mae"], float(np.mean(errs)), 1e-10):
                bad.append(f"{p}{m}{fo}")
        add("formula_metrics.values", not bad, str(bad[:3]))
    except (OSError, KeyError, ValueError, TypeError, AttributeError) as exc:
        section("comparison", exc)

    # ── 14. 开发解释：成员、模型、森林、置换、PDP、相关
    try:
        dman = read_csv(run / "development_manifest.csv")
        dev_in = inners[("group", DEV_OUTER)][DEV_INNER]
        add("development.manifest_rows", len(dman) == 284, len(dman))
        role_map = {}
        for r in dman:
            role_map.setdefault(r["role"], set()).add(r["entry_id"])
        add("development.members",
            role_map.get("train") == {rows[i]["entry_id"] for i in dev_in["train_idx"]}
            and role_map.get("eval") == {rows[i]["entry_id"] for i in dev_in["eval_idx"]},
            f"{len(role_map.get('train', []))}/{len(role_map.get('eval', []))}")

        dmod = load_json(run / "development_model.json")
        if not isinstance(dmod, dict):
            add("development.root", False, type(dmod).__name__)
            dmod = {}
        dev = dmod.get("development") if isinstance(dmod.get("development"), dict) else {}
        tr_idx, ev_idx = dev_in["train_idx"], dev_in["eval_idx"]
        add("development.identity",
            dev.get("protocol") == "group" and dev.get("outer_fold") == DEV_OUTER
            and dev.get("inner_fold") == DEV_INNER
            and dev.get("n_train") == len(tr_idx) and dev.get("n_eval") == len(ev_idx)
            and dev.get("eval_groups") == sorted({rows[i]["formula"] for i in ev_idx}),
            f"{dev.get('n_train')}/{dev.get('n_eval')}")
        add("development.seed",
            dev.get("seed_base") == SEEDS["development"] and dev.get("inner_slot") == DEV_INNER,
            f"{dev.get('seed_base')}/{dev.get('inner_slot')}")
        add("development.rf_params",
            dev.get("rf_params") == label_params(dev.get("rf_label")),
            str(dev.get("rf_params")))
        add("development.subsets",
            len({rows[i]["formula"] for i in tr_idx}) == 7
            and len({rows[i]["formula"] for i in ev_idx}) == 4
            and len({rows[i]["formula"] for i in folds["group"][DEV_OUTER]["train_idx"]}) == 11,
            f"train {len({rows[i]['formula'] for i in tr_idx})} / "
            f"eval {len({rows[i]['formula'] for i in ev_idx})}")

        # 8 组 RF 的 dev 内层全精度分数
        dev_scores = {}
        for k in range(3):
            iev = inners[("group", DEV_OUTER)][k]["eval_idx"]
            for d, l, m in RF_GRID:
                lab = rf_label({"max_depth": d, "min_leaf": l, "mtry": m})
                tk = trees.get(("group", DEV_OUTER, f"dev-inner{k}", lab))
                if tk is None:
                    continue
                dev_scores.setdefault(lab, []).extend(
                    (y[iev] - np.array([forest_pred(tk, X[i]) for i in iev])).tolist())
        dev_vals = {lab: mae([0.0] * len(v), v) for lab, v in dev_scores.items()}
        add("development.inner_scores",
            len(dev_vals) == len(RF_GRID)
            and isinstance(dev.get("inner_scores"), dict)
            and all(close(dev["inner_scores"].get(lab), v, 1e-12)
                    for lab, v in dev_vals.items()),
            f"{len(dev_vals)} 组")

        dev_trees = trees.get(("group", DEV_OUTER, "dev", dev.get("rf_label")))
        add("development.forest", dev_trees is not None, str(dev.get("rf_label")))
        if dev_trees is not None:
            base = mae(y[ev_idx], np.array([forest_pred(dev_trees, X[i]) for i in ev_idx]))
            add("development.base_mae", close(dev.get("base_mae_eV"), base, 1e-12),
                f"{dev.get('base_mae_eV')} / {base}")

            # 40 次置换：逐次重算
            perm_rows = read_csv(run / "permutation_importance.csv")
            add("permutation.rows", len(perm_rows) == 40, len(perm_rows))
            bad = []
            deltas = {f: [] for f in FEATURES}
            Xtr = X[tr_idx]
            for fi, name in enumerate(FEATURES):
                for rep in range(10):
                    rng = np.random.default_rng(np.random.SeedSequence(
                        [SEEDS["permutation"], fi, rep]))
                    Xp = X[ev_idx].copy()
                    Xp[:, fi] = Xp[rng.permutation(len(Xp)), fi]
                    v = mae(y[ev_idx], np.array([forest_pred(dev_trees, x) for x in Xp]))
                    deltas[name].append(v - base)
                    row = next((r for r in perm_rows
                                if r["feature"] == name and int(r["repeat"]) == rep), None)
                    if row is None or not close(row["mae"], v, 1e-12) \
                            or not close(row["delta_mae"], v - base, 1e-12):
                        bad.append(f"{name}#{rep}")
            add("permutation.values", not bad, f"{len(bad)} 项：{bad[:3]}")

            summ = load_json(run / "permutation_summary.json")
            if not isinstance(summ, dict):
                add("permutation.root", False, type(summ).__name__)
                summ = {}
            srows = summ.get("permutation") if isinstance(summ.get("permutation"), list) else []
            bad = []
            for s0 in srows:
                name = s0.get("feature")
                if name not in deltas:
                    bad.append(f"unknown {name}")
                    continue
                v = np.array(deltas[name])
                if not (close(s0.get("delta_mean"), float(v.mean()), 1e-12)
                        and close(s0.get("delta_std_ddof0"), float(v.std(ddof=0)), 1e-12)
                        and close(s0.get("delta_min"), float(v.min()), 1e-12)
                        and close(s0.get("delta_max"), float(v.max()), 1e-12)
                        and s0.get("n_repeats") == 10):
                    bad.append(name)
            add("permutation.summary", not bad and len(srows) == 4,
                f"{len(srows)} 组 / bad {bad[:3]}")
            add("permutation.base",
                close((summ.get("development") or {}).get("base_mae_eV"), base, 1e-12),
                str((summ.get("development") or {}).get("base_mae_eV")))

            # PDP 4 点
            qs = np.linspace(0.05, 0.95, 11)
            grid = np.unique(np.quantile(Xtr[:, 0], qs, method="linear"))
            pdp = read_csv(run / "pdp.csv")
            add("pdp.grid", len(pdp) == len(grid)
                and all(close(r["mean_Z"], g, 1e-12) for r, g in zip(pdp, grid)),
                f"{len(pdp)} / {len(grid)}")
            bad = []
            for r, g in zip(pdp, grid):
                Xb = Xtr.copy()
                Xb[:, 0] = g
                v = float(np.mean([forest_pred(dev_trees, x) for x in Xb]))
                if not close(r["pdp_eV"], v, 1e-12):
                    bad.append(f"{g:.3f}")
            add("pdp.values", not bad, str(bad[:3]))
            add("development.pdp_config",
                (dev.get("pdp_n_grid") == len(grid)
                 and all(close(a, b, 1e-12) for a, b in zip(dev.get("pdp_quantiles") or [], qs))),
                f"{dev.get('pdp_n_grid')}")

            corr = np.corrcoef(Xtr, rowvar=False)
            crows = read_csv(run / "feature_correlation.csv")
            bad = []
            for i, r in enumerate(crows):
                for j, name in enumerate(FEATURES):
                    if not close(r[name], corr[i, j], 1e-10):
                        bad.append(f"{i}{j}")
            add("feature_correlation.values", not bad, str(bad[:3]))
        add("development.text",
            isinstance(dev.get("note"), str) and "开发诊断" in dev.get("note", "")
            and isinstance(dev.get("limits"), str) and len(dev.get("limits", "")) > 20,
            "note/limits")
    except (OSError, json.JSONDecodeError, KeyError, ValueError, TypeError) as exc:
        section("development", exc)

    # ── 15. 冻结独立检查器（其既有科学检查）
    report = {}
    try:
        tmp = Path(tempfile.mkdtemp(prefix=f".check_v5_{uuid.uuid4().hex[:8]}_",
                                    dir=str(target_tmp_parent(out, run))))
    except OSError as exc:
        _say(f"[check_v5] 无法创建暂存目录（{exc}）；未写报告：{out}", err=True)
        return 3
    try:
        try:
            rp = tmp / "student_check.json"
            child_env = dict(os.environ)
            child_env["PYTHONUTF8"] = "1"
            child_env["PYTHONIOENCODING"] = "utf-8"
            so, se = tmp / "child.out", tmp / "child.err"
            try:
                with so.open("wb") as fo, se.open("wb") as fe:
                    proc = subprocess.run(
                        [sys.executable, "-X", "utf8", str(CHECKER),
                         "--oof", str(run / "oof_predictions.csv"),
                         "--data", str(DATA), "--out", str(rp)],
                        cwd=str(HERE), stdout=fo, stderr=fe, env=child_env)
                child_out = so.read_text(encoding="utf-8", errors="replace")
            except OSError as exc:
                add("independent.spawn", False, exc)
                child_out = ""
                proc = None
            add("independent.exit", proc is not None and proc.returncode == 0,
                ((child_out or "").strip().splitlines()[-1:] or
                 (proc.returncode if proc is not None else "spawn")))
            report = load_json(rp) if rp.is_file() else {}
            if not isinstance(report, dict):
                add("independent.type", False, type(report).__name__)
                report = {}
            add("independent.ok", bool(report.get("ok")))
            add("independent.rows", report.get("rows_checked") == 2274,
                report.get("rows_checked"))
            add("independent.metrics", len(report.get("metrics") or {}) == 6,
                len(report.get("metrics") or {}))
            add("independent.failures", not report.get("failures"), report.get("failures"))
        except (OSError, json.JSONDecodeError) as exc:
            add("independent.run", False, exc)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    # ── 16. 写报告
    failures = [c for c in CHECKS if not c["ok"]]
    result = {
        "schema": "lec9-v5-check/1",
        "lecture": 9,
        "generated_at_local": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "run_dir": str(run),
        "mode": wf.get("mode"),
        "checks_total": len(CHECKS),
        "checks_passed": len(CHECKS) - len(failures),
        "failures": failures[:60],
        "all_match": not failures,
        "groups": {
            "workflow": "schema/任务/模式/两输入 SHA/四代码 SHA/七种子/覆盖/输出集合",
            "models": "scaler、均值、Ridge 系数与 OOF、λ 与 RF 全精度选型、外层森林 meta",
            "explanation": "194/90 成员、7/4 式、开发森林、40 置换、4 PDP、相关矩阵",
            "independent": "冻结 student_check 的 2274 行 OOF 复算",
        },
        "independent_report": report,
        "boundary": [
            "只读运行目录、源 CSV、成员与审计森林；不训练任何模型、不改原输出。",
            "RF 内层分数来自审计森林前向预测（同一批冻结树），不是重训后再选。",
            "inner_cv_scores.csv 为四位显示，选型用本脚本重算的全精度值判定并列。",
            "全过表示与冻结协议/数据/底表自洽，不等于可外推到新家族。",
            "single / development 不提供完整 OOF，本脚本按输入错误拒绝。",
        ],
    }

    try:
        stage = Path(tempfile.mkdtemp(prefix=f".check_out_{uuid.uuid4().hex[:8]}_",
                                      dir=str(target_tmp_parent(out, run))))
    except OSError as exc:
        _say(f"[check_v5] 无法创建报告暂存目录（{exc}）；未写报告：{out}", err=True)
        return 3
    try:
        try:
            (stage / "check_report.json").write_text(
                json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
            with (stage / "check_table.csv").open("w", encoding="utf-8-sig", newline="") as f:
                w = csv.writer(f)
                w.writerow(["check", "ok", "detail"])
                for c in CHECKS:
                    w.writerow([c["name"], "1" if c["ok"] else "0", c["detail"]])
            out.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            _say(f"[check_v5] 写报告失败（{exc}）；目标未创建：{out}", err=True)
            return 3
        status = _publish(stage, out)
        if status == "exists":
            die2(f"发布时目标被并发创建：{out}")
        if status != "ok":
            _say(f"[check_v5] 报告发布失败（{status[6:]}）", err=True)
            return 3
    finally:
        shutil.rmtree(stage, ignore_errors=True)

    _say(f"[check_v5] checks={len(CHECKS)} passed={len(CHECKS) - len(failures)} "
         f"failures={len(failures)}")
    _say(f"[check_v5] report -> {out}")
    if failures:
        for x in failures[:10]:
            _say(f"  - {x['name']}: {x['detail']}")
        return 1
    _say("[check_v5] 全部通过：workflow 绑定、折成员、模型复算、解释底表与独立检查器一致")
    return 0


def _publish(stage: Path, target: Path) -> str:
    """同目录 os.rename 发布；仅对 Windows 共享冲突（5/32/33）做有限重试。

    返回 'ok' / 'exists' / 'error:<msg>'。
    """
    last = None
    for attempt in range(4):
        try:
            os.rename(stage, target)
            return "ok"
        except FileExistsError:
            return "exists"
        except OSError as exc:
            last = exc
            if getattr(exc, "winerror", None) in (5, 32, 33) and attempt < 3:
                time.sleep(0.2)
                continue
            return f"error:{exc}"
    return f"error:{last}"


def target_tmp_parent(out: Path, run: Path) -> Path:
    probe = out.parent
    while not probe.exists():
        probe = probe.parent
    return probe


if __name__ == "__main__":
    raise SystemExit(main())
