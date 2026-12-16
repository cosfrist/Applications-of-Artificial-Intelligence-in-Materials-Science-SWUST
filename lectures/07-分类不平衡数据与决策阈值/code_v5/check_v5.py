# -*- coding: utf-8 -*-
"""第 7 讲 V5 学生复算入口：只用 val 预测表与阈值表复算「计数 → 指标 → 代价」。

它刻意不读模型系数、scaler 或任何中间量：把 val 的每条 (y, p) 当给定输入，
按 yhat = 1[p >= t] 逐条计数，重算 22 个阈值点，并按「最小代价、平分取较大 t」
独立重选阈值；随后验证 `yhat_selected` 是否**逐条**等于所选 t 的预测
（旧检查器只验证与某个单一阈值相容，不足以证明）。

有效输入（严格按本任务 schema）：
  * `--pred`：列 sample_id, batch_id, y, p, yhat_selected；y/ŷ 只接受 0/1；
    p 必须是 [0,1] 内的有限数（合法 p=0/1 允许）；sample_id 非空且不重复，batch_id 非空。
  * `--ref`：列 t, TN, FP, FN, TP（可含 accuracy/selected_count/n 等正式列）；t 必须**原始值**
    与 0, 0.05, …, 1.00, 1.01 共 22 个网格点在 1e-9 内一致，不得重复或缺失；
    不接受四舍五入后的“近似网格”（如 0.00001）。若含 accuracy / selected_count / n 列，
    也逐行核对（accuracy=(TN+TP)/n，selected_count=TP+FP，n=四格之和）。
  * 允许合法的单类评价集：precision/recall/AUC/AP 不可定义时如实 NA，Brier 仍计算。

用法（任意 cwd；路径可含中文与空格）：
    python check_v5.py --pred "学生输出/运行01/val_predictions.csv" \
                       --ref  "学生输出/运行01/val_threshold_cost.csv" \
                       --out  "学生输出/复算01"

退出码：0 = 22 点逐格一致且 yhat_selected 与所选 t 一致；1 = 存在差异（已写报告）；
2 = 输入/目标不合法（不写任何东西）；3 = 执行或写入失败（不留正式目录）。
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

COST_FP, COST_FN = 2, 10
GRID = [round(0.05 * i, 2) for i in range(21)] + [1.01]
NA = "NA"

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "photovoltaic_synthetic.csv"
SHIPPED = HERE / "outputs"

PRED_COLS = ("sample_id", "batch_id", "y", "p", "yhat_selected")
REF_COLS = ("t", "TN", "FP", "FN", "TP")


class Refuse(Exception):
    """输入/目标不合法：exit 2。"""


class Failure(Exception):
    """执行或写入失败：exit 3。"""


def _norm(path: Path) -> str:
    return os.path.normcase(os.path.normpath(str(path)))


def _inside(child: Path, parent: Path) -> bool:
    c, p = _norm(child), _norm(parent)
    if c == p:
        return True
    p_sep = p if p.endswith(os.sep) else p + os.sep
    return c.startswith(p_sep)


def check_out(raw: str) -> Path:
    if not isinstance(raw, str) or not raw.strip():
        raise Refuse("--out 必须是非空路径")
    target = Path(raw).expanduser().resolve()
    if target.exists() or target.is_symlink():
        raise Refuse(f"目标已存在：{target}（本入口不覆盖任何已有目录/文件）")
    if _inside(target, HERE):
        raise Refuse(f"--out 不能指向或写进代码目录：{target}")
    if _inside(HERE, target):
        raise Refuse(f"--out 不能是代码目录的上级：{target}")
    if _inside(target, DATA.parent):
        raise Refuse(f"--out 不能指向或写进 data 目录：{target}")
    if _inside(target, SHIPPED):
        raise Refuse(f"--out 不能指向或写进随包 outputs：{target}")
    parent = target.parent
    if parent.exists() and not parent.is_dir():
        raise Refuse(f"父路径不是目录：{parent}")
    if not parent.exists():
        try:
            parent.mkdir(parents=True)
        except OSError as exc:
            raise Refuse(f"无法创建父目录：{parent}（{exc}）") from exc
    return target


def _publish(temp: Path, target: Path) -> None:
    """一次 rename 发布；对 Windows 上偶发的共享/扫描占用做有限重试，绝不覆盖既有目标。"""
    last: OSError | None = None
    for attempt in range(3):
        if target.exists() or target.is_symlink():
            raise Refuse(f"发布时目标已存在：{target}（保留目标，不覆盖）")
        try:
            os.rename(str(temp), str(target))
            return
        except OSError as exc:
            last = exc
            if target.exists() or target.is_symlink():
                raise Refuse(f"发布时目标已存在：{target}（保留目标，不覆盖）") from exc
            if getattr(exc, "winerror", None) not in (5, 32, 33):
                raise Failure(f"发布失败（{exc}）；未留下正式目录") from exc
            time.sleep(0.06 * (attempt + 1))
    raise Failure(f"发布失败（{last}）；未留下正式目录")


def _read_csv(path: Path, who: str) -> list[dict]:
    if not path.is_file():
        raise Refuse(f"{who} 文件不存在：{path}")
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise Refuse(f"{who} 是空表：{path}")
    return rows


def _int01(text: str, what: str, where: str) -> int:
    s = (text or "").strip()
    if s not in ("0", "1"):
        # 不做 int() 截断：0.5 / 1.0 / 空 都必须显式拒绝
        raise Refuse(f"{where} 的 {what} 必须是 0 或 1，实际为 {text!r}")
    return int(s)


def _number(text: str, what: str, where: str) -> float:
    try:
        v = float((text or "").strip())
    except ValueError as exc:
        raise Refuse(f"{where} 的 {what} 不是数字：{text!r}") from exc
    if not math.isfinite(v):
        raise Refuse(f"{where} 的 {what} 必须是有限数，实际为 {text!r}")
    return v


def load_predictions(path: Path) -> tuple[list[str], list[str], list[int], list[float], list[int]]:
    rows = _read_csv(path, "--pred")
    missing = [c for c in PRED_COLS if c not in rows[0]]
    if missing:
        raise Refuse("--pred 缺列：" + "、".join(missing))
    ids, batches, ys, ps, sels = [], [], [], [], []
    seen = set()
    for i, r in enumerate(rows, start=2):
        where = f"--pred 第 {i} 行"
        sid = (r["sample_id"] or "").strip()
        if not sid:
            raise Refuse(f"{where} 的 sample_id 为空")
        if sid in seen:
            raise Refuse(f"{where} 的 sample_id 重复：{sid}")
        seen.add(sid)
        bat = (r["batch_id"] or "").strip()
        if not bat:
            raise Refuse(f"{where} 的 batch_id 为空")
        y = _int01(r["y"], "y", where)
        p = _number(r["p"], "p", where)
        if p < 0.0 or p > 1.0:
            raise Refuse(f"{where} 的 p 越界（应在 [0,1]）：{p}")
        sel = _int01(r["yhat_selected"], "yhat_selected", where)
        ids.append(sid)
        batches.append(bat)
        ys.append(y)
        ps.append(p)
        sels.append(sel)
    return ids, batches, ys, ps, sels


def load_reference(path: Path) -> dict[float, dict]:
    rows = _read_csv(path, "--ref")
    missing = [c for c in REF_COLS if c not in rows[0]]
    if missing:
        raise Refuse("--ref 缺列：" + "、".join(missing))
    header = set(rows[0])
    metric_cols = [c for c in ("accuracy", "precision", "recall", "F1", "specificity",
                               "cost", "cost_per_sample") if c in header]
    has_n = "n" in header
    has_selected = "selected_count" in header
    table = {}
    for i, r in enumerate(rows, start=2):
        where = f"--ref 第 {i} 行"
        t = _canon_t(_number(r["t"], "t", where), where)
        if t in table:
            raise Refuse(f"--ref 阈值重复：{t}")
        counts = {}
        for col in ("TN", "FP", "FN", "TP"):
            s = (r[col] or "").strip()
            if not s.lstrip("-").isdigit() or int(s) < 0:
                raise Refuse(f"{where} 的 {col} 必须是非负整数，实际为 {r[col]!r}")
            counts[col] = int(s)
        counts["n_counts"] = sum(counts[c] for c in ("TN", "FP", "FN", "TP"))

        # 列头一旦存在，该列每行都必须有合法值：不可定义写显式 NA，不能用空串绕过复算。
        counts["n"] = None
        if has_n:
            s = (r["n"] or "").strip()
            if not s:
                raise Refuse(f"{where} 的 n 为空；列头存在时每行必须有值")
            if not s.lstrip("-").isdigit() or int(s) < 0:
                raise Refuse(f"{where} 的 n 必须是非负整数，实际为 {r['n']!r}")
            counts["n"] = int(s)

        if has_selected:
            s = (r["selected_count"] or "").strip()
            if not s:
                raise Refuse(f"{where} 的 selected_count 为空；列头存在时每行必须有值")
            if not s.lstrip("-").isdigit() or int(s) < 0:
                raise Refuse(f"{where} 的 selected_count 必须是非负整数，"
                             f"实际为 {r['selected_count']!r}")
            counts["selected_count"] = s

        for col in metric_cols:
            s = (r[col] or "").strip()
            if not s:
                raise Refuse(f"{where} 的 {col} 为空；列头存在时每行必须有值"
                             f"（不可定义请写 {NA}）")
            if s.upper() != NA:
                try:
                    v = float(s)
                except ValueError as exc:
                    raise Refuse(f"{where} 的 {col} 不是数字或 {NA}：{s!r}") from exc
                if not math.isfinite(v):
                    raise Refuse(f"{where} 的 {col} 必须是有限数或 {NA}：{s!r}")
            counts[col] = s
        table[t] = counts
    expected = [round(t, 4) for t in GRID]
    if sorted(table) != expected:
        missing_t = [t for t in expected if t not in table]
        extra_t = [t for t in sorted(table) if t not in expected]
        raise Refuse(f"--ref 阈值网格不完整：缺 {missing_t}，多 {extra_t}")
    return table


def _canon_t(raw: float, where: str) -> float:
    """把原始 t 归到 22 个网格键；只容忍浮点表示误差，不容忍四舍五入。"""
    for g in GRID:
        if abs(raw - g) <= 1e-9:
            return round(g, 4)
    raise Refuse(f"{where} 的 t 不在既定网格内：{raw!r}"
                 f"（只接受 0, 0.05, …, 1.00, 1.01；不做四舍五入容忍）")


def counts_at(ps: list[float], ys: list[int], t: float) -> tuple[int, int, int, int]:
    tn = fp = fn = tp = 0
    for p, y in zip(ps, ys):
        yhat = 1 if p >= t else 0        # 规则含等号，与冻结核心一致
        if y == 1:
            tp += yhat
            fn += 1 - yhat
        else:
            fp += yhat
            tn += 1 - yhat
    return tn, fp, fn, tp


def _ratio(num: float, den: float):
    return None if den == 0 else num / den


def metrics_at(ps: list[float], ys: list[int], t: float,
               cfp: int = COST_FP, cfn: int = COST_FN) -> dict:
    tn, fp, fn, tp = counts_at(ps, ys, t)
    n = tn + fp + fn + tp
    cost = cfp * fp + cfn * fn
    return {
        "t": f"{t:.4f}", "TN": tn, "FP": fp, "FN": fn, "TP": tp,
        "accuracy": _ratio(tp + tn, n),
        "precision": _ratio(tp, tp + fp),
        "recall": _ratio(tp, tp + fn),
        "F1": _ratio(2 * tp, 2 * tp + fp + fn),
        "specificity": _ratio(tn, tn + fp),
        "cost": float(cost),
        "cost_per_sample": _ratio(cost, n),
        "selected_count": tp + fp,
        "n": n,
    }


def auc_rank(ps: list[float], ys: list[int]):
    """Mann–Whitney 形式：并列计半次。单类时不可定义 → None。"""
    pos = sum(1 for y in ys if y == 1)
    neg = len(ys) - pos
    if pos == 0 or neg == 0:
        return None
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    ranks = [0.0] * len(ps)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and ps[order[j + 1]] == ps[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    rank_sum = sum(ranks[i] for i in range(len(ps)) if ys[i] == 1)
    return (rank_sum - pos * (pos + 1) / 2.0) / (pos * neg)


def average_precision(ps: list[float], ys: list[int]):
    """阶梯加权 AP = Σ (ΔRecall)·Precision；无正类时不可定义 → None。"""
    pos = sum(1 for y in ys if y == 1)
    if pos == 0:
        return None
    order = sorted(range(len(ps)), key=lambda i: (-ps[i], i))
    tp = fp = 0
    prev_recall = 0.0
    ap = 0.0
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and ps[order[j + 1]] == ps[order[i]]:
            j += 1
        group = order[i:j + 1]
        tp += sum(1 for k in group if ys[k] == 1)
        fp += sum(1 for k in group if ys[k] == 0)
        recall = tp / pos
        precision = tp / (tp + fp) if (tp + fp) else 1.0
        ap += (recall - prev_recall) * precision
        prev_recall = recall
        i = j + 1
    return ap


def brier(ps: list[float], ys: list[int]):
    if not ps:
        return None
    return sum((p - y) ** 2 for p, y in zip(ps, ys)) / len(ps)


def _fmt_num(v):
    return NA if v is None else f"{v:.4f}"


def _close(a: str, b: float | None, digits: int = 4) -> bool:
    """参考文献里的指标写到 4 位小数；按同一精度比较，避免把显示舍入当成差异。"""
    sa = (a or "").strip()
    if sa.upper() == NA:
        return b is None
    if b is None:
        return False
    try:
        v = float(sa)
    except ValueError:
        return False
    # 参考表通常写 4 位小数；也接受同值的高精度写法，两者都算一致
    return abs(v - b) <= 1e-9 or abs(v - round(b, digits)) <= 1e-9


def _close_int(a: str, value: int) -> bool:
    """整数列（selected_count / n）允许写成 120 或 120.0000，但值必须相等。"""
    sa = (a or "").strip()
    if not sa:
        return False
    try:
        v = float(sa)
    except ValueError:
        return False
    return abs(v - value) <= 1e-9


def verify(pred_path: Path, ref_path: Path) -> tuple[dict, list[str], list[dict]]:
    ids, batches, ys, ps, sels = load_predictions(pred_path)
    ref = load_reference(ref_path)

    first = ref[round(GRID[0], 4)]
    if first["n_counts"] != len(ys):
        raise Refuse(f"--ref 的计数之和 {first['n_counts']} 与 --pred 行数 {len(ys)} 不符")
    if first["n"] is not None and first["n"] != len(ys):
        raise Refuse(f"--ref 的 n={first['n']} 与 --pred 行数 {len(ys)} 不符")

    mine = [metrics_at(ps, ys, t) for t in GRID]

    issues: list[str] = []
    for row in mine:
        t = round(float(row["t"]), 4)
        ref_row = ref[t]
        for col in ("TN", "FP", "FN", "TP"):
            if ref_row[col] != row[col]:
                issues.append(f"t={row['t']}：{col} 复算 {row[col]}，参考表 {ref_row[col]}")
        if ref_row["n"] is not None and ref_row["n"] != row["n"]:
            issues.append(f"t={row['t']}：n 显式列 {ref_row['n']}，四格之和 {row['n']}")
        if "selected_count" in ref_row and not _close_int(ref_row["selected_count"],
                                                          row["selected_count"]):
            issues.append(f"t={row['t']}：selected_count 复算 {row['selected_count']}，"
                          f"参考表 {ref_row['selected_count']}")
        for col in ("accuracy", "precision", "recall", "F1", "specificity", "cost",
                    "cost_per_sample"):
            if col in ref_row and not _close(ref_row[col], row[col]):
                issues.append(f"t={row['t']}：{col} 复算 {_fmt_num(row[col])}，"
                              f"参考表 {ref_row[col]}")

    # 独立重选阈值：最小代价，平分取较大 t
    best = min(mine, key=lambda r: (r["cost"], -float(r["t"])))
    t_sel = round(float(best["t"]), 4)

    mismatch = [ids[i] for i, (p, s) in enumerate(zip(ps, sels))
                if (1 if p >= t_sel else 0) != s]
    if mismatch:
        issues.append(f"yhat_selected 与所选 t={t_sel:.2f} 的预测不一致：{len(mismatch)} 条"
                      f"（如 {', '.join(mismatch[:5])}）")

    # 参考表里被选中的那一行必须与逐条重算的计数一致
    ref_sel = ref[t_sel]
    if (ref_sel["TN"], ref_sel["FP"], ref_sel["FN"], ref_sel["TP"]) != (
            best["TN"], best["FP"], best["FN"], best["TP"]):
        issues.append(f"t={t_sel:.2f} 行与重算计数不一致")

    n_pos = sum(ys)
    auc = auc_rank(ps, ys)
    ap = average_precision(ps, ys)
    summary = {
        "n": len(ys),
        "n_positive": n_pos,
        "n_batch": len(set(batches)),
        "threshold_grid_points": len(GRID),
        "selected_t": t_sel,
        "selected_cost": best["cost"],
        "selected_counts": {"TN": best["TN"], "FP": best["FP"],
                            "FN": best["FN"], "TP": best["TP"]},
        "selected_precision": best["precision"],
        "selected_recall": best["recall"],
        "selected_count": best["selected_count"],
        "auc": auc,
        "ap": ap,
        "brier": brier(ps, ys),
        # precision 与 recall 的 NA 原因分开：有正类但无预测阳性时 recall 可定义、
        # precision 仍不可定义，不能只看 n_positive 就把两者一起写 null。
        "na_reason": {
            "precision": None if best["precision"] is not None
            else "所选 t 下 TP+FP=0（无预测阳性）",
            "recall": None if best["recall"] is not None
            else "所选 t 下 TP+FN=0（评价集无正类）",
            "auc": None if auc is not None else "评价集只有单一类别（无负类或无正类）",
            "ap": None if ap is not None else "评价集无正类",
        },
        "yhat_mismatch": len(mismatch),
        "issues": issues,
        "passed": not issues,
        "rule": "yhat = 1[p >= t]；C = 2·FP + 10·FN；最小代价、平分取较大 t",
    }
    return summary, issues, mine


def write_reports(out_dir: Path, summary: dict, mine: list[dict], ids: list[str],
                  ys: list[int], ps: list[float], sels: list[int]) -> None:
    cols = ["t", "TN", "FP", "FN", "TP", "accuracy", "precision", "recall", "F1",
            "specificity", "cost", "cost_per_sample", "selected_count", "n"]
    with (out_dir / "check_threshold_table.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for row in mine:
            w.writerow([_fmt_num(row[c]) if c != "t" else row[c] for c in cols])
    with (out_dir / "check_rows.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sample_id", "y", "p", "yhat_selected", "yhat_at_selected_t", "match"])
        for i, s in enumerate(sels):
            yhat = 1 if ps[i] >= summary["selected_t"] else 0
            w.writerow([ids[i], ys[i], repr(ps[i]), s, yhat, int(yhat == s)])
    (out_dir / "check_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="第 7 讲 V5 复算入口（只用 y 与 p）")
    ap.add_argument("--pred", required=True, help="run_v5 产出的 val_predictions.csv")
    ap.add_argument("--ref", required=True, help="run_v5 产出的 val_threshold_cost.csv")
    ap.add_argument("--out", required=True, help="全新的复算输出目录")
    args = ap.parse_args(argv)

    target = None
    temp = None
    try:
        pred = Path(args.pred).expanduser().resolve()
        ref = Path(args.ref).expanduser().resolve()
        for p, who in ((pred, "--pred"), (ref, "--ref")):
            if p.exists() and not p.is_file():
                raise Refuse(f"{who} 不是文件：{p}")
        target = check_out(args.out)

        summary, issues, mine = verify(pred, ref)
        ids, _batches, ys, ps, sels = load_predictions(pred)

        temp = Path(tempfile.mkdtemp(prefix=f".{target.name or 'check'}.tmp-",
                                     dir=str(target.parent)))
        write_reports(temp, summary, mine, ids, ys, ps, sels)
        _publish(temp, target)
        temp = None

        print(f"[check_v5] 已发布：{target}")
        print(f"[check_v5] {summary['n']} 条 / {summary['n_positive']} 正 / "
              f"{summary['threshold_grid_points']} 个阈值点；所选 t={summary['selected_t']:.2f}，"
              f"C={summary['selected_cost']:.0f}")
        if issues:
            print(f"[check_v5] 发现 {len(issues)} 处差异：")
            for line in issues[:10]:
                print("  - " + line)
            return 1
        print("[check_v5] 22 个阈值点逐格一致（含 accuracy / selected_count / n）；"
              "yhat_selected 与所选 t 逐条一致")
        return 0
    except Refuse as exc:
        print(f"[check_v5] 拒绝（exit 2）：{exc}", file=sys.stderr)
        return 2
    except Failure as exc:
        print(f"[check_v5] 失败（exit 3）：{exc}", file=sys.stderr)
        return 3
    except Exception:  # noqa: BLE001
        import traceback

        traceback.print_exc()
        print("[check_v5] 运行异常（exit 3）；未发布正式目录", file=sys.stderr)
        return 3
    finally:
        if temp is not None and Path(temp).exists():
            shutil.rmtree(temp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
