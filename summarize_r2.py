# -*- coding: utf-8 -*-
r"""把 runs/r2_eval 下各实验的 summary.csv 汇总成「每条件 3 seed 均值 ± 标准差」。

只读，不改任何实验产物。输出：
    runs/r2_eval/summary_by_condition.csv      每个条件一行（含 mean/std/种子数）
    runs/r2_eval/summary_by_condition.md       同内容的 markdown 表，直接贴进文档

用法：
    .venv/Scripts/python.exe summarize_r2.py
    .venv/Scripts/python.exe summarize_r2.py --stage base
"""
import argparse
import csv
import statistics
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

REPO = Path(__file__).resolve().parent
EVAL_ROOT = REPO / "runs" / "r2_eval"

# 实验名 -> (条件标签, 数据集代号, 模型)。名字是 run_r2.py 里 build_jobs 定的
COND_LABEL = {
    "D0": "D0 原生 npy（基准）",
    "C1": "C1 滤波",
    "C2": "C2 洞里填零",
    "C3": "C3 填中位数",
    "C4": "C4 cv2.inpaint",
    "D1": "D1 缩窄 1200~1700",
    "C6": "C6 纯生成",
    "C5": "C5 融合（取长补短）",
    "S5": "S5 通道缩放（对照组）",
    "S6": "S6 零门控深度支路",
    "R3": "R3 纯 3 通道（探针：深度有没有用）",
    "P176": "P176 加数据 176 张（探针：数据量）",
    "E120": "E120 关早停跑满 120 轮（探针：选点）",
}


def parse_name(name):
    """base_v8_s0 -> (v8, 0, D0)；c1_26_s2 -> (26, 2, C1)。"""
    parts = name.split("_")
    if parts[0] == "base":
        return parts[1], int(parts[2][1:]), "D0"
    return parts[1], int(parts[2][1:]), parts[0].upper()


def read_one(exp_dir):
    """读一个实验的 summary.csv，返回 (nme, matched, total, avg_ms)。"""
    p = exp_dir / "summary.csv"
    if not p.is_file():
        return None
    with open(p, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return None
    r = rows[0]
    try:
        nme = float(r["nme"])
    except (KeyError, ValueError):
        return None
    return nme, r.get("matched", ""), r.get("total", ""), r.get("avg_ms", "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="", help="只汇总某个阶段（base / dataset），留空=全部")
    args = ap.parse_args()

    groups = {}
    for d in sorted(EVAL_ROOT.iterdir()):
        if not d.is_dir():
            continue
        one = read_one(d)
        if one is None:
            continue
        # cross/ 之类不是实验目录（名字里没有 _sN），直接跳过
        try:
            model, seed, code = parse_name(d.name)
        except (IndexError, ValueError):
            continue
        if args.stage:
            # base 阶段名字带 base，dataset 阶段名字不带
            is_base = d.name.startswith("base_")
            if args.stage == "base" and not is_base:
                continue
            if args.stage == "dataset" and is_base:
                continue
        groups.setdefault((code, model), []).append((seed, one))

    out_rows = []
    for (code, model), items in sorted(groups.items()):
        items.sort()
        nmes = [it[1][0] for it in items]
        hits = [it[1][1] for it in items]
        mean = statistics.fmean(nmes)
        std = statistics.stdev(nmes) if len(nmes) > 1 else 0.0
        spread = (max(nmes) - min(nmes)) / min(nmes) * 100 if min(nmes) > 0 else 0.0
        out_rows.append({
            "condition": code,
            "label": COND_LABEL.get(code, code),
            "model": model,
            "seeds": len(nmes),
            "mean": "%.6f" % mean,
            "std": "%.6f" % std,
            "min": "%.6f" % min(nmes),
            "max": "%.6f" % max(nmes),
            "spread_pct": "%.1f" % spread,
            "per_seed": " / ".join("%.6f" % v for v in nmes),
            "hits": ", ".join(str(h) for h in hits),
        })

    if not out_rows:
        print("还没有任何评测结果（runs/r2_eval 下没有 summary.csv）")
        return 1

    csv_path = EVAL_ROOT / "summary_by_condition.csv"
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)

    lines = ["| 条件 | 模型 | 种子 | 均值 | 标准差 | 最小 | 最大 | 组内跨度 | 逐 seed | 命中 |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in out_rows:
        lines.append("| %s | %s | %d | **%s** | %s | %s | %s | %s%% | %s | %s |"
                     % (r["label"], r["model"], r["seeds"], r["mean"], r["std"],
                        r["min"], r["max"], r["spread_pct"], r["per_seed"], r["hits"]))
    md = "\n".join(lines) + "\n"
    md_path = EVAL_ROOT / "summary_by_condition.md"
    md_path.write_text(md, encoding="utf-8")

    print(md)
    print("已写：%s" % csv_path)
    print("已写：%s" % md_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
