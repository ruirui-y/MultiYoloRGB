r"""第 14 轮统计：空洞退化压力测试的汇总表、逐点表、逐图胜负与配对检验。

输入：runs/r2_eval/r14_stress_per_image.csv（stress_hole_eval.py 生成）
输出：
    runs/r2_eval/r14_hole_stress_summary.csv     条件 × 组 × seed（NME、命中、实测空洞率、K3）
    runs/r2_eval/r14_hole_stress_keypoints.csv   条件 × 组 × K0~K6（池化均值/中位）
    runs/r2_eval/r14_hole_stress_winrate.csv     条件 × 组对比（S8-full vs E120 / vs S8-nogen）
"""

from __future__ import annotations

import csv
import statistics
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

REPO = Path(__file__).resolve().parent
R2_EVAL = REPO / "runs" / "r2_eval"
PER_IMAGE = R2_EVAL / "r14_stress_per_image.csv"

KPT = 7
GROUPS = (("E120", 5), ("S8-full", 5), ("S8-nogen", 3))
COND_ORDER = ["A_0", "A_25", "A_50", "A_75", "A_90", "A_100", "B_25", "B_50"]


def read_per_image() -> list[dict]:
    with PER_IMAGE.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def num(value):
    return None if value in (None, "", "None") else float(value)


def main() -> None:
    rows = read_per_image()
    if not rows:
        raise SystemExit(f"没有读到 {PER_IMAGE}")
    conditions = [c for c in COND_ORDER if any(r["condition"] == c for r in rows)]
    print(f"读入 {len(rows)} 行（{len(conditions)} 档条件 × 逐图 × 逐权重）")

    summary: list[dict] = []
    for cond in conditions:
        cond_rows = [r for r in rows if r["condition"] == cond]
        hole = statistics.fmean(float(r["hole_pct"]) for r in cond_rows)
        for group, n_seed in GROUPS:
            for seed in range(n_seed):
                key = f"{group}_s{seed}"
                nme_values = [num(r[f"{key}_nme"]) for r in cond_rows]
                nme_values = [v for v in nme_values if v is not None]
                matched = sum(1 for r in cond_rows if r[f"{key}_matched"] == "True")
                k3 = [num(r[f"{key}_k3_px"]) for r in cond_rows]
                k3 = [v for v in k3 if v is not None]
                summary.append({
                    "condition": cond, "group": group, "seed": seed,
                    "hole_pct": round(hole, 4),
                    "nme": round(statistics.fmean(nme_values), 6) if nme_values else "",
                    "matched": matched, "total": len(cond_rows),
                    "k3_px": round(statistics.fmean(k3), 4) if k3 else "",
                    "avg_nme_all": round(statistics.fmean(
                        [v for v in (num(r[f"{key}_nme"]) for r in cond_rows) if v is not None]), 6)
                    if nme_values else "",
                })
    out = R2_EVAL / "r14_hole_stress_summary.csv"
    with out.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)
    print(f"写入 {out.name}：{len(summary)} 行")

    # 逐关键点（池化 所有 seed × 89 图）
    kp_rows: list[dict] = []
    for cond in conditions:
        cond_rows = [r for r in rows if r["condition"] == cond]
        for group, n_seed in GROUPS:
            for k in range(KPT):
                values = []
                for seed in range(n_seed):
                    key = f"{group}_s{seed}"
                    values += [v for v in (num(r[f"{key}_k{k}_px"]) for r in cond_rows) if v is not None]
                if not values:
                    continue
                kp_rows.append({
                    "condition": cond, "group": group, "keypoint": f"K{k}",
                    "n": len(values),
                    "mean": round(statistics.fmean(values), 4),
                    "median": round(statistics.median(values), 4),
                })
    out_kp = R2_EVAL / "r14_hole_stress_keypoints.csv"
    with out_kp.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(kp_rows[0].keys()))
        writer.writeheader()
        writer.writerows(kp_rows)
    print(f"写入 {out_kp.name}：{len(kp_rows)} 行")

    # 逐图胜负与配对检验：同 seed 同图配对（S8-full vs E120、S8-full vs S8-nogen）
    pairs = [("S8-full", "E120", 5), ("S8-full", "S8-nogen", 3)]
    win_rows: list[dict] = []
    for cond in conditions:
        cond_rows = [r for r in rows if r["condition"] == cond]
        for group_a, group_b, n in pairs:
            diffs, wins, loses, ties = [], 0, 0, 0
            a_all, b_all = [], []
            for seed in range(n):
                for r in cond_rows:
                    a = num(r[f"{group_a}_s{seed}_nme"])
                    b = num(r[f"{group_b}_s{seed}_nme"])
                    if a is None or b is None:
                        continue
                    a_all.append(a)
                    b_all.append(b)
                    diffs.append(a - b)
                    if a < b:
                        wins += 1
                    elif a > b:
                        loses += 1
                    else:
                        ties += 1
            if not a_all:
                continue
            mean_a, mean_b = statistics.fmean(a_all), statistics.fmean(b_all)
            win_rows.append({
                "condition": cond, "pair": f"{group_a} vs {group_b}",
                "n_pairs": len(a_all),
                "mean_a": round(mean_a, 6), "mean_b": round(mean_b, 6),
                "delta_pct": round((mean_a / mean_b - 1) * 100, 2),
                "wins": wins, "loses": loses, "ties": ties,
                "win_rate_pct": round(wins / len(a_all) * 100, 2),
                "mean_diff": round(statistics.fmean(diffs), 6),
            })
    out_win = R2_EVAL / "r14_hole_stress_winrate.csv"
    with out_win.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(win_rows[0].keys()))
        writer.writeheader()
        writer.writerows(win_rows)
    print(f"写入 {out_win.name}：{len(win_rows)} 行")

    # 聚合表：条件 × 组（跨 seed 的均值/std/跨度 + 命中区间）；文档里的每个均值/跨度都从这张表查
    agg_rows: list[dict] = []
    for cond in conditions:
        block = [r for r in summary if r["condition"] == cond]
        hole = block[0]["hole_pct"]
        for group, _ in GROUPS:
            rows_g = [r for r in block if r["group"] == group and r["nme"] != ""]
            if not rows_g:
                continue
            values = [float(r["nme"]) for r in rows_g]
            hits = [int(r["matched"]) for r in block if r["group"] == group]
            k3 = [float(r["k3_px"]) for r in block if r["group"] == group and r["k3_px"] != ""]
            mean = statistics.fmean(values)
            std = statistics.stdev(values) if len(values) > 1 else 0.0
            agg_rows.append({
                "condition": cond, "hole_pct": hole, "group": group,
                "n_seed": len(values),
                "mean": round(mean, 6), "std": round(std, 6),
                "min": round(min(values), 6), "max": round(max(values), 6),
                "span_pct": round((max(values) - min(values)) / min(values) * 100, 2),
                "hits_min": min(hits) if hits else "", "hits_max": max(hits) if hits else "",
                "total": int(block[0]["total"]),
                "k3_mean": round(statistics.fmean(k3), 4) if k3 else "",
                "n_image_means": len(values),
            })
    out_agg = R2_EVAL / "r14_hole_stress_agg.csv"
    with out_agg.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(agg_rows[0].keys()))
        writer.writeheader()
        writer.writerows(agg_rows)
    print(f"写入 {out_agg.name}：{len(agg_rows)} 行")

    # 终端汇总
    print(f"\n{'条件':<8}{'空洞%':>8}{'E120':>11}{'S8-nogen':>11}{'S8-full':>11}{'Δ(full-E120)%':>16}{'K3full':>9}{'K3e120':>9}")
    for cond in conditions:
        block = [r for r in summary if r["condition"] == cond]
        hole = block[0]["hole_pct"]

        def agg(group: str) -> tuple[float, float]:
            vals = [float(r["nme"]) for r in block if r["group"] == group and r["nme"] != ""]
            return statistics.fmean(vals), (statistics.stdev(vals) if len(vals) > 1 else 0.0)

        e_m, e_s = agg("E120")
        n_m, n_s = agg("S8-nogen")
        f_m, f_s = agg("S8-full")
        k3_full = statistics.fmean([float(r["k3_px"]) for r in block
                                    if r["group"] == "S8-full" and r["k3_px"] != ""])
        k3_base = statistics.fmean([float(r["k3_px"]) for r in block
                                    if r["group"] == "E120" and r["k3_px"] != ""])
        print(f"{cond:<8}{hole:>8.2f}{e_m:>11.6f}{n_m:>11.6f}{f_m:>11.6f}"
              f"{(f_m / e_m - 1) * 100:>16.2f}{k3_full:>9.2f}{k3_base:>9.2f}")

    print("\n逐图胜负（同 seed 同图配对）")
    for r in win_rows:
        print(f"  {r['condition']:<8}{r['pair']:<22}{r['wins']:>4}:{r['loses']:<4}"
              f"({r['win_rate_pct']:>6}%)  Δ{r['delta_pct']:>7}%")


if __name__ == "__main__":
    main()
